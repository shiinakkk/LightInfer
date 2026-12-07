"""PassManager: Auto-discovered, topologically ordered, SSA-verified compiler rule runner.

New optimization rules are added by dropping a `.py` file into `lightcompiler/rules/`
(or loading a plugin via `--plugins`) decorated with `@register_rule(...)` — zero edits
to `lowering.py` or `passes.py`.

Features:
1. Auto-discovery (`pkgutil.iter_modules`) of all modules under `lightcompiler.rules`.
2. Deterministic ordering via `after=(...)` dependency DAG + `priority` descending (cycle detection).
3. Unified toggle checks (`FusionConfig.disable_fusions` / `only_fusions`) and phase filtering.
4. Automatic per-pass SSA dataflow verification (`verify_graph_ssa`) catching broken rewrites immediately.
5. Structured `PassExecutionLog` and human-readable `explain()` report.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from lightcompiler.ir import MacroGraph
from lightcompiler.passes.common import is_rule_enabled
from lightcompiler.passes.pipeline import ALL_STAGES, CORE_PASS_MODULES, StageName
from lightinfer.config import EngineConfig

RuleStatus = Literal["applied", "noop", "disabled", "skipped_phase"]
RuleFn = Callable[..., MacroGraph]

_DIRECT_FORWARD_ARGS = frozenset({"input_ids", "weights", "states", "ctx"})


@dataclass(frozen=True)
class RuleEntry:
    name: str
    stage: StageName
    fn: RuleFn
    phases: tuple[str, ...] = ("prefill", "decode", "verify")
    priority: int = 50
    after: tuple[str, ...] = ()
    required: bool = False
    description: str = ""
    accepts_phase: bool = False


@dataclass(frozen=True)
class PassRecord:
    name: str
    stage: str
    phase: str
    status: RuleStatus
    nodes_before: int
    nodes_after: int
    elapsed_ms: float
    changed: bool
    source: str = "rule"  # "rule" | "core" | "plugin"


@dataclass
class PassExecutionLog:
    """Audit trail of every compiler pass executed across all phases."""

    records: list[PassRecord] = field(default_factory=list)

    def add(self, rec: PassRecord) -> None:
        self.records.append(rec)

    def for_phase(self, phase: str) -> list[PassRecord]:
        return [r for r in self.records if r.phase == phase]

    def applied_rules(self, phase: str | None = None) -> list[str]:
        recs = self.records if phase is None else self.for_phase(phase)
        return [r.name for r in recs if r.status == "applied"]

    def explain(self, phase: str | None = None) -> str:
        """Render a readable summary of every pass: status, node delta, and elapsed time."""
        recs = self.records if phase is None else self.for_phase(phase)
        if not recs:
            return "(no compiler passes recorded)"
        phases_seen: list[str] = []
        for r in recs:
            if r.phase not in phases_seen:
                phases_seen.append(r.phase)

        lines: list[str] = ["=== LightCompiler Pass Execution Plan ==="]
        for ph in phases_seen:
            lines.append(f"\n[{ph}]")
            for r in recs:
                if r.phase != ph:
                    continue
                delta = r.nodes_after - r.nodes_before
                delta_str = f"{r.nodes_before} -> {r.nodes_after} ({delta:+d})" if delta != 0 else f"{r.nodes_after}"
                tag = f"[{r.status.upper():13s}]"
                lines.append(
                    f"  {tag} {r.stage:12s} | {r.name:30s} | nodes: {delta_str:18s} | {r.elapsed_ms:.2f} ms"
                )
        return "\n".join(lines)


_RULE_REGISTRY: dict[str, RuleEntry] = {}
_DISCOVERED: bool = False


def _fn_accepts_phase(fn: Callable[..., Any]) -> bool:
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params):
        return True
    if "phase" in sig.parameters:
        return True
    positional = [
        p
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    return len(positional) >= 3


def register_rule(
    name: str,
    *,
    stage: StageName,
    phases: tuple[str, ...] = ("prefill", "decode", "verify"),
    priority: int = 50,
    after: tuple[str, ...] = (),
    required: bool = False,
    description: str = "",
) -> Callable[[RuleFn], RuleFn]:
    """Decorator registering a compiler pass (core or switchable rule) for auto-execution."""

    def _decorator(fn: RuleFn) -> RuleFn:
        _RULE_REGISTRY[name] = RuleEntry(
            name=name,
            stage=stage,
            fn=fn,
            phases=tuple(phases),
            priority=priority,
            after=tuple(after),
            required=required,
            description=description or ((fn.__doc__ or "").strip().splitlines()[0] if fn.__doc__ else ""),
            accepts_phase=_fn_accepts_phase(fn),
        )
        return fn

    return _decorator


def unregister_rule(name: str) -> None:
    """Remove a registered rule by name (primarily for test isolation)."""
    _RULE_REGISTRY.pop(name, None)


def discover_builtin_rules(*, force: bool = False) -> None:
    """Auto-discover and import all core pass modules and rule modules under `lightcompiler.passes.rules`."""
    global _DISCOVERED
    if _DISCOVERED and not force:
        return
    # Mark early to prevent re-entrant discovery during module imports
    _DISCOVERED = True

    for mod_name in CORE_PASS_MODULES:
        importlib.import_module(mod_name)

    import lightcompiler.passes.rules as rules_pkg

    for mod_info in pkgutil.iter_modules(rules_pkg.__path__):
        if mod_info.name.startswith("_"):
            continue
        importlib.import_module(f"lightcompiler.passes.rules.{mod_info.name}")


def list_registered_rules(*, stage: StageName | None = None) -> list[RuleEntry]:
    """Return all registered passes (after auto-discovering built-ins), topologically ordered."""
    discover_builtin_rules()
    entries = [r for r in _RULE_REGISTRY.values() if stage is None or r.stage == stage]
    if stage is not None:
        return topological_sort_rules(entries)
    ordered: list[RuleEntry] = []
    for st in ALL_STAGES:
        ordered.extend(topological_sort_rules([r for r in entries if r.stage == st]))
    return ordered


def topological_sort_rules(rules: list[RuleEntry]) -> list[RuleEntry]:
    """Order rules respecting `after=(...)` dependencies and `priority` descending; raise on cycles."""
    by_name = {r.name: r for r in rules}
    in_degree: dict[str, int] = {r.name: 0 for r in rules}
    dependents: dict[str, list[str]] = {r.name: [] for r in rules}

    for r in rules:
        for dep in r.after:
            if dep == r.name:
                raise ValueError(f"Cyclic rule dependency: rule '{r.name}' depends on itself")
            if dep in by_name:
                in_degree[r.name] += 1
                dependents[dep].append(r.name)

    ready = [r for r in rules if in_degree[r.name] == 0]
    ordered: list[RuleEntry] = []

    while ready:
        # Deterministic: highest priority first, then alphabetical name
        ready.sort(key=lambda r: (-r.priority, r.name))
        cur = ready.pop(0)
        ordered.append(cur)
        for nxt_name in dependents[cur.name]:
            in_degree[nxt_name] -= 1
            if in_degree[nxt_name] == 0:
                ready.append(by_name[nxt_name])

    if len(ordered) != len(rules):
        remaining = sorted(name for name, deg in in_degree.items() if deg > 0)
        raise ValueError(f"Cyclic rule dependency detected among rules: {remaining}")
    return ordered


def verify_graph_ssa(graph: MacroGraph, *, pass_name: str = "<unknown>") -> None:
    """Fast O(N) SSA dataflow check run automatically after every compiler pass.

    Ensures no pass leaves dangling tensor references or drops graph outputs.
    """
    defined: set[str] = {t.name for t in graph.inputs} | set(_DIRECT_FORWARD_ARGS)
    for node in graph.nodes:
        for inp in node.inputs:
            if inp.name not in defined:
                raise ValueError(
                    f"SSA verification failed after pass '{pass_name}': "
                    f"node '{node.name}' ({node.target_lightop or node.semantic_op}) "
                    f"reads undefined tensor '{inp.name}'"
                )
        for out in node.outputs:
            defined.add(out.name)
    for out in graph.outputs:
        if out.name not in defined:
            raise ValueError(
                f"SSA verification failed after pass '{pass_name}': "
                f"graph output '{out.name}' is never produced"
            )


def _graph_fingerprint(graph: MacroGraph) -> tuple[Any, ...]:
    return (
        len(graph.nodes),
        tuple(
            (
                n.name,
                n.semantic_op,
                n.target_lightop,
                tuple(t.name for t in n.inputs),
                tuple(t.name for t in n.outputs),
                n.weights,
                n.state_name,
                tuple(sorted((k, repr(v)) for k, v in n.attrs.items())),
            )
            for n in graph.nodes
        ),
    )


class PassManager:
    """Coordinates all `@register_rule` passes (core & optional) and external `IRPass` plugins."""

    def __init__(self, *, verify_ssa: bool = True, log: PassExecutionLog | None = None) -> None:
        discover_builtin_rules()
        self.verify_ssa = verify_ssa
        self.log = log if log is not None else PassExecutionLog()

    def run_pipeline(
        self,
        stages: tuple[StageName, ...],
        graph: MacroGraph,
        cfg: EngineConfig,
        phase: str,
        *,
        include_plugins: bool = False,
    ) -> MacroGraph:
        """Execute an ordered tuple of pipeline stages end-to-end."""
        cur = graph
        for st in stages:
            cur = self.run_stage(st, cur, cfg, phase, include_plugins=include_plugins)
        return cur

    def run_stage(
        self,
        stage: StageName,
        graph: MacroGraph,
        cfg: EngineConfig,
        phase: str,
        *,
        include_plugins: bool = False,
    ) -> MacroGraph:
        """Run all registered `@register_rule` passes (and optional IRPass plugins) for `stage`."""
        cur = graph
        rules = list_registered_rules(stage=stage)

        for entry in rules:
            n_before = len(cur.nodes)
            src_kind = "core" if entry.required else "rule"
            if phase != "all" and phase not in entry.phases:
                self.log.add(
                    PassRecord(
                        name=entry.name,
                        stage=stage,
                        phase=phase,
                        status="skipped_phase",
                        nodes_before=n_before,
                        nodes_after=n_before,
                        elapsed_ms=0.0,
                        changed=False,
                        source=src_kind,
                    )
                )
                continue

            if not entry.required and not is_rule_enabled(entry.name, cfg):
                self.log.add(
                    PassRecord(
                        name=entry.name,
                        stage=stage,
                        phase=phase,
                        status="disabled",
                        nodes_before=n_before,
                        nodes_after=n_before,
                        elapsed_ms=0.0,
                        changed=False,
                        source=src_kind,
                    )
                )
                continue

            fp_before = _graph_fingerprint(cur)
            t0 = time.perf_counter()
            if entry.accepts_phase:
                nxt = entry.fn(cur, cfg, phase)
            else:
                nxt = entry.fn(cur, cfg)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            if self.verify_ssa:
                verify_graph_ssa(nxt, pass_name=entry.name)
            changed = _graph_fingerprint(nxt) != fp_before
            self.log.add(
                PassRecord(
                    name=entry.name,
                    stage=stage,
                    phase=phase,
                    status="applied" if changed else "noop",
                    nodes_before=n_before,
                    nodes_after=len(nxt.nodes),
                    elapsed_ms=elapsed_ms,
                    changed=changed,
                    source=src_kind,
                )
            )
            cur = nxt

        if include_plugins and stage in ("pre_lower", "post_lower", "post_fuse"):
            from lightinfer.plugins.protocols import get_ir_passes

            for plugin_pass in get_ir_passes(stage):
                n_before = len(cur.nodes)
                if not is_rule_enabled(plugin_pass.name, cfg):
                    self.log.add(
                        PassRecord(
                            name=plugin_pass.name,
                            stage=stage,
                            phase=phase,
                            status="disabled",
                            nodes_before=n_before,
                            nodes_after=n_before,
                            elapsed_ms=0.0,
                            changed=False,
                            source="plugin",
                        )
                    )
                    continue
                fp_before = _graph_fingerprint(cur)
                t0 = time.perf_counter()
                nxt = plugin_pass.run(cur, cfg)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if self.verify_ssa:
                    verify_graph_ssa(nxt, pass_name=plugin_pass.name)
                changed = _graph_fingerprint(nxt) != fp_before
                self.log.add(
                    PassRecord(
                        name=plugin_pass.name,
                        stage=stage,
                        phase=phase,
                        status="applied" if changed else "noop",
                        nodes_before=n_before,
                        nodes_after=len(nxt.nodes),
                        elapsed_ms=elapsed_ms,
                        changed=changed,
                        source="plugin",
                    )
                )
                cur = nxt

        return cur
