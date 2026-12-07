"""Fold repeated, straight-line layer sections in an exported Python forward.

The flat emitter remains the authority on operator selection and fusion. This
pass sees its actual calls (including a post/pre spanning two layers), changes
local spellings, and shares identical statements across loop iterations. It
does not interpret tensors or depend on a particular model's layer schedule.
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from itertools import pairwise
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from lightcompiler.ir import MacroGraph


_SECTION = re.compile(r"layers\.(\d+)\.([a-zA-Z_]\w*(?:\.[a-zA-Z_]\w*)*)\Z")
_LOCAL = re.compile(r"layer(\d+)_(\w+)\Z")
_HEADING = re.compile(r"    # (Embedding|Output|layers\.\d+\.[\w.]+)\s*\Z")
_WEIGHT_LAYER = re.compile(r"(?<=\blayers\.)(\d+)(?=\.)")
_PROBE_LAYER = re.compile(r"(?<=\bl)(\d+)(?=_)")


class _CannotFold(Exception):
    """The unrolled program is the safe and readable fallback."""


def _local(name: str) -> str:
    m = _LOCAL.fullmatch(name)
    if not m:
        return name
    role = m.group(2)
    # Alternative producers feed the same position in the layer computation.
    # The binding check below rejects this spelling if BOTH values are live.
    return {
        "attn_kda_output": "attn",
        "attn_dsa_output": "attn",
        "attn_gqa_output": "attn",
        "mlp_down_proj": "mlp_output",
        "mlp_experts_output": "mlp_output",
    }.get(role, role)


@dataclass(frozen=True)
class _Step:
    key: str
    text: str = field(compare=False)
    blank_before: bool = field(default=False, compare=False)


def _layer_string(value: str, pattern: re.Pattern, layer: int) -> str | None:
    """Make a layer-relative f-string only for a known weight/probe argument."""
    replaced = False

    def index(m: re.Match) -> str:
        nonlocal replaced
        if str(int(m[0])) != m[0]:
            return m[0]  # an explicitly formatted key, e.g. layers.003.weight
        delta = int(m[0]) - layer
        if delta not in (-1, 0, 1):
            return m[0]
        replaced = True
        return "{layer}" if not delta else ("{layer - 1}" if delta < 0 else "{layer + 1}")

    fmt = pattern.sub(index, value.replace("{", "{{").replace("}", "}}"))
    return "f" + repr(fmt) if replaced else None


class _Bindings:
    """Prove a renamed load still refers to the original flat definition."""

    def __init__(self, fn: ast.FunctionDef):
        self.locals = {
            n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
        }
        self.env = {a.arg: a.arg for a in fn.args.args}
        original_names = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)}
        globals_used = original_names - self.locals
        printed = {_local(n) for n in self.locals}
        unqualified = {n for n in original_names if not _LOCAL.fullmatch(n)}
        if (
            printed & globals_used
            or {_local(n) for n in self.locals if _LOCAL.fullmatch(n)} & unqualified
            or {"range", "layer"} & (original_names | printed)
        ):
            raise _CannotFold

    def check(self, stmt: ast.stmt) -> None:
        if not isinstance(stmt, (ast.Assign, ast.Expr, ast.Delete, ast.Return)):
            raise _CannotFold
        names = [n for n in ast.walk(stmt) if isinstance(n, ast.Name)]
        # Generated statements are straight line: Python evaluates RHS before stores.
        for n in names:
            if (
                isinstance(n.ctx, (ast.Load, ast.Del))
                and n.id in self.locals
                and self.env.get(_local(n.id)) != n.id
            ):
                raise _CannotFold
        if any(
            isinstance(t, (ast.Lambda, ast.NamedExpr, ast.comprehension)) for t in ast.walk(stmt)
        ):
            raise _CannotFold
        for n in names:
            if isinstance(n.ctx, ast.Del):
                self.env.pop(_local(n.id), None)
            elif isinstance(n.ctx, ast.Store):
                self.env[_local(n.id)] = n.id


def _statement(stmt: ast.stmt, lines: list[bytes], layer: int | None, pinned: set[str]) -> _Step:
    """Rewrite only AST-proven tokens; retain the emitter's multiline layout."""
    edits: dict[int, list[tuple[int, int, bytes]]] = {}

    def edit(node: ast.AST, value: str | None) -> None:
        if value is None:
            return
        if node.lineno != node.end_lineno:
            raise _CannotFold
        edits.setdefault(node.lineno - 1, []).append(
            (node.col_offset, node.end_col_offset, value.encode())
        )

    for n in ast.walk(stmt):
        if isinstance(n, ast.Name):
            printed = _local(n.id)
            if printed != n.id:
                edit(n, printed)
        elif layer is not None and isinstance(n, ast.keyword) and n.arg == "layer":
            if (
                isinstance(n.value, ast.Constant)
                and type(n.value.value) is int
                and n.value.value == layer
            ):
                edit(n.value, "layer")
        elif (
            layer is not None
            and isinstance(n, ast.Subscript)
            and (
                (isinstance(n.value, ast.Name) and n.value.id == "weights")
                or (
                    isinstance(n.value, ast.Attribute)
                    and isinstance(n.value.value, ast.Name)
                    and n.value.value.id == "weights"
                    and n.value.attr == "meta"
                )
            )
        ):
            if (
                isinstance(n.slice, ast.Constant)
                and isinstance(n.slice.value, str)
                and n.slice.value not in pinned
            ):
                edit(n.slice, _layer_string(n.slice.value, _WEIGHT_LAYER, layer))
        elif (
            layer is not None
            and isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and isinstance(n.func.value, ast.Name)
            and n.func.value.id == "weights"
            and n.func.attr == "get"
        ):
            if (
                n.args
                and isinstance(n.args[0], ast.Constant)
                and isinstance(n.args[0].value, str)
                and n.args[0].value not in pinned
            ):
                edit(n.args[0], _layer_string(n.args[0].value, _WEIGHT_LAYER, layer))
        elif (
            layer is not None
            and isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "record_probe"
        ):
            if n.args and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str):
                edit(n.args[0], _layer_string(n.args[0].value, _PROBE_LAYER, layer))

    chunk = []
    for i in range(stmt.lineno - 1, stmt.end_lineno):
        line = lines[i][: stmt.end_col_offset] if i == stmt.end_lineno - 1 else lines[i]
        for start, end, text in sorted(edits.get(i, ()), reverse=True):
            line = line[:start] + text + line[end:]
        chunk.append(line[4:].decode())
    text = "\n".join(chunk)
    blank_before = stmt.lineno > 1 and not lines[stmt.lineno - 2].strip()
    return _Step(ast.dump(ast.parse(text).body[0]), text, blank_before)


def _condition(ids: tuple[int, ...], count: int) -> str:
    if len(ids) == 1:
        return f"layer == {ids[0]}"
    if ids == tuple(range(ids[-1] + 1)):
        return f"layer < {ids[-1] + 1}"
    if ids == tuple(range(ids[0], count)):
        return f"layer >= {ids[0]}"
    stride = ids[1] - ids[0]
    if stride > 1 and ids == tuple(range(ids[0] % stride, count, stride)):
        return f"layer % {stride} == {ids[0] % stride}"
    return f"layer in {ids!r}"


def _columns(rows: list[list[_Step]]):
    """Align each row to the most common one, never reordering a statement."""
    base = Counter(map(tuple, rows)).most_common(1)[0][0]
    matches, inserts = [], []
    for row in rows:
        matched = [None] * len(base)
        gaps: dict[int, list[_Step]] = {}
        for _, a, b, c, d in SequenceMatcher(None, base, row, autojunk=False).get_opcodes():
            size = min(b - a, d - c)
            matched[a : a + size] = row[c : c + size]
            if c + size < d:
                gaps[b] = row[c + size : d]
        matches.append(matched)
        inserts.append(gaps)
    for pos in range(len(base) + 1):
        gaps = [g.get(pos, ()) for g in inserts]
        for j in range(max(map(len, gaps), default=0)):
            yield [g[j] if j < len(g) else None for g in gaps]
        if pos != len(base):
            yield [m[pos] for m in matches]


def _select_operand(col: list[_Step | None]) -> list[_Step | None]:
    """Print one common call when only a positional input changes at a boundary."""
    groups: dict[_Step | None, list[int]] = {}
    for i, step in enumerate(col):
        groups.setdefault(step, []).append(i)
    if None in groups or len(groups) != 2:
        return col
    (a, ids), (b, _) = sorted(groups.items(), key=lambda kv: len(kv[1]))
    left, right = (ast.parse(s.text).body[0] for s in (a, b))
    if not all(isinstance(s, ast.Assign) and isinstance(s.value, ast.Call) for s in (left, right)):
        return col
    for x, y in zip(left.value.args, right.value.args):
        if not (isinstance(x, ast.Name) and isinstance(y, ast.Name) and x.id != y.id):
            continue
        first = x.id
        x.id = y.id
        same = ast.dump(left) == b.key
        x.id = first
        if same:
            lines = a.text.splitlines()
            row = lines[x.lineno - 1].encode()
            operand = f"{first} if {_condition(tuple(ids), len(col))} else {y.id}".encode()
            lines[x.lineno - 1] = (row[: x.col_offset] + operand + row[x.end_col_offset :]).decode()
            text = "\n".join(lines)
            return [_Step(ast.dump(ast.parse(text).body[0]), text, a.blank_before)] * len(col)
    return col


def _body(rows: list[list[_Step]]) -> list[str]:
    """Coalesce adjacent choices, so e.g. all dense calls share one guard."""
    n = len(rows)
    sections = []
    for col in _columns(rows):
        col = _select_operand(col)
        groups: dict[_Step | None, list[int]] = {}
        for i, step in enumerate(col):
            groups.setdefault(step, []).append(i)
        partition = tuple(sorted(tuple(group) for group in groups.values()))
        if len(partition) > 8:
            raise _CannotFold  # many unrelated layers don't form a useful template
        if not sections or sections[-1][0] != partition:
            sections.append((partition, {g: [] for g in partition}))
        for g, body in sections[-1][1].items():
            if col[g[0]] is not None:
                body.append(col[g[0]])

    lines = []
    for partition, bodies in sections:
        active = sorted((g for g in partition if bodies[g]), key=lambda g: (len(g), g))
        for j, group in enumerate(active):
            guarded = len(group) != n
            if guarded:
                if j and j == len(partition) - 1:
                    lines.append("        else:")
                else:
                    keyword = "if" if j == 0 else "elif"
                    lines.append(f"        {keyword} {_condition(group, n)}:")
            indent = "            " if guarded else "        "
            for step in bodies[group]:
                if step.blank_before and lines and not lines[-1].endswith(":"):
                    lines.append("")
                lines.extend(indent + line for line in step.text.splitlines())
    return lines


def _layers(paths: list[str]) -> tuple[int, list[str]]:
    if not paths or paths[0] != "embedding" or paths[-1] != "output":
        raise _CannotFold
    kinds = []
    for path in paths[1:-1]:
        m = _SECTION.fullmatch(path)
        if not m:
            raise _CannotFold
        if int(m[1]) == 0:
            kinds.append(m[2])
    if not kinds or len(set(kinds)) != len(kinds):
        raise _CannotFold
    count = (len(paths) - 2) // len(kinds)
    if count < 2 or paths[1:-1] != [f"layers.{i}.{k}" for i in range(count) for k in kinds]:
        raise _CannotFold
    return count, kinds


def fold_layer_loop(
    flat_source: str, graph: MacroGraph, sections: Sequence[tuple[str, int]] | None = None
) -> str:
    """Fold complete, consecutive module sections, or return the input unchanged.

    sections contains (module_path, zero-based physical heading line). If not
    supplied, the exact section headings emitted by forward codegen are used.
    """
    if sections is None:
        sections = [
            (m[1].lower() if m[1] in ("Embedding", "Output") else m[1], i)
            for i, line in enumerate(flat_source.splitlines())
            if (m := _HEADING.fullmatch(line))
        ]
    paths = [p for p, _ in sections]
    graph_paths = {n.attrs.get("module_path") for n in graph.nodes}
    if set(paths) != graph_paths or any(a[1] >= b[1] for a, b in pairwise(sections)):
        return flat_source

    try:
        count, kinds = _layers(paths)
        module = ast.parse(flat_source)
        if len(module.body) != 1 or not isinstance(module.body[0], ast.FunctionDef):
            raise _CannotFold
        fn = module.body[0]
        raw = flat_source.splitlines()
        lines = [s.encode() for s in raw]
        bindings = _Bindings(fn)
        groups: dict[str, list[_Step]] = {p: [] for p in paths}
        located = []
        weight_owners: dict[str, int] = {}
        pinned = set()
        section = 0
        for stmt in fn.body:
            line = stmt.lineno - 1
            if line < sections[0][1]:
                if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Constant):
                    raise _CannotFold
                continue  # function docstring is retained in the source preamble
            while section + 1 < len(sections) and sections[section + 1][1] < line:
                section += 1
            path = paths[section]
            layer_section = _SECTION.fullmatch(path)
            layer = int(layer_section[1]) if layer_section else None
            bindings.check(stmt)
            located.append((path, layer, stmt))
            if layer is not None:
                for n in ast.walk(stmt):
                    if (
                        isinstance(n, ast.Subscript)
                        and isinstance(n.value, ast.Name)
                        and n.value.id == "weights"
                        and isinstance(n.slice, ast.Constant)
                        and isinstance(key := n.slice.value, str)
                        and weight_owners.setdefault(key, layer) != layer
                    ):
                        pinned.add(key)
        for path, layer, stmt in located:
            groups[path].append(_statement(stmt, lines, layer, pinned))
        if any(not body for body in groups.values()):
            raise _CannotFold
        out = raw[: sections[0][1] + 1]
        out += ["    " + line for s in groups["embedding"] for line in s.text.splitlines()]
        out += ["", f"    for layer in range({count}):"]
        for kind in kinds:
            out.append(f"        # {kind}")
            out += _body([groups[f"layers.{i}.{kind}"] for i in range(count)])
            out.append("")
        out.append("    # Output")
        out += ["    " + line for s in groups["output"] for line in s.text.splitlines()]
        return "\n".join(out)
    except (_CannotFold, SyntaxError):
        return flat_source
