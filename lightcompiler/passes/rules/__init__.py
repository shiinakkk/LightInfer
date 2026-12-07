"""Switchable optimization rules auto-discovered by PassManager.

Drop any new `.py` file with `@register_rule(...)` into this directory and it will be
automatically discovered, ordered, toggled via FusionConfig, SSA-verified, and explained.
"""
