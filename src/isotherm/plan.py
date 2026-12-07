"""Plans are DAGs of tool calls.

A planner (Claude or the offline router) returns steps with dependencies.
Arguments may reference facts from earlier steps as "$S1.mean_musd"; the
executor resolves them once S1 has run, so a step like "how much worse is El
Nino than La Nina" is a `calculate` that waits on two `nav_at_risk` steps that
run in parallel.

Validation happens before anything runs: unknown tools, bad arguments,
dangling or cyclic dependencies and over-budget plans are rejected with
reasons the planner can fix.
"""
from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field

from .tools import REGISTRY, ToolError, validate

REF = re.compile(r"^\$(S\d+)\.([A-Za-z0-9_:+\-. ]+)$")
MAX_STEPS = 12


class Step(BaseModel):
    id: str = Field(description="S1, S2, ...")
    tool: str
    args_json: str = Field(description="JSON object of arguments for the tool. Use \"$S1.fact_key\" to pass a fact from an earlier step.")
    depends_on: list[str] = Field(default_factory=list)
    purpose: str = Field(description="One short line: what this step answers.")

    def args(self) -> dict[str, Any]:
        return json.loads(self.args_json or "{}")


class Plan(BaseModel):
    reasoning: str = Field(description="Two or three sentences on how the question breaks down.")
    in_scope: bool = Field(description="False if no tool can answer the question.")
    steps: list[Step]


def _refs(obj: Any) -> list[tuple[str, str]]:
    out = []
    if isinstance(obj, str):
        m = REF.match(obj)
        if m:
            out.append((m.group(1), m.group(2)))
    elif isinstance(obj, dict):
        for v in obj.values():
            out += _refs(v)
    elif isinstance(obj, list):
        for v in obj:
            out += _refs(v)
    return out


def _placeholder(obj: Any) -> Any:
    """Swap refs for a dummy number so argument shapes can be validated up front."""
    if isinstance(obj, str) and REF.match(obj):
        return 1.0
    if isinstance(obj, dict):
        return {k: _placeholder(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_placeholder(v) for v in obj]
    return obj


def validate_plan(p: Plan) -> list[str]:
    errs: list[str] = []
    if not p.in_scope:
        return errs
    if not p.steps:
        errs.append("plan has no steps")
    if len(p.steps) > MAX_STEPS:
        errs.append(f"plan has {len(p.steps)} steps; the budget is {MAX_STEPS}")
    ids = [s.id for s in p.steps]
    if len(set(ids)) != len(ids):
        errs.append("step ids are not unique")
    known = set(ids)
    for s in p.steps:
        if s.tool not in REGISTRY:
            errs.append(f"{s.id}: unknown tool '{s.tool}'")
            continue
        try:
            a = s.args()
        except json.JSONDecodeError as e:
            errs.append(f"{s.id}: args_json is not valid JSON ({e.msg})")
            continue
        for dep in s.depends_on:
            if dep not in known:
                errs.append(f"{s.id}: depends on unknown step {dep}")
        for dep, _ in _refs(a):
            if dep not in s.depends_on:
                errs.append(f"{s.id}: references {dep} but does not list it in depends_on")
        try:
            validate(s.tool, _placeholder(a))
        except ToolError as e:
            errs.append(f"{s.id}: {e}")
    if not errs and _has_cycle(p):
        errs.append("dependencies contain a cycle")
    return errs


def _has_cycle(p: Plan) -> bool:
    graph = {s.id: set(s.depends_on) for s in p.steps}
    seen, stack = set(), set()

    def visit(n: str) -> bool:
        if n in stack:
            return True
        if n in seen:
            return False
        stack.add(n)
        if any(visit(d) for d in graph.get(n, ())):
            return True
        stack.discard(n)
        seen.add(n)
        return False

    return any(visit(n) for n in graph)


def levels(p: Plan) -> list[list[Step]]:
    """Topological layers: every step in a layer can run at the same time."""
    done: set[str] = set()
    remaining = list(p.steps)
    out = []
    while remaining:
        layer = [s for s in remaining if set(s.depends_on) <= done]
        if not layer:
            raise ValueError("cycle")
        out.append(layer)
        done |= {s.id for s in layer}
        remaining = [s for s in remaining if s.id not in done]
    return out
