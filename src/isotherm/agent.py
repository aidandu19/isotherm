"""The agent loop.

    guard input -> plan -> validate (repair) -> execute DAG in parallel layers
      -> draft -> critic -> [revise | replan for gaps] x N -> guard output
      -> answer, or abstain with reasons

Every stage is a span. Budgets cap steps, model calls, dollars and wall time;
hitting one ends the run with what is verified so far, never with a guess.
"""
from __future__ import annotations

import contextvars
import json
import random
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

from . import critic as critic_mod
from .guardrails import check_input, sanitize_tool_text
from .ledger import Ledger
from .llm import Backend
from .plan import REF, Plan, Step, levels, validate_plan
from .telemetry import run_span, runs_dir, span
from .tools import ToolError, call


@dataclass
class Budget:
    max_revisions: int = 2
    max_plan_attempts: int = 3
    max_tool_calls: int = 20
    max_cost_usd: float = 0.50
    max_seconds: float = 180.0
    retries_per_step: int = 1


@dataclass
class StepResult:
    step: Step
    status: str  # ok | repaired | failed | skipped
    entry_id: str | None = None
    error: str | None = None
    ms: float = 0.0


@dataclass
class RunResult:
    run_id: str
    question: str
    backend: str
    status: str  # answered | abstained | blocked
    answer: str
    plan: dict | None
    steps: list[dict]
    ledger: dict
    verdicts: list[dict]
    flags: list[str]
    usage: dict
    seconds: float
    reason: str | None = None

    def save(self) -> None:
        (runs_dir() / self.run_id / "run.json").write_text(json.dumps(asdict(self), indent=1, default=str))


Event = Callable[[str, dict[str, Any]], None]


def _noop(kind: str, payload: dict[str, Any]) -> None:
    pass


def _resolve(obj: Any, by_step: dict[str, str], ledger: Ledger) -> Any:
    if isinstance(obj, str):
        m = REF.match(obj)
        if m:
            sid, key = m.groups()
            e = ledger.get(by_step.get(sid, ""))
            if e is None:
                raise ToolError(f"{sid} produced no result to reference")
            for f in e.facts:
                if f.key == key:
                    return f.value
            raise ToolError(f"{sid} has no fact '{key}'. Available: {', '.join(f.key for f in e.facts[:15])}")
        return obj
    if isinstance(obj, dict):
        return {k: _resolve(v, by_step, ledger) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_resolve(v, by_step, ledger) for v in obj]
    return obj


def _corrupt(text: str, rng: random.Random) -> str:
    """Chaos mode: change one cited number so the critic has something real to catch."""
    nums = list(re.finditer(r"\$\d[\d,]*\.\d", text))
    if nums:
        m = rng.choice(nums)
        v = float(m.group(0)[1:].replace(",", ""))
        return text[: m.start()] + f"${v * 1.37:,.1f}" + text[m.end():]
    nums = list(re.finditer(r"\b(\d+)(/100|\.\d%)", text))
    if nums:
        m = rng.choice(nums)
        return text[: m.start()] + str(int(m.group(1)) + 13) + m.group(2) + text[m.end():]
    return text


class Agent:
    def __init__(self, backend: Backend, budget: Budget | None = None, on_event: Event | None = None,
                 llm_critic: bool = True, chaos: bool = False, seed: int = 0) -> None:
        self.b = backend
        self.budget = budget or Budget()
        self.emit = on_event or _noop
        self.llm_critic = llm_critic
        self.chaos = chaos
        self.rng = random.Random(seed)

    # ------------------------------------------------------------------ public
    def run(self, question: str) -> RunResult:
        run_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        t0 = time.perf_counter()
        ledger = Ledger()
        steps_out: list[StepResult] = []
        verdicts: list[critic_mod.Verdict] = []
        plan: Plan | None = None
        with run_span(run_id, question) as root:
            root.set_attribute("isotherm.backend", self.b.name)
            status, answer, reason, flags = self._run(question, ledger, steps_out, verdicts, t0, plan_box := [])
            plan = plan_box[0] if plan_box else None
            root.set_attribute("isotherm.status", status)
            root.set_attribute("isotherm.cost_usd", round(self.b.usage.cost_usd, 6))
            root.set_attribute("isotherm.tool_calls", len(ledger.entries))
        res = RunResult(
            run_id=run_id, question=question, backend=self.b.name, status=status, answer=answer,
            plan=plan.model_dump() if plan else None,
            steps=[{"id": s.step.id, "tool": s.step.tool, "args": s.step.args_json, "status": s.status,
                    "entry": s.entry_id, "error": s.error, "ms": round(s.ms, 2), "purpose": s.step.purpose}
                   for s in steps_out],
            ledger={eid: {"tool": e.tool, "args": e.args, "facts": [asdict(f) for f in e.facts]}
                    for eid, e in ledger.entries.items()},
            verdicts=[{"passed": v.passed, "groundedness": v.groundedness, "checked": v.numbers_checked,
                       "issues": [asdict(i) for i in v.issues]} for v in verdicts],
            flags=flags, usage=asdict(self.b.usage), seconds=round(time.perf_counter() - t0, 3), reason=reason)
        res.save()
        self.emit("done", {"result": res})
        return res

    # ---------------------------------------------------------------- internals
    def _over_budget(self, t0: float, ledger: Ledger) -> str | None:
        if self.b.usage.cost_usd > self.budget.max_cost_usd:
            return f"cost budget of ${self.budget.max_cost_usd:.2f} reached"
        if time.perf_counter() - t0 > self.budget.max_seconds:
            return f"time budget of {self.budget.max_seconds:.0f}s reached"
        if len(ledger.entries) >= self.budget.max_tool_calls:
            return f"tool-call budget of {self.budget.max_tool_calls} reached"
        return None

    def _run(self, question, ledger, steps_out, verdicts, t0, plan_box):
        with span("guard.input") as sp:
            g = check_input(question)
            sp.set_attribute("isotherm.flags", ",".join(g.flags))
            sp.set_attribute("isotherm.allowed", g.allowed)
        self.emit("guard", {"allowed": g.allowed, "flags": g.flags, "reason": g.reason})
        if not g.allowed:
            return "blocked", f"Blocked: {g.reason}.", g.reason, g.flags
        q = g.text

        plan = self._plan(q, g.flags, ledger)
        if plan is None:
            return "abstained", "I could not build a valid plan for that question.", "planning failed", g.flags
        plan_box.append(plan)
        if not plan.in_scope:
            msg = ("That is outside what isotherm's data covers: physical climate risk on its 36-asset portfolio, "
                   "green bond allocation reports, and new pension commitments.")
            return "abstained", msg, "out of scope", g.flags

        self._execute(plan, ledger, steps_out)
        if not ledger.entries:
            return "abstained", "Every tool call failed, so there is no evidence to answer from.", "no evidence", g.flags

        draft, prev, feedback = "", "", ""
        for rnd in range(self.budget.max_revisions + 1):
            if (why := self._over_budget(t0, ledger)) and rnd > 0:
                return "abstained", prev or "", why, g.flags
            with span("write", **{"isotherm.round": rnd}):
                draft = self.b.write(q, ledger, g.flags, feedback, prev)
            if self.chaos and rnd == 0:
                draft = _corrupt(draft, self.rng)
                self.emit("chaos", {"draft": draft})
            self.emit("draft", {"round": rnd, "text": draft})
            with span("critic", **{"isotherm.round": rnd}) as sp:
                v = critic_mod.check(draft, ledger, q)
                if self.llm_critic:
                    v.issues += self.b.critique(q, draft, ledger)
                sp.set_attribute("isotherm.passed", v.passed)
                sp.set_attribute("isotherm.groundedness", round(v.groundedness, 4))
                sp.set_attribute("isotherm.issues", len(v.issues))
            verdicts.append(v)
            self.emit("verdict", {"round": rnd, "verdict": v})
            if v.passed:
                return "answered", draft, None, g.flags
            gaps = [i for i in v.issues if i.kind == "semantic:unanswered"]
            if gaps and rnd < self.budget.max_revisions:
                with span("replan", **{"isotherm.round": rnd}):
                    extra = self._plan(q, g.flags, ledger, feedback="\n".join(i.message for i in gaps))
                if extra and extra.in_scope:
                    for s in extra.steps:
                        s.id = f"R{rnd + 1}{s.id}"
                        s.depends_on = [f"R{rnd + 1}{d}" for d in s.depends_on]
                        s.args_json = re.sub(r'"\$(S\d+)\.', lambda m: f'"$R{rnd + 1}{m.group(1)}.', s.args_json)
                    self._execute(extra, ledger, steps_out)
            prev, feedback = draft, v.feedback()
        return "abstained", draft, "critic still found unsupported claims after the revision budget", g.flags

    def _plan(self, q: str, flags: list[str], ledger: Ledger, feedback: str = "") -> Plan | None:
        fb = feedback
        for attempt in range(self.budget.max_plan_attempts):
            with span("plan", **{"isotherm.attempt": attempt}) as sp:
                try:
                    p = self.b.plan(q, flags, fb, ledger if ledger.entries else None)
                except Exception as e:  # malformed model output
                    fb = f"Planner output could not be parsed: {e}"
                    sp.set_attribute("isotherm.error", fb[:300])
                    continue
                errs = validate_plan(p)
                sp.set_attribute("isotherm.steps", len(p.steps))
                sp.set_attribute("isotherm.valid", not errs)
                self.emit("plan", {"plan": p, "errors": errs, "attempt": attempt})
                if not errs:
                    return p
                fb = "\n".join(errs)
                sp.set_attribute("isotherm.errors", fb[:500])
        return None

    def _execute(self, plan: Plan, ledger: Ledger, out: list[StepResult]) -> None:
        by_step: dict[str, str] = {r.step.id: r.entry_id for r in out if r.entry_id}
        for depth, layer in enumerate(levels(plan)):
            with span("execute.layer", **{"isotherm.depth": depth, "isotherm.width": len(layer)}):
                ready = []
                for s in layer:
                    if any(d not in by_step for d in s.depends_on):
                        out.append(StepResult(s, "skipped", error="a dependency failed"))
                        self.emit("step", {"result": out[-1]})
                    else:
                        ready.append(s)
                # copy the OTel context into each worker so tool spans nest under this layer
                ctxs = [contextvars.copy_context() for _ in ready]
                with ThreadPoolExecutor(max_workers=max(1, len(ready))) as pool:
                    results = list(pool.map(lambda sc: sc[1].run(self._run_step, sc[0], ledger, by_step), zip(ready, ctxs)))
                for r in results:
                    out.append(r)
                    if r.entry_id:
                        by_step[r.step.id] = r.entry_id
                    self.emit("step", {"result": r})

    def _run_step(self, s: Step, ledger: Ledger, by_step: dict[str, str]) -> StepResult:
        status = "ok"
        args_json = s.args_json
        last_err = None
        for attempt in range(self.budget.retries_per_step + 1):
            with span("tool." + s.tool, **{"gen_ai.tool.name": s.tool, "isotherm.step": s.id,
                                           "isotherm.attempt": attempt, "gen_ai.tool.call.arguments": args_json[:500]}) as sp:
                t0 = time.perf_counter()
                try:
                    args = _resolve(json.loads(args_json), by_step, ledger)
                    entry, _ = call(s.tool, args, ledger, s.id)
                    for k, v in list(entry.data.items()):
                        if isinstance(v, str):
                            entry.data[k] = sanitize_tool_text(v)
                    sp.set_attribute("isotherm.entry", entry.id)
                    sp.set_attribute("isotherm.facts", len(entry.facts))
                    if attempt:
                        s.args_json = args_json
                    return StepResult(s, status, entry.id, ms=(time.perf_counter() - t0) * 1000)
                except (ToolError, json.JSONDecodeError) as e:
                    last_err = str(e)
                    sp.set_attribute("isotherm.error", last_err[:300])
                    sp.add_event("tool_error", {"message": last_err[:300]})
            fixed = self.b.repair(s, last_err) if attempt < self.budget.retries_per_step else None
            if not fixed:
                break
            args_json, status = fixed, "repaired"
        return StepResult(s, "failed", error=last_err)
