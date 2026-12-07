"""The same agent, as a LangGraph state machine.

    START -> guard -> plan -> [approve] -> dispatch => run_step (xN, Send) -> join
                 \\        ^                   ^                               |
                  \\       |                   +------- more layers ----------+
                   \\      |                                                   v
                    \\     +---- replan (critic found a gap) ---- critic <- write
                     \\                                           |   \\
                      +--> finish <------ answer / abstain -------+    +-> revise -> write

Why a second engine: LangGraph gives three things the native loop does not.
  * Fan-out with Send: every step in a DAG layer becomes its own graph task, run
    concurrently, and their results merge through a reducer.
  * Checkpointing: state is saved after every node, so a run can be paused and
    resumed (and inspected) by thread id.
  * interrupt(): a human can approve or reject the plan before any tool runs.

Both engines share the tools, the ledger, the critic, the backends and the
telemetry, and return the same RunResult, so the eval suite scores both.
"""
from __future__ import annotations

import json
import random
import time
import uuid
from dataclasses import asdict
from typing import Annotated, Any, Callable, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt

from . import critic as critic_mod
from .agent import Budget, RunResult, _corrupt, _resolve
from .guardrails import check_input, sanitize_tool_text
from .ledger import Fact, Ledger
from .llm import Backend
from .plan import Plan, Step, levels, validate_plan
from .telemetry import run_span, span
from .tools import ToolError, call


RESET = [{"__reset__": True}]


def _merge(a: list[dict] | None, b: list[dict] | None) -> list[dict]:
    """Reducer for parallel step results: append, or clear on RESET."""
    if b == RESET:
        return []
    return (a or []) + (b or [])


class State(TypedDict, total=False):
    question: str
    q: str
    flags: list[str]
    plan: dict | None
    plan_feedback: str
    plan_attempts: int
    layers: list[list[str]]          # step ids per layer, current plan
    layer_ix: int
    pending: Annotated[list[dict], _merge]   # results from run_step, merged by reducer
    entries: list[dict]              # the ledger, serialisable
    by_step: dict[str, str]
    step_log: list[dict]
    draft: str
    prev: str
    feedback: str
    round: int
    verdicts: list[dict]
    status: str
    answer: str
    reason: str | None


def _ledger(entries: list[dict]) -> Ledger:
    L = Ledger()
    for e in entries:
        L.add(e["tool"], e["args"], e["data"], [Fact(**f) for f in e["facts"]], e.get("step_id"))
    return L


def build(backend: Backend, budget: Budget | None = None, emit: Callable[[str, dict], None] | None = None,
          llm_critic: bool = True, chaos: bool = False, seed: int = 0, approve: bool = False, checkpointer=None):
    budget = budget or Budget()
    emit = emit or (lambda k, p: None)
    rng = random.Random(seed)
    t_start = [time.perf_counter()]

    def traced(name: str):
        def deco(fn):
            def node(state: State):
                with span(f"graph.{name}"):
                    return fn(state)
            node.__name__ = name
            return node
        return deco

    # ---------------------------------------------------------------- nodes
    @traced("guard")
    def guard(s: State):
        t_start[0] = time.perf_counter()
        g = check_input(s["question"])
        emit("guard", {"allowed": g.allowed, "flags": g.flags, "reason": g.reason})
        if not g.allowed:
            return {"status": "blocked", "answer": f"Blocked: {g.reason}.", "reason": g.reason, "flags": g.flags}
        return {"q": g.text, "flags": g.flags, "plan_attempts": 0, "plan_feedback": "", "entries": [], "by_step": {},
                "step_log": [], "round": 0, "verdicts": [], "prev": "", "feedback": "", "pending": RESET}

    @traced("plan")
    def plan_node(s: State):
        L = _ledger(s.get("entries", []))
        fb = s.get("plan_feedback", "")
        try:
            p = backend.plan(s["q"], s["flags"], fb, L if L.entries else None)
            errs = validate_plan(p)
        except Exception as e:  # malformed model output
            p, errs = None, [f"planner output could not be parsed: {e}"]
        attempts = s.get("plan_attempts", 0) + 1
        if p is not None:
            emit("plan", {"plan": p, "errors": errs, "attempt": attempts - 1})
        if errs:
            return {"plan": None, "plan_feedback": "\n".join(errs), "plan_attempts": attempts}
        if s.get("round", 0) > 0 and L.entries:  # a replan adds steps under fresh ids
            tag = f"R{s['round']}"
            for st in p.steps:
                st.args_json = st.args_json.replace('"$S', f'"${tag}S')
                st.id, st.depends_on = tag + st.id, [tag + d for d in st.depends_on]
        return {"plan": p.model_dump(), "plan_feedback": "", "plan_attempts": attempts,
                "layers": [[x.id for x in layer] for layer in levels(p)] if p.in_scope else [], "layer_ix": 0}

    def after_plan(s: State):
        if s.get("plan") is None:
            return "plan" if s.get("plan_attempts", 0) < budget.max_plan_attempts else "finish"
        if not s["plan"]["in_scope"]:
            return "finish"
        return "approve" if approve else "dispatch"

    @traced("approve")
    def approve_node(s: State):
        ok = interrupt({"plan": s["plan"]})
        if not ok:
            return {"status": "abstained", "answer": "Plan rejected by the reviewer; nothing was run.",
                    "reason": "plan rejected"}
        return {}

    def after_approve(s: State):
        return "finish" if s.get("status") else "dispatch"

    @traced("dispatch")
    def dispatch(s: State):
        return {"pending": RESET}

    def fan_out(s: State):
        steps = {st["id"]: st for st in s["plan"]["steps"]}
        ids = s["layers"][s["layer_ix"]]
        sends = []
        for sid in ids:
            st = steps[sid]
            if any(d not in s["by_step"] for d in st["depends_on"]):
                continue
            sends.append(Send("run_step", {"step": st, "entries": s["entries"], "by_step": s["by_step"]}))
        return sends or ["join"]

    def run_step(arg: dict):
        st = Step(**arg["step"])
        L = _ledger(arg["entries"])
        with span("tool." + st.tool, **{"gen_ai.tool.name": st.tool, "isotherm.step": st.id,
                                        "gen_ai.tool.call.arguments": st.args_json[:500]}) as sp:
            t0 = time.perf_counter()
            args_json, status, err = st.args_json, "ok", None
            for attempt in range(budget.retries_per_step + 1):
                try:
                    args = _resolve(json.loads(args_json), arg["by_step"], L)
                    e, _ = call(st.tool, args, Ledger(), st.id)  # id assigned at join, in plan order
                    data = {k: sanitize_tool_text(v) if isinstance(v, str) else v for k, v in e.data.items()}
                    return {"pending": [{"step": st.model_dump() | {"args_json": args_json}, "status": status,
                                         "tool": e.tool, "args": e.args, "data": data,
                                         "facts": [asdict(f) for f in e.facts],
                                         "ms": (time.perf_counter() - t0) * 1000}]}
                except (ToolError, json.JSONDecodeError) as ex:
                    err = str(ex)
                    sp.add_event("tool_error", {"message": err[:300]})
                    fixed = backend.repair(st, err) if attempt < budget.retries_per_step else None
                    if not fixed:
                        break
                    args_json, status = fixed, "repaired"
            sp.set_attribute("isotherm.error", (err or "")[:300])
            return {"pending": [{"step": st.model_dump(), "status": "failed", "error": err, "ms": 0.0}]}

    @traced("join")
    def join(s: State):
        order = {sid: i for i, sid in enumerate(x["id"] for x in s["plan"]["steps"])}
        entries, by_step, log = list(s["entries"]), dict(s["by_step"]), list(s["step_log"])
        done_ids = {r["step"]["id"] for r in s.get("pending", [])}
        for r in sorted(s.get("pending", []), key=lambda r: order[r["step"]["id"]]):
            eid = None
            if r["status"] != "failed":
                eid = f"E{len(entries) + 1}"
                entries.append({"tool": r["tool"], "args": r["args"], "data": r["data"], "facts": r["facts"],
                                "step_id": r["step"]["id"]})
                by_step[r["step"]["id"]] = eid
            rec = {"id": r["step"]["id"], "tool": r["step"]["tool"], "args": r["step"]["args_json"],
                   "status": r["status"], "entry": eid, "error": r.get("error"), "ms": round(r["ms"], 2),
                   "purpose": r["step"]["purpose"]}
            log.append(rec)
            emit("step_dict", rec)
        for sid in s["layers"][s["layer_ix"]]:
            if sid not in done_ids:
                rec = {"id": sid, "tool": next(x["tool"] for x in s["plan"]["steps"] if x["id"] == sid),
                       "args": "", "status": "skipped", "entry": None, "error": "a dependency failed", "ms": 0.0, "purpose": ""}
                log.append(rec)
                emit("step_dict", rec)
        return {"entries": entries, "by_step": by_step, "step_log": log, "layer_ix": s["layer_ix"] + 1, "pending": RESET}

    def after_join(s: State):
        if s["layer_ix"] < len(s["layers"]):
            return "dispatch"
        return "write" if s["entries"] else "finish"

    @traced("write")
    def write(s: State):
        L = _ledger(s["entries"])
        draft = backend.write(s["q"], L, s["flags"], s.get("feedback", ""), s.get("prev", ""))
        if chaos and s.get("round", 0) == 0:
            draft = _corrupt(draft, rng)
            emit("chaos", {"draft": draft})
        emit("draft", {"round": s.get("round", 0), "text": draft})
        return {"draft": draft}

    @traced("critic")
    def critic(s: State):
        L = _ledger(s["entries"])
        v = critic_mod.check(s["draft"], L, s["q"])
        if llm_critic:
            v.issues += backend.critique(s["q"], s["draft"], L)
        emit("verdict", {"round": s["round"], "verdict": v})
        rec = {"passed": v.passed, "groundedness": v.groundedness, "checked": v.numbers_checked,
               "issues": [asdict(i) for i in v.issues]}
        out: dict[str, Any] = {"verdicts": s["verdicts"] + [rec]}
        if v.passed:
            out.update(status="answered", answer=s["draft"])
        elif s["round"] >= budget.max_revisions or backend.usage.cost_usd > budget.max_cost_usd \
                or time.perf_counter() - t_start[0] > budget.max_seconds:
            out.update(status="abstained", answer=s["draft"],
                       reason="critic still found unsupported claims after the revision budget")
        else:
            gaps = [i.message for i in v.issues if i.kind == "semantic:unanswered"]
            out.update(round=s["round"] + 1, prev=s["draft"], feedback=v.feedback(),
                       plan_feedback="\n".join(gaps), plan_attempts=0)
        return out

    def after_critic(s: State):
        if s.get("status"):
            return "finish"
        return "plan" if s.get("plan_feedback") else "write"

    @traced("finish")
    def finish(s: State):
        if s.get("status"):
            return {}
        if s.get("plan") is None:
            return {"status": "abstained", "answer": "I could not build a valid plan for that question.",
                    "reason": "planning failed"}
        if not s["plan"]["in_scope"]:
            return {"status": "abstained", "reason": "out of scope",
                    "answer": ("That is outside what isotherm's data covers: physical climate risk on its 36-asset "
                               "portfolio, green bond allocation reports, and new pension commitments.")}
        return {"status": "abstained", "answer": "Every tool call failed, so there is no evidence to answer from.",
                "reason": "no evidence"}

    # ---------------------------------------------------------------- wiring
    g = StateGraph(State)
    for name, fn in (("guard", guard), ("plan", plan_node), ("approve", approve_node), ("dispatch", dispatch),
                     ("run_step", run_step), ("join", join), ("write", write), ("critic", critic), ("finish", finish)):
        g.add_node(name, fn)
    g.add_edge(START, "guard")
    g.add_conditional_edges("guard", lambda s: "finish" if s.get("status") else "plan", ["plan", "finish"])
    g.add_conditional_edges("plan", after_plan, ["plan", "approve", "dispatch", "finish"])
    g.add_conditional_edges("approve", after_approve, ["dispatch", "finish"])
    g.add_conditional_edges("dispatch", fan_out, ["run_step", "join"])
    g.add_edge("run_step", "join")
    g.add_conditional_edges("join", after_join, ["dispatch", "write", "finish"])
    g.add_edge("write", "critic")
    g.add_conditional_edges("critic", after_critic, ["write", "plan", "finish"])
    g.add_edge("finish", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())


class GraphAgent:
    """Drop-in for agent.Agent that runs the LangGraph engine."""

    def __init__(self, backend: Backend, budget: Budget | None = None, on_event=None, llm_critic: bool = True,
                 chaos: bool = False, seed: int = 0, approver: Callable[[dict], bool] | None = None) -> None:
        self.b = backend
        self.on_event = on_event or (lambda k, p: None)
        self.approver = approver
        self.app = build(backend, budget, self._emit, llm_critic, chaos, seed, approve=approver is not None)

    def _emit(self, kind: str, p: dict) -> None:
        if kind == "step_dict":
            from .agent import StepResult

            r = StepResult(Step(id=p["id"], tool=p["tool"], args_json=p["args"] or "{}", depends_on=[],
                                purpose=p["purpose"]), p["status"], p["entry"], p["error"], p["ms"])
            self.on_event("step", {"result": r})
        else:
            self.on_event(kind, p)

    def run(self, question: str) -> RunResult:
        run_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        cfg = {"configurable": {"thread_id": run_id}, "recursion_limit": 80}
        t0 = time.perf_counter()
        with run_span(run_id, question) as root:
            root.set_attribute("isotherm.backend", self.b.name)
            root.set_attribute("isotherm.engine", "langgraph")
            state = self.app.invoke({"question": question}, cfg)
            while "__interrupt__" in state:
                ok = self.approver(state["__interrupt__"][0].value) if self.approver else True
                state = self.app.invoke(Command(resume=ok), cfg)
            root.set_attribute("isotherm.status", state.get("status", "abstained"))
            root.set_attribute("isotherm.cost_usd", round(self.b.usage.cost_usd, 6))
        res = RunResult(
            run_id=run_id, question=question, backend=self.b.name, status=state.get("status", "abstained"),
            answer=state.get("answer", ""), plan=state.get("plan"), steps=state.get("step_log", []),
            ledger={f"E{i + 1}": {"tool": e["tool"], "args": e["args"], "facts": e["facts"]}
                    for i, e in enumerate(state.get("entries", []))},
            verdicts=state.get("verdicts", []), flags=state.get("flags", []), usage=asdict(self.b.usage),
            seconds=round(time.perf_counter() - t0, 3), reason=state.get("reason"))
        res.save()
        self.on_event("done", {"result": res})
        return res


def mermaid() -> str:
    from .llm import OfflineBackend

    return build(OfflineBackend(), approve=True).get_graph().draw_mermaid()
