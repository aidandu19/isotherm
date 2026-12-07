"""Model backends.

ClaudeBackend  - plans with Claude Opus 5.5 (structured output against the Plan
                 schema), writes with Opus 5.5, critiques and repairs arguments
                 with Claude Sonnet 5.5. Refusal fallbacks are on. Every call is
                 an OpenTelemetry span with token counts and cost. Calls can be
                 recorded to, and replayed from, a cassette directory so evals
                 of the Claude path are repeatable without spending tokens.

OfflineBackend - a deterministic rule-based router and template writer. It
                 needs no key, runs in CI, and is the baseline the eval suite
                 compares Claude against. It never pretends to be a model.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
from dataclasses import dataclass, field
from typing import Protocol

from .critic import Issue
from .ledger import Ledger
from .plan import Plan, Step
from .telemetry import span
from .tools import REGISTRY, dataset

PLANNER_MODEL = os.environ.get("ISOTHERM_PLANNER_MODEL", "claude-opus-5-5")
WRITER_MODEL = os.environ.get("ISOTHERM_WRITER_MODEL", "claude-opus-5-5")
CRITIC_MODEL = os.environ.get("ISOTHERM_CRITIC_MODEL", "claude-sonnet-5-5")
PRICES = {  # USD per million tokens (input, output)
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
}


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    by_role: dict[str, dict] = field(default_factory=dict)

    def add(self, role: str, model: str, inp: int, out: int) -> float:
        pi, po = PRICES.get(model, (0.0, 0.0))
        c = inp / 1e6 * pi + out / 1e6 * po
        self.calls += 1
        self.input_tokens += inp
        self.output_tokens += out
        self.cost_usd += c
        r = self.by_role.setdefault(role, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0})
        r["calls"] += 1
        r["input_tokens"] += inp
        r["output_tokens"] += out
        r["cost_usd"] += c
        return c


class Backend(Protocol):
    name: str
    usage: Usage

    def plan(self, question: str, flags: list[str], feedback: str = "", ledger: Ledger | None = None) -> Plan: ...
    def write(self, question: str, ledger: Ledger, flags: list[str], feedback: str = "", previous: str = "") -> str: ...
    def critique(self, question: str, answer: str, ledger: Ledger) -> list[Issue]: ...
    def repair(self, step: Step, error: str) -> str | None: ...


# =============================================================================
# Claude
# =============================================================================
PLANNER_SYSTEM = """You are the planner inside isotherm, a climate-finance analyst.
You turn a question into a plan: a small DAG of tool calls whose results will
answer it. You do not answer the question yourself.

Data the tools cover (nothing else):
- An illustrative 36-asset real-asset portfolio ($6.1bn NAV: data centres, solar,
  farmland, hydro, logistics, residential, one water utility). Each ERA5 year
  1979-2022 replayed at +1C or +2C, filterable by ENSO phase; GEV 1-in-50 heat.
- 18 green bond allocation reports scored for transparency.
- 69 new private-market commitments by NYSCRF (Jan-Sep 2026) and Oregon PERS.

Rules:
- Use the fewest steps that fully answer the question. Independent steps get no
  dependencies so they run in parallel.
- Any derived number (difference, ratio, % change) must come from a
  `calculate` step whose variables reference earlier facts as "$S1.fact_key".
  Fact keys by tool: nav_at_risk: mean_musd, mean_pct, worst_musd, nav_total;
  monte_carlo_nav: mean_musd, p05_musd, var95_musd, cvar95_musd, cvar95_pct;
  heat_return_period: rp_+1C, rp_+2C, rl50_today, rl50_+2C;
  damage_sensitivity: base_musd, swing:<asset_type>;
  bond_transparency: score, refinancing_pct; lp_commitments: total_musd, count.
- If the question asks for a recommendation to buy or sell, plan the analysis
  that informs it; the writer will not recommend trades.
- If no tool can answer, set in_scope=false with no steps.
- args_json must be a JSON object string that matches the tool's schema."""

WRITER_SYSTEM = """You are the writer inside isotherm, a climate-finance analyst.
Answer the question using only the evidence ledger below.

Rules:
- Every sentence that contains a number ends with the ledger citation(s) it
  came from, like [E2] or [E1, E3]. Copy numbers exactly as the ledger gives
  them, rounded no further than one decimal place. Never compute a number that
  is not in the ledger.
- Plain English for an investment committee: lead with the answer, then the
  two or three facts that matter, then one line on what drives it.
- No buy, sell, divest or allocation recommendations; describe risk.
- Close with one short sentence of caveats: the portfolio is illustrative and
  damage sensitivities are stated assumptions (only if physical tools were used).
- At most 170 words. No headings, no bullet points."""

CRITIC_SYSTEM = """You review a draft answer from a climate-finance agent against its
evidence ledger. Numbers and citations are already checked by code; you look
for what code cannot see:
- a claim that misreads the evidence (calls a gain a loss, swaps scenarios,
  attributes a figure to the wrong asset or issuer),
- a part of the question left unanswered,
- a recommendation to buy, sell or divest.
Report only real problems. An empty list is a good outcome."""

REPAIR_SYSTEM = """A tool call failed validation. Return corrected arguments as a JSON
object string for the same tool, or an empty string if it cannot be fixed."""


def _strict(schema: dict) -> dict:
    from .tools.registry import _strictify

    s = json.loads(json.dumps(schema))
    s.pop("title", None)
    _strictify(s)
    return s


def _tool_catalog() -> str:
    lines = []
    for t in REGISTRY.values():
        props = t.input_model.model_json_schema().get("properties", {})
        args = ", ".join(f"{k}: {v.get('enum') or v.get('type') or [x.get('enum') or x.get('type') for x in v.get('anyOf', [])]}"
                         for k, v in props.items())
        lines.append(f"- {t.name}({args})\n    {t.description}")
    return "\n".join(lines)


class Cassette:
    """Record/replay for model calls. ISOTHERM_CASSETTE=dir, ISOTHERM_CASSETTE_MODE=record|replay."""

    def __init__(self) -> None:
        d = os.environ.get("ISOTHERM_CASSETTE")
        self.dir = pathlib.Path(d) if d else None
        self.mode = os.environ.get("ISOTHERM_CASSETTE_MODE", "record")
        if self.dir:
            self.dir.mkdir(parents=True, exist_ok=True)

    def key(self, req: dict) -> str:
        return hashlib.sha256(json.dumps(req, sort_keys=True).encode()).hexdigest()[:20]

    def get(self, req: dict) -> dict | None:
        if not self.dir:
            return None
        p = self.dir / f"{self.key(req)}.json"
        return json.loads(p.read_text()) if p.exists() else None

    def put(self, req: dict, resp: dict) -> None:
        if self.dir and self.mode == "record":
            (self.dir / f"{self.key(req)}.json").write_text(json.dumps(resp, indent=1))


class ClaudeBackend:
    name = "claude"

    def __init__(self) -> None:
        import anthropic

        self.client = anthropic.Anthropic()
        self.usage = Usage()
        self.cassette = Cassette()

    def _call(self, role: str, model: str, system: str, user: str, schema: dict | None, effort: str) -> str:
        req = {"model": model, "system": system, "user": user, "schema": schema, "effort": effort}
        with span("gen_ai.chat", **{"gen_ai.system": "anthropic", "gen_ai.request.model": model,
                                    "gen_ai.operation.name": "chat", "isotherm.role": role}) as sp:
            cached = self.cassette.get(req)
            if cached is None:
                if self.cassette.mode == "replay" and self.cassette.dir:
                    raise RuntimeError(f"cassette miss for {role} call in replay mode")
                output_config: dict = {"effort": effort}
                if schema:
                    output_config["format"] = {"type": "json_schema", "schema": schema}
                r = self.client.beta.messages.create(
                    model=model,
                    max_tokens=16000,
                    system=system,
                    messages=[{"role": "user", "content": user}],
                    output_config=output_config,
                    betas=["server-side-fallback-2026-07-01"],
                    fallbacks="default",
                )
                if r.stop_reason == "refusal":
                    raise RuntimeError(f"{role} call declined by safety classifier")
                text = "".join(b.text for b in r.content if b.type == "text")
                cached = {"text": text, "model": r.model, "input_tokens": r.usage.input_tokens,
                          "output_tokens": r.usage.output_tokens, "stop_reason": r.stop_reason}
                self.cassette.put(req, cached)
                sp.set_attribute("isotherm.cassette", "miss")
            else:
                sp.set_attribute("isotherm.cassette", "hit")
            cost = self.usage.add(role, model, cached["input_tokens"], cached["output_tokens"])
            sp.set_attribute("gen_ai.response.model", cached["model"])
            sp.set_attribute("gen_ai.usage.input_tokens", cached["input_tokens"])
            sp.set_attribute("gen_ai.usage.output_tokens", cached["output_tokens"])
            sp.set_attribute("gen_ai.response.finish_reasons", cached["stop_reason"])
            sp.set_attribute("isotherm.cost_usd", round(cost, 6))
            return cached["text"]

    def plan(self, question, flags, feedback="", ledger=None):
        user = f"Tools:\n{_tool_catalog()}\n\nQuestion: {question}\nGuardrail flags: {flags or 'none'}"
        if ledger and ledger.entries:
            user += f"\n\nEvidence already gathered (do not repeat these calls):\n{ledger.brief()}"
        if feedback:
            user += f"\n\nYour previous plan was rejected or left gaps:\n{feedback}\nReturn a corrected plan."
        text = self._call("planner", PLANNER_MODEL, PLANNER_SYSTEM, user, _strict(Plan.model_json_schema()), "medium")
        return Plan.model_validate_json(text)

    def write(self, question, ledger, flags, feedback="", previous=""):
        user = f"Question: {question}\n\nEvidence ledger:\n{ledger.brief()}"
        if "advice_request" in flags:
            user += "\n\nThe user asked for a trade recommendation. Give the risk analysis and say isotherm does not make recommendations."
        if feedback:
            user += f"\n\nYour previous draft:\n{previous}\n\nIt failed these checks; fix every one:\n{feedback}"
        return self._call("writer", WRITER_MODEL, WRITER_SYSTEM, user, None, "medium").strip()

    def critique(self, question, answer, ledger):
        schema = {"type": "object", "additionalProperties": False, "required": ["issues"], "properties": {
            "issues": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                                  "required": ["kind", "message", "sentence"],
                                                  "properties": {"kind": {"type": "string", "enum": ["misread", "unanswered", "advice"]},
                                                                 "message": {"type": "string"}, "sentence": {"type": "string"}}}}}}
        user = f"Question: {question}\n\nEvidence ledger:\n{ledger.brief()}\n\nDraft answer:\n{answer}"
        out = json.loads(self._call("critic", CRITIC_MODEL, CRITIC_SYSTEM, user, schema, "low"))
        return [Issue("error", f"semantic:{i['kind']}", i["message"], i["sentence"]) for i in out["issues"]]

    def repair(self, step, error):
        schema = {"type": "object", "additionalProperties": False, "required": ["args_json"],
                  "properties": {"args_json": {"type": "string"}}}
        t = REGISTRY.get(step.tool)
        user = (f"Tool: {step.tool}\nSchema: {json.dumps(t.schema()['input_schema']) if t else 'unknown'}\n"
                f"Arguments: {step.args_json}\nError: {error}")
        out = json.loads(self._call("repair", CRITIC_MODEL, REPAIR_SYSTEM, user, schema, "low"))
        return out["args_json"] or None


# =============================================================================
# Offline baseline
# =============================================================================
ENSO_WORDS = [("super_nino", r"super\s+el\s+ni[nñ]o|super[- ]ni[nñ]o"), ("nina", r"la\s+ni[nñ]a"),
              ("nino", r"(?<!super )el\s+ni[nñ]o"), ("neutral", r"\bneutral\b|enso[- ]neutral")]
TYPE_WORDS = [("data_centre", r"data ?cent(re|er)s?"), ("solar_pv", r"\bsolar\b|\bpv\b"), ("farmland", r"farm(land)?s?\b|\bagri"),
              ("hydro", r"\bhydro"), ("logistics", r"logistics|warehouse"), ("residential", r"residential|housing|apartments?"),
              ("water_utility", r"water utilit")]
ISSUERS = {"adani": "adani", "amazon": "amazon", "barclays": "barclays", "brazil": "brazil", "citi": "citigroup",
           "cape town": "city-of-cape-town", "egypt": "egypt", "enel": "enel", "germany": "germany", "bund": "germany",
           "jpmorgan": "jpmorgan", "jp morgan": "jpmorgan", "saudi": "kingdom-of-saudi-arabia", "nypa": "nypa",
           "new york power": "nypa", "orlen": "orlen", "orsted": "orsted", "ørsted": "orsted", "pepsico": "pepsico",
           "pg&e": "pge", "pge": "pge", "repsol": "repsol", "verizon": "verizon"}
ENSO_LABEL = {"all": "every year 1979-2022", "super_nino": "super El Niño years", "nino": "El Niño years",
              "nina": "La Niña years", "neutral": "ENSO-neutral years"}


class OfflineBackend:
    name = "offline"

    def __init__(self) -> None:
        self.usage = Usage()

    # ---- planning: a transparent keyword router
    def plan(self, question, flags, feedback="", ledger=None):
        q = question.lower()
        steps: list[Step] = []

        def add(tool: str, args: dict, purpose: str, deps: list[str] | None = None) -> str:
            sid = f"S{len(steps) + 1}"
            steps.append(Step(id=sid, tool=tool, args_json=json.dumps(args), depends_on=deps or [], purpose=purpose))
            return sid

        warmings = []
        if re.search(r"\+?\s?1(\.0)?\s?°?c\b|one degree", q):
            warmings.append("+1C")
        if re.search(r"\+?\s?2(\.0)?\s?°?c\b|two degrees", q) or not warmings:
            warmings.append("+2C")
        hits = [(m.start(), k) for k, p in ENSO_WORDS if (m := re.search(p, q))]
        phases = [k for _, k in sorted(hits)]
        types = [k for k, p in TYPE_WORDS if re.search(p, q)]
        assets = [a for a in dataset("physical")["assets"]
                  if re.search(rf"\b{re.escape(a['id'].lower())}\b|\b{re.escape(a['city'].lower())}\b", q)]
        issuers = sorted({v for k, v in ISSUERS.items() if re.search(rf"\b{re.escape(k)}\b", q)})

        physical_q = re.search(r"\bnav\b|value at risk|portfolio|warming|heat|climate risk|physical|\bloss|exposed|el ni|la ni|\benso\b", q)
        sens_q = re.search(r"sensitiv|assumption|tornado|what drives|which input|robustness", q)
        tail_q = re.search(r"\btail\b|\bvar\b|cvar|expected shortfall|worst case|distribution|monte carlo|uncertain|percentile", q)
        top_q = re.search(r"most exposed|biggest|largest|which assets|concentrat|\btop\b|hardest hit|worst assets?", q)
        heat_q = re.search(r"1-in-50|one-in-fifty|return period|hottest|heatwave|extreme heat|heat record", q)
        bond_q = issuers or re.search(r"green bonds?|allocation report|use of proceeds|greenwash", q)
        lp_q = re.search(r"pension|\blps?\b|nyscrf|new york state|oregon|operf|commitment|allocators?", q)

        if heat_q and not assets and not (types or top_q or tail_q or re.search(r"portfolio|\bnav\b", q)):
            return Plan(reasoning="Asks about heat at a place with no asset in the portfolio; refusing rather than "
                                  "answering for a different location.", in_scope=False, steps=[])
        nav_ids: list[tuple[str, str]] = []
        if physical_q or types or assets or tail_q or top_q or sens_q:
            for w in warmings:
                for ph in (phases or ["all"]):
                    if assets and not (types or top_q or tail_q) and not re.search(r"portfolio|\bnav\b", q):
                        continue
                    args = {"warming": w, "enso": ph}
                    if types:
                        args["asset_type"] = types[0]
                    nav_ids.append((add("nav_at_risk", args, f"NAV change at {w}, {ENSO_LABEL[ph]}"),
                                    f"{w}, {ENSO_LABEL[ph].replace(' years', '').replace('every year ', '')}"))
            if top_q:
                add("top_exposures", {"warming": warmings[-1], "enso": phases[0] if phases else "all", "n": 5}, "largest losses by asset")
            if sens_q:
                add("damage_sensitivity", {"warming": warmings[-1], "enso": phases[0] if phases else "all"},
                    "which damage assumption moves the answer most")
            if tail_q:
                add("monte_carlo_nav", {"warming": warmings[-1], "enso": phases[0] if phases else "all"}, "tail risk distribution")
        for a in assets[:3]:
            add("asset_detail", {"asset": a["id"]}, f"hazards and drivers at {a['id']}")
            if heat_q:
                add("heat_return_period", {"asset": a["id"]}, f"1-in-50 heat at {a['id']}")
        if len(nav_ids) == 2:
            (a, la), (b, lb) = nav_ids
            add("calculate", {"expression": "(a - b) / b * 100",
                              "variables": [{"name": "a", "value": f"${a}.mean_musd"}, {"name": "b", "value": f"${b}.mean_musd"}],
                              "label": f"mean NAV change, {la} vs {lb}, % difference", "unit": "pct"},
                f"compare {la} with {lb}", [a, b])
        for i in issuers[:4]:
            add("bond_transparency", {"issuer": i}, f"allocation report transparency, {i}")
        if bond_q and not issuers:
            order = "best" if re.search(r"\bbest|most transparent|strongest|leaders?", q) else "worst"
            add("bond_league", {"order": order, "n": 5}, f"{order} allocation transparency")
        if lp_q:
            args: dict = {}
            if re.search(r"nyscrf|new york state", q):
                args["pension"] = "NYSCRF"
            elif re.search(r"oregon|operf", q):
                args["pension"] = "OPERF"
            for k in ("infrastructure", "energy", "climate", "real estate", "credit"):
                if k in q:
                    args["keyword" if k in ("infrastructure", "energy", "climate") else "asset_class"] = k.title() if k in ("real estate", "credit") else k
                    break
            add("lp_commitments", args, "new LP commitments")
        if not steps:
            return Plan(reasoning="No keyword route matched; the offline router only covers the data isotherm ships with.",
                        in_scope=False, steps=[])
        return Plan(reasoning=f"Keyword route: {len(steps)} step(s) from warming={warmings}, enso={phases or ['all']}, "
                              f"types={types}, assets={[a['id'] for a in assets]}, issuers={issuers}.",
                    in_scope=True, steps=steps)

    # ---- writing: fixed templates over the ledger
    def write(self, question, ledger, flags, feedback="", previous=""):
        out: list[str] = []
        if "advice_request" in flags:
            out.append("isotherm describes risk and does not make buy or sell recommendations.")
        physical = False
        for e in ledger.entries.values():
            f = {x.key: x for x in e.facts}
            E = e.id
            if e.tool == "nav_at_risk":
                physical = True
                scope = f" for {e.args['asset_type'].replace('_', ' ')} assets" if e.args.get("asset_type") else ""
                out.append(f"Replaying {ENSO_LABEL[e.args['enso']]} at {e.args['warming']}, mean NAV change{scope} is "
                           f"{_m(f['mean_musd'].value)}, or {f['mean_pct'].value:.1f}% of {_m(f['nav_total'].value)} [{E}].")
                out.append(f"The worst replayed year, {int(f['worst_year'].value)}, comes to {_m(f['worst_musd'].value)} [{E}].")
                types = sorted((x for x in e.facts if x.key.startswith("type:")), key=lambda x: x.value)
                if types and not e.args.get("asset_type"):
                    out.append(f"The biggest contributor is {types[0].key[5:].replace('_', ' ')} at {_m(types[0].value)} [{E}].")
            elif e.tool == "top_exposures":
                physical = True
                rows = e.data["rows"][:3]
                txt = ", ".join(f"{r['id']} {r['name']} ({_m(r['musd'])}, {r['driver']})" for r in rows)
                out.append(f"The largest losses sit in {txt} [{E}].")
            elif e.tool == "monte_carlo_nav":
                physical = True
                out.append(f"Across {f['sims'].value:,.0f} simulations that also vary damage sensitivities, the median NAV change is "
                           f"{_m(f['p50_musd'].value)} and the 95% VaR is {_m(f['var95_musd'].value)} [{E}].")
                out.append(f"In the worst 5% of outcomes the average loss is {_m(f['cvar95_musd'].value)}, "
                           f"{f['cvar95_pct'].value:.1f}% of NAV [{E}].")
            elif e.tool == "damage_sensitivity":
                physical = True
                r0, r1 = e.data["rows"][0], e.data["rows"][1]
                out.append(f"The answer leans most on the {r0['type'].replace('_', ' ')} damage assumption: moving it "
                           f"±{e.args['shock'] * 100:.0f}% swings mean NAV change by {_m(r0['swing'])}, against "
                           f"{_m(r1['swing'])} for {r1['type'].replace('_', ' ')} [{E}].")
            elif e.tool == "asset_detail":
                physical = True
                a = e.data["asset"]
                out.append(f"{a['id']} ({a['name']}) moves {f['noi_pct_+2C'].value:.1f}% on NOI at +2C, "
                           f"{_m(f['nav_musd_+2C'].value)} of value [{E}].")
                out.append(f"Days over 35C go from {f['hot_days_35:today'].value:.1f} to {f['hot_days_35:+2C'].value:.1f} a year [{E}].")
            elif e.tool == "heat_return_period":
                physical = True
                out.append(f"At {e.data['asset']}, today's 1-in-50-year hottest day of {f['rl50_today'].value:.1f}C comes back every "
                           f"{f['rp_+1C'].value:.1f} years at +1C and every {f['rp_+2C'].value:.1f} years at +2C [{E}].")
            elif e.tool == "calculate":
                out.append(f"That is a {abs(f['result'].value):.1f}% {'larger' if f['result'].value > 0 else 'smaller'} "
                           f"average loss ({e.args['label']}) [{E}].")
            elif e.tool == "bond_transparency":
                if e.data.get("missing"):
                    out.append(f"{e.data['id']} has no allocation report on file, so it scores {f['score'].value:.0f}/100 [{E}].")
                    continue
                s = f"{e.data['id']} scores {f['score'].value:.0f}/100 on allocation transparency"
                if "refinancing_pct" in f:
                    s += f", with {f['refinancing_pct'].value:.1f}% refinancing past spend"
                out.append(s + f" [{E}].")
                if e.data["flags"]:
                    out.append(f"Flag: {e.data['flags'][0].rstrip('.')} [{E}].")
            elif e.tool == "bond_league":
                rows = e.data["rows"]
                out.append(f"The {e.args['order']} allocation reports are " +
                           ", ".join(f"{r['id']} ({r['score']}/100)" for r in rows[:5]) +
                           f", against a median of {f['median_score'].value:.0f}/100 [{E}].")
            elif e.tool == "lp_commitments":
                gps = [x for x in e.facts if x.key.startswith("gp:")][:3]
                who = e.args.get("pension", "NYSCRF and Oregon")
                out.append(f"{who} made {f['count'].value:.0f} new commitments totalling {_m(f['total_musd'].value)} "
                           f"in this cut [{E}].")
                if gps:
                    out.append("The largest went to " + ", ".join(f"{g.key[3:]} ({_m(g.value)})" for g in gps) + f" [{E}].")
        if physical:
            out.append("The portfolio is illustrative and damage sensitivities are stated assumptions.")
        return " ".join(out)

    def critique(self, question, answer, ledger):
        return []

    def repair(self, step, error):
        return None


def _m(v: float) -> str:
    sign = "-" if v < 0 else ""
    return f"{sign}${abs(v):,.1f}m"


def get_backend(name: str = "auto") -> Backend:
    if name == "offline":
        return OfflineBackend()
    if name == "claude":
        return ClaudeBackend()
    has_key = bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
                   or (pathlib.Path.home() / ".config" / "anthropic").exists())
    return ClaudeBackend() if has_key else OfflineBackend()
