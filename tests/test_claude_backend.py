"""Wiring test for the Claude backend with a stub client (no network, no key).

It checks request shapes (model ids, structured output, fallbacks) and that the
agent loop drives planner -> writer -> critic -> revision correctly. It is not
a substitute for running against the API.
"""
import json
from types import SimpleNamespace as NS

from isotherm.agent import Agent
from isotherm.llm import ClaudeBackend, Usage, Cassette


class StubMessages:
    def __init__(self, script):
        self.script, self.requests = script, []

    def create(self, **kw):
        self.requests.append(kw)
        role = ("planner" if "planner" in kw["system"] else "writer" if "writer inside" in kw["system"]
                else "critic" if "review a draft" in kw["system"] else "repair")
        text = self.script[role].pop(0)
        return NS(stop_reason="end_turn", model=kw["model"], usage=NS(input_tokens=1000, output_tokens=200),
                  content=[NS(type="text", text=text)])


def backend(script):
    b = ClaudeBackend.__new__(ClaudeBackend)
    b.usage, b.cassette = Usage(), Cassette()
    b.client = NS(beta=NS(messages=StubMessages(script)))
    return b


PLAN = json.dumps({"reasoning": "two phases then a ratio", "in_scope": True, "steps": [
    {"id": "S1", "tool": "nav_at_risk", "args_json": json.dumps({"warming": "+2C", "enso": "nino"}), "depends_on": [], "purpose": "nino"},
    {"id": "S2", "tool": "nav_at_risk", "args_json": json.dumps({"warming": "+2C", "enso": "nina"}), "depends_on": [], "purpose": "nina"},
    {"id": "S3", "tool": "calculate", "args_json": json.dumps({"expression": "(a-b)/b*100", "label": "gap", "unit": "pct",
     "variables": [{"name": "a", "value": "$S1.mean_musd"}, {"name": "b", "value": "$S2.mean_musd"}]}),
     "depends_on": ["S1", "S2"], "purpose": "gap"}]})


def test_claude_loop_revises_after_a_bad_draft():
    b = backend({
        "planner": [PLAN],
        "writer": ["El Nino years lose $600.0m on average [E1].",
                   "El Nino years lose -$544.7m on average [E1], 7.9% more than La Nina's -$504.6m [E2, E3]."],
        "critic": [json.dumps({"issues": []}), json.dumps({"issues": []})],
    })
    r = Agent(b).run("How much worse is El Nino than La Nina at +2C?")
    assert r.status == "answered"
    assert len(r.verdicts) == 2 and not r.verdicts[0]["passed"] and r.verdicts[1]["passed"]
    reqs = b.client.beta.messages.requests
    assert reqs[0]["model"] == "claude-opus-5-5" and reqs[0]["output_config"]["format"]["type"] == "json_schema"
    assert all(q["fallbacks"] == "default" and "server-side-fallback-2026-07-01" in q["betas"] for q in reqs)
    assert {q["model"] for q in reqs if "review a draft" in q["system"]} == {"claude-sonnet-5-5"}
    assert "It failed these checks" in reqs[3]["messages"][0]["content"]
    assert r.usage["calls"] == 5 and r.usage["cost_usd"] > 0


def test_planner_retries_on_invalid_plan():
    bad = json.dumps({"reasoning": "", "in_scope": True,
                      "steps": [{"id": "S1", "tool": "nav_at_risk", "args_json": "{\"warming\": \"+4C\"}", "depends_on": [], "purpose": ""}]})
    b = backend({"planner": [bad, PLAN], "writer": ["Answer -$544.7m [E1]; -$504.6m [E2]; 7.9% [E3]."],
                 "critic": [json.dumps({"issues": []})]})
    r = Agent(b).run("El Nino vs La Nina at +2C")
    assert r.status == "answered"
    assert "invalid arguments" in b.client.beta.messages.requests[1]["messages"][0]["content"]


def test_strict_plan_schema_has_no_defaults():
    from isotherm.llm import _strict
    from isotherm.plan import Plan
    s = json.dumps(_strict(Plan.model_json_schema()))
    assert '"default"' not in s and '"additionalProperties": false' in s
