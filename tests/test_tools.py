import json

import pytest

from isotherm.ledger import Ledger
from isotherm.tools import REGISTRY, ToolError, call, schemas


def test_every_tool_has_a_strict_schema():
    for s in schemas():
        assert s["strict"] is True
        sch = s["input_schema"]
        assert sch["additionalProperties"] is False
        assert set(sch["required"]) == set(sch["properties"])
        assert len(s["description"]) > 40


def test_nav_at_risk_matches_per_year_sum():
    L = Ledger()
    e, _ = call("nav_at_risk", {"warming": "+2C"}, L)
    f = {x.key: x.value for x in e.facts}
    assert f["nav_total"] == pytest.approx(6100.0)
    assert f["mean_musd"] == pytest.approx(sum(e.data["per_year_musd"]) / 44, abs=0.05)
    assert sum(v for k, v in f.items() if k.startswith("type:")) == pytest.approx(f["mean_musd"], abs=0.05)


def test_monte_carlo_is_seeded_and_ordered():
    a, _ = call("monte_carlo_nav", {"warming": "+2C", "sims": 5000}, Ledger())
    b, _ = call("monte_carlo_nav", {"warming": "+2C", "sims": 5000}, Ledger())
    fa = {x.key: x.value for x in a.facts}
    assert fa == {x.key: x.value for x in b.facts}
    assert fa["p05_musd"] < fa["p50_musd"] < fa["p95_musd"]
    assert fa["cvar95_musd"] >= fa["var95_musd"]


def test_zero_damage_uncertainty_reduces_to_bootstrap():
    e, _ = call("monte_carlo_nav", {"warming": "+2C", "sims": 40000, "damage_uncertainty": 0.0}, Ledger())
    mean = {x.key: x.value for x in e.facts}["mean_musd"]
    assert mean == pytest.approx(-506.4, abs=8)


def test_bad_args_raise_tool_error():
    with pytest.raises(ToolError):
        call("nav_at_risk", {"warming": "+3C"}, Ledger())
    with pytest.raises(ToolError):
        call("heat_return_period", {"asset": "Tokyo"}, Ledger())
    with pytest.raises(ToolError):
        call("no_such_tool", {}, Ledger())


@pytest.mark.parametrize("expr", ["__import__('os')", "a.b", "f(1)", "[1,2]", "2**99"])
def test_calculator_rejects_non_arithmetic(expr):
    with pytest.raises(ToolError):
        call("calculate", {"expression": expr, "variables": [{"name": "a", "value": 1}], "label": "x"}, Ledger())


def test_bond_scores_match_green_bond_checker_rules():
    L = Ledger()
    e, _ = call("bond_transparency", {"issuer": "orsted"}, L)
    assert {x.key: x.value for x in e.facts}["score"] == 85
    e, _ = call("bond_transparency", {"issuer": "amazon"}, L)
    assert e.data["missing"] is True


def test_lp_eur_converted():
    e, _ = call("lp_commitments", {"gp": "Bridgepoint"}, Ledger())
    assert {x.key: x.value for x in e.facts}["total_musd"] == pytest.approx(536.25, abs=0.01)


def test_registry_size():
    assert len(REGISTRY) == 10


def test_damage_sensitivity_ranks_and_brackets_base():
    e, _ = call("damage_sensitivity", {"warming": "+2C"}, Ledger())
    rows = e.data["rows"]
    assert rows == sorted(rows, key=lambda r: -r["swing"])
    for r in rows:
        if r["swing"] > 1:  # tiny swings can be non-monotonic: the +/-60%/100% NOI caps bind
            assert min(r["low"], r["high"]) <= e.data["base"] <= max(r["low"], r["high"])
