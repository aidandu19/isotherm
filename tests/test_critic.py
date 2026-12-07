from isotherm.critic import check
from isotherm.ledger import Fact, Ledger


def ledger():
    L = Ledger()
    L.add("nav_at_risk", {}, {}, [Fact("mean_musd", -506.43, "musd", "mean"), Fact("mean_pct", -8.302, "pct", "pct"),
                                  Fact("worst_year", 2019, "year", "worst year")])
    L.add("monte_carlo_nav", {}, {}, [Fact("var95_musd", 779.04, "musd", "var")])
    return L


def test_grounded_answer_passes():
    v = check("Mean NAV change is -$506.4m, or -8.3% of NAV [E1]. The 95% VaR is $779.0m [E2].", ledger())
    assert v.passed and v.numbers_checked == 3 and v.groundedness == 1.0


def test_rounding_and_units():
    v = check("A loss of about $0.5bn [E1]. VaR is $779m [E2].", ledger())
    assert v.passed, v.feedback()


def test_uncited_number_fails():
    v = check("Mean NAV change is -$506.4m.", ledger())
    assert not v.passed and v.issues[0].kind == "uncited_number"


def test_wrong_citation_is_named():
    v = check("The 95% VaR is $779.0m [E1].", ledger())
    assert any(i.kind == "wrong_citation" and "E2" in i.message for i in v.issues)


def test_made_up_number_fails():
    v = check("Mean NAV change is -$612.0m [E1].", ledger())
    assert any(i.kind == "unsupported_number" for i in v.issues)


def test_bad_citation():
    v = check("Something [E9].", ledger())
    assert any(i.kind == "bad_citation" for i in v.issues)


def test_advice_language_fails():
    v = check("Given -$506.4m [E1], you should sell the farmland.", ledger())
    assert any(i.kind == "advice" for i in v.issues)


def test_exemptions():
    v = check("At +2C, today's 1-in-50 day over 35C recurs; 1979-2022 replay; the 95% VaR is $779.0m [E2]. "
              "Worst year 2019 [E1].", ledger())
    assert v.passed, v.feedback()
