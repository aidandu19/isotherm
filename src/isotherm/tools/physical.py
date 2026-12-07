"""Physical-risk tools over the climate-emulator-stress outputs.

Each ERA5 year 1979-2022 is replayed in a +1C or +2C world (pattern scaling),
hazards are turned into NOI changes with explicit sensitivities, and with a
constant cap rate the NOI change is the NAV change. Years can be filtered by
ENSO phase. Everything here is arithmetic over that snapshot.
"""
from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from ..ledger import Fact
from .registry import ToolError, dataset, tool

Warming = Literal["+1C", "+2C"]
Enso = Literal["all", "super_nino", "nino", "neutral", "nina"]
AssetType = Literal["data_centre", "solar_pv", "farmland", "hydro", "logistics", "residential", "water_utility"]


def _phys():
    return dataset("physical")


def _assets(asset_type: str | None = None, country: str | None = None) -> list[dict]:
    out = _phys()["assets"]
    if asset_type:
        out = [a for a in out if a["asset_type"] == asset_type]
    if country:
        out = [a for a in out if a["country"].upper() == country.upper()]
    if not out:
        raise ToolError(f"no assets match asset_type={asset_type!r} country={country!r}")
    return out


def _matrix(warming: str, enso: str, assets: list[dict]) -> tuple[np.ndarray, list[int]]:
    """(n_assets, n_years) array of fractional NOI change, and the replay years."""
    s = _phys()["scenarios"][enso][warming.strip("+C")]
    m = np.array([s["assets"][a["id"]]["m"] for a in assets], dtype=float)
    return m, s["years"]


def _find_asset(ref: str) -> dict:
    ref_l = ref.strip().lower()
    for a in _phys()["assets"]:
        if ref_l in (a["id"].lower(), a["city"].lower(), a["name"].lower()):
            return a
    for a in _phys()["assets"]:
        if ref_l in a["name"].lower() or ref_l in a["city"].lower():
            return a
    raise ToolError(f"no asset matches '{ref}'. Use an id like DC02 or a city like Phoenix.")


# ---------------------------------------------------------------- nav_at_risk
class NavArgs(BaseModel):
    warming: Warming = Field(description="Warming above today's climate.")
    enso: Enso = Field("all", description="Replay only years of this ENSO phase; 'all' uses every year 1979-2022.")
    asset_type: AssetType | None = Field(None, description="Restrict to one asset type.")
    country: str | None = Field(None, description="Restrict to a two-letter country code, e.g. US, ZA.")


@tool("nav_at_risk", "physical", NavArgs)
def nav_at_risk(a: NavArgs):
    """Portfolio NAV change ($m and % of NAV) when every historical year in the chosen ENSO phase is replayed at +1C or +2C. Returns the mean across replayed years, the worst and best year, and a breakdown by asset type. Use for 'how much value is at risk' questions."""
    assets = _assets(a.asset_type, a.country)
    m, years = _matrix(a.warming, a.enso, assets)
    val = np.array([x["value_musd"] for x in assets])
    per_year = (m * val[:, None]).sum(axis=0)  # $m per replayed year
    nav = float(val.sum())
    i_w, i_b = int(per_year.argmin()), int(per_year.argmax())
    by_type: dict[str, float] = {}
    for x, row in zip(assets, m):
        by_type[x["asset_type"]] = by_type.get(x["asset_type"], 0.0) + float(row.mean() * x["value_musd"])
    facts = [
        Fact("nav_total", nav, "musd", "NAV in scope"),
        Fact("n_assets", len(assets), "count", "assets in scope"),
        Fact("n_years", len(years), "count", "replayed years"),
        Fact("mean_musd", float(per_year.mean()), "musd", "mean NAV change"),
        Fact("mean_pct", float(per_year.mean() / nav * 100), "pct", "mean NAV change as % of NAV"),
        Fact("worst_musd", float(per_year[i_w]), "musd", f"worst replayed year ({years[i_w]})"),
        Fact("worst_year", years[i_w], "year", "worst year"),
        Fact("best_musd", float(per_year[i_b]), "musd", f"best replayed year ({years[i_b]})"),
        Fact("best_year", years[i_b], "year", "best year"),
    ]
    for t, v in sorted(by_type.items(), key=lambda kv: kv[1]):
        facts.append(Fact(f"type:{t}", v, "musd", f"mean NAV change, {t}"))
    data = {"warming": a.warming, "enso": a.enso, "years": years, "per_year_musd": per_year.round(2).tolist(),
            "by_type_musd": {k: round(v, 2) for k, v in by_type.items()}}
    return data, facts


# --------------------------------------------------------------- top_exposures
class TopArgs(BaseModel):
    warming: Warming
    enso: Enso = "all"
    n: int = Field(5, ge=1, le=36, description="How many assets to return.")


@tool("top_exposures", "physical", TopArgs)
def top_exposures(a: TopArgs):
    """The n assets with the largest mean NAV loss in $m under a warming level and ENSO phase, with each asset's % NOI change and its main hazard driver. Use to find where the risk is concentrated."""
    assets = _assets()
    m, _ = _matrix(a.warming, a.enso, assets)
    s = _phys()["scenarios"][a.enso][a.warming.strip("+C")]
    rows = []
    for x, row in zip(assets, m):
        drv = s["assets"][x["id"]]["drivers"]
        main = min(drv, key=drv.get) if drv else "n/a"
        rows.append({"id": x["id"], "name": x["name"], "type": x["asset_type"],
                     "musd": float(row.mean() * x["value_musd"]), "pct": float(row.mean() * 100), "driver": main})
    rows.sort(key=lambda r: r["musd"])
    rows = rows[: a.n]
    facts = []
    for r in rows:
        facts.append(Fact(f"{r['id']}:musd", r["musd"], "musd", f"{r['id']} {r['name']} mean NAV change (driver: {r['driver']})"))
        facts.append(Fact(f"{r['id']}:pct", r["pct"], "pct", f"{r['id']} mean NOI change"))
    facts.append(Fact("top_n_sum", sum(r["musd"] for r in rows), "musd", f"sum of the top {len(rows)} losses"))
    return {"rows": rows}, facts


# ---------------------------------------------------------------- asset_detail
class AssetArgs(BaseModel):
    asset: str = Field(description="Asset id (e.g. DC02) or city (e.g. Phoenix).")


@tool("asset_detail", "physical", AssetArgs)
def asset_detail(a: AssetArgs):
    """One asset: value, mean NOI change at +1C and +2C, the hazard drivers at +2C, and how hazards change (hot days over 35C, cooling degree days, rainfall, longest dry spell)."""
    x = _find_asset(a.asset)
    out = {"asset": x}
    facts = [Fact("value", x["value_musd"], "musd", f"{x['id']} value")]
    for w in ("1", "2"):
        s = _phys()["scenarios"]["all"][w]["assets"][x["id"]]
        mean = float(np.mean(s["m"]))
        facts.append(Fact(f"noi_pct_+{w}C", mean * 100, "pct", f"mean NOI change at +{w}C"))
        facts.append(Fact(f"nav_musd_+{w}C", mean * x["value_musd"], "musd", f"mean NAV change at +{w}C"))
    s2 = _phys()["scenarios"]["all"]["2"]["assets"][x["id"]]
    for k, v in s2["drivers"].items():
        facts.append(Fact(f"driver:{k}", v * 100, "pct", f"+2C driver '{k}' (NOI %)"))
    h0, h1 = s2["h0"], s2["h1"]
    for k, lab, u in (("hot_days_35", "days over 35C a year", "count"), ("cdd18", "cooling degree days", "count"),
                      ("precip", "annual rainfall mm", "count"), ("dry_spell", "longest dry spell, days", "count"),
                      ("txx", "hottest day of the year", "degC")):
        facts.append(Fact(f"{k}:today", h0[k], u, f"{lab}, today"))
        facts.append(Fact(f"{k}:+2C", h1[k], u, f"{lab}, +2C"))
    out["h0"], out["h1"], out["drivers"] = h0, h1, s2["drivers"]
    return out, facts


# ----------------------------------------------------------- heat_return_period
class RPArgs(BaseModel):
    asset: str = Field(description="Asset id or city.")


@tool("heat_return_period", "physical", RPArgs)
def heat_return_period(a: RPArgs):
    """Extreme heat at one asset from a GEV fit to annual maxima: today's 1-in-50-year hottest day (C), and how often that same temperature recurs at +1C and +2C (return period in years)."""
    x = _find_asset(a.asset)
    e = _phys()["extremes"][x["id"]]
    facts = [
        Fact("record", e["record"], "degC", f"{x['id']} record daily max 1979-2022"),
        Fact("rl50_today", e["rl50"][0], "degC", "1-in-50-year hottest day, today"),
        Fact("rl50_+1C", e["rl50"][1], "degC", "1-in-50-year hottest day, +1C"),
        Fact("rl50_+2C", e["rl50"][2], "degC", "1-in-50-year hottest day, +2C"),
        Fact("rp_+1C", e["rp_of_today50"][1], "years", "return period of today's 1-in-50 day at +1C"),
        Fact("rp_+2C", e["rp_of_today50"][2], "years", "return period of today's 1-in-50 day at +2C"),
    ]
    return {"asset": x["id"], **e}, facts


# ------------------------------------------------------------------ monte_carlo
class MCArgs(BaseModel):
    warming: Warming
    enso: Enso = "all"
    sims: int = Field(20000, ge=1000, le=200000, description="Number of simulations.")
    damage_uncertainty: float = Field(0.3, ge=0.0, le=1.0, description="Log-sd of the multiplier on each asset type's damage sensitivity.")
    seed: int = 7


@tool("monte_carlo_nav", "physical", MCArgs)
def monte_carlo_nav(a: MCArgs):
    """Monte Carlo distribution of portfolio NAV change. Each simulation draws one replayed year (keeping the real spatial correlation of weather across assets) and one lognormal multiplier per asset type on the damage sensitivities (model uncertainty). Returns mean, median, 5th and 95th percentiles, 95% VaR and 95% expected shortfall (CVaR) in $m."""
    assets = _assets()
    m, years = _matrix(a.warming, a.enso, assets)
    val = np.array([x["value_musd"] for x in assets])
    types = sorted({x["asset_type"] for x in assets})
    tix = np.array([types.index(x["asset_type"]) for x in assets])
    rng = np.random.default_rng(a.seed)
    yi = rng.integers(0, len(years), a.sims)
    sig = a.damage_uncertainty
    mult = rng.lognormal(-0.5 * sig**2, sig, size=(a.sims, len(types)))  # mean 1
    frac = np.clip(m[:, yi].T * mult[:, tix], -0.6, 1.0)  # (sims, assets), same floor as loss.py
    nav = frac @ val
    q = np.percentile(nav, [5, 50, 95])
    var95 = -q[0]
    cvar95 = -float(nav[nav <= q[0]].mean())
    total = float(val.sum())
    facts = [
        Fact("sims", a.sims, "count", "simulations"),
        Fact("mean_musd", float(nav.mean()), "musd", "mean NAV change"),
        Fact("p50_musd", float(q[1]), "musd", "median NAV change"),
        Fact("p05_musd", float(q[0]), "musd", "5th percentile NAV change"),
        Fact("p95_musd", float(q[2]), "musd", "95th percentile NAV change"),
        Fact("var95_musd", float(var95), "musd", "95% VaR (loss)"),
        Fact("cvar95_musd", cvar95, "musd", "95% expected shortfall (loss)"),
        Fact("cvar95_pct", cvar95 / total * 100, "pct", "95% expected shortfall as % of NAV"),
        Fact("damage_sd", sig, "x", "log-sd of damage multiplier"),
    ]
    hist, edges = np.histogram(nav, bins=24)
    return {"hist": hist.tolist(), "edges": edges.round(1).tolist(), "warming": a.warming, "enso": a.enso}, facts


# ---------------------------------------------------------- damage_sensitivity
class SensArgs(BaseModel):
    warming: Warming
    enso: Enso = "all"
    shock: float = Field(0.5, ge=0.05, le=1.0, description="Scale each asset type's damage sensitivity down and up by this fraction.")


@tool("damage_sensitivity", "physical", SensArgs)
def damage_sensitivity(a: SensArgs):
    """Tornado analysis of the model's assumptions: for each asset type, scale its damage sensitivity down and up by `shock` (others fixed) and report how far the portfolio's mean NAV change moves. Ranks which assumption the answer depends on most."""
    assets = _assets()
    m, _ = _matrix(a.warming, a.enso, assets)
    val = np.array([x["value_musd"] for x in assets])
    types = np.array([x["asset_type"] for x in assets])

    def mean_nav(mult: dict[str, float]) -> float:
        k = np.array([mult.get(t, 1.0) for t in types])
        return float((np.clip(m * k[:, None], -0.6, 1.0) * val[:, None]).sum(axis=0).mean())

    base = mean_nav({})
    rows = []
    for t in sorted(set(types)):
        lo, hi = mean_nav({t: 1 - a.shock}), mean_nav({t: 1 + a.shock})
        rows.append({"type": str(t), "low": lo, "high": hi, "swing": abs(hi - lo)})
    rows.sort(key=lambda r: -r["swing"])
    facts = [Fact("base_musd", base, "musd", "base mean NAV change"),
             Fact("shock_pct", a.shock * 100, "pct", "size of the up/down shock to each sensitivity")]
    for r in rows:
        facts.append(Fact(f"swing:{r['type']}", r["swing"], "musd", f"swing from ±{a.shock:.0%} on {r['type']} sensitivity"))
        facts.append(Fact(f"low:{r['type']}", r["low"], "musd", f"mean NAV change with {r['type']} damage x{1 - a.shock:.2f}"))
        facts.append(Fact(f"high:{r['type']}", r["high"], "musd", f"mean NAV change with {r['type']} damage x{1 + a.shock:.2f}"))
    return {"rows": rows, "base": base, "shock": a.shock}, facts
