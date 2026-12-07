"""Capital-flow tools over LP Radar: new private-market commitments by two US pensions."""
from __future__ import annotations

from collections import defaultdict

from pydantic import BaseModel, Field

from ..ledger import Fact
from .registry import ToolError, dataset, tool


class LPArgs(BaseModel):
    pension: str | None = Field(None, description="NYSCRF or OPERF; omit for both.")
    gp: str | None = Field(None, description="Filter to GPs whose name contains this text.")
    asset_class: str | None = Field(None, description="e.g. 'Private Equity', 'Real Estate', 'Credit', 'Real Assets'.")
    keyword: str | None = Field(None, description="Match fund name or note, e.g. 'infrastructure', 'energy', 'climate'.")


@tool("lp_commitments", "capital", LPArgs)
def lp_commitments(a: LPArgs):
    """New commitments by New York State Common (Jan-Sep 2026) and Oregon PERS (vintage 2025-26) to private funds. Returns total $m, count, co-invest share and the top GPs for whatever filter is given. Use for 'where is LP money going' questions."""
    rows = dataset("capital")["rows"]
    if a.pension:
        rows = [r for r in rows if r["pension"].lower() == a.pension.lower()]
    if a.gp:
        rows = [r for r in rows if a.gp.lower() in r["gp"].lower()]
    if a.asset_class:
        rows = [r for r in rows if a.asset_class.lower() in r["asset_class"].lower()]
    if a.keyword:
        k = a.keyword.lower()
        rows = [r for r in rows if k in r["fund"].lower() or k in (r.get("note") or "").lower()]
    if not rows:
        raise ToolError("no commitments match that filter")
    total = sum(r["usd_m"] for r in rows)
    co = sum(r["usd_m"] for r in rows if r["co_invest"])
    by_gp: dict[str, float] = defaultdict(float)
    for r in rows:
        by_gp[r["gp"]] += r["usd_m"]
    top = sorted(by_gp.items(), key=lambda kv: -kv[1])[:5]
    facts = [
        Fact("total_musd", total, "musd", "total committed"),
        Fact("count", len(rows), "count", "commitments"),
        Fact("coinvest_pct", co / total * 100, "pct", "share as co-invest"),
    ]
    for gp, v in top:
        facts.append(Fact(f"gp:{gp}", v, "musd", f"committed to {gp}"))
    return {"rows": [{k: r[k] for k in ("pension", "month", "asset_class", "fund", "gp", "usd_m")} for r in rows],
            "fx_eur_usd": dataset("capital")["fx_eur_usd"]}, facts
