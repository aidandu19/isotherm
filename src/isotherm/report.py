"""Render a saved run as a markdown memo an analyst could forward."""
from __future__ import annotations


def _fmt(f: dict) -> str:
    v, u = f["value"], f["unit"]
    if u == "musd":
        return f"{'-' if v < 0 else ''}${abs(v):,.1f}m"
    return {"pct": f"{v:.1f}%", "degC": f"{v:.1f}C", "years": f"{v:.1f} years", "year": f"{v:.0f}",
            "count": f"{v:,.0f}", "score": f"{v:.0f}/100"}.get(u, f"{v:,.4g}")


def to_markdown(run: dict) -> str:
    out = [f"# {run['question']}", "",
           f"*isotherm run `{run['run_id']}` · {run['backend']} backend · status: **{run['status']}***", "",
           "## Answer", "", run["answer"] or "_no answer_", ""]
    if run.get("reason"):
        out += [f"> Stopped because: {run['reason']}", ""]
    if run["ledger"]:
        out += ["## Evidence", "", "| ref | tool | arguments | key facts |", "|---|---|---|---|"]
        for eid, e in run["ledger"].items():
            args = ", ".join(f"{k}={v}" for k, v in e["args"].items() if k != "variables")
            facts = "; ".join(f"{f['label']}: {_fmt(f)}" for f in e["facts"][:5])
            out.append(f"| {eid} | `{e['tool']}` | {args} | {facts} |")
        out.append("")
    if run.get("plan") and run["plan"].get("steps"):
        out += ["## Method", "", run["plan"].get("reasoning", ""), ""]
        for s in run["steps"]:
            dep = f" (after {', '.join(s.get('depends_on', []))})" if s.get("depends_on") else ""
            out.append(f"- **{s['id']}** `{s['tool']}`: {s.get('purpose', '')} → {s['status']}"
                       + (f", {s['entry']}" if s.get("entry") else "") + dep)
        out.append("")
    if run["verdicts"]:
        out += ["## Checks", ""]
        for i, v in enumerate(run["verdicts"]):
            errs = [x for x in v["issues"] if x["severity"] == "error"]
            line = (f"- Round {i}: {'passed' if v['passed'] else f'{len(errs)} issue(s)'}, "
                    f"{v['groundedness']:.0%} of {v['checked']} numbers traced to evidence")
            out.append(line)
            for x in errs[:3]:
                out.append(f"  - {x['kind']}: {x['message']}")
        out.append("")
    u = run["usage"]
    out += ["## Audit", "",
            f"{run['seconds']:.2f}s · {len(run['ledger'])} tool results · {u['calls']} model calls · "
            f"{u['input_tokens']:,} in / {u['output_tokens']:,} out tokens · ${u['cost_usd']:.4f}", "",
            "_The portfolio is illustrative and damage sensitivities are stated assumptions. "
            "isotherm describes risk; it does not make investment recommendations._", ""]
    return "\n".join(out)
