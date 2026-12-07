"""Terminal rendering with Rich."""
from __future__ import annotations

import json
import re

from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.tree import Tree

from .critic import Verdict
from .plan import Plan, levels

ICON = {"ok": "[green]✓[/]", "repaired": "[yellow]↻[/]", "failed": "[red]✗[/]", "skipped": "[dim]–[/]"}


def args_short(args_json: str) -> str:
    try:
        a = json.loads(args_json)
    except json.JSONDecodeError:
        return args_json[:60]
    parts = []
    for k, v in a.items():
        if k == "variables":
            v = ",".join(f"{x['name']}={x['value']}" for x in v)
        parts.append(f"{k}={v}")
    s = ", ".join(parts)
    return s if len(s) < 90 else s[:87] + "..."


def plan_tree(p: Plan, title: str = "Plan") -> Tree:
    lv = levels(p)
    t = Tree(f"[bold]{title}[/] [dim]{len(p.steps)} steps in {len(lv)} parallel layer(s)[/]")
    for i, layer in enumerate(lv):
        br = t.add(f"[dim]layer {i + 1}[/]")
        for s in layer:
            dep = f" [dim]← {', '.join(s.depends_on)}[/]" if s.depends_on else ""
            br.add(f"[cyan]{s.id}[/] [bold]{s.tool}[/]({args_short(s.args_json)}){dep}\n   [dim]{s.purpose}[/]")
    return t


def verdict_line(rnd: int, v: Verdict) -> Text:
    errs = [i for i in v.issues if i.severity == "error"]
    if v.passed:
        return Text.from_markup(f"  critic round {rnd}: [green]pass[/]  "
                                f"[dim]{v.numbers_verified}/{v.numbers_checked} numbers traced to the ledger[/]")
    lines = [f"  critic round {rnd}: [red]{len(errs)} issue(s)[/]"]
    for i in errs[:4]:
        lines.append(f"    [red]•[/] [bold]{i.kind}[/] {i.message}")
    return Text.from_markup("\n".join(lines))


def answer_panel(answer: str, status: str) -> Panel:
    t = Text(answer)
    t.highlight_regex(r"\[E\d+(?:,\s*E\d+)*\]", "bold cyan")
    t.highlight_regex(r"-?\$[\d,]+(?:\.\d+)?m|-?\d+(?:\.\d+)?%", "bold")
    color = {"answered": "green", "abstained": "yellow", "blocked": "red"}[status]
    return Panel(t, title=f"[{color}]{status}[/]", border_style=color, padding=(1, 2))


def evidence_table(ledger: dict) -> Table:
    t = Table(title="Evidence ledger", title_justify="left", show_lines=False, box=None, padding=(0, 1))
    t.add_column("id", style="cyan")
    t.add_column("tool")
    t.add_column("key facts", overflow="fold")
    for eid, e in ledger.items():
        facts = e["facts"][:4]
        t.add_row(eid, e["tool"], "; ".join(f"{f['label']}: {_fmt(f)}" for f in facts))
    return t


def _fmt(f: dict) -> str:
    v, u = f["value"], f["unit"]
    if u == "musd":
        return f"{'-' if v < 0 else ''}${abs(v):,.1f}m"
    return {"pct": f"{v:.1f}%", "degC": f"{v:.1f}C", "years": f"{v:.1f}y", "year": f"{v:.0f}",
            "count": f"{v:,.0f}", "score": f"{v:.0f}/100"}.get(u, f"{v:,.4g}")


def footer(res) -> Text:
    u = res.usage
    model = f"{u['calls']} model calls · {u['input_tokens']:,} in / {u['output_tokens']:,} out tokens · ${u['cost_usd']:.4f}" \
        if res.backend == "claude" else "offline backend · no model calls"
    return Text.from_markup(f"[dim]run {res.run_id} · {res.seconds:.2f}s · {len(res.ledger)} tool results · {model}\n"
                            f"trace: isotherm trace {res.run_id}[/]")


def waterfall(spans: list[dict], console: Console) -> None:
    if not spans:
        console.print("[red]no spans for that run[/]")
        return
    t0 = min(s["start_ns"] for s in spans)
    t1 = max(s["end_ns"] for s in spans)
    total = max(t1 - t0, 1)
    kids: dict[str | None, list[dict]] = {}
    for s in spans:
        kids.setdefault(s["parent_id"], []).append(s)
    for v in kids.values():
        v.sort(key=lambda s: s["start_ns"])
    ids = {s["span_id"] for s in spans}
    roots = [s for s in spans if s["parent_id"] not in ids]
    width = 36
    tbl = Table(box=None, padding=(0, 1), show_header=True, header_style="dim")
    tbl.add_column("span")
    tbl.add_column("timeline", no_wrap=True)
    tbl.add_column("ms", justify="right")
    tbl.add_column("detail", style="dim", overflow="fold")

    def walk(s: dict, depth: int) -> None:
        a = (s["start_ns"] - t0) / total
        b = (s["end_ns"] - t0) / total
        i, j = int(a * width), max(int(a * width) + 1, int(b * width))
        color = "red" if s["status"] == "ERROR" or "isotherm.error" in s["attrs"] else (
            "magenta" if s["name"].startswith("gen_ai") else "cyan" if s["name"].startswith("tool.") else "green")
        bar = " " * i + f"[{color}]" + "█" * (j - i) + "[/]" + " " * (width - j)
        tbl.add_row(("  " * depth) + s["name"], bar, f"{(s['end_ns'] - s['start_ns']) / 1e6:,.1f}", _detail(s["attrs"]))
        for c in kids.get(s["span_id"], []):
            walk(c, depth + 1)

    for r in roots:
        walk(r, 0)
    console.print(tbl)


def _detail(a: dict) -> str:
    keys = [("gen_ai.request.model", ""), ("isotherm.role", ""), ("gen_ai.usage.input_tokens", "in "),
            ("gen_ai.usage.output_tokens", "out "), ("isotherm.cost_usd", "$"), ("isotherm.entry", ""),
            ("isotherm.passed", "passed="), ("isotherm.groundedness", "grounded="), ("isotherm.steps", "steps="),
            ("isotherm.width", "parallel="), ("isotherm.error", "error: "), ("isotherm.flags", "flags="),
            ("isotherm.cassette", "cassette ")]
    out = []
    for k, p in keys:
        if k in a and a[k] not in ("", None):
            out.append(f"{p}{a[k]}")
    return " ".join(out)[:120]


def strip_markup(s: str) -> str:
    return re.sub(r"\[/?[a-z ]+\]", "", s)


__all__ = ["plan_tree", "verdict_line", "answer_panel", "evidence_table", "footer", "waterfall", "Group", "ICON"]
