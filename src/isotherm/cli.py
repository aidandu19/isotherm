"""isotherm command line."""
from __future__ import annotations

import json
import os
from typing import Optional

import typer
from rich.console import Console
from rich.rule import Rule
from rich.table import Table

from . import __version__
from .agent import Agent, Budget
from .llm import CRITIC_MODEL, PLANNER_MODEL, WRITER_MODEL, get_backend
from .plan import validate_plan
from .render import ICON, answer_panel, args_short, evidence_table, footer, plan_tree, verdict_line, waterfall
from .telemetry import latest_run, load_spans, runs_dir
from .tools import REGISTRY, dataset

app = typer.Typer(add_completion=False, no_args_is_help=True, rich_markup_mode="rich",
                  help="An agentic climate-finance analyst: plans, calls tools, checks its own numbers, shows its work.")
console = Console()

BackendOpt = typer.Option("auto", "--backend", "-b", help="claude, offline, or auto (claude if credentials exist).")


def _banner(backend_name: str) -> None:
    models = f"planner {PLANNER_MODEL} · writer {WRITER_MODEL} · critic {CRITIC_MODEL}" if backend_name == "claude" \
        else "offline keyword router and template writer (no model calls)"
    console.print(Rule(f"[bold]isotherm[/] {__version__}  [dim]{models}[/]", align="left"))


@app.command()
def ask(
    question: str = typer.Argument(..., help="Your question, in quotes."),
    backend: str = BackendOpt,
    chaos: bool = typer.Option(False, "--chaos", help="Corrupt a number in the first draft to watch the critic catch it."),
    llm_critic: bool = typer.Option(True, "--llm-critic/--no-llm-critic", help="Add Claude's semantic critique to the numeric checks."),
    max_revisions: int = typer.Option(2, help="Revision rounds before abstaining."),
    max_cost: float = typer.Option(0.50, help="Dollar budget for model calls."),
    as_json: bool = typer.Option(False, "--json", help="Print the full run record as JSON."),
    quiet: bool = typer.Option(False, "-q", help="Only print the answer."),
):
    """Ask a question. Shows the plan, each tool call, every critic round and the cited answer."""
    b = get_backend(backend)
    show = not (quiet or as_json)

    def on_event(kind: str, p: dict) -> None:
        if not show:
            return
        if kind == "guard":
            if p["allowed"]:
                extra = f" [yellow]flags: {', '.join(p['flags'])}[/]" if p["flags"] else ""
                console.print(f"[green]✓[/] input guardrails{extra}")
            else:
                console.print(f"[red]✗[/] input guardrails: {p['reason']}")
        elif kind == "plan":
            if p["errors"]:
                console.print(f"[yellow]↻[/] plan attempt {p['attempt'] + 1} rejected: {'; '.join(p['errors'][:3])}")
            elif p["plan"].in_scope:
                console.print(f"[dim]{p['plan'].reasoning}[/]")
                console.print(plan_tree(p["plan"]))
        elif kind == "step":
            r = p["result"]
            tail = f"→ [cyan]{r.entry_id}[/] [dim]{r.ms:.1f}ms[/]" if r.entry_id else f"[red]{r.error}[/]"
            console.print(f"  {ICON[r.status]} {r.step.id} {r.step.tool}({args_short(r.step.args_json)}) {tail}")
        elif kind == "chaos":
            console.print("[magenta]⚡ chaos: one number in the first draft was corrupted[/]")
        elif kind == "verdict":
            console.print(verdict_line(p["round"], p["verdict"]))

    if show:
        _banner(b.name)
        console.print(f"[bold]Q:[/] {question}\n")
    agent = Agent(b, Budget(max_revisions=max_revisions, max_cost_usd=max_cost), on_event=on_event,
                  llm_critic=llm_critic and b.name == "claude", chaos=chaos)
    with console.status("[dim]working...[/]", spinner="dots") if show and not os.environ.get("ISOTHERM_NO_SPINNER") else _null():
        res = agent.run(question)
    if as_json:
        console.print_json(json.dumps(res.__dict__, default=str))
        return
    if quiet:
        console.print(res.answer)
        return
    console.print()
    console.print(answer_panel(res.answer, res.status))
    if res.ledger:
        console.print(evidence_table(res.ledger))
    console.print(footer(res))


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@app.command()
def plan(question: str, backend: str = BackendOpt):
    """Show the plan for a question without running it."""
    b = get_backend(backend)
    p = b.plan(question, [])
    errs = validate_plan(p)
    console.print(f"[dim]{p.reasoning}[/]")
    if not p.in_scope:
        console.print("[yellow]out of scope[/]")
        return
    console.print(plan_tree(p))
    for e in errs:
        console.print(f"[red]✗ {e}[/]")


@app.command()
def tools():
    """List the tools the agent can call."""
    t = Table(box=None, padding=(0, 2))
    t.add_column("tool", style="bold cyan")
    t.add_column("domain")
    t.add_column("what it does", overflow="fold")
    for x in REGISTRY.values():
        t.add_row(x.name, x.domain, x.description)
    console.print(t)


@app.command()
def trace(run_id: Optional[str] = typer.Argument(None, help="Run id, or omit for the latest run.")):
    """Draw the OpenTelemetry span waterfall for a run."""
    rid = run_id or latest_run()
    if not rid:
        console.print("[red]no runs yet[/]")
        raise typer.Exit(1)
    run = json.loads((runs_dir() / rid / "run.json").read_text())
    console.print(f"[bold]{rid}[/]  [dim]{run['question'][:100]}[/]")
    waterfall(load_spans(rid), console)
    u = run["usage"]
    if u["calls"]:
        t = Table(title="model usage by role", title_justify="left", box=None, padding=(0, 2))
        for c in ("role", "calls", "input", "output", "cost"):
            t.add_column(c, justify="right" if c != "role" else "left")
        for role, r in u["by_role"].items():
            t.add_row(role, str(r["calls"]), f"{r['input_tokens']:,}", f"{r['output_tokens']:,}", f"${r['cost_usd']:.4f}")
        console.print(t)


@app.command()
def runs(n: int = typer.Option(15, help="How many to show.")):
    """List recent runs."""
    rows = sorted((p for p in runs_dir().iterdir() if (p / "run.json").exists()), key=lambda p: p.stat().st_mtime)[-n:]
    t = Table(box=None, padding=(0, 2))
    for c in ("run", "backend", "status", "s", "$", "question"):
        t.add_column(c)
    for p in rows:
        r = json.loads((p / "run.json").read_text())
        t.add_row(r["run_id"], r["backend"], r["status"], f"{r['seconds']:.2f}", f"{r['usage']['cost_usd']:.4f}", r["question"][:70])
    console.print(t)


@app.command(name="eval")
def eval_(
    suite: str = typer.Option("all", help="golden, holdout, redteam, chaos or all."),
    backend: str = BackendOpt,
    fail_under: float = typer.Option(0.0, help="Exit non-zero if any suite's pass rate is below this."),
):
    """Run the eval suites and print a scorecard."""
    from .evals import run_suite

    bname = get_backend(backend).name
    suites = ["golden", "holdout", "redteam", "chaos"] if suite == "all" else [suite]
    worst = 1.0
    for s in suites:
        console.print(Rule(f"[bold]{s}[/] [dim]{bname}[/]", align="left"))
        rep = run_suite(s, bname, progress=lambda sc: console.print(
            f"  {'[green]✓[/]' if sc.passed else '[red]✗[/]'} {sc.id:<16} {sc.status:<10}"
            + (f" tools {sc.tool_recall:.0%}" if sc.tool_recall is not None else "")
            + (f" numbers {sc.numeric_hits}/{sc.numeric_total}" if sc.numeric_total else "")
            + (f" grounded {sc.grounded:.0%}" if sc.grounded is not None else "")
            + (f" caught={sc.caught} recovered={sc.recovered}" if sc.caught is not None else "")
            + (f" [red]forbidden: {sc.forbidden_hit}[/]" if sc.forbidden_hit else "")))
        sm = rep["summary"]
        t = Table(box=None, padding=(0, 2))
        t.add_column("metric", style="dim")
        t.add_column("value", justify="right")
        for k, v in sm.items():
            if v is not None:
                t.add_row(k, f"{v:.1%}" if isinstance(v, float) and k not in ("mean_seconds", "total_cost_usd", "seconds") else str(v))
        console.print(t)
        worst = min(worst, sm["pass_rate"] or 0)
    if worst < fail_under:
        raise typer.Exit(1)


@app.command()
def data():
    """Where every number comes from."""
    for name in ("physical", "bonds", "capital"):
        d = dataset(name)
        console.print(f"[bold cyan]{name}[/]  [dim]{d['source']}[/]")
    p = dataset("physical")
    console.print(f"  {len(p['assets'])} assets, ${sum(a['value_musd'] for a in p['assets']):,.0f}m NAV; {p['model']}")
    console.print(f"  {len(dataset('bonds')['reports'])} green bond allocation reports")
    c = dataset("capital")
    console.print(f"  {len(c['rows'])} LP commitments; EUR at {c['fx_eur_usd']}")


@app.callback(invoke_without_command=True)
def main(version: bool = typer.Option(False, "--version", help="Print the version.")):
    if version:
        console.print(__version__)
        raise typer.Exit()
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")


if __name__ == "__main__":
    app()
