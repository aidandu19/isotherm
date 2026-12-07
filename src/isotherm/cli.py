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
EngineOpt = typer.Option("native", "--engine", "-e", help="native (hand-written loop) or langgraph (state graph with checkpoints).")


def make_agent(engine: str, b, budget=None, on_event=None, llm_critic=True, chaos=False, seed=0, approver=None):
    if engine == "langgraph" or approver is not None:
        from .graph import GraphAgent

        return GraphAgent(b, budget, on_event, llm_critic, chaos, seed, approver)
    return Agent(b, budget, on_event=on_event, llm_critic=llm_critic, chaos=chaos, seed=seed)


def _banner(backend_name: str) -> None:
    models = f"planner {PLANNER_MODEL} · writer {WRITER_MODEL} · critic {CRITIC_MODEL}" if backend_name == "claude" \
        else "offline keyword router and template writer (no model calls)"
    console.print(Rule(f"[bold]isotherm[/] {__version__}  [dim]{models}[/]", align="left"))


@app.command()
def ask(
    question: str = typer.Argument(..., help="Your question, in quotes."),
    backend: str = BackendOpt,
    engine: str = EngineOpt,
    approve: bool = typer.Option(False, "--approve", help="Pause after planning and ask you to approve the plan (LangGraph interrupt)."),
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
    approver = None
    if approve:
        def approver(payload: dict) -> bool:
            return typer.confirm("Run this plan?", default=True)
    agent = make_agent(engine, b, Budget(max_revisions=max_revisions, max_cost_usd=max_cost), on_event,
                       llm_critic and b.name == "claude", chaos, 0, approver)
    if show:
        console.print(f"[dim]engine: {'langgraph' if (engine == 'langgraph' or approve) else 'native'}[/]")
    spin = show and not approve and not os.environ.get("ISOTHERM_NO_SPINNER")
    with console.status("[dim]working...[/]", spinner="dots") if spin else _null():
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
    engine: str = EngineOpt,
    fail_under: float = typer.Option(0.0, help="Exit non-zero if any suite's pass rate is below this."),
):
    """Run the eval suites and print a scorecard."""
    from .evals import run_suite

    bname = get_backend(backend).name
    suites = ["golden", "holdout", "redteam", "chaos"] if suite == "all" else [suite]
    worst = 1.0
    for s in suites:
        console.print(Rule(f"[bold]{s}[/] [dim]{bname} · {engine}[/]", align="left"))
        rep = run_suite(s, bname, engine=engine, progress=lambda sc: console.print(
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
def graph(mermaid: bool = typer.Option(False, "--mermaid", help="Print Mermaid source instead of the node table.")):
    """Show the LangGraph state machine: nodes and the edges between them."""
    from .graph import build, mermaid as mm
    from .llm import OfflineBackend

    if mermaid:
        console.print(mm(), markup=False, highlight=False)
        return
    g = build(OfflineBackend(), approve=True).get_graph()
    t = Table(box=None, padding=(0, 2))
    t.add_column("from", style="cyan")
    t.add_column("to", style="cyan")
    t.add_column("kind", style="dim")
    for e in sorted(g.edges, key=lambda e: (e.source, e.target)):
        t.add_row(e.source, e.target, "conditional" if e.conditional else "always")
    console.print(t)
    console.print("[dim]run_step is fanned out with Send: one task per step in the current DAG layer.[/]")


@app.command()
def report(run_id: Optional[str] = typer.Argument(None, help="Run id, or omit for the latest run."),
           out: Optional[str] = typer.Option(None, "-o", help="Write to this file instead of the terminal.")):
    """Turn a run into a short markdown memo: answer, evidence, method and audit trail."""
    from .report import to_markdown

    rid = run_id or latest_run()
    if not rid:
        console.print("[red]no runs yet[/]")
        raise typer.Exit(1)
    md = to_markdown(json.loads((runs_dir() / rid / "run.json").read_text()))
    if out:
        with open(out, "w") as f:
            f.write(md)
        console.print(f"wrote {out}")
    else:
        from rich.markdown import Markdown

        console.print(Markdown(md))


@app.command()
def chat(backend: str = BackendOpt, engine: str = EngineOpt):
    """Interactive session. Follow-ups carry the last answer as context. /trace, /report, /quit."""
    b = get_backend(backend)
    _banner(b.name)
    console.print("[dim]Ask about climate risk on the portfolio, green bonds or LP flows. /trace /report /quit[/]")
    last: tuple[str, str] | None = None
    while True:
        try:
            q = console.input("[bold cyan]isotherm>[/] ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            continue
        if q in ("/quit", "/exit", "/q"):
            break
        if q == "/trace":
            trace(None)
            continue
        if q == "/report":
            report(None, None)
            continue
        asked = q
        if last and b.name == "claude":
            asked = f"Earlier question: {last[0]}\nEarlier answer: {last[1]}\n\nFollow-up: {q}"
        agent = make_agent(engine, b, Budget(), None, b.name == "claude")
        with console.status("[dim]working...[/]", spinner="dots"):
            res = agent.run(asked)
        console.print(answer_panel(res.answer, res.status))
        console.print(footer(res))
        last = (q, res.answer)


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
