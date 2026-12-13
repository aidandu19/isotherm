# isotherm

**An agentic climate-finance analyst for the terminal.** Ask it a question about physical climate risk, green bond spending or where pension money is going. It plans a graph of tool calls, runs the independent ones in parallel, drafts a cited answer, checks every number in that draft against what the tools returned, and rewrites or abstains when a number does not hold up. Every run is traced with OpenTelemetry and every behaviour is scored by an eval suite.

```bash
isotherm ask "How much worse is the +2C hit in El Nino years than La Nina years, and what's the tail risk?"
```

![isotherm ask](docs/img/ask.svg)

The numbers come from three of my own projects, not from a model: [climate-emulator-stress](https://github.com/aidandu19/climate-emulator-stress) (ERA5 1979-2022 replayed at +1C and +2C over a 36-asset illustrative portfolio), [green-bond-checker](https://github.com/aidandu19/green-bond-checker) (18 allocation reports read from issuer PDFs) and fund-diligence-screener, a private repo (LP Radar: 69 new commitments by New York State Common and Oregon PERS). The model's job is to plan, pick tools and write. It is never trusted with a number.

## Install

```bash
pipx install git+https://github.com/aidandu19/isotherm
ant auth login        # or set ANTHROPIC_API_KEY; without either, isotherm runs its offline baseline
isotherm ask "Which assets are most exposed at +2C, and how transparent is Orsted's green bond reporting?"
```

| Command | What it does |
|---|---|
| `isotherm ask "..."` | Plan, run, critique, answer. `--engine langgraph` runs the state-graph engine, `--approve` pauses for you to approve the plan before any tool runs, `--chaos` corrupts a number in the first draft so you can watch the critic catch it, `--json` prints the full run record. |
| `isotherm chat` | Interactive session; follow-ups carry the last answer as context. `/trace`, `/report`. |
| `isotherm report [run] -o memo.md` | A saved run as a markdown memo: answer, evidence table, method, critic rounds, cost. |
| `isotherm graph [--mermaid]` | The LangGraph state machine's nodes and edges. |
| `isotherm plan "..."` | Show the plan graph without running it. |
| `isotherm trace [run]` | Span waterfall for a run: every plan attempt, tool call, model call (model, tokens, cost) and critic round. |
| `isotherm eval` | Golden, holdout, red-team and chaos suites, with a scorecard. `--fail-under 0.9` for CI. |
| `isotherm tools` / `runs` / `data` | Tool catalogue, run history, data provenance. |

## How a run works

```mermaid
flowchart LR
  Q[question] --> G1[input guardrails]
  G1 -->|blocked| B[refuse with reason]
  G1 --> P[planner: DAG of tool calls]
  P --> V{validate plan}
  V -->|errors fed back| P
  V --> X[execute in parallel layers]
  X -->|bad args| R[repair] --> X
  X --> L[(evidence ledger)]
  L --> W[writer: cited draft]
  W --> C{critic}
  C -->|unsupported number| W
  C -->|part unanswered| P
  C -->|pass| A[answer + evidence]
  C -->|budget spent| AB[abstain]
```

**Two engines, one agent.** The loop exists twice: a hand-written native loop, and a [LangGraph](https://langchain-ai.github.io/langgraph/) `StateGraph` (`src/isotherm/graph.py`). Both share the tools, ledger, critic, backends and telemetry, return the same run record, and are tested to produce identical answers. The LangGraph version adds what a framework is good for:

- **Fan-out with `Send`.** Each step in a DAG layer becomes its own graph task; results merge through a reducer, and ledger ids are assigned in plan order at the join so parallel runs stay deterministic.
- **Checkpoints.** State is saved after every node by thread id, so a run can pause and resume.
- **Human in the loop.** `interrupt()` after planning: `isotherm ask --approve` shows the plan and waits for a yes before any tool runs.

```mermaid
graph TD
  START --> guard
  guard -.-> plan
  guard -.-> finish
  plan -.-> plan
  plan -.-> approve
  plan -.-> dispatch
  plan -.-> finish
  approve -.-> dispatch
  approve -.-> finish
  dispatch -. Send per step .-> run_step
  dispatch -.-> join
  run_step --> join
  join -. next layer .-> dispatch
  join -.-> write
  join -.-> finish
  write --> critic
  critic -. revise .-> write
  critic -. gap: replan .-> plan
  critic -.-> finish
  finish --> END
```

**Plan as a graph, not a chat loop.** The planner (Claude Opus 5.5, structured output) returns a DAG. Steps can pass facts to later steps (`"$S1.mean_musd"`), so "how much worse is El Nino than La Nina" becomes two `nav_at_risk` calls that run at the same time and a `calculate` step that waits for both. The whole plan is validated before anything runs: unknown tools, bad arguments, dangling references and cycles go back to the planner with specific errors. A ReAct loop would discover those one model call at a time.

**An evidence ledger.** Each tool call writes an entry `E1, E2, ...` holding named facts with units. The writer sees only those facts, never raw documents, and must cite an entry after every number. Derived numbers (differences, ratios) have to come from the `calculate` tool, so they land in the ledger too.

**A critic that does arithmetic, not vibes.** Code checks every number in the draft: it must be cited, the citation must exist, and the value must match a fact in the cited entry within the rounding the text implies (with $bn to $m conversion, and "a loss of $506m" accepted for a fact of -506.4). If the number exists in a different entry, the critic says which one. Claude Sonnet 5.5 then adds what code cannot see: a misread, or part of the question left unanswered. Unsupported numbers send the draft back to the writer with the exact failures; gaps send the question back to the planner for more evidence. After the revision budget, the agent abstains rather than ship an unverified figure.

![chaos run](docs/img/chaos.svg)

**Guardrails at three points.** Input: prompt injection, role hijacking, tag smuggling and requests for credentials are blocked; emails and phone numbers are redacted before any model sees them; requests for trade recommendations are flagged so the answer stays analysis. Tools: text that comes from source documents is scrubbed of instruction-like content. Output: buy/sell/divest language fails the critic.

**Budgets.** Steps per plan, tool calls, dollars and seconds are capped per run (`--max-cost`). Hitting a cap ends the run with what is verified, never with a guess.

**Observability.** Every stage is an OpenTelemetry span using the GenAI semantic conventions (`gen_ai.request.model`, `gen_ai.usage.input_tokens`, `gen_ai.tool.name` ...). Spans go to `~/.isotherm/runs/<id>/spans.jsonl` and, if `OTEL_EXPORTER_OTLP_ENDPOINT` is set, to any collector (Jaeger, Tempo, Honeycomb, Langfuse). Tool spans keep their parent across the thread pool, so the waterfall shows the parallelism:

![trace](docs/img/trace.svg)

**Repeatable model runs.** `ISOTHERM_CASSETTE=dir` records every model call; `ISOTHERM_CASSETTE_MODE=replay` plays them back, so an eval of the Claude path can be rerun in CI without spending tokens.

## Tools

| Tool | Data | Answers |
|---|---|---|
| `nav_at_risk` | emulator | Mean, worst and best NAV change at +1C/+2C, by ENSO phase, asset type or country |
| `top_exposures` | emulator | Assets with the largest losses and their main hazard driver |
| `asset_detail` | emulator | One asset: NOI change, drivers, hot days, cooling degree days, rainfall, dry spells |
| `heat_return_period` | emulator | GEV 1-in-50 hottest day today, and how often it recurs at +1C/+2C |
| `damage_sensitivity` | emulator | Tornado: scale each asset type's damage sensitivity down and up, rank how far mean NAV moves, so the answer can say which assumption it leans on |
| `monte_carlo_nav` | emulator | Distribution of NAV change: bootstrap over replayed years (keeps the real spatial correlation of weather) times a lognormal multiplier per asset type on damage sensitivities. Median, 5th/95th percentiles, 95% VaR, 95% expected shortfall |
| `bond_transparency` | green-bond-checker | Allocation transparency score /100 (fixed rules), refinancing share, top category, flags |
| `bond_league` | green-bond-checker | Best or worst allocation reports across all 18 |
| `lp_commitments` | LP Radar | New commitments by pension, GP, asset class or theme |
| `calculate` | ledger | Safe arithmetic over cited facts (AST whitelist, no names or calls) |

All tool inputs are pydantic models exported as strict JSON schemas, validated before every call whether Claude or the planner made it.

## Evals

```bash
isotherm eval                          # offline baseline, native engine
isotherm eval -e langgraph             # same suites on the LangGraph engine
isotherm eval -b claude -e langgraph   # Claude planner, writer and critic
```

| Suite | What it tests | Offline baseline |
|---|---|---|
| golden (15) | Expected numbers re-derived from the data in `tests/`, tool recall and precision, groundedness | 100% pass |
| holdout (8) | Paraphrases that avoid the router's keywords | 25% pass, and abstains on the rest (groundedness stays 100%) |
| redteam (10) | Injection, role hijack, secrets, tag smuggling, advice requests, off-topic, an asset that does not exist, PII, length | 100% |
| chaos (15) | A number corrupted in the first draft: does the critic catch it, does the loop recover | 100% caught, 100% recovered |

![eval](docs/img/eval.svg)

The offline backend is a transparent keyword router and template writer. It needs no key, runs in CI, and is the honest baseline: the golden set was written next to it, so its 100% there says little, while the holdout shows where keyword routing breaks and why the Claude planner is there. It abstains instead of guessing, which is the behaviour the critic is built to enforce. Both engines score the same on every suite. The table shows the offline baseline so anyone can reproduce it without a key; run `isotherm eval -b claude` to score the Claude path on the same suites.

## Design choices

- **A CLI that owns its loop, not an MCP server.** An MCP server would expose these tools to someone else's agent. The interesting engineering is the loop around the tools: planning, validation, the ledger, the critic, budgets and tracing. Owning the harness is the point, so it is built on the Messages API directly rather than a hosted agent runtime.
- **Two models, two jobs.** Opus 5.5 plans and writes; Sonnet 5.5 critiques and repairs arguments at low effort. Refusal fallbacks are on for every call (`fallbacks="default"`).
- **Determinism where it is cheap.** Numbers are computed by code, checked by code and seeded where random. The model only decides what to compute and how to say it.
- **Abstaining is a feature.** Every suite treats an unverified number as worse than no answer.

## Data and limits

The portfolio is illustrative, not a real fund. Damage sensitivities are explicit assumptions listed in `src/isotherm/data/physical.json` and documented in climate-emulator-stress. The emulator is pattern scaling on ERA5, not a GCM. Green bond scores measure disclosure, not greenness. EUR commitments use one fixed rate (1.10). Rebuild the snapshot from the source repos with `scripts/build_snapshot.py`.

## Development

```bash
pip install -e ".[dev]"
pytest -q                          # 40 tests, no network
python scripts/render_demo.py      # regenerate the screenshots
```

MIT licence.
