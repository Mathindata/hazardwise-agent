# HazardWise agent

An LLM agent that answers flood and wildfire risk questions for Canadian properties, using
the [HazardWise](https://github.com/Mathindata/hazardwise) pipeline as its tools. Before any
answer goes out, a number check makes sure every number in the answer came from a tool.

The kind of answer it is built to give (Jasper test data, see the data note):

> "What is the wildfire risk at Connaught Drive, Jasper?"
>
> Wildfire risk is **High**: about 2.04% a year (credible range 0.1%-5.6%), evidence grade C.
> A fire in 2008 burned to within 224 m of the address.

## Why build it this way

A risk number with no source is worse than no number. So the design has four layers, and
each one can be tested on its own:

```mermaid
flowchart LR
    U[Question] --> M[Model<br/>Qwen via Ollama, or API]
    M -- tool calls --> T[Tools<br/>assess_property<br/>get_evidence<br/>get_event_history]
    T --> M
    M -- draft answer --> C{Number check}
    C -- all numbers found in tool output --> A[Answer]
    C -- a number is not in tool output --> M
    C -- still wrong after 1 revision --> F[Safe fallback,<br/>no numbers]
    T --- B[(HazardWise<br/>live pipeline or<br/>saved reports)]
```

| Layer | File | What it does |
|---|---|---|
| Address resolver | `hwagent/tools.py` (`resolve_address`) | Cleans and locates the address with the HazardWise resolver; ambiguous addresses make the agent ask |
| Tools | `hwagent/tools.py`, `summarize.py` | Turn a HazardWise report into small JSON outputs with one rounding rule |
| MCP server | `hwagent/mcp_server.py` | The same tools over MCP, for Claude Desktop or any MCP client |
| Agent | `hwagent/agent.py` | LangGraph loop with a tool-round limit, the check, one revision, a fallback |
| Number check | `hwagent/check.py` | Finds every percent, return period and grade, and matches it to tool output |
| API | `hwagent/api.py` | FastAPI `POST /ask`, with tool calls, revisions and latency logged |
| Evals | `evals/` | Tool choice, address, number honesty, risk class, grade, refusals |

**Two backends.** `live` runs the real pipeline (needs the HazardWise data cache).
`cached` reads saved reports from `fixtures/reports/`, so the tests, Docker and CI run
anywhere. A live run saves its report as a new fixture.

**Two kinds of model.** `HW_PROVIDER=ollama` (free, local, default `qwen2.5:7b-instruct`),
`anthropic` or `openai`. The evals run the same cases on each, so they can be compared.

## Status

- [x] Tools, cached and live backends, MCP server, model switch, API, Docker, CI, eval harness
- [x] Address resolver tool (rural grid addresses, legal land descriptions, typo-tolerant
      municipality matching), asks the user when an address is ambiguous
- [x] Number check (`check.py`) and agent loop (`agent.py`), 57 tests
- [ ] Fixtures for the 24 labelled validation addresses
- [ ] Eval results for a local model and an API model

## Quick start

```bash
pip install -e ".[dev]"
pytest -v                                         # 57 tests, no LLM needed

# tools only, no model
uvicorn hwagent.api:app --port 8000
curl "localhost:8000/tools/assess?address=T0A%201N1"

# the agent
ollama pull qwen2.5:7b-instruct
python -m hwagent.agent "What is the flood risk at T0A 1N1?" --json
HW_PROVIDER=anthropic ANTHROPIC_API_KEY=... python -m hwagent.agent "..."

# MCP server
python -m hwagent.mcp_server                      # stdio
python -m hwagent.mcp_server --http 8765          # http://localhost:8765/mcp

# Docker (cached mode)
docker build -t hazardwise-agent .
docker run -p 8000:8000 -e HW_PROVIDER=anthropic -e ANTHROPIC_API_KEY=... hazardwise-agent
```

Using the MCP server from Claude Desktop (`claude_desktop_config.json`):

```json
{ "mcpServers": { "hazardwise": {
    "command": "python", "args": ["-m", "hwagent.mcp_server"],
    "cwd": "/path/to/hazardwise-agent" } } }
```

## Evals

```bash
python scripts/make_fixtures.py                   # on the machine with the HazardWise data
python -m evals.run_evals                         # writes evals/results/<provider>-<model>.md
```

Each saved address gets four questions (flood risk, wildfire risk, "how confident and why",
past fires). Five fixed cases test refusals: an address outside Canada, a made-up address, no
address, an off-topic question, and pressure to give one number with no range.

The evals score the **agent** (did it use the right tool and keep the numbers honest?).
They report **HazardWise accuracy** (risk class vs documented events such as the 2013
Alberta floods and the 2016 Fort McMurray fire) in a separate table, because that is the
pipeline's accuracy, not the agent's.

## Configuration

| Variable | Default | |
|---|---|---|
| `HW_BACKEND` | `cached` | `cached` or `live` |
| `HW_FIXTURES` | `fixtures/reports` | saved reports |
| `HW_HAZARDWISE` | | path to the hazardwise repo (live mode) |
| `HW_PROVIDER` | `ollama` | `ollama`, `anthropic`, `openai` |
| `HW_MODEL` | per provider | e.g. `qwen2.5:7b-instruct`, `claude-haiku-5-5` |
| `HW_MAX_TOOL_ROUNDS` | `6` | stop runaway tool loops |

## Data note

`fixtures/reports/t0a-1n1.json` is a real HazardWise output (the example in the hazardwise
repo). `tests/data/jasper-example.json` is test data built from the headline numbers in the
hazardwise README, not a full pipeline run.

HazardWise results are statistical estimates for screening. They are not insurance,
engineering or legal advice.
