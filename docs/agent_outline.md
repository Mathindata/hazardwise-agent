# Design notes: the agent loop (A) and the number check (B)

> Both parts are now implemented (`hwagent/agent.py`, `hwagent/check.py`). This file was the
> build outline; it stays as the explanation of how each part works and why each guard exists.

Everything else is built: the tools, the MCP server, the model switch, the API, Docker,
CI and the evals. Two files are left for you, `hwagent/check.py` and `hwagent/agent.py`.
Each function you need to write raises `NotImplementedError` today.

**How you know you are done:** every spec test for a function is skipped until you replace its
stub, then it runs. When `pytest -v` shows 0 skipped and 0 failed, both parts are done.

```
pytest tests/test_check_spec.py -v      # part B
pytest tests/test_agent_spec.py -v      # part A (needs part B too)
```

Do **part B first**. It is plain Python with no framework, and part A runs it.

---

## Part B: `check.py`, the number check

### The idea

The tools return numbers. The model writes an answer. The check asks one question:
*is every number in the answer an honest copy of a number the tools returned?*

Think of it as a membership test with a tolerance. Let T be the set of numbers the tools
returned (already built for you by `collect_tool_values`, split into `percents`,
`numbers` and `grades`). For each number q the answer claims, it passes if some t in T
is "close enough" to q. The answer passes if every claim passes.

### Step 1. `extract_claims(answer) -> list[Claim]`

Find three kinds of claims with regular expressions:

| Kind | Examples that must be found | Value |
|---|---|---|
| percent | `10.4%`, `0.1%-5.6%`, `0.1–5.6%`, `0.1 to 5.6%`, `between 0% and 25%` | float |
| return_period | `once every 49 years`, `1 in 13,000 years`, `1-in-10-year` | float, commas removed |
| grade | `grade C`, `Grade: B`, `grade is C`, `evidence grade of D` | letter |

and must ignore: address numbers (`309B Macleod Trail`), years (`2013`), distances (`1.3 m`),
words that contain "grade" (`Upgrade`), and lowercase letters (`the grade is a rough guide`).

Suggested order:
1. Find ranges first (two numbers, then `%` after the second). Remember where they were
   (`match.span()`), so step 2 does not count the same `5.6%` twice.
2. Find single percents, skipping any inside a range you already took.
3. Find return periods, then grades.

A number pattern that handles `13,000` and `6.36`: `\d[\d,]*(?:\.\d+)?`.
For the grade, only the word "grade" should ignore case, not the letter: `(?i:grade)` does that.

### Step 2. `matches(claim_value, tool_value, claim_decimals, rel_tol) -> bool`

Two ways a quoted number q can honestly come from a tool number t:

1. **Rounding:** `round(t, d) == q`, where d is how many decimals q was written with
   (`decimals("6.4") == 1`). So t = 6.36 supports "6.4%" and "6%", but not "6.3%".
2. **Relative closeness:** `|q - t| / |t| <= rel_tol` (5% by default). This is for
   "about 13,000 years" when the tool said 13341 (2.6% off).

Careful with t = 0: rule 2 would divide by zero. Only rule 1 can match a zero.
Compare floats with a small tolerance (`abs(a - b) < 1e-9`) rather than `==`.

### Step 3. `check_answer(answer, tool_outputs, rel_tol=0.05) -> CheckResult`

1. `vals = collect_tool_values(tool_outputs)` (given).
2. For each claim: a percent is checked against `vals["percents"]` only, a return period against
   `vals["numbers"]`, and a grade by membership in `vals["grades"]`.
   *Why percents only against percents:* the tools also return "38 yr" and "1.3 m". Without
   this rule, an invented "38% chance" would pass. There is a test for exactly that.
3. Return `CheckResult(ok, claims, unsupported, message)`. Put the claim's text, not its value,
   in the lists, so the message can say "Unsupported numbers: 35%".

---

## Part A: `agent.py`, the loop

### The idea in one picture

LangGraph is a **state machine**. The state is a small dict that every step can read:

```
state = {messages, tool_rounds, revisions, check, final}
```

Each node is a function `f(state) -> update`. The update is a dict of only the keys you
change. LangGraph merges it into the state. `messages` is special: its update is
*appended*, not replaced (that's what `MessagesState` gives you). After each node, an
edge or a **router** (a function `state -> name of next node`) picks where to go next.

```
START -> model -> (router) -> tools -> model -> ... -> check -> (router) -> END
                          \-> give_up -> END           \-> model (one revision)
```

It is the same idea as a discrete-time system: x[k+1] = x[k] + f(x[k]), and the routers
are the switching logic.

### The five pieces (write them in this order)

1. **`make_call_model(model)`** returns a node. It calls `model.invoke(state["messages"])`
   and returns `{"messages": [reply]}`. If `reply.tool_calls` is not empty, also return
   `"tool_rounds": state["tool_rounds"] + 1`.

2. **`make_route_after_model(max_tool_rounds)`** returns a router. Look at the last AI
   message (`last_ai` is given):
   - it has tool calls and `tool_rounds <= max_tool_rounds` → `"tools"`
   - it has tool calls and `tool_rounds > max_tool_rounds` → `"give_up"`
   - no tool calls, so it's a draft answer → `"check"`

3. **`make_check_node(checker, max_revisions)`** returns a node. Take the draft text
   (`text_of(last_ai(...))`) and the tool outputs (`tool_outputs_from(messages)`), and run
   `checker(draft, outputs)`. Always return `"check": asdict(result)`. Then:
   - result ok → `"final": draft`
   - not ok, `revisions < max_revisions` → append
     `HumanMessage(REVISION_PROMPT.format(unsupported=", ".join(result.unsupported)))`
     and `"revisions": revisions + 1`
   - not ok, no revisions left → `"final": FALLBACK_TEXT`

4. **`give_up(state)`** → `{"final": FALLBACK_TEXT}`.
   **`route_after_check(state)`** → `END` if `state["final"]` is set, else `"model"`.

5. **`build_graph(model, tools, *, checker=None, max_tool_rounds=6, max_revisions=1)`**:
   ```python
   checker = checker or check_module.check_answer
   g = StateGraph(AgentState)
   g.add_node("model", make_call_model(model.bind_tools(tools)))
   g.add_node("tools", ToolNode(tools))          # runs every tool call, adds ToolMessages
   # ... add "check" and "give_up"
   g.add_edge(START, "model")
   g.add_conditional_edges("model", <router>, ["tools", "check", "give_up"])
   # ... tools -> model, check -> router, give_up -> END
   return g.compile()
   ```

### Why each guard exists (be ready to explain these in an interview)

- **tool_rounds limit:** a model can get stuck calling tools forever. Without a limit
  that costs money and never answers.
- **one revision, then fallback:** one retry fixes most rounding slips. A second failure
  usually means the model is confused, and a wrong number is worse than no answer for a
  risk product.
- **the check runs even when no tool was called:** a model that answers "about 20%" from
  memory must be caught too (`test_answer_without_tools_is_still_checked`).

### The fake model in the tests

`tests/fakes.py` has `ScriptedModel`: you give it the replies in order, and each `invoke`
returns the next one. `call("assess_property", address=...)` makes a tool-call reply and
`say("...")` makes a final answer. If your loop calls the model more times than the script
allows, the test fails with "the agent loop did not stop". That usually means a router bug.

---

## After the tests pass

1. Try it for real: `ollama pull qwen2.5:7b-instruct`, then
   `python -m hwagent.agent "What is the wildfire risk at T0A 1N1?" --json`
2. Generate fixtures on your machine (`scripts/make_fixtures.py`), commit them.
3. Run the evals for both models and put the two tables in the README:
   `HW_PROVIDER=ollama python -m evals.run_evals` and
   `HW_PROVIDER=anthropic python -m evals.run_evals`
