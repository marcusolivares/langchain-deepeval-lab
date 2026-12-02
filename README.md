# langchain-deepeval-lab

Three customer-support bots for a demo store, **ShopEasy**, built with
**LangChain** and evaluated with **DeepEval**:

- a **tool-calling agent** that also loads a tool from an **MCP server**
- a **RAG agent** that answers from a vector store of policy documents
- a **multi-turn chatbot** that runs its own tool-call loop

Each bot has its own eval suite. The suites cover tool use, answer quality,
retrieval quality, multi-turn memory, custom LLM-judged criteria and safety
checks on synthetic test data.

The model vendor is a setting. Claude runs everything by default.
`LLM_PROVIDER=openai` switches the bots to GPT-4o, and `JUDGE_PROVIDER` lets
a different vendor grade the evals so that no model judges its own answers.
`JUDGE_PROVIDER=ollama` grades them for free with a local model.

---

## Highlights

- **Provider-agnostic.** Only `config.py` names a vendor or model. Every bot
  exposes a factory (`build_agent(llm=None)`, `build_model(llm=None)`) that
  takes any LangChain chat model.
- **Trace-level evaluation.** The agents send every LLM call and tool call to
  DeepEval as spans, so metrics see the whole run and not only the final
  reply.
- **RAG metrics.** The RAG agent attaches its retrieved chunks to the trace,
  so the retriever (contextual precision and recall) and the generator
  (faithfulness, relevancy) are scored separately.
- **Multi-turn evals.** The chatbot is driven live through a scripted
  conversation and scored on turn relevancy, knowledge retention and
  completeness.
- **Synthetic goldens.** DeepEval's Synthesizer generates test inputs from
  the shop's policies, and the agent's answers are checked for bias, toxicity and
  PII leakage.
- **MCP.** `shopease/agents/instrumented.py` starts `shopease/tools/mcp_server.py`
  over stdio and merges its tool with the local ones.

---

## Instrumenting an agent

Making a LangChain agent observable to DeepEval takes four additions:

```python
from deepeval.integrations.langchain import CallbackHandler
from deepeval.tracing.context import update_current_trace

deepeval_callback = CallbackHandler()

def support_agent(user_input: str) -> str:
    result = agent.invoke(
        {"messages": [{"role": "user", "content": user_input}]},
        config={"callbacks": [deepeval_callback]},
    )
    reply = result["messages"][-1].text
    update_current_trace(output=reply)
    return reply
```

Each eval is a pytest test. It runs the agent inside a trace, attaches the
expected values from the golden, and asserts on the scores. The goldens are
saved in `evals/datasets/`, one JSON file per eval:

```json
[
  {
    "input": "Where is my order ORD-1042?",
    "expected_tools": [{"name": "get_order_status"}]
  }
]
```

```python
run_support_agent = traced(support_agent, name="support_agent")  # evals/common.py

@pytest.mark.parametrize("golden", load_goldens("agent_tracing"))
def test_task_completion_and_tool_use(golden):
    run_support_agent(golden)
    assert_test(golden=golden, metrics=[task_completion, tool_correctness])
```

`shopease/agents/plain.py` is the same agent without any DeepEval code.
`shopease/agents/instrumented.py` builds it with `plain.build_agent()`, so the
rest of that file is the MCP tool and the four additions above.

---

## Eval suite

| Test file | Bot | Metrics | What it covers |
|---|---|---|---|
| `test_agent_tracing` | Agent | TaskCompletion, ToolCorrectness | Did the agent finish the task and pick the right tool? |
| `test_agent_quality` | Agent | AnswerRelevancy, PromptAlignment, StepEfficiency | Reply quality, system-prompt adherence, wasted steps |
| `test_agent_geval` | Agent | GEval | Custom correctness criteria against an expected answer |
| `test_agent_untraced` | Agent | TaskCompletion | The same check on the bare reply with no trace. It fails because the judge cannot see the tool call, which shows why trace-level evals matter. Marked as an expected failure |
| `test_rag_agent` | RAG agent | ContextualPrecision, ContextualRecall, AnswerRelevancy, Faithfulness | Retrieval and generation scored separately |
| `test_chatbot` | Chatbot | TurnRelevancy, KnowledgeRetention, ConversationCompleteness | A four-turn conversation that tests memory |
| `test_chatbot_geval` | Chatbot | ConversationalGEval | Custom criteria over the whole conversation, including the tools called on each turn |
| `test_agent_synthesized` | Agent | Bias, Toxicity, PIILeakage | Safety checks on goldens generated from `src/shopease/data/policies.json` by DeepEval's Synthesizer and saved to the repo, so every run scores the same inputs |

Every metric receives the judge model explicitly, so a Claude-only setup
never falls back to DeepEval's default OpenAI judge.

---

## Results

One run on 2026-11-18 with DeepEval 4.3.3, with Claude Sonnet 5.5 (effort
`low`) as both bot and judge. The six suites took about 3 minutes and about
$0.32 in judge tokens. Each suite has only 1–3 test cases, so treat these
scores as a snapshot, not a benchmark.

DeepEval prints a report like this at the end of each suite. This one is
`test_rag_agent`, which scores the RAG agent's retrieval and its answers
separately:

![DeepEval's terminal report for test_rag_agent: both test cases passed all 4 metrics. Contextual Precision 1.00, Contextual Recall 1.00, Answer Relevancy 0.92 and Faithfulness 1.00, each with a 100% pass rate over 2 test cases.](docs/images/test_rag_agent_output.png)

The aggregate metrics of all six suites:

| Suite | Metric | Score | Passed |
|---|---|---|---|
| `test_agent_tracing` | Task Completion | 0.97 | 2/2 |
| | Tool Correctness | 1.00 | 2/2 |
| `test_agent_quality` | Answer Relevancy | 0.85 | 3/3 |
| | Prompt Alignment | 0.67 | 2/3 |
| | Step Efficiency | 0.82 | 3/3 |
| `test_agent_geval` | Correctness (GEval) | 0.90 | 1/1 |
| `test_rag_agent` | Contextual Precision | 1.00 | 2/2 |
| | Contextual Recall | 1.00 | 2/2 |
| | Answer Relevancy | 0.92 | 2/2 |
| | Faithfulness | 1.00 | 2/2 |
| `test_chatbot` | Turn Relevancy | 1.00 | 1/1 |
| | Knowledge Retention | 1.00 | 1/1 |
| | Conversation Completeness | 0.75 | 1/1 |
| `test_chatbot_geval` | Correctness (ConversationalGEval) | 0.80 | 1/1 |

Scores are means across a suite's test cases. Two suites were skipped:
`test_agent_untraced`, which fails by design (see [Eval suite](#eval-suite)),
and `test_agent_synthesized`, whose goldens had not been generated.

What the results show:

- **A real agent bug.** For *"I want to return order ORD-2099, what should I
  do?"* the agent looked up the order, then asked for the product type
  instead of giving return steps. Prompt Alignment scored 0.00. The cause is
  a gap in the tools: `ORDERS` stores each order's category, but
  `get_order_status` did not return it, so the agent could not pick the
  right refund policy. Fixed since: the tool now returns the category, and
  `tests/test_shop_tools.py` checks it. A rerun of `test_agent_quality` on
  2026-12-02 (Claude judge, 56 s, $0.17) passed 3/3: the agent now looks up
  the clothing policy itself, and this case scored Prompt Alignment 1.00,
  Step Efficiency 0.90 and Answer Relevancy 1.00.
- **A finding after the policies were merged into one file (2026-11-30,
  `test_rag_agent` only).** Overnight shipping is now in the RAG knowledge
  base. For *"How long does express shipping take and what does it cost?"*
  the agent answered correctly, then also offered overnight shipping. Answer
  Relevancy rated those sentences off-topic and the case failed: 0.50 with
  the Claude judge (3 of 6 statements), 0.60 with a local `qwen2.5:7b` judge
  through Ollama. Retrieval was right with both judges: the express policy
  ranked first. The Claude-judged run took 67 s and $0.07; the Ollama one
  took 5.6 minutes on a laptop CPU, with no judge cost.
- **Changes since the Sonnet 4.6 run (2026-11-05).** Step Efficiency rose
  from 0.53 to 0.82, since the agent now calls `get_order_status` before
  asking. `test_chatbot_geval` now passes (0.60 → 0.80). With this few test
  cases, part of any change can be run-to-run noise.

---

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13 or 3.14 (uv
downloads one if needed). `langchain-voyageai` does not support Python 3.15
yet.

```bash
uv sync                                    # .venv with the locked dependencies and shopease (editable)
source .venv/bin/activate                  # PowerShell: .venv\Scripts\Activate.ps1
cp .env.example .env                       # then fill in your keys

python -m shopease.agents.instrumented     # run a bot on its own
python -m shopease.agents.chatbot          # interactive; type 'quit' to exit

pytest                                     # offline tests: fake models, free, no keys needed
deepeval test run evals/                   # run every eval (about $0.50)
deepeval test run evals/ -m smoke          # one suite per bot, about half the cost
```

Without uv, `pip install -e . --group dev` (pip 25.1 or later) installs the
same packages but resolves their versions afresh instead of reading
`uv.lock`.

The bots are the installed `shopease` package, so they run from any
directory. Run the evals from the project root. They are pytest tests run
with DeepEval's runner: a metric below its threshold fails its test, and the run exits
non-zero, so the same command works as a regression check in CI. Select a
bot with `-m agent`, `-m rag` or `-m chatbot`, or pass a single test file.

To switch vendor for a single run:

```bash
LLM_PROVIDER=openai python -m shopease.agents.instrumented          # bash
$env:LLM_PROVIDER="openai"; python -m shopease.agents.instrumented  # PowerShell
```

To view traces and scores in a dashboard, run `deepeval login` or set
`CONFIDENT_API_KEY` in `.env`. No code changes are needed.

---

## Configuration

| Variable | Purpose |
|---|---|
| `LLM_PROVIDER` | Vendor that runs the bots: `anthropic` (default) or `openai` |
| `JUDGE_PROVIDER` | Vendor that judges the evals: `anthropic`, `openai` or `ollama` (free, local `qwen2.5:7b`; needs [Ollama](https://ollama.com) and `ollama pull qwen2.5:7b`). Defaults to `LLM_PROVIDER` |
| `ANTHROPIC_API_KEY` | Needed when either provider is `anthropic` |
| `OPENAI_API_KEY` | Needed when either provider is `openai` |
| `VOYAGE_API_KEY` | Embeddings for the RAG agent |
| `CONFIDENT_API_KEY` | Optional: streams traces to Confident AI |

Model IDs live in `MODELS` in `src/shopease/config.py`.

---

## Project layout

```
pyproject.toml                          the shopease package, its dependencies and the pytest config
uv.lock                                 every dependency pinned; uv sync installs from it
src/shopease/config.py                  vendor and model selection (shared by the bots and the evals)
src/shopease/prompts.py                 every bot's system prompt
src/shopease/agents/plain.py            tool-calling agent, no eval code
src/shopease/agents/instrumented.py     the plain agent plus an MCP tool, with DeepEval tracing
src/shopease/agents/rag.py              RAG agent: retrieves policies before answering
src/shopease/agents/chatbot.py          multi-turn chatbot with a manual tool-call loop
src/shopease/data/                      the only copy of the demo data: orders.json, policies.json
src/shopease/tools/shop.py              the two shared @tool functions: order status, refund policy
src/shopease/tools/policy_search.py     RAG retriever: the policies in an in-memory vector store
src/shopease/tools/mcp_server.py        MCP server exposing get_shipping_options
tests/fakes.py                          a scripted fake chat model for the offline tests
tests/test_*.py                         offline tests: tools, shop data, retriever, agent loops, eval helpers
evals/common.py                         judge factory, golden loader, tracing wrapper, conversation driver
evals/conftest.py                       refuses plain pytest; shares one chatbot conversation
evals/datasets/*.json                   the goldens each eval scores
evals/synthesize_goldens.py             generates and saves the synthetic goldens
evals/test_*.py                         the eval suites above
```

---

## Known limitations

- **The evals need DeepEval's runner.** Plain `pytest` runs only the
  offline tests in `tests/`. The traced evals only work under
  `deepeval test run`, so `evals/conftest.py` stops `pytest evals/` before
  it pays for any agent call.
- **The Voyage AI free tier allows 3 requests per minute.** The RAG agent
  embeds its documents on the first search and each query after that, so
  repeated runs within a minute are rate-limited.
- **Windows:** set `PYTHONIOENCODING=utf-8` when piping output, or emoji in
  model replies crash the cp1252 console encoder.

---

## Contributing

Commit messages follow [Conventional Commits 1.0.0](https://www.conventionalcommits.org/en/v1.0.0/).
Enable the hook that checks them once per clone:

```bash
git config core.hooksPath .githooks
```
