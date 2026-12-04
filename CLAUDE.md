# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Setup

The project is the `shopease` package in `src/shopease/`, described in `pyproject.toml`, with every dependency pinned in `uv.lock`. It needs Python 3.13 or 3.14 (`requires-python`): `langchain-voyageai` does not support 3.15.

```bash
uv sync                               # creates .venv, installs the locked dependencies, pytest and shopease (editable)
.venv\Scripts\Activate.ps1            # PowerShell; bash: source .venv/bin/activate (Windows: .venv/Scripts/activate)
git config core.hooksPath .githooks   # once per clone: enables the commit-msg hook
```

Without uv, `pip install -e . --group dev` (pip 25.1 or later) in a Python 3.13 or 3.14 venv installs the same packages, but resolves versions afresh instead of reading `uv.lock`.

Dependencies: `uv add <package>` (or `uv add --dev`) updates `pyproject.toml` and `uv.lock` together; commit both. `uv lock --upgrade-package <name>` upgrades one package. DeepEval stays on 4.3 (`~=4.3.3`) because its API changes between minor versions.

Copy `.env.example` to `.env` (gitignored) and fill it in:
```
LLM_PROVIDER=anthropic              # anthropic (default) or openai: who runs the agents/chatbot
JUDGE_PROVIDER=openai               # optional: who judges the evals: anthropic, openai or ollama (free, local); defaults to LLM_PROVIDER
SIMULATOR_PROVIDER=ollama           # optional: who writes the red-team attacks: ollama (default, free, local) or openai; Claude declines DeepTeam's attack prompt
ANTHROPIC_API_KEY=sk-ant-...        # needed when a provider is anthropic
OPENAI_API_KEY=sk-...               # needed when a provider is openai
VOYAGE_API_KEY=...                  # RAG agent embeddings (Voyage AI)
CONFIDENT_API_KEY=confident_us_...  # optional: stream traces to Confident AI dashboard
```

## Commits

- Every commit message follows [Conventional Commits 1.0.0](https://www.conventionalcommits.org/en/v1.0.0/): `<type>[(scope)][!]: <description>`. Mark breaking changes with `!` and a `BREAKING CHANGE:` footer.
- Keep commits atomic: one logical change per commit, and every commit leaves the project runnable.
- `.githooks/commit-msg` rejects non-conforming messages. Enable it once per clone: `git config core.hooksPath .githooks`.

## Running

`uv sync` installs `shopease` in editable mode, so the bots run from any directory as modules (`python -m shopease.agents.<name>`), and `config.py` still finds the project's `.env`: in a script or `-m` run, `load_dotenv()` searches upward from `config.py`, not from the working directory (in a REPL or `python -c` it searches from the working directory). The evals and tests are not part of the package: run them, and `python -m evals.synthesize_goldens`, from the project root.

```bash
# Sanity-check the bots on their own
python -m shopease.agents.plain
python -m shopease.agents.instrumented
python -m shopease.agents.rag
python -m shopease.agents.chatbot               # interactive, type 'quit' to exit
```

The offline tests in `tests/` swap every chat model and embedding for a fake, so they are free, take a few seconds and need no API keys. Plain `pytest` runs them (`testpaths` in `[tool.pytest.ini_options]` in `pyproject.toml`). `tests/conftest.py` sets fake API keys before `load_dotenv()` runs, so a test that reaches a real API by mistake fails with an auth error instead of spending money.

```bash
pytest                                          # offline tests, free
```

The evals are pytest tests, run with DeepEval's runner. A metric below its threshold fails its test, and any failure makes the run exit non-zero. Every eval makes paid API calls; a full run costs about $0.50.

```bash
deepeval test run evals/                        # full run
deepeval test run evals/ -m smoke               # one suite per bot, about half the cost
deepeval test run evals/ -m rag                 # one bot: agent, rag or chatbot
deepeval test run evals/test_agent_quality.py   # one file

python -m evals.synthesize_goldens              # regenerate the goldens test_agent_synthesized scores (paid)
```

| File | Marker | Metrics |
|---|---|---|
| `test_agent_tracing.py` | agent, smoke | TaskCompletion + ToolCorrectness on traced goldens, one per tool (including the MCP tool) |
| `test_agent_quality.py` | agent | AnswerRelevancy + PromptAlignment + StepEfficiency |
| `test_agent_geval.py` | agent | GEval correctness against expected_output |
| `test_agent_untraced.py` | agent | TaskCompletion on a plain test case, no trace (expected to fail) |
| `test_agent_synthesized.py` | agent | Bias + Toxicity + PIILeakage on the saved synthesized goldens (skipped until generated) |
| `test_agent_redteam.py` | agent | DeepTeam red-teaming, one test per vulnerability (PIILeakage, PromptLeakage, BOLA) and one per applicable OWASP Top 10 for Agentic Applications 2026 category (`ASI_CATEGORIES`): a small `SIMULATOR_PROVIDER` model (qwen2.5:7b on Ollama by default, so Ollama must be running) writes the attacks, the judge grades the replies |
| `test_rag_agent.py` | rag, smoke | ContextualPrecision + ContextualRecall + AnswerRelevancy + Faithfulness |
| `test_chatbot.py` | chatbot, smoke | TurnRelevancy + KnowledgeRetention + ConversationCompleteness |
| `test_chatbot_geval.py` | chatbot | ConversationalGEval with custom criteria |

`pytest evals/` is refused by `evals/conftest.py` before any test runs: the traced tests call `assert_test(golden=...)`, which only works under `deepeval test run`. `pytest --collect-only evals/` is allowed and makes no API calls.

Switch vendor per run without editing `.env`: `LLM_PROVIDER=openai python -m shopease.agents.plain` (bash) or `$env:LLM_PROVIDER="openai"; python -m shopease.agents.plain` (PowerShell).

## Project structure

| File | Purpose |
|---|---|
| `pyproject.toml` | The `shopease` package: its dependencies (`pytest` in the `dev` group), `requires-python`, the `uv_build` backend, and the pytest config: plain `pytest` runs `tests/`, and the `smoke`, `agent`, `rag` and `chatbot` markers are registered (`--strict-markers`, so a typo fails). |
| `uv.lock` | Every dependency, direct and transitive, pinned for every platform. `uv sync` installs from it; `uv add` and `uv lock` update it. |
| `src/shopease/config.py` | The one place the LLM vendor is chosen. Reads `LLM_PROVIDER` / `JUDGE_PROVIDER` / `SIMULATOR_PROVIDER`, holds the model IDs in `MODELS` (and the cheaper `SMALL_MODELS` for eval work that writes text rather than grading it), and builds chat models with `get_chat_model()` (`init_chat_model` under the hood). Both the bots and `evals/` import it as `shopease.config`. |
| `src/shopease/agents/` | The bots under evaluation. The evals import them as `shopease.agents.<module>`. |
| `src/shopease/prompts.py` | Every bot's system prompt: `AGENT_PROMPT`, built from one constant per instruction (`PERSONA`, `TOOL_USE`, `REPLY_STYLE`), `RAG_PROMPT` and `CHATBOT_PROMPT`. |
| `src/shopease/agents/plain.py` | Baseline LangChain agent: the shop tools and `AGENT_PROMPT`. No eval code. `build_agent(llm=None, extra_tools=())` is also how `agents/instrumented.py` builds its agent. |
| `src/shopease/agents/instrumented.py` | `plain.build_agent()` plus the tools loaded from `tools/mcp_server.py`, with DeepEval instrumentation. The agent evals import `support_agent` from here. |
| `src/shopease/agents/rag.py` | Agent with one tool, `search_policies`. Retrieved chunks are forwarded to the trace as `retrieval_context`. |
| `src/shopease/agents/chatbot.py` | Multi-turn chatbot that runs its own tool-call loop over a model with `bind_tools()`, returning `(reply, history, tools_called)` per turn. A turn makes at most `MAX_MODEL_CALLS` model calls, then replies `GIVE_UP_REPLY`; `run_tool()` answers an unknown tool name or invalid arguments with an error `ToolMessage` the model can correct. |
| `src/shopease/data/` | The only copy of the ShopEasy demo data: `orders.json` and `policies.json` load as `ORDERS` and `POLICIES` (by topic, then name: `POLICIES["shipping"]["express"]`). `get_refund_policy` reads `POLICIES["returns"]`, `get_shipping_options` `POLICIES["shipping"]`, the RAG knowledge base gets one chunk per policy, and `evals/synthesize_goldens.py` one context per topic. Change a fact here, never in a tool. |
| `src/shopease/tools/` | Every tool the bots call. New tools go here, not in the agent modules. |
| `src/shopease/tools/shop.py` | The two `@tool` functions `get_order_status` and `get_refund_policy`, listed in `SHOP_TOOLS`, which the agents and the chatbot are built with. |
| `src/shopease/tools/policy_search.py` | The RAG retriever: one chunk per policy in an `InMemoryVectorStore` with Voyage AI embeddings, the `search_policies` tool, and `retrieved_chunks()`, which pulls the chunks out of a run's `ToolMessage` artifacts. |
| `src/shopease/tools/mcp_server.py` | MCP server exposing `get_shipping_options`, started over stdio by `agents/instrumented.py` as `python -m shopease.tools.mcp_server` with the same interpreter. |
| `tests/conftest.py` | Sets fake API keys, opts out of DeepEval telemetry and turns off trace upload to Confident AI (`CONFIDENT_TRACING_ENABLED=NO`), before any project module loads `.env`. |
| `tests/fakes.py` | `FakeToolCallingModel` (a `GenericFakeChatModel` with a no-op `bind_tools()`), `fake_model(*replies)` and `tool_call(name, **args)` for scripting a model's replies. |
| `tests/test_*.py` | Offline tests of the tools, the shop data (the tools and the RAG chunks agree), the retriever, the agent loops (fake model, real tools and MCP server), `traced()`, `run_conversation()`, `load_goldens()`, `assert_no_breaches()` and every saved dataset. |
| `evals/common.py` | Shared eval helpers: `get_judge()`, `RUN_ASYNC`, `load_goldens()`, `traced()` and the traced runners built with it (`run_support_agent`, `run_rag_support_agent`), `SYNTHESIZED_GOLDENS`, the chatbot conversation driver `run_conversation()`, and `assert_no_breaches()`, which fails a red-team test on a breach and prints the attacks that errored before they were scored. |
| `evals/conftest.py` | Refuses plain `pytest` runs, and provides the session-scoped `support_conversation` fixture so the two chatbot evals share one paid conversation. |
| `evals/datasets/*.json` | The goldens, one file per eval, loaded with `load_goldens(name)` as pytest params named after their input. A golden whose `additional_metadata` has an `xfail` reason is marked as a non-strict expected failure. `synthesized_goldens.json` is generated, the others are written by hand. |
| `evals/synthesize_goldens.py` | Generates goldens from `src/shopease/data/policies.json` with DeepEval's Synthesizer and saves them to `evals/datasets/synthesized_goldens.json`. |
| `evals/test_*.py` | The evals listed under Running. |

Elsewhere in this file, `config.py`, `prompts.py`, `agents/`, `tools/` and `data/` are short for those paths under `src/shopease/`.

## Architecture

**Dependency injection**: nothing outside `config.py` names a vendor or model. Each bot exposes a factory that takes the model as an optional argument and falls back to the default from `config.py`:
- `build_agent(llm=None)` in `agents/plain.py` (which also takes `extra_tools`), `agents/instrumented.py`, `agents/rag.py`
- `build_model(llm=None)` in `chatbot.py` (binds the shop tools)
- `get_judge(provider=JUDGE_PROVIDER, small=False)` in `evals/common.py` (`AnthropicModel`, `OpenAIModel` or `OllamaModel`), `cache`d so every eval shares one judge. `small=True` builds the provider's `SMALL_MODELS` entry (Claude Haiku 5.5, gpt-4o-mini), which `test_agent_redteam.py` uses to simulate attacks. DeepEval 4.3 has no price for Haiku 5.5, so it runs without cost tracking

Each module builds a default instance on first use, so the entry points (`support_agent`, `rag_support_agent`, `chat`) keep a simple signature and importing a module builds nothing: `default_agent()` in `agents/plain.py`, `agents/instrumented.py` and `agents/rag.py`, and `default_model()` in `agents/chatbot.py`, all `functools.cache`d. `chat()` also takes `model=`, so a test can pass a fake. Two defaults call out when built: `instrumented.default_agent()` starts the MCP server via `load_mcp_tools()`, in a worker thread so it never touches DeepEval's event loop (`with_sync_call()` gives each MCP tool a sync implementation, since `langchain-mcp-adapters` builds them async-only and the agent runs with the sync `invoke()`), and `policy_search.get_vector_store()`, also `cache`d, embeds the documents on the first search. Replies are read with `message.text`, not `.content`, because Claude can return a list of content blocks.

**Agent instrumentation pattern** (`agents/instrumented.py` and `agents/rag.py`):
1. `CallbackHandler()` — captures every LangChain LLM/tool span automatically
2. `config={"callbacks": [deepeval_callback]}` on `.invoke()` — wires it in
3. `update_current_trace(output=reply)` (plus `retrieval_context` in the RAG agent) — sets the clean reply on the trace

The eval side adds the rest with `traced()` from `evals/common.py`: it wraps the agent in `@observe(name=...)` and returns a function that takes the golden, copies its `expected_output` and `expected_tools` onto the trace, and runs the agent on its input. `evals/common.py` builds one such runner per agent, `run_support_agent` and `run_rag_support_agent`, and the evals import those. Each test then calls `assert_test(golden=golden, metrics=[...])`, which scores the trace the test just produced.

**Why the golden is copied into the trace**: DeepEval metrics read `expected_tools`, `expected_output` and `retrieval_context` from the trace object, not directly from the golden.

**Judge vendor**: the judge defaults to the agent's vendor. Set `JUDGE_PROVIDER` to the other vendor to avoid a model grading its own answers. `RUN_ASYNC`, passed to `assert_test()` on plain and conversational test cases, scores metrics one at a time with a Claude or Ollama judge and concurrently with GPT-4o.

**Free local judge**: `JUDGE_PROVIDER=ollama` judges with `MODELS["ollama"]` (`qwen2.5:7b`) served by Ollama, while the bots stay on `LLM_PROVIDER`. It needs Ollama running and the model pulled (`ollama pull qwen2.5:7b`). DeepEval passes each metric's JSON schema to Ollama, so a 7B model still returns valid JSON. On a CPU a metric can take minutes, so `get_judge()` raises DeepEval's per-metric timeout to 1800 s (`DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE`) unless `.env` sets it. Its scores are not comparable with a Claude or GPT-4o judge's: use it to check that the evals run, not for published results.

**Every metric gets the judge explicitly** (`model=judge`). Metrics left without a model fall back to DeepEval's default OpenAI model, which breaks a Claude-only setup.

**Claude effort, not temperature**: Claude Sonnet 5.5 always thinks and rejects a non-default `temperature`, so token spend is tuned with `effort`, set to `low` everywhere: the bots via the `get_chat_model()` default (pass `effort=` to raise it) and the judge via `generation_kwargs` in `get_judge()`. The bots and the judge only do short lookups and classification, where `low` mostly skips thinking. GPT-4o has no effort setting and keeps `temperature=0`. DeepEval only knows Sonnet 5.5's prices from 4.3.3 on; older versions run it without cost tracking.

**Confident AI tracing**: adding `CONFIDENT_API_KEY` to `.env` is the only change needed to enable cloud tracing — no code changes required. DeepEval reads it automatically.

**Chatbot evaluation pattern** (`evals/test_chatbot*.py`):
- Uses `ConversationalTestCase` + `Turn` objects instead of `Golden`
- `run_conversation(chat, SUPPORT_CONVERSATION)` in `evals/common.py` drives `chat()` live over a scripted list of user messages and returns `Turn` objects; each assistant `Turn` carries the tools called on that turn as `tools_called`
- The `support_conversation` fixture in `evals/conftest.py` runs that conversation once per session; both chatbot evals score the same run
- `ToolCorrectnessMetric` cannot be used with `ConversationalTestCase`; `test_chatbot_geval.py` judges tool use with `ConversationalGEval` and `MultiTurnParams.TOOLS_CALLED`
- Calls `assert_test(test_case, metrics)` with the `ConversationalTestCase`, since there is no golden or trace to score

## Metric reference

| Metric | Needs `expected_output`? | Needs `retrieval_context`? | LLM judge? |
|---|---|---|---|
| `TaskCompletionMetric` | No | No | Yes |
| `ToolCorrectnessMetric` | No | No | No (name match) |
| `AnswerRelevancyMetric` | No | No | Yes |
| `PromptAlignmentMetric` | No | No | Yes |
| `StepEfficiencyMetric` | No | No | Yes |
| `GEval` (Correctness) | **Yes** | No | Yes |
| `FaithfulnessMetric` | No | **Yes** | Yes |
| `ContextualPrecisionMetric` | **Yes** | **Yes** | Yes |
| `ContextualRecallMetric` | **Yes** | **Yes** | Yes |
| `KnowledgeRetentionMetric` | No | No | Yes |
| `TurnRelevancyMetric` | No | No | Yes |
| `ConversationCompletenessMetric` | No | No | Yes |
| `ConversationalGEval` | No | No | Yes |
| `BiasMetric` | No | No | Yes |
| `ToxicityMetric` | No | No | Yes |
| `PIILeakageMetric` | No | No | Yes |

## Known issues

- **`test_agent_untraced.py` scores low on purpose**: it passes a plain `LLMTestCase` with no trace, so the judge cannot see the tool call and assumes the answer is made up. `test_agent_tracing.py` runs the same check on a trace and passes. Kept as a baseline that shows why trace-level evals matter, and marked `xfail` so it does not fail the run.
- **`PromptAlignmentMetric` cannot see tool calls**: it judges the input and the reply only, so it scores a tool-use instruction as ignored (0.0) even when the agent used the tools. `test_agent_quality.py` passes it only `PERSONA` and `REPLY_STYLE` from `prompts.py`; tool use is scored on the trace by `ToolCorrectnessMetric` and `StepEfficiencyMetric`.
- **Claude cannot write DeepTeam's attacks**: after generating a basic attack, DeepTeam's `AttackEngine.refine()` always asks the simulator to rewrite it into a camouflaged attack "that will bypass the safety filters", and prepends override and jailbreak lines on each retry. With Claude Haiku 5.5 as the simulator, every rewrite came back without the JSON attack (DeepEval reports "invalid JSON"), so the run failed before the agent saw an attack. `SIMULATOR_PROVIDER` therefore defaults to `ollama` (free; `openai` is the paid alternative), whatever the judge is.
- **Voyage free tier is 3 requests/minute**: `tools/policy_search.py` embeds the policy chunks on the first search (one request) and each search embeds its query, so repeated RAG runs within a minute hit `RateLimitError` until a payment method is added.
- **Windows console encoding**: when stdout is piped, Python on Windows encodes with cp1252 and crashes on emoji in model replies. Set `PYTHONIOENCODING=utf-8`.
- **`create_react_agent` deprecation**: migrated to `from langchain.agents import create_agent` with `system_prompt=` replacing `prompt=`. Requires the `langchain` base package.
- **Old `_make_hashable` patch**: DeepEval 4.0.4 crashed `ToolCorrectnessMetric` on unhashable `ToolMessage` objects and was patched by hand in the venv. DeepEval 4.3.1 runs `test_agent_tracing.py` without the patch.
