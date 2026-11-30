# Refactor plan

The remaining refactor steps for this repo. Steps 1 to 5 and an MCP bug fix
are done (see below); this file lists what is left so the work can continue on
any machine. Delete it once the plan is finished.

## Picking this up

Setup on a new machine (from [CLAUDE.md](CLAUDE.md)):

```bash
pip install -r requirements.txt
git config core.hooksPath .githooks   # Conventional Commits hook
cp .env.example .env                  # then fill in the keys
pytest                                # offline tests: should be 33 passed, 1 xfailed
```

`.vscode/` is gitignored, so recreate it by hand if you use VS Code:

- `.vscode/settings.json`: `"python.testing.pytestEnabled": true`,
  `"python.testing.unittestEnabled": false`, `"python.testing.pytestArgs": ["tests"]`,
  `"python.terminal.useEnvFile": true`
- `.vscode/launch.json`: a test-debug config with `"subProcess": false`.
  Without it, debugging `test_instrumented_agent_calls_the_mcp_tool` hangs,
  because the debugger attaches to the MCP server child process.

  ```json
  {
      "version": "0.2.0",
      "configurations": [
          {
              "name": "Python: Debug Tests",
              "type": "debugpy",
              "request": "launch",
              "program": "${file}",
              "purpose": ["debug-test"],
              "console": "integratedTerminal",
              "justMyCode": false,
              "subProcess": false
          }
      ]
  }
  ```

How the work is done:

- **Ask before any paid run.** `deepeval test run evals/` costs about $0.50
  (`-m smoke` about half); a single live bot call is about a cent. Plain
  `pytest` is free: `tests/conftest.py` sets fake API keys.
- **One step at a time, one commit per logical change.** Review each diff
  before it is committed. Commit messages follow Conventional Commits.
- **Showcase, not lesson.** Docs and comments describe what the project does
  and shows, with no course or lesson wording.
- **Evals first.** The work focuses on the evals. Changes to what the bots can
  do (new tools, tool fixes, prompt changes) wait: see
  [Later](#later-agent-and-tool-improvements).
- **Free judging.** `JUDGE_PROVIDER=ollama` judges with a local model at no
  cost (setup in CLAUDE.md); the bots on Claude still cost a few cents per
  suite. Its scores are not comparable with Claude's, so confirm a finding
  with a Claude judge before acting on it.

## Done

| Commit | Change |
|---|---|
| `e929a0c` | test: offline unit tests in `tests/` with a fake chat model; plain `pytest` runs them |
| `feaba39` | fix(agents): MCP tools get a sync implementation, so `invoke()` can call `get_shipping_options` |
| `001e1d1` | refactor(agents): `instrumented.build_agent()` reuses `plain.build_agent()`; `SHOP_TOOLS` in `shop.py` |
| `2334088` | refactor(agents): every default bot is built on first use; `chat()` takes `model=` |
| `fb7b129` | refactor(evals): `get_judge()` is `cache`d, so every eval shares one judge |
| `77e7735` | refactor(evals): `run_support_agent` and `run_rag_support_agent` are defined once in `evals/common.py` |
| `e9e3236` | refactor(evals): goldens in `evals/datasets/*.json`, loaded by `load_goldens()`; a known bug's `xfail` reason lives in the golden's `additional_metadata` |
| `c26b2e9` | test: offline test for `traced()`; `tests/conftest.py` sets `CONFIDENT_TRACING_ENABLED=NO` so tests never upload traces |
| `7efa6d9` | test(evals): tool-correctness golden for the MCP tool `get_shipping_options` (paid run passed) |
| `1c60f80` | refactor(evals): `PromptAlignmentMetric` scores `plain.PERSONA` and `plain.REPLY_STYLE`; with `TOOL_USE` it scored 0.0, since it cannot see tool calls |
| `a9f57fd` | fix(agents): step 1, the shop data has one copy in `agents/data/` (`orders.json`, `policies.json`); conflicting values settled in the commit body |
| `41fb41d` | feat(evals): `JUDGE_PROVIDER=ollama` judges with a local `qwen2.5:7b`; `get_judge()` raises DeepEval's per-metric timeout to 1800 s |
| `17af104` | fix(agents): step 4, the chatbot makes at most `MAX_MODEL_CALLS` model calls per turn; `run_tool()` returns an unknown tool or invalid arguments to the model as an error `ToolMessage` |

## Remaining

### Paid checks

- **RAG, confirm one score with a Claude judge.** On 2026-11-30, `-m rag`
  with the Ollama judge (5.6 min, no judge cost) scored retrieval 1.00 on
  both goldens (Contextual Precision and Recall) and Faithfulness 1.00. The
  express golden failed Answer Relevancy at 0.60: the agent also offered
  overnight shipping, which is now in the knowledge base, and the judge rated
  those two sentences irrelevant. The 7B judge's reason contradicted its own
  verdicts, so rerun `-m rag` with `JUDGE_PROVIDER=anthropic` (a few cents).
  If Claude agrees, record it as a finding in the README's Results; changing
  the RAG prompt waits (see Later).
- **Synthesized goldens.** `evals/datasets/synthesized_goldens.json` has
  never been generated. `python -m evals.synthesize_goldens` reads
  `agents/data/policies.json` and needs only the judge's key.

### Step 6: packaging, layout and CI

- Replace `requirements.txt` with `pyproject.toml` plus a lock file (uv). Move
  the pytest config into it. An editable install removes the "run as a module
  from the project root" rule.
- Rename the `agents` package, for example to `shopease`. The OpenAI Agents
  SDK also installs a top-level `agents` module, so the two cannot share an
  environment. A `src/` layout is optional.
- GitHub Actions:
  - `tests.yml` runs `pytest` on every PR. It needs no secrets.
  - `evals.yml` runs `deepeval test run evals/ -m smoke` by hand
    (`workflow_dispatch`) or nightly, with the API keys as secrets.
- Delete `evals/INTRO_WHY_AI_EVALS.md`. It is leftover course material and
  points to `test_agent.py`, which no longer exists.

Proposed layout:

```
pyproject.toml, uv.lock
src/shopease/
  config.py, prompts.py
  data/          orders.json, policies.json (the only copy of the facts)
  tools/         shop.py, policy_search.py, mcp_server.py
  agents/        plain.py, instrumented.py, rag.py, chatbot.py
tests/           offline, fake models, plain pytest, every PR
evals/           paid, deepeval test run
  conftest.py, common.py, datasets/*.json, test_*.py
.github/workflows/  tests.yml (PR), evals.yml (manual/nightly)
```

### Later: agent and tool improvements

Out of scope while the work focuses on the evals. Known candidates:

- **Order category bug.** `get_order_status` does not return the order's
  category, so the agent cannot look up the refund policy for "I want to
  return order ORD-2099". The README's Results section presents this as a
  real finding. A strict `xfail` in `tests/test_shop_tools.py` and a
  non-strict one in `evals/datasets/agent_quality.json` record it. To fix it,
  include the category in the tool's output and remove both marks.
  Confirming the eval now passes needs a paid run.
- **Shipping questions in the chatbot.** Turn 4 of `SUPPORT_CONVERSATION`
  asks "Can I upgrade to express shipping?", but the chatbot has no
  `get_shipping_options`. The turn stays as it is; giving the chatbot the
  tool waits.
- **RAG answers that stay on the question.** If a Claude judge confirms the
  Answer Relevancy finding under Paid checks, tell the RAG agent to answer
  only what was asked.

## References

- [LangChain: unit testing](https://docs.langchain.com/oss/python/langchain/test/unit-testing) and [integration testing](https://docs.langchain.com/oss/python/langchain/test/integration-testing)
- [langchain-ai/react-agent template](https://github.com/langchain-ai/react-agent)
- [DeepEval: LangChain integration](https://deepeval.com/integrations/frameworks/langchain), [end-to-end evals](https://deepeval.com/docs/evaluation-end-to-end-single-turn), [regression testing in CI/CD](https://deepeval.com/guides/guides-regression-testing-in-cicd)
- [Anthropic: Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)
