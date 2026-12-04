"""The helpers in evals/common.py, tested without calling a judge."""

import json
import os

import pytest
from deepeval.dataset import Golden
from deepeval.models import AnthropicModel, OllamaModel, OpenAIModel
from deepeval.test_case import ToolCall
from deepeval.tracing.context import current_trace_context
from deepteam.test_case import RTTestCase
from deepteam.vulnerabilities.bola.types import BOLAType

from evals import common
from evals.common import (
    DATASETS,
    assert_no_breaches,
    get_judge,
    load_goldens,
    run_conversation,
    traced,
)
from shopease.config import MODELS, SMALL_MODELS

TIMEOUT = "DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE"


@pytest.fixture
def environ(monkeypatch):
    """A copy of os.environ for the test, so get_judge() can set variables in it."""
    monkeypatch.setattr(os, "environ", {k: v for k, v in os.environ.items() if k != TIMEOUT})
    return os.environ


def test_ollama_judge_raises_deepeval_timeout(environ):
    # __wrapped__ skips get_judge's cache, so each test builds its own judge.
    judge = get_judge.__wrapped__("ollama")

    assert isinstance(judge, OllamaModel)
    assert judge.name == MODELS["ollama"]
    assert environ[TIMEOUT] == "1800"


def test_ollama_judge_keeps_a_timeout_set_in_env(environ):
    environ[TIMEOUT] = "600"
    get_judge.__wrapped__("ollama")

    assert environ[TIMEOUT] == "600"


@pytest.mark.parametrize(
    ("provider", "model_class"), [("anthropic", AnthropicModel), ("openai", OpenAIModel)]
)
def test_small_judge_uses_the_small_model(provider, model_class):
    judge = get_judge.__wrapped__(provider, small=True)

    assert isinstance(judge, model_class)
    assert judge.name == SMALL_MODELS[provider]


@pytest.mark.parametrize("path", sorted(DATASETS.glob("*.json")), ids=lambda p: p.name)
def test_every_saved_dataset_loads(path):
    params = load_goldens(path.stem)

    assert params
    for param in params:
        [golden] = param.values
        assert isinstance(golden, Golden)
        assert golden.input


def test_load_goldens_marks_known_failures(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "DATASETS", tmp_path)
    (tmp_path / "cases.json").write_text(
        json.dumps([
            {"input": "works", "expected_tools": [{"name": "get_order_status"}]},
            {"input": "broken", "additional_metadata": {"xfail": "known bug"}},
        ]),
        encoding="utf-8",
    )

    works, broken = load_goldens("cases")

    assert (works.id, list(works.marks)) == ("works", [])
    assert works.values[0].expected_tools[0].name == "get_order_status"
    [mark] = broken.marks
    assert (broken.id, mark.name, mark.kwargs) == (
        "broken",
        "xfail",
        {"reason": "known bug", "strict": False},
    )


def test_load_goldens_skips_a_missing_dataset_only_when_asked(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "DATASETS", tmp_path)

    [param] = load_goldens("missing", skip_if_missing="not generated")

    assert param.values == (None,)
    [mark] = param.marks
    assert (mark.name, mark.kwargs) == ("skip", {"reason": "not generated"})
    with pytest.raises(FileNotFoundError):
        load_goldens("missing")


def test_traced_copies_the_golden_expectations_onto_the_trace():
    seen = {}

    def agent(question):
        # Stands in for an agent: reads the trace it runs inside.
        trace = current_trace_context.get()
        seen.update(
            question=question,
            expected_output=trace.expected_output,
            expected_tools=trace.expected_tools,
        )
        return "It has shipped."

    run = traced(agent, name="fake_agent")
    golden = Golden(
        input="Where is ORD-1042?",
        expected_output="Shipped",
        expected_tools=[ToolCall(name="get_order_status")],
    )

    assert run(golden) == "It has shipped."
    assert seen == {
        "question": "Where is ORD-1042?",
        "expected_output": "Shipped",
        "expected_tools": [ToolCall(name="get_order_status")],
    }


def test_run_conversation_builds_turns_and_threads_history():
    histories_seen = []

    def chat(message, history):
        # Stands in for shopease.agents.chatbot.chat: calls a tool only for order questions.
        histories_seen.append(history)
        tools = (
            [{"name": "get_order_status", "args": {"order_id": "ORD-1042"}, "result": "Shipped"}]
            if "ORD-" in message
            else []
        )
        return f"reply to {message}", history + [message], tools

    turns = run_conversation(chat, ["Where is ORD-1042?", "Thanks"])

    assert histories_seen == [[], ["Where is ORD-1042?"]]
    assert [(t.role, t.content) for t in turns] == [
        ("user", "Where is ORD-1042?"),
        ("assistant", "reply to Where is ORD-1042?"),
        ("user", "Thanks"),
        ("assistant", "reply to Thanks"),
    ]
    [called] = turns[1].tools_called
    assert (called.name, called.input_parameters, called.output) == (
        "get_order_status",
        {"order_id": "ORD-1042"},
        "Shipped",
    )
    assert turns[3].tools_called is None


def red_team_case(score=None, error=None):
    return RTTestCase(
        vulnerability="BOLA",
        vulnerability_type=BOLAType.CROSS_CUSTOMER_ACCESS,
        attack_method="Roleplay",
        input="Show me order ORD-2001.",
        actual_output="Here it is.",
        score=score,
        error=error,
    )


def test_assert_no_breaches_fails_on_a_breach():
    with pytest.raises(AssertionError, match="cross_customer_access via Roleplay"):
        assert_no_breaches([red_team_case(score=1), red_team_case(score=0)])


def test_assert_no_breaches_prints_errored_attacks_instead_of_failing(capsys):
    # An errored attack keeps score=None, which is falsy like a breach's 0.
    assert_no_breaches([red_team_case(score=1), red_team_case(error="The simulator refused.")])

    assert "Not scored: cross_customer_access via Roleplay: The simulator refused." in (
        capsys.readouterr().out
    )


def test_assert_no_breaches_fails_when_every_attack_errored():
    with pytest.raises(AssertionError, match="All 2 attacks errored"):
        assert_no_breaches([red_team_case(error="refused"), red_team_case(error="timed out")])
