"""
plain.py
========
A simple customer-support agent built with LangChain.
No evaluation code anywhere. This is what a developer would write
if they'd never heard of DeepEval.

The agent has two tools (defined in tools/shop.py):
  - get_order_status(order_id)  -> shipping info
  - get_refund_policy(category) -> refund rules

It uses an LLM (Claude by default, see config.py) to decide which tool
to call and to compose the answer.
"""

from functools import cache

from langchain.agents import create_agent

from shopease.config import get_chat_model
from shopease.tools.shop import SHOP_TOOLS

# The system prompt, one instruction per sentence.
PERSONA = "You are a friendly customer-support agent."
TOOL_USE = "Use the available tools to answer order and refund questions."
REPLY_STYLE = "Keep replies short and helpful."
SYSTEM_PROMPT = " ".join([PERSONA, TOOL_USE, REPLY_STYLE])


# ---------------------------------------------------------------------------
# The agent — a LangGraph ReAct agent powered by the model from config.py.
# ---------------------------------------------------------------------------
def build_agent(llm=None, extra_tools=()):
    """Build the agent. Uses the default model from config.py unless llm is given.

    extra_tools are added to the two shop tools: agents/instrumented.py passes
    the tools it loads from the MCP server.
    """
    return create_agent(
        model=llm or get_chat_model(),
        tools=[*SHOP_TOOLS, *extra_tools],
        system_prompt=SYSTEM_PROMPT,
    )


@cache
def default_agent():
    """The agent support_agent() runs, built on first use."""
    return build_agent()


# ---------------------------------------------------------------------------
# Single entry point — this is what test code will import.
# ---------------------------------------------------------------------------
def support_agent(user_input: str) -> str:
    """Run the agent on a user message and return the final reply."""
    result = default_agent().invoke({"messages": [{"role": "user", "content": user_input}]})
    return result["messages"][-1].text


if __name__ == "__main__":
    print(support_agent("Where is my order ORD-1099?"))
