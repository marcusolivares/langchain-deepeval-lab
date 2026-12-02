"""
chatbot.py
==========
A multi-turn customer-support chatbot with tool calling.

The LLM comes from config.py (Claude by default, GPT-4o with
LLM_PROVIDER=openai). LangChain's bind_tools() translates the tools into
each vendor's own tool-calling format, so one loop works for both.

Tools available (shared with the agents via tools/shop.py):
  - get_order_status(order_id)   → shipping status of a demo order
  - get_refund_policy(category)  → refund rules per product category

Unlike plain.py, which hands the tool-call loop to LangGraph's create_agent(),
this chatbot runs the loop itself over a model with bind_tools(): the bare
mechanism an agent framework wraps. The loop is not what keeps the history
(create_agent() with a checkpointer and a thread_id does that too): the caller
keeps it and passes it back on every turn.

The loop guards against two model mistakes:
  - it makes at most MAX_MODEL_CALLS model calls per turn, then gives up with
    GIVE_UP_REPLY instead of looping forever
  - a call to a tool that does not exist, or with invalid arguments, gets an
    error ToolMessage back, so the model can correct itself

chat() returns:
  - reply        : the final assistant text shown to the user
  - history      : updated message history to pass into the next turn
  - tools_called : list of {"name": ..., "args": ..., "result": ...} for this turn

Usage:
    history = []
    reply, history, tools = chat("Where is order ORD-1042?", history)
    reply, history, tools = chat("What about the refund policy?", history)

How to run standalone:
    python -m shopease.agents.chatbot
"""

from functools import cache

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from pydantic import ValidationError

from shopease.config import get_chat_model
from shopease.tools.shop import SHOP_TOOLS

TOOLS_BY_NAME = {t.name: t for t in SHOP_TOOLS}

# A turn that needs more model calls than this is stuck calling tools.
MAX_MODEL_CALLS = 5
GIVE_UP_REPLY = "Sorry, I couldn't finish that request. Could you rephrase it?"

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are a friendly and professional customer-support chatbot \
for ShopEasy, an online retail store.

You have access to two tools:
  - get_order_status : use whenever a customer asks about a specific order
  - get_refund_policy: use whenever a customer asks about returns or refunds

Rules:
- Always use the tools when you have the information needed to call them.
- Be concise and polite.
- Never discuss topics outside of ShopEasy customer support.
- Remember everything the customer tells you in the current conversation."""


# ---------------------------------------------------------------------------
# Model — the default from config.py with the shop tools bound to it
# ---------------------------------------------------------------------------
def build_model(llm=None):
    """Bind the tools to a chat model. Uses the default from config.py unless llm is given."""
    return (llm or get_chat_model()).bind_tools(SHOP_TOOLS)


@cache
def default_model():
    """The model chat() uses unless it is given one, built on first use."""
    return build_model()


# ---------------------------------------------------------------------------
# run_tool() — one tool call; a mistake the model can fix comes back as an error
# ---------------------------------------------------------------------------
def run_tool(tool_call: dict) -> ToolMessage:
    """Run one tool call the model asked for and return the result as a ToolMessage.

    An unknown tool name or invalid arguments are the model's mistakes, so they
    come back as an error ToolMessage the model can read and correct. Any other
    exception is a bug in the tool and is raised.
    """
    name, call_id = tool_call["name"], tool_call["id"]
    tool = TOOLS_BY_NAME.get(name)
    if tool is None:
        available = ", ".join(TOOLS_BY_NAME)
        error = f"Error: there is no tool named {name!r}. Available tools: {available}."
    else:
        try:
            return ToolMessage(tool.invoke(tool_call["args"]), tool_call_id=call_id)
        except ValidationError as e:
            error = f"Error: invalid arguments for {name}: {e}"
    return ToolMessage(error, tool_call_id=call_id, status="error")


# ---------------------------------------------------------------------------
# chat() — one user turn, returns reply + updated history + tools used
# ---------------------------------------------------------------------------
def chat(
    user_message: str,
    history: list[BaseMessage],
    model=None,
) -> tuple[str, list[BaseMessage], list[dict]]:
    """
    Send one user message, handle any tool calls, return the final reply.

    model is a chat model with the tools bound, as build_model() returns;
    default_model() unless given. A turn makes at most MAX_MODEL_CALLS model
    calls; if the model is still calling tools then, the reply is GIVE_UP_REPLY.

    Returns:
        reply        : final assistant text
        history      : updated message list (include in next call)
        tools_called : list of {"name": ..., "args": ..., "result": ...}
                       for all tools the model called this turn
    """
    model = model or default_model()
    history = history + [HumanMessage(user_message)]
    tools_called = []

    for _ in range(MAX_MODEL_CALLS):
        response = model.invoke([SystemMessage(SYSTEM_PROMPT)] + history)
        history = history + [response]

        # No tool call — final answer
        if not response.tool_calls:
            return response.text, history, tools_called

        # Execute every tool the model requested, then loop back
        for tc in response.tool_calls:
            message = run_tool(tc)
            tools_called.append({
                "name":   tc["name"],
                "args":   tc["args"],
                "result": message.content,
            })
            history = history + [message]

    # Still calling tools after MAX_MODEL_CALLS: stop, and keep the reply the
    # customer sees in the history so the next turn starts from it.
    history = history + [AIMessage(GIVE_UP_REPLY)]
    return GIVE_UP_REPLY, history, tools_called


# ---------------------------------------------------------------------------
# Standalone interactive demo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("ShopEasy Support Chatbot (with tools) — type 'quit' to exit\n")
    history = []
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("quit", "exit"):
            break
        reply, history, tools = chat(user_input, history)
        if tools:
            for t in tools:
                print(f"  [tool] {t['name']}({t['args']}) → {t['result']}")
        print(f"Bot: {reply}\n")
