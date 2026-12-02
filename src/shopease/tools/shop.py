"""
shop.py
=======
The ShopEasy demo data and the two tools every support bot shares:
  - get_order_status(order_id)  -> shipping status, ETA and product category
  - get_refund_policy(category) -> refund rules

Kept in one place so the agents and the chatbot answer from the same data.
The data itself lives in data/: the orders in orders.json, the refund
rules under "returns" in policies.json.
"""

from langchain_core.tools import tool

from shopease.data import ORDERS, POLICIES


# ---------------------------------------------------------------------------
# Tools — plain Python functions exposed to the LLM via @tool.
# The docstring becomes the tool description the model sees.
# ---------------------------------------------------------------------------
@tool(parse_docstring=True)
def get_order_status(order_id: str) -> str:
    """Look up a customer order by its ID: its shipping status, ETA and product category.

    Args:
        order_id: The order ID, e.g. ORD-1042.
    """
    order = ORDERS.get(order_id.upper())
    if not order:
        return f"No order found with ID {order_id}."
    return (
        f"Order {order_id} is {order['status']}. ETA: {order['eta']}. "
        f"Category: {order['category']}."
    )


@tool(parse_docstring=True)
def get_refund_policy(category: str) -> str:
    """Return the refund/return policy for a product category.

    Args:
        category: Product category, e.g. electronics, clothing, food.
    """
    policy = POLICIES["returns"].get(category.lower())
    if not policy:
        return f"No refund policy on file for '{category}'."
    return policy


# The tool list the agents and the chatbot are built with.
SHOP_TOOLS = [get_order_status, get_refund_policy]
