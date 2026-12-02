"""The tools and the RAG knowledge base answer from the same shop data."""

import pytest

from shopease.data import ORDERS, POLICIES
from shopease.tools.mcp_server import get_shipping_options
from shopease.tools.policy_search import POLICY_DOCS
from shopease.tools.shop import get_refund_policy


def test_every_order_category_has_a_refund_policy():
    assert {order["category"] for order in ORDERS.values()} <= POLICIES["returns"].keys()


@pytest.mark.parametrize("category", sorted(POLICIES["returns"]))
def test_refund_policy_tool_agrees_with_the_rag_knowledge_base(category):
    assert get_refund_policy.invoke({"category": category}) in POLICY_DOCS


def test_shipping_tool_agrees_with_the_rag_knowledge_base():
    options = get_shipping_options().splitlines()
    assert len(options) == len(POLICIES["shipping"])
    for option in options:
        assert option in POLICY_DOCS
