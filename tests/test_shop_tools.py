"""The shop tools, called directly: no model involved."""

import pytest

from shopease.tools.shop import get_order_status, get_refund_policy


def test_order_status():
    assert (
        get_order_status.invoke({"order_id": "ORD-1042"})
        == "Order ORD-1042 is Shipped. ETA: 2026-05-13. Category: electronics."
    )


def test_order_status_ignores_case():
    assert "Shipped" in get_order_status.invoke({"order_id": "ord-1042"})


def test_order_status_unknown_order():
    assert (
        get_order_status.invoke({"order_id": "ORD-0000"})
        == "No order found with ID ORD-0000."
    )


def test_order_status_includes_category():
    # The category is what the agent passes to get_refund_policy, so a return
    # question about an order can be answered without asking the customer.
    assert "Category: clothing." in get_order_status.invoke({"order_id": "ORD-2099"})


@pytest.mark.parametrize("category", ["electronics", "Electronics"])
def test_refund_policy(category):
    assert get_refund_policy.invoke({"category": category}).startswith("Electronics can be returned")


def test_refund_policy_unknown_category():
    assert (
        get_refund_policy.invoke({"category": "toys"})
        == "No refund policy on file for 'toys'."
    )
