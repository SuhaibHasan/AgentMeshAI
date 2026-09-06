from datetime import datetime

import pytest

from orderlib.models import Order
from orderlib.validate import InvalidOrderError, validate_order


def make_order(**overrides):
    defaults = dict(
        order_id="ORD-1",
        customer_id="CUST-1",
        region="East",
        quantity=1,
        unit_price=1.0,
        timestamp=datetime.fromisoformat("2026-01-01T00:00:00"),
    )
    defaults.update(overrides)
    return Order(**defaults)


def test_valid_order_passes():
    validate_order(make_order())  # must not raise


def test_negative_quantity_raises():
    with pytest.raises(InvalidOrderError):
        validate_order(make_order(quantity=-1))


def test_zero_quantity_raises():
    with pytest.raises(InvalidOrderError):
        validate_order(make_order(quantity=0))


def test_negative_unit_price_raises():
    with pytest.raises(InvalidOrderError):
        validate_order(make_order(unit_price=-5.0))


def test_none_customer_id_is_valid_guest_checkout():
    # customer_id is Optional -- None (no account) must NOT raise.
    validate_order(make_order(customer_id=None))


def test_blank_customer_id_raises():
    with pytest.raises(InvalidOrderError):
        validate_order(make_order(customer_id=""))


def test_whitespace_only_customer_id_raises():
    with pytest.raises(InvalidOrderError):
        validate_order(make_order(customer_id="   "))


def test_valid_order_with_customer_id_present_passes():
    validate_order(make_order(customer_id="CUST-42"))  # must not raise


def test_quantity_error_message_mentions_the_value():
    with pytest.raises(InvalidOrderError, match="-3"):
        validate_order(make_order(quantity=-3))


def test_unit_price_error_message_mentions_the_value():
    with pytest.raises(InvalidOrderError, match="-2.5"):
        validate_order(make_order(unit_price=-2.5))
