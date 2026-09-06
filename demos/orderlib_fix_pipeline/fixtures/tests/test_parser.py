from datetime import datetime

from orderlib.parser import parse_orders


def test_parses_a_single_order():
    text = "ORD-1,CUST-1,East,3,9.99,2026-01-01T10:00:00"
    orders = parse_orders(text)
    assert len(orders) == 1
    o = orders[0]
    assert o.order_id == "ORD-1"
    assert o.customer_id == "CUST-1"
    assert o.region == "East"
    assert o.quantity == 3
    assert o.unit_price == 9.99
    assert o.timestamp == datetime.fromisoformat("2026-01-01T10:00:00")


def test_parses_multiple_orders():
    text = (
        "ORD-1,CUST-1,East,3,9.99,2026-01-01T10:00:00\n"
        "ORD-2,CUST-2,West,7,4.50,2026-01-02T11:00:00\n"
    )
    orders = parse_orders(text)
    assert len(orders) == 2
    assert [o.order_id for o in orders] == ["ORD-1", "ORD-2"]


def test_blank_customer_id_becomes_none():
    text = "ORD-1,,East,3,9.99,2026-01-01T10:00:00"
    orders = parse_orders(text)
    assert orders[0].customer_id is None


def test_comment_lines_are_skipped():
    text = "# this is a header comment\nORD-1,CUST-1,East,3,9.99,2026-01-01T10:00:00\n"
    orders = parse_orders(text)
    assert len(orders) == 1


def test_blank_lines_are_skipped():
    text = "\nORD-1,CUST-1,East,3,9.99,2026-01-01T10:00:00\n\n"
    orders = parse_orders(text)
    assert len(orders) == 1


def test_quoted_region_with_embedded_comma():
    text = 'ORD-1,CUST-1,"Springfield, IL",3,9.99,2026-01-01T10:00:00'
    orders = parse_orders(text)
    assert len(orders) == 1
    assert orders[0].region == "Springfield, IL"


def test_quoted_customer_name_with_embedded_comma():
    text = 'ORD-1,"Smith, John",East,3,9.99,2026-01-01T10:00:00'
    orders = parse_orders(text)
    assert orders[0].customer_id == "Smith, John"


def test_whitespace_around_fields_is_trimmed():
    text = " ORD-1 , CUST-1 , East , 3 , 9.99 , 2026-01-01T10:00:00 "
    orders = parse_orders(text)
    assert orders[0].order_id == "ORD-1"
    assert orders[0].region == "East"


def test_quantity_is_parsed_as_int():
    text = "ORD-1,CUST-1,East,42,9.99,2026-01-01T10:00:00"
    orders = parse_orders(text)
    assert orders[0].quantity == 42
    assert isinstance(orders[0].quantity, int)


def test_unit_price_is_parsed_as_float():
    text = "ORD-1,CUST-1,East,3,19.5,2026-01-01T10:00:00"
    orders = parse_orders(text)
    assert orders[0].unit_price == 19.5
    assert isinstance(orders[0].unit_price, float)
