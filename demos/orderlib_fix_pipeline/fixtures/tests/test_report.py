from datetime import datetime

from orderlib.models import Order
from orderlib.report import summarize_by_region


def make_order(region, quantity, unit_price):
    return Order(
        order_id="ORD-X",
        customer_id="CUST-1",
        region=region,
        quantity=quantity,
        unit_price=unit_price,
        timestamp=datetime.fromisoformat("2026-01-01T00:00:00"),
    )


def test_single_order_region_total():
    orders = [make_order("East", 5, 10.0)]
    assert summarize_by_region(orders) == {"east": 54.0}


def test_multiple_orders_same_region_are_summed():
    orders = [make_order("East", 5, 10.0), make_order("East", 3, 1.008)]
    assert summarize_by_region(orders) == {"east": 57.27}


def test_case_insensitive_grouping():
    orders = [make_order("West", 5, 10.0), make_order("west", 3, 1.008)]
    result = summarize_by_region(orders)
    assert set(result.keys()) == {"west"}
    assert result["west"] == 57.27


def test_whitespace_in_region_is_trimmed_for_grouping():
    orders = [make_order(" East ", 5, 10.0), make_order("East", 3, 1.008)]
    result = summarize_by_region(orders)
    assert set(result.keys()) == {"east"}
    assert result["east"] == 57.27


def test_multiple_regions_produce_separate_totals():
    orders = [make_order("East", 5, 10.0), make_order("North", 12, 1.001)]
    result = summarize_by_region(orders)
    assert result == {"east": 54.0, "north": 11.68}


def test_empty_orders_list_produces_empty_report():
    assert summarize_by_region([]) == {}


def test_aggregated_total_is_rounded_to_cents():
    orders = [make_order("East", 1, 0.33), make_order("East", 1, 0.33), make_order("East", 1, 0.34)]
    assert summarize_by_region(orders) == {"east": 1.09}


def test_report_includes_bulk_discount_via_compute_total():
    # quantity 12 crosses the bulk-discount threshold -- the report must
    # reflect the discounted total, not the naive undiscounted sum.
    orders = [make_order("South", 12, 1.001)]
    assert summarize_by_region(orders) == {"south": 11.68}
