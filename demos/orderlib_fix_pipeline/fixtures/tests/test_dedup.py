from datetime import datetime

from orderlib.dedup import dedup_orders
from orderlib.models import Order


def make_order(order_id, timestamp, region="East"):
    return Order(
        order_id=order_id,
        customer_id="CUST-1",
        region=region,
        quantity=1,
        unit_price=1.0,
        timestamp=datetime.fromisoformat(timestamp),
    )


def test_no_duplicates_passthrough():
    orders = [make_order("A", "2026-01-01T00:00:00"), make_order("B", "2026-01-02T00:00:00")]
    result = dedup_orders(orders)
    assert len(result) == 2


def test_duplicate_keeps_the_later_timestamp_when_seen_second():
    orders = [
        make_order("A", "2026-01-01T00:00:00"),
        make_order("A", "2026-01-05T00:00:00"),
    ]
    result = dedup_orders(orders)
    assert len(result) == 1
    assert result[0].timestamp == datetime.fromisoformat("2026-01-05T00:00:00")


def test_duplicate_keeps_the_later_timestamp_when_seen_first():
    orders = [
        make_order("A", "2026-01-05T00:00:00"),
        make_order("A", "2026-01-01T00:00:00"),
    ]
    result = dedup_orders(orders)
    assert len(result) == 1
    assert result[0].timestamp == datetime.fromisoformat("2026-01-05T00:00:00")


def test_latest_picked_among_three_duplicates():
    orders = [
        make_order("A", "2026-01-02T00:00:00"),
        make_order("A", "2026-01-05T00:00:00"),
        make_order("A", "2026-01-01T00:00:00"),
    ]
    result = dedup_orders(orders)
    assert len(result) == 1
    assert result[0].timestamp == datetime.fromisoformat("2026-01-05T00:00:00")


def test_ties_keep_the_later_seen_record():
    same_ts = "2026-01-01T00:00:00"
    first = make_order("A", same_ts, region="East")
    second = make_order("A", same_ts, region="West")
    result = dedup_orders([first, second])
    assert len(result) == 1
    assert result[0].region == "West"


def test_multiple_distinct_ids_each_deduped_independently():
    orders = [
        make_order("A", "2026-01-01T00:00:00"),
        make_order("B", "2026-01-01T00:00:00"),
        make_order("A", "2026-01-05T00:00:00"),
        make_order("B", "2026-01-05T00:00:00"),
    ]
    result = dedup_orders(orders)
    assert len(result) == 2
    by_id = {o.order_id: o for o in result}
    assert by_id["A"].timestamp == datetime.fromisoformat("2026-01-05T00:00:00")
    assert by_id["B"].timestamp == datetime.fromisoformat("2026-01-05T00:00:00")


def test_empty_list():
    assert dedup_orders([]) == []


def test_single_order():
    orders = [make_order("A", "2026-01-01T00:00:00")]
    result = dedup_orders(orders)
    assert len(result) == 1
    assert result[0].order_id == "A"
