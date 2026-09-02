import pytest

from orderlib.pipeline import process_batch
from orderlib.validate import InvalidOrderError


def test_end_to_end_happy_path():
    text = (
        "ORD-1,CUST-1,East,5,10.0,2026-01-01T10:00:00\n"
        "ORD-2,CUST-2,West,12,1.001,2026-01-01T11:00:00\n"
    )
    result = process_batch(text)
    assert result == {"east": 54.0, "west": 11.68}


def test_guest_checkout_with_blank_customer_id_does_not_raise():
    # customer_id is Optional -- a blank CSV field (guest checkout) must
    # process cleanly, not crash the pipeline.
    text = "ORD-1,,East,5,10.0,2026-01-01T10:00:00\n"
    result = process_batch(text)
    assert result == {"east": 54.0}


def test_duplicate_orders_are_deduped_before_reporting():
    text = (
        "ORD-1,CUST-1,East,3,2.0,2026-01-01T10:00:00\n"
        "ORD-1,CUST-1,East,7,2.0,2026-01-02T10:00:00\n"  # later timestamp wins
    )
    result = process_batch(text)
    assert result == {"east": 15.12}


def test_invalid_order_raises_before_reporting():
    text = "ORD-1,CUST-1,East,-3,10.0,2026-01-01T10:00:00\n"
    with pytest.raises(InvalidOrderError):
        process_batch(text)


def test_multiple_regions_are_aggregated_separately():
    text = (
        "ORD-1,CUST-1,East,5,10.0,2026-01-01T10:00:00\n"
        "ORD-2,CUST-2,west,12,1.001,2026-01-01T11:00:00\n"
        "ORD-3,CUST-3,WEST,5,10.0,2026-01-01T12:00:00\n"
    )
    result = process_batch(text)
    assert result == {"east": 54.0, "west": round(11.68 + 54.0, 2)}


def test_quoted_csv_fields_flow_through_end_to_end():
    text = 'ORD-1,"Smith, John","Springfield, IL",5,10.0,2026-01-01T10:00:00\n'
    result = process_batch(text)
    assert result == {"springfield, il": 54.0}


def test_bulk_discount_reflected_end_to_end():
    text = "ORD-1,CUST-1,East,10,10.0,2026-01-01T10:00:00\n"
    result = process_batch(text)
    assert result == {"east": 97.2}
