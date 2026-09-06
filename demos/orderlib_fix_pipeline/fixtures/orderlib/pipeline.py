from orderlib.dedup import dedup_orders
from orderlib.parser import parse_orders
from orderlib.report import summarize_by_region
from orderlib.validate import validate_order


def process_batch(text: str) -> dict[str, float]:
    """Parse, validate, deduplicate, and summarize a batch of raw order
    records (CSV text) by region. Raises InvalidOrderError if any order
    fails validation."""
    orders = parse_orders(text)
    for order in orders:
        validate_order(order)
    deduped = dedup_orders(orders)
    return summarize_by_region(deduped)
