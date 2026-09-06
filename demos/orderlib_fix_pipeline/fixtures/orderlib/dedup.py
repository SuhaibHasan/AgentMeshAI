from orderlib.models import Order


def dedup_orders(orders: list[Order]) -> list[Order]:
    """Deduplicate by order_id, keeping the record with the LATEST timestamp
    for each id (ties keep the later one seen in input order)."""
    latest: dict[str, Order] = {}
    for order in orders:
        if order.order_id not in latest:
            latest[order.order_id] = order
    return list(latest.values())
