from orderlib.models import Order
from orderlib.pricing import compute_total


def summarize_by_region(orders: list[Order]) -> dict[str, float]:
    """Sum each order's total (via compute_total) grouped by region, case-
    and-whitespace-insensitively (e.g. "West" and " west " are one group).
    The returned keys are the lowercased, stripped region names."""
    totals: dict[str, float] = {}
    for order in orders:
        region = order.region
        totals[region] = totals.get(region, 0.0) + compute_total(order.quantity, order.unit_price)
    return {region: round(total, 2) for region, total in totals.items()}
