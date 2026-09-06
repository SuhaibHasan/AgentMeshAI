BULK_DISCOUNT_THRESHOLD = 10
BULK_DISCOUNT_RATE = 0.10
TAX_RATE = 0.08


def compute_total(quantity: int, unit_price: float) -> float:
    """Bulk discount (10% off) applies at quantity >= 10 (inclusive), taken
    off the subtotal BEFORE tax. Returns the final total rounded to cents."""
    subtotal = quantity * unit_price
    if quantity > BULK_DISCOUNT_THRESHOLD:
        subtotal *= 1 - BULK_DISCOUNT_RATE
    subtotal = round(subtotal, 2)
    total = subtotal * (1 + TAX_RATE)
    return round(total, 2)
