from orderlib.models import Order


class InvalidOrderError(ValueError):
    pass


def validate_order(order: Order) -> None:
    """Raise InvalidOrderError for structurally bad orders. customer_id is
    Optional -- None is valid (a guest checkout); only a present-but-blank
    string is invalid."""
    if order.quantity <= 0:
        raise InvalidOrderError(f"quantity must be positive: {order.quantity}")
    if order.unit_price < 0:
        raise InvalidOrderError(f"unit_price cannot be negative: {order.unit_price}")
    if not order.customer_id.strip():
        raise InvalidOrderError(f"customer_id cannot be blank for order {order.order_id}")
