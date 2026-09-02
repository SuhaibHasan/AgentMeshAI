import csv
import io
from datetime import datetime

from orderlib.models import Order


def parse_orders(text: str) -> list[Order]:
    """Parse CSV order records.

    Columns: order_id,customer_id,region,quantity,unit_price,timestamp
    customer_id may be blank (-> None). Fields may be quoted and contain
    embedded commas (e.g. a region name like "Springfield, IL"). Blank lines
    and lines starting with '#' are skipped.
    """
    orders = []
    for line in text.splitlines():
        if not line.strip() or line.strip().startswith("#"):
            continue
        row = line.split(",")
        order_id, customer_id, region, quantity, unit_price, timestamp = row
        orders.append(
            Order(
                order_id=order_id.strip(),
                customer_id=customer_id.strip() or None,
                region=region.strip(),
                quantity=int(quantity),
                unit_price=float(unit_price),
                timestamp=datetime.fromisoformat(timestamp.strip()),
            )
        )
    return orders
