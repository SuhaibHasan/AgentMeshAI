from dataclasses import dataclass
from datetime import datetime
from typing import Optional


@dataclass
class Order:
    order_id: str
    customer_id: Optional[str]
    region: str
    quantity: int
    unit_price: float
    timestamp: datetime
