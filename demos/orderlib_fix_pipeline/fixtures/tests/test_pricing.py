from orderlib.pricing import compute_total


def test_no_discount_below_threshold():
    assert compute_total(5, 10.0) == 54.0


def test_no_discount_just_below_threshold():
    assert compute_total(9, 10.0) == 97.2


def test_discount_applies_at_threshold_inclusive():
    # quantity == 10 must get the bulk discount (>=, not >).
    assert compute_total(10, 10.0) == 97.2


def test_discount_applies_above_threshold():
    assert compute_total(11, 10.0) == 106.92


def test_rounding_below_threshold_uses_full_precision():
    # unit_price with 3 decimal places -- rounding the subtotal before
    # applying tax (instead of only rounding the final total) shifts this
    # by a cent.
    assert compute_total(3, 1.008) == 3.27


def test_rounding_above_threshold_with_discount():
    assert compute_total(12, 1.001) == 11.68
