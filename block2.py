import math


def order_quantity(position, daily_demand, lead_time, safety, rop,
                   review_days=1, moq=1, pack=1, free=None, shelf_life_days=None):
    """How much to order for ONE product. Returns (quantity, note)."""
    if position > rop:
        return 0, "stock above reorder point"

    target = daily_demand * (lead_time + review_days) + safety
    qty = max(target - position, moq)
    qty = math.ceil(qty / pack) * pack
    note = "ok"

    if free is not None and qty > free:                
        qty = (free // pack) * pack
        note = "reduced: not enough warehouse space"

    if shelf_life_days is not None:                    
        useful = max(int(daily_demand * shelf_life_days - position), 0)
        useful = (useful // pack) * pack
        if qty > useful:
            qty = useful
            note = "reduced: would expire before use"

    if qty < moq:
        return 0, "blocked: " + note + " (below MOQ)"
    return qty, note
