import math


def order_quantity(position_kg, daily_demand_kg, lead_time_days, safety_stock_kg,
                   reorder_point_kg, review_days=1, moq_kg=1, pack_kg=1,
                   free_space_kg=None, shelf_life_days=None, total_limit_kg=None,
                   headroom_kg=0):
    """How much to order for ONE product. Returns (order_kg, note)."""
    if position_kg > reorder_point_kg:
        return 0, "stock above reorder point"

    target_kg = daily_demand_kg * (lead_time_days + review_days) + safety_stock_kg
    order_kg = max(target_kg - position_kg, moq_kg)
    order_kg = math.ceil(order_kg / pack_kg) * pack_kg
    note = "ok"

    # caps, in this order
    if total_limit_kg is not None:                     # product's own X + Y allocation
        room_kg = max(total_limit_kg - position_kg, 0)
        if order_kg > room_kg:
            order_kg = math.floor(room_kg / pack_kg) * pack_kg
            note = "reduced: would exceed product allocation (X + Y)"

    if free_space_kg is not None and order_kg > free_space_kg:      # shared warehouse space
        order_kg = math.floor(free_space_kg / pack_kg) * pack_kg
        note = "reduced: not enough warehouse space"

    if shelf_life_days is not None:                    # would it expire before use?
        useful_kg = max(daily_demand_kg * shelf_life_days - position_kg, 0)
        useful_kg = math.floor(useful_kg / pack_kg) * pack_kg
        if order_kg > useful_kg:
            order_kg = useful_kg
            note = "reduced: would expire before use"

    if order_kg >= moq_kg:
        return order_kg, note

    # The minimum order is a HARD supplier rule; the X + Y allocation is a planning target.
    # So a minimum-size order may go past the allocation, but only into the warehouse's
    # unallocated headroom, and never past physical space or shelf life.
    moq_order_kg = math.ceil(moq_kg / pack_kg) * pack_kg
    over_limit_kg = 0 if total_limit_kg is None else max(position_kg + moq_order_kg - total_limit_kg, 0)
    fits_headroom = over_limit_kg <= headroom_kg
    fits_space = free_space_kg is None or moq_order_kg <= free_space_kg
    fits_shelf = shelf_life_days is None or moq_order_kg <= daily_demand_kg * shelf_life_days - position_kg
    if fits_headroom and fits_space and fits_shelf:
        return moq_order_kg, (f"minimum order {moq_order_kg:.0f} kg; goes {over_limit_kg:.0f} kg "
                              f"past X + Y, using warehouse headroom" if over_limit_kg else "minimum order")
    reason = ("no headroom left" if not fits_headroom else
              "no physical space" if not fits_space else "would expire before use")
    return 0, f"BLOCKED: minimum order {moq_order_kg:.0f} kg cannot be placed ({reason})"
