from datetime import date, timedelta

from numpy import block
from helpers import on_hand, incoming, free_space
from block1 import reorder_point
from block2 import order_quantity
from block3 import factory_request
from block4 import fefo_issue, write_off_expired
from block5 import space_check
from block6 import new_bins, use_reuse


def run_day(today, warehouses, products, bins, factory_need, forecasts):
    """
    factory_need : {product id: units the factory wants today}
    forecasts    : {product id: (daily_demand, demand_std, lead_time, lead_time_std)}
                   <- from your spike model and delay model
    """
    wh = {w["name"]: w for w in warehouses}
    log = []

    for p in products:
        pid = p["id"]

        
        dead = write_off_expired(p["batches"], today)
        if dead:
            log.append(f"{pid}: wrote off expired {dead}")

       
        used, need = use_reuse(factory_need.get(pid, 0), bins[pid])
        if used:
            log.append(f"{pid}: reuse {used}")

        give, short = factory_request(need, p)
        if give:
            picks, _ = fefo_issue(p["batches"], give, today)
            log.append(f"{pid}: {p['warehouse']} gives {give} {picks}")
        if short:
            log.append(f"{pid}: SHORTFALL {short} -> urgent order")

        
        d, d_std, L, L_std = forecasts[pid]
        rop, safety = reorder_point(d, d_std, L, L_std)
        position = on_hand(p) + incoming(p)
        qty, note = order_quantity(position, d, L, safety, rop,
                                   moq=p["moq"], pack=p["pack"],
                                   free=free_space(wh[p["warehouse"]], products),
                                   shelf_life_days=p["shelf_life_days"])
        log.append(f"{pid}: position {position}, reorder point {rop}, order {qty} ({note})")
        if qty:
            p["arrivals"].append({"qty": qty, "day": today + timedelta(days=L)})

    
    for w in warehouses:
        for day, over in space_check(w, products, today):
            log.append(f"SPACE: {w['name']} overflows by {over} on {day}")
    return log


if __name__ == "__main__":
    t = date(2026, 12, 14)
    def batch(i, q, days): return {"id": i, "qty": q, "expiry": t + timedelta(days=days)}

    warehouses = [{"name": "W1", "capacity": 1000}, {"name": "W2", "capacity": 600}]
    products = [
        {"id": "ADH-1", "warehouse": "W1", "daily_demand": 60, "moq": 100, "pack": 50, "shelf_life_days": 90,
         "batches": [batch("A1", 300, 20), batch("A2", 150, 60), batch("A0", 20, -1)], "arrivals": []},
        {"id": "RES-2", "warehouse": "W1", "daily_demand": 30, "moq": 50, "pack": 25, "shelf_life_days": 60,
         "batches": [batch("R1", 200, 15)], "arrivals": [{"qty": 100, "day": t + timedelta(days=1)}]},
        {"id": "CHM-3", "warehouse": "W2", "daily_demand": 50, "moq": 100, "pack": 50, "shelf_life_days": 45,
         "batches": [batch("C1", 100, 10), batch("C2", 150, 30)], "arrivals": []},
    ]
    bins = {p["id"]: new_bins() for p in products}
    bins["ADH-1"][1] = 20
    bins["ADH-1"][3] = 5

    need = {"ADH-1": 100, "RES-2": 40, "CHM-3": 300}
    fc = {"ADH-1": (60, 10, 6, 1.5), "RES-2": (30, 5, 5, 1.0), "CHM-3": (50, 8, 7, 2.0)}
    for line in run_day(t, warehouses, products, bins, need, fc):
        print(line)