from datetime import timedelta


def write_off_expired(batches, today):
    dead = []
    for b in batches:
        if b["expiry"] < today and b["qty"] > 0:
            dead.append((b["id"], b["qty"]))
            b["qty"] = 0
    return dead


def fefo_issue(batches, qty, today):
    """Earliest expiry first. Returns (picks, still_missing)."""
    write_off_expired(batches, today)
    picks, left = [], qty
    for b in sorted(batches, key=lambda b: b["expiry"]):
        if left <= 0:
            break
        take = min(b["qty"], left)
        if take > 0:
            b["qty"] -= take
            left -= take
            picks.append((b["id"], take))
    return picks, left


def at_risk(batches, today, within_days=5):
    return [b["id"] for b in batches
            if b["qty"] > 0 and today <= b["expiry"] <= today + timedelta(days=within_days)]