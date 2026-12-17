def new_bins():
    return {1: 0, 2: 0, 3: 0}          

def add_leftover(bins, qty, grade):
    if grade not in (1, 2, 3):
        raise ValueError("grade must be 1, 2 or 3")
    bins[grade] += qty


def use_reuse(need, bins):
    """Grade 1 first, then 2. Never grade 3. Returns (used, need still missing)."""
    used = {}
    for g in (1, 2):
        take = min(bins[g], need)
        if take > 0:
            bins[g] -= take
            need -= take
            used[g] = take
    return used, need