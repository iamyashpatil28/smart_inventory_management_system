"""
BLOCK 6 — REUSABLE LEFTOVERS

Purpose:
    Track production leftovers by grade and decide which grades can be reused.

Current rule:
    Grade 1 is consumed first, then Grade 2. Grade 3 is stored but is not
    currently eligible for reuse.
"""


def new_bins():
    # Every product starts with an empty quantity for each supported grade.
    return {1: 0, 2: 0, 3: 0}


def add_leftover(bins, qty, grade):
    # Reject unknown grades so material is not silently misclassified.
    if grade not in (1, 2, 3):
        raise ValueError("grade must be 1, 2 or 3")
    bins[grade] += qty


def use_reuse(need, bins):
    # Consume the best eligible grade first: grade 1, then grade 2.
    used = {}
    for grade in (1, 2):
        take = min(bins[grade], need)
        if take > 0:
            bins[grade] -= take
            need -= take
            used[grade] = take

    # Return the amount reused and the factory requirement still not covered.
    return used, need
