from helpers import on_hand


def factory_request(need, product):
    """The factory asks the ONE warehouse that stores this product.
    Returns (units given, shortfall)."""
    give = min(on_hand(product), need)
    return give, need - give        