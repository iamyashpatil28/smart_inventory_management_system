"""
PRODUCT ID MAPPING

Purpose:
    Connect product IDs in the six-product demand dataset with the older
    product IDs used by the supplier shipment dataset and saved delay model.

Some products borrow a related material family's supplier profile because
they do not yet have their own shipment history.
"""

# Master demand-data product ID -> supplier-history/model product ID.
PART_ID_MAP = {
    "EPX_BASE_101": "EPX-101",   # Bisphenol-A Epoxy Base Resin
    "HRD_AMN_201": "HRD-204",    # Polyamide Curing Hardener
    "DIL_RCT_301": "DIL-309",    # Reactive Epoxy Diluent
    "EPX_NOV_102": "EPX-101",    # Borrowed from the resin family
    "HRD_CYC_202": "HRD-204",    # Borrowed from the hardener family
    "DIL_SLV_302": "DIL-309",    # Borrowed from the diluent family
}

# These IDs do not have independent supplier shipment histories yet.
BORROWED_PARTS = {"EPX_NOV_102", "HRD_CYC_202", "DIL_SLV_302"}

# The old model learned warehouse IDs that no longer exist in the new demand
# dataset. Passing UNKNOWN gives the model a neutral/unseen warehouse category.
UNKNOWN_WAREHOUSE = "UNKNOWN"
