"""
The demand CSV is the master: one warehouse per product, IDs like EPX_BASE_101.
The delay data/model use older IDs (EPX-101, WH-NORTH ...). This file is the ONE place
that translates between them.
"""

# demand-CSV part_id -> delay-data part_id
PART_ID_MAP = {
    "EPX_BASE_101": "EPX-101",   # Bisphenol-A Epoxy Base Resin   (same material)
    "HRD_AMN_201": "HRD-204",    # Polyamide Curing Hardener      (same material)
    "DIL_RCT_301": "DIL-309",    # Reactive (Epoxy) Diluent       (same material, name differs slightly)
    "EPX_NOV_102": "EPX-101",    # BORROWED: no delay data, uses the resin family's
    "HRD_CYC_202": "HRD-204",    # BORROWED: uses the hardener family's
    "DIL_SLV_302": "DIL-309",    # BORROWED: uses the diluent family's
}
BORROWED_PARTS = {"EPX_NOV_102", "HRD_CYC_202", "DIL_SLV_302"}

# The delay model was trained with WH-NORTH/SOUTH/WEST. Those do not exist any more,
# so we pass an unseen value: its one-hot columns become all zeros (no warehouse effect).
# Measured effect on predictions: mean 0.08 day.
UNKNOWN_WAREHOUSE = "UNKNOWN"
