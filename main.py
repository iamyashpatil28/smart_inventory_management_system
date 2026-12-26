import importlib
import inspect
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODULES = [
    "demand_prediction.demand_data_generator",
    "demand_prediction.demand_model_output_v1",
    "demand_prediction.demand_model_trainer_v1",
    "delay_prediction.data_generator_v2",
    "delay_prediction.model_trainer_v2",
    "delay_prediction.model_output_v2",
    "delay_prediction.delay_percentiles_hgb_trainer",
    "delay_prediction.delay_percentiles_hgb_output",
    "code.demand_forecast",
    "code.expiry_management",
    "code.factory_issue",
    "code.forecast_builder",
    "code.inventory_helpers",
    "code.inventory_state_builder",
    "code.order_quantity",
    "code.product_id_mapping",
    "code.receiving",
    "code.reorder_point",
    "code.reusable_material",
]

ALIASES = {
    "make_demand_data": ("demand_prediction.demand_data_generator", "generate_weekly_chemical_demand"),
    "predict_demand": ("demand_prediction.demand_model_output_v1", "get_demand_predictions"),
    "make_orders": ("delay_prediction.data_generator_v2", "generate_orders"),
    "predict_delay": ("delay_prediction.model_output_v2", "get_delay_predictions"),
    "delay_percentiles": ("delay_prediction.delay_percentiles_hgb_output", "add_delay_percentiles"),
}


def load_module(mod_name: str):
    return importlib.import_module(mod_name)


def get_fn(mod_name: str, fn_name: str):
    mod = importlib.import_module(mod_name)
    return getattr(mod, fn_name)


def run(name_or_module: str, *args, **kwargs):
    if name_or_module in ALIASES:
        mod_name, fn_name = ALIASES[name_or_module]
        return get_fn(mod_name, fn_name)(*args, **kwargs)
    raise KeyError(f"Unknown alias '{name_or_module}'. Use list_functions() or get_fn(mod, fn).")


def list_functions() -> dict[str, list[str]]:
    found = {}
    for mod_name in MODULES:
        try:
            mod = importlib.import_module(mod_name)
        except Exception as exc:
            found[mod_name] = [f"<import error: {exc}>"]
            continue
        found[mod_name] = [
            fn_name
            for fn_name, obj in inspect.getmembers(mod, inspect.isfunction)
            if obj.__module__ == mod_name and not fn_name.startswith("_")
        ]
    return found


if __name__ == "__main__":
    for mod_name, fns in list_functions().items():
        print(f"{mod_name}: {fns}")