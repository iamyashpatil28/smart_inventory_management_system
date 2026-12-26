import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, r2_score


def tune_depth_and_leaves(
    base_pipeline,
    X_train,
    y_train,
    X_val,
    y_val,
    depths=(4, 6, 8, 10, 12, None),
    leaves=(2, 5, 8, 10, 15, 20),
    model_step_name: str = "rf",
    rank_by: str = "val_mae",  # "val_mae" (lower is better) or "val_r2" (higher is better)
):
    """Try (max_depth, min_samples_leaf) combos on a sklearn Pipeline and return (best_params, results_df)."""
    rows = []

    for depth in depths:
        for leaf in leaves:
            pipe = clone(base_pipeline)
            pipe.set_params(**{
                f"{model_step_name}__max_depth": depth,
                f"{model_step_name}__min_samples_leaf": leaf,
            })

            pipe.fit(X_train, y_train)
            val_preds = pipe.predict(X_val)
            train_preds = pipe.predict(X_train)

            val_mae = float(mean_absolute_error(y_val, val_preds))
            val_r2 = float(r2_score(y_val, val_preds))
            train_mae = float(mean_absolute_error(y_train, train_preds))
            train_r2 = float(r2_score(y_train, train_preds))

            rows.append({
                "max_depth": depth,
                "min_samples_leaf": leaf,
                "val_mae": round(val_mae, 4),
                "val_r2": round(val_r2, 4),
                "train_mae": round(train_mae, 4),
                "train_r2": round(train_r2, 4),
                "mae_gap_val_minus_train": round(val_mae - train_mae, 4),
            })

    results_df = pd.DataFrame(rows)
    if rank_by == "val_r2":
        results_df = results_df.sort_values(["val_r2", "val_mae"], ascending=[False, True]).reset_index(drop=True)
    else:
        results_df = results_df.sort_values(["val_mae", "val_r2"], ascending=[True, False]).reset_index(drop=True)

    best_row = results_df.iloc[0]
    best_params = {
        "max_depth": None if pd.isna(best_row["max_depth"]) else int(best_row["max_depth"]),
        "min_samples_leaf": int(best_row["min_samples_leaf"]),
    }
    return best_params, results_df