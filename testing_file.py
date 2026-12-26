import main

orders = main.run("make_orders", start_date="2025-01-01", end_date="2025-01-07")
preds = main.run("predict_delay", orders)

print(preds[["order_date", "supplier_name", "predicted_delay_days", "safety_lead_shift_days"]].to_string(index=False))