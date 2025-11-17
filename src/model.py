# src/model.py

from lightgbm import LGBMRegressor
import pandas as pd
import os
from config import SUBMISSION_DIR

def build_model():
    return LGBMRegressor(
        boosting_type="gbdt",
        objective="regression",
        n_estimators=500,
        learning_rate=0.05,
        random_state=42
    )


def predict_and_save(model, test):
    """Generate submission.csv automatically."""
    preds = model.predict(test)

    submission = pd.DataFrame({
        "id": test["id"],
        "harga": preds
    })

    os.makedirs(SUBMISSION_DIR, exist_ok=True)
    out_path = os.path.join(SUBMISSION_DIR, "submission.csv")

    submission.to_csv(out_path, index=False)
    print(f"Submission saved to: {out_path}")
