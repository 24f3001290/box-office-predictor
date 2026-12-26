from __future__ import annotations

import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=Path("artifacts/box_office_model.joblib"))
    p.add_argument("--budget", type=float, required=True)
    p.add_argument("--runtime", type=float, default=118.0)
    p.add_argument("--month", type=int, default=6)
    p.add_argument("--franchise", type=int, default=0)
    p.add_argument("--genre", type=str, default="Action")
    a = p.parse_args()

    bundle = joblib.load(a.model)
    row = pd.DataFrame([{
        "budget": a.budget,
        "runtime_min": a.runtime,
        "release_month": a.month,
        "is_franchise": a.franchise,
        "genre": a.genre,
    }])
    log_pred = float(np.clip(bundle["pipeline"].predict(row)[0], 0, 24))
    band = float(bundle.get("log_band_p80", 0.0))
    pred = float(np.expm1(log_pred))
    low = float(np.expm1(max(0.0, log_pred - band)))
    high = float(np.expm1(min(24.0, log_pred + band)))
    print(f"pred={pred:,.0f} | 80% band=[{low:,.0f}, {high:,.0f}]")


if __name__ == "__main__":
    main()
