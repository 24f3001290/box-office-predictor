from __future__ import annotations

import argparse
import ast
from pathlib import Path
import numpy as np
import pandas as pd


def parse_first_name(val: object, key: str = "name", default: str = "Unknown") -> str:
    if not isinstance(val, str) or not val.startswith("["):
        return default
    try:
        items = ast.literal_eval(val)
        if items and isinstance(items, list) and isinstance(items[0], dict):
            return str(items[0].get(key, default))
    except (ValueError, SyntaxError):
        pass
    return default


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=Path("data/train.csv"))
    p.add_argument("--output", type=Path, default=Path("data/movies_clean.csv"))
    args = p.parse_args()

    df = pd.read_csv(args.input)
    df = df[(df["budget"] > 0) & (df["revenue"] > 0)].copy()

    dt = pd.to_datetime(df["release_date"], errors="coerce")
    out = pd.DataFrame({
        "budget": df["budget"].astype(float),
        "runtime_min": pd.to_numeric(df["runtime"], errors="coerce").fillna(108.0).clip(30, 300),
        "release_month": dt.dt.month.fillna(6).astype(int),
        "is_franchise": df["belongs_to_collection"].notna().astype(int),
        "genre": df["genres"].apply(lambda v: parse_first_name(v, "name", "Unknown")),
        "revenue": df["revenue"].astype(float),
    })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"Saved {len(out)} cleaned rows to {args.output}")


if __name__ == "__main__":
    main()
