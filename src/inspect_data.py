import argparse
import glob
import os
from typing import Optional

import pandas as pd


def find_label_column(df: pd.DataFrame, explicit_col: Optional[str]) -> str:
    if explicit_col:
        if explicit_col not in df.columns:
            raise ValueError(f"Label column '{explicit_col}' not found.")
        return explicit_col
    for candidate in ["Label", "label", "Attack", "attack_cat", "class", "Class"]:
        if candidate in df.columns:
            return candidate
    return df.columns[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect raw cybersecurity CSVs and class distribution")
    parser.add_argument("--raw-dir", default=os.path.join("data", "raw"), help="Folder containing raw CSV files")
    parser.add_argument("--label-col", default=None, help="Explicit label column name (optional)")
    args = parser.parse_args()

    csv_files = sorted(glob.glob(os.path.join(args.raw_dir, "*.csv")))
    if not csv_files:
        print(f"No CSV files found in '{args.raw_dir}'. Place your CSV files there first.")
        raise SystemExit(1)

    print(f"Found {len(csv_files)} CSV file(s):")
    for f in csv_files:
        print(f"  - {os.path.basename(f)}")

    dfs = []
    column_sets = []
    for f in csv_files:
        temp = pd.read_csv(f, low_memory=False)
        temp.columns = [c.strip() for c in temp.columns]
        temp["__source_file__"] = os.path.basename(f)
        column_sets.append(set(temp.columns) - {"__source_file__"})
        dfs.append(temp)

    common_cols = set.intersection(*column_sets)
    print(f"\nCommon columns across all files: {len(common_cols)}")

    combined = pd.concat(dfs, ignore_index=True)
    label_col = find_label_column(combined, args.label_col)
    labels = combined[label_col].astype(str).str.strip()

    print(f"Total rows combined: {len(combined):,}")
    print(f"Total columns (including __source_file__): {combined.shape[1]}")
    print(f"\nClass distribution ('{label_col}'):")
    counts = labels.value_counts(dropna=False)
    for cls_name, cnt in counts.items():
        pct = (cnt / len(combined)) * 100
        print(f"  {cls_name:<35} {cnt:>10,}  ({pct:6.2f}%)")

    # Quick check for NaN or +/-inf in numeric columns
    num_cols = combined.drop(columns=["__source_file__", label_col], errors="ignore").select_dtypes(
        include=["number"]
    ).columns
    inf_count = 0
    for c in num_cols:
        inf_count += int(pd.Series(combined[c]).isin([float("inf"), float("-inf")]).sum())
    nan_count = int(combined[num_cols].isna().sum().sum()) if len(num_cols) else 0
    print(f"\nData quality summary -> NaN cells: {nan_count:,} | Inf/-Inf cells: {inf_count:,}")


if __name__ == "__main__":
    main()