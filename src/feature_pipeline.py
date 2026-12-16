import argparse
import glob
import os
import re
from typing import Dict, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample


#loads csv files even if not encoded UTF-8
def read_csv_with_fallback(path: str) -> pd.DataFrame:
    for enc in ("utf-8-sig", "cp1252", "latin1"):
        try:
            df = pd.read_csv(path, encoding=enc, low_memory=False)
            df.columns = [re.sub(r"\s+", " ", str(c).strip()) for c in df.columns]
            return df
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Could not decode CSV file: {path}")

#finds which columns in the dataset hodls the labels, also mentions default
# label column names to find it
def find_label_column(df: pd.DataFrame, explicit_col: Optional[str]) -> str:
    if explicit_col:
        if explicit_col not in df.columns:
            raise ValueError(f"Label column '{explicit_col}' not found.")
        return explicit_col
    for candidate in ["Label", "label", "Attack", "attack_cat", "class", "Class"]:
        if candidate in df.columns:
            return candidate
    return df.columns[-1]

# normalizes all the labels and merges similar ones together
def normalize_label(raw_label: str, merge_patator: bool = True) -> str:
    cleaned = re.sub(r"\s+", " ", str(raw_label).strip())
    lower = cleaned.lower()

    if lower == "benign":
        return "BENIGN"

    # Merge all DoS and DDoS variants into one class
    if "dos" in lower or "ddos" in lower:
        return "DoS/DDoS"

    # Merge all Web Attack variants (including encoding artifacts)
    if (
        "web attack" in lower
        or ("brute force" in lower and "web" in lower)
        or "xss" in lower
        or "sql injection" in lower
    ):
        return "Web Attack"

    # Merge FTP-Patator and SSH-Patator into Brute-Force by default
    if merge_patator and "patator" in lower:
        return "Brute-Force"

    if "portscan" in lower or "port scan" in lower:
        return "PortScan"
    if "bot" in lower:
        return "Bot"
    if "infiltration" in lower:
        return "Infiltration"
    if "heartbleed" in lower:
        return "Heartbleed"

    return cleaned

#for class balancing in tarin set only, no test data leakage
def balance_training_data(
    X_train: np.ndarray,
    y_train: np.ndarray,
    strategy: str = "cap_and_upsample",
    target_per_class: int = 50000,
    min_samples: int = 1500,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Balance training classes without leaking test data.
    - 'cap_and_upsample': downsamples large classes to `target_per_class` and upsamples
      smaller classes up to at least `min_samples`.
    - 'undersample_cap': caps every class at `target_per_class` (keeps original counts if smaller).
    - 'none': keeps original class distribution.
    """
    if strategy == "none":
        return X_train, y_train

    rng = np.random.default_rng(seed)
    balanced_X: List[np.ndarray] = []
    balanced_y: List[np.ndarray] = []

    unique_classes = np.unique(y_train)
    for cls in unique_classes:
        idx = np.where(y_train == cls)[0]
        n = len(idx)

        if strategy == "undersample_cap":
            if n > target_per_class:
                chosen = rng.choice(idx, size=target_per_class, replace=False)
            else:
                chosen = idx
        elif strategy == "cap_and_upsample":
            if n > target_per_class:
                chosen = rng.choice(idx, size=target_per_class, replace=False)
            elif n < min_samples:
                chosen = resample(idx, replace=True, n_samples=min_samples, random_state=seed)
            else:
                chosen = idx
        else:
            raise ValueError(f"Unknown balance strategy: {strategy}")

        balanced_X.append(X_train[chosen])
        balanced_y.append(y_train[chosen])

    X_bal = np.vstack(balanced_X)
    y_bal = np.concatenate(balanced_y)

    perm = rng.permutation(len(y_bal))
    return X_bal[perm], y_bal[perm]

##this is the orchestrator
#information from raw csv's , saved the processed and cleaned ones
#labels are encoded with stratified splitting
# class balancing done and features scaled
def main() -> None:
    parser = argparse.ArgumentParser(description="Feature Pipeline: Clean, Merge, Balance & Scale")
    parser.add_argument("--raw-dir", default=os.path.join("data", "raw"), help="Raw CSV directory")
    parser.add_argument("--out-dir", default=os.path.join("data", "processed"), help="Processed output directory")
    parser.add_argument("--label-col", default=None, help="Label column name")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split fraction (default: 0.2)")
    parser.add_argument(
        "--no-merge-patator",
        action="store_true",
        help="Keep FTP-Patator and SSH-Patator separate instead of merging into Brute-Force",
    )
    parser.add_argument("--drop-duplicates", action="store_true", help="Drop exact duplicate feature+label rows")
    parser.add_argument(
        "--balance-strategy",
        choices=["cap_and_upsample", "undersample_cap", "none"],
        default="cap_and_upsample",
        help="Class balancing strategy applied to training data only",
    )
    parser.add_argument(
        "--target-per-class",
        type=int,
        default=50000,
        help="Max samples per class in training set (default: 50000)",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=1500,
        help="Minimum samples per class after upsampling rare classes in train set (default: 1500)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    merge_patator = not args.no_merge_patator
    os.makedirs(args.out_dir, exist_ok=True)

    csv_files = sorted(glob.glob(os.path.join(args.raw_dir, "*.csv")))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in '{args.raw_dir}'.")

    print(f"Loading {len(csv_files)} CSV file(s)...")
    frames = [read_csv_with_fallback(f) for f in csv_files]
    df = pd.concat(frames, ignore_index=True)
    raw_rows = len(df)
    print(f"Loaded {raw_rows:,} raw rows across {df.shape[1]} columns.")

    label_col = find_label_column(df, args.label_col)

    candidate_cols = [c for c in df.columns if c != label_col]
    numeric_cols = df[candidate_cols].select_dtypes(include=[np.number]).columns.tolist()

    work_df = df[numeric_cols + [label_col]].copy()
    work_df[numeric_cols] = work_df[numeric_cols].replace([np.inf, -np.inf], np.nan)
    work_df[label_col] = work_df[label_col].astype(str).str.strip()
    work_df = work_df[
        work_df[label_col].notna()
        & (work_df[label_col] != "")
        & (work_df[label_col].str.lower() != "nan")
    ]

    before_drop = len(work_df)
    work_df = work_df.dropna(subset=numeric_cols)
    dropped_corrupt = before_drop - len(work_df)
    print(f"Dropped {dropped_corrupt:,} corrupt/NaN/Inf rows. Remaining clean rows: {len(work_df):,}")

    if args.drop_duplicates:
        before_dedup = len(work_df)
        work_df = work_df.drop_duplicates()
        print(f"Dropped {before_dedup - len(work_df):,} duplicate rows. Remaining: {len(work_df):,}")

    work_df["target_class"] = work_df[label_col].apply(
        lambda x: normalize_label(x, merge_patator=merge_patator)
    )

    print("\nClass distribution AFTER merging (before balancing):")
    for cls, cnt in work_df["target_class"].value_counts().items():
        print(f"  {cls:<25} {cnt:>10,} ({cnt / len(work_df) * 100:6.2f}%)")

    X = work_df[numeric_cols].to_numpy(dtype=np.float64)
    y_str = work_df["target_class"].to_numpy()

    classes_sorted = sorted(np.unique(y_str))
    label_to_id: Dict[str, int] = {cls: idx for idx, cls in enumerate(classes_sorted)}
    id_to_label: Dict[int, str] = {idx: cls for cls, idx in label_to_id.items()}
    y = np.array([label_to_id[lbl] for lbl in y_str], dtype=np.int64)

    stratify_arg = y if np.min(np.bincount(y)) >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=stratify_arg,
    )

    print("\nTraining class counts BEFORE balancing:")
    for cls_id in np.unique(y_train):
        print(f"  {id_to_label[cls_id]:<25} {int(np.sum(y_train == cls_id)):>10,}")

    X_train_bal, y_train_bal = balance_training_data(
        X_train,
        y_train,
        strategy=args.balance_strategy,
        target_per_class=args.target_per_class,
        min_samples=args.min_samples,
        seed=args.seed,
    )

    print(f"\nTraining class counts AFTER balancing ('{args.balance_strategy}'):")
    for cls_id in np.unique(y_train_bal):
        print(f"  {id_to_label[cls_id]:<25} {int(np.sum(y_train_bal == cls_id)):>10,}")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_bal).astype(np.float32)
    X_test_scaled = scaler.transform(X_test).astype(np.float32)
    y_train_out = y_train_bal.astype(np.int64)
    y_test_out = y_test.astype(np.int64)

    np.save(os.path.join(args.out_dir, "X_train.npy"), X_train_scaled)
    np.save(os.path.join(args.out_dir, "X_test.npy"), X_test_scaled)
    np.save(os.path.join(args.out_dir, "y_train.npy"), y_train_out)
    np.save(os.path.join(args.out_dir, "y_test.npy"), y_test_out)

    bundle = {
        "feature_cols": numeric_cols,
        "label_to_id": label_to_id,
        "id_to_label": id_to_label,
        "scaler": scaler,
        "merge_patator": merge_patator,
        "balance_strategy": args.balance_strategy,
    }
    bundle_path = os.path.join(args.out_dir, "preprocessor_bundle.joblib")
    joblib.dump(bundle, bundle_path)

    print(f"\nSaved processed arrays and '{bundle_path}' to '{args.out_dir}'.")
    print(f"Final shapes -> X_train: {X_train_scaled.shape}, X_test: {X_test_scaled.shape}")

if __name__ == "__main__":
    main()