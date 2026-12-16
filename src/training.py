#hybrid training script for the preprocessed data.
#uses ml and dl
#for anomaly detection = isolation forest, it is trained on benign so it flags unusual behaviour
#supervised ml randomforest used, it si strong multiclass classifier on tabular data that produces class probabilities
# dl classifier MLP trained on scaled features

import argparse
import json
import os
from typing import Dict, Optional, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class IDSNet(nn.Module if HAS_TORCH else object):
    """Feedforward neural network (MLP) for tabular network-flow multi-class IDS."""

    def __init__(self, input_dim: int, num_classes: int):
        if HAS_TORCH:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(),
                nn.Dropout(0.25),
                nn.Linear(256, 128),
                nn.BatchNorm1d(128),
                nn.ReLU(),
                nn.Dropout(0.20),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, num_classes),
            )

    def forward(self, x):
        return self.net(x)


def train_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    num_classes: int,
    epochs: int = 10,
    batch_size: int = 512,
    lr: float = 1e-3,
    seed: int = 42,
) -> Tuple[Optional[object], Optional[np.ndarray], Optional[np.ndarray]]:
    if not HAS_TORCH:
        print("PyTorch is not installed in this environment; skipping DL MLP training.")
        return None, None, None

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = IDSNet(X_train.shape[1], num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model.train()
    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(by)
        avg_loss = running_loss / len(train_ds)
        print(f"  [MLP] Epoch {epoch:02d}/{epochs:02d} - loss: {avg_loss:.4f}")

    model.eval()
    probs_list = []
    with torch.no_grad():
        test_ds = TensorDataset(torch.tensor(X_test, dtype=torch.float32))
        test_loader = DataLoader(test_ds, batch_size=batch_size * 2, shuffle=False)
        for (bx,) in test_loader:
            bx = bx.to(device)
            probs = torch.softmax(model(bx), dim=1).cpu().numpy()
            probs_list.append(probs)

    test_probs = np.vstack(probs_list)
    test_preds = np.argmax(test_probs, axis=1)
    return model, test_preds, test_probs


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    out_path: str,
    title: str,
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    fig, ax = plt.subplots(figsize=(10, 8))
    disp.plot(ax=ax, xticks_rotation=40, cmap="Blues", colorbar=False)
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def summarize_metrics(name: str, y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> Dict:
    prec_w = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    rec_w = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    f1_w = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    f1_m = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    print(f"\n=== {name} ===")
    print(f"Weighted Precision : {prec_w:.4f}")
    print(f"Weighted Recall    : {rec_w:.4f}")
    print(f"Weighted F1-Score  : {f1_w:.4f}")
    print(f"Macro F1-Score     : {f1_m:.4f}")

    present_labels = sorted(list(np.unique(np.concatenate([y_true, y_pred]))))
    present_names = [class_names[i] for i in present_labels]
    print(
        classification_report(
            y_true,
            y_pred,
            labels=present_labels,
            target_names=present_names,
            zero_division=0,
        )
    )
    return {
        "weighted_precision": prec_w,
        "weighted_recall": rec_w,
        "weighted_f1": f1_w,
        "macro_f1": f1_m,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Hybrid ML/DL Intrusion Detection System")
    parser.add_argument("--data-dir", default=os.path.join("data", "processed"), help="Processed arrays folder")
    parser.add_argument("--out-dir", default="artifacts", help="Output folder for models, metrics, and plots")
    parser.add_argument("--n-estimators", type=int, default=150, help="Random Forest trees (default: 150)")
    parser.add_argument("--max-depth", type=int, default=20, help="Max depth for Random Forest (default: 20)")
    parser.add_argument(
        "--iso-max-samples",
        type=int,
        default=50000,
        help="Max benign samples used to fit IsolationForest (default: 50000)",
    )
    parser.add_argument("--train-mlp", action="store_true", help="Train PyTorch Deep Learning MLP classifier")
    parser.add_argument("--epochs", type=int, default=10, help="PyTorch epochs (default: 10)")
    parser.add_argument("--batch-size", type=int, default=512, help="PyTorch batch size (default: 512)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    X_train = np.load(os.path.join(args.data_dir, "X_train.npy"))
    X_test = np.load(os.path.join(args.data_dir, "X_test.npy"))
    y_train = np.load(os.path.join(args.data_dir, "y_train.npy"))
    y_test = np.load(os.path.join(args.data_dir, "y_test.npy"))

    prep_bundle = joblib.load(os.path.join(args.data_dir, "preprocessor_bundle.joblib"))
    id_to_label: Dict[int, str] = prep_bundle["id_to_label"]
    num_classes = len(id_to_label)
    class_names = [id_to_label[i] for i in range(num_classes)]

    print(f"Loaded X_train: {X_train.shape}, X_test: {X_test.shape}, Classes ({num_classes}): {class_names}")

    # 1. Unsupervised Anomaly Layer (IsolationForest trained on BENIGN traffic)
    benign_ids = [idx for idx, name in id_to_label.items() if name.upper() == "BENIGN"]
    if benign_ids:
        benign_mask = np.isin(y_train, benign_ids)
        X_benign = X_train[benign_mask]
    else:
        X_benign = X_train

    if len(X_benign) > args.iso_max_samples:
        rng = np.random.default_rng(args.seed)
        chosen = rng.choice(len(X_benign), size=args.iso_max_samples, replace=False)
        X_benign = X_benign[chosen]

    iso_forest = IsolationForest(
        n_estimators=100,
        contamination=0.05,
        random_state=args.seed,
        n_jobs=-1,
    )
    iso_forest.fit(X_benign)
    # 1 = anomaly (-1 from IsolationForest), 0 = normal (+1)
    test_anomaly_flags = (iso_forest.predict(X_test) == -1).astype(int)
    print(f"IsolationForest flagged {int(test_anomaly_flags.sum()):,} / {len(test_anomaly_flags):,} test flows as anomalous.")

    # 2. Supervised Classical ML Layer (RandomForest)
    print("\nTraining RandomForestClassifier...")
    rf_model = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        random_state=args.seed,
        n_jobs=-1,
    )
    rf_model.fit(X_train, y_train)
    rf_preds = rf_model.predict(X_test)
    rf_probs = rf_model.predict_proba(X_test)

    metrics_report: Dict[str, Dict] = {}
    metrics_report["RandomForest"] = summarize_metrics("Random Forest (ML)", y_test, rf_preds, class_names)
    save_confusion_matrix(
        y_test,
        rf_preds,
        class_names,
        os.path.join(args.out_dir, "cm_random_forest.png"),
        "Confusion Matrix - Random Forest IDS",
    )

    # 3. Optional Deep Learning Layer (PyTorch MLP) + Hybrid Probability Blend
    mlp_model = None
    final_preds = rf_preds
    final_conf = rf_probs.max(axis=1)
    hybrid_mode = "RF + IsolationForest"

    if args.train_mlp:
        print("\nTraining PyTorch MLP (DL)...")
        mlp_model, mlp_preds, mlp_probs = train_mlp(
            X_train,
            y_train,
            X_test,
            num_classes=num_classes,
            epochs=args.epochs,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        if mlp_preds is not None and mlp_probs is not None:
            metrics_report["PyTorch_MLP"] = summarize_metrics("PyTorch MLP (DL)", y_test, mlp_preds, class_names)
            save_confusion_matrix(
                y_test,
                mlp_preds,
                class_names,
                os.path.join(args.out_dir, "cm_pytorch_mlp.png"),
                "Confusion Matrix - PyTorch MLP IDS",
            )

            # Blend RF and MLP class probabilities (50/50) for a combined ML+DL decision
            blended_probs = 0.5 * rf_probs + 0.5 * mlp_probs
            final_preds = np.argmax(blended_probs, axis=1)
            final_conf = blended_probs.max(axis=1)
            hybrid_mode = "RF + PyTorch_MLP + IsolationForest"
            metrics_report["Hybrid_RF_MLP"] = summarize_metrics(
                "Hybrid Ensemble (RF + MLP)", y_test, final_preds, class_names
            )
            save_confusion_matrix(
                y_test,
                final_preds,
                class_names,
                os.path.join(args.out_dir, "cm_hybrid_rf_mlp.png"),
                "Confusion Matrix - Hybrid (RF + MLP) IDS",
            )

    # Save trained bundle for IPS integration
    bundle_out = {
        "hybrid_mode": hybrid_mode,
        "feature_cols": prep_bundle["feature_cols"],
        "label_to_id": prep_bundle["label_to_id"],
        "id_to_label": id_to_label,
        "scaler": prep_bundle["scaler"],
        "iso_forest": iso_forest,
        "rf_model": rf_model,
        "mlp_state_dict": mlp_model.state_dict() if (mlp_model is not None and HAS_TORCH) else None,
        "num_classes": num_classes,
        "input_dim": X_train.shape[1],
    }
    bundle_path = os.path.join(args.out_dir, "hybrid_ids_model.joblib")
    joblib.dump(bundle_out, bundle_path)

    metrics_path = os.path.join(args.out_dir, "evaluation_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "hybrid_mode": hybrid_mode,
                "anomaly_flagged_test_count": int(test_anomaly_flags.sum()),
                "mean_final_confidence": float(final_conf.mean()),
                "metrics": metrics_report,
            },
            f,
            indent=2,
        )

    print(f"\nSaved model bundle to '{bundle_path}'")
    print(f"Saved metrics report to '{metrics_path}'")
    print(f"Saved confusion matrix plot(s) to '{args.out_dir}'")


if __name__ == "__main__":
    main()