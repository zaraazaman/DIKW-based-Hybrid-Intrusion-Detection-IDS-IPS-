# DIKW Hybrid IDS/IPS & Tamper-Evident Audit Pipeline

An end-to-end network Intrusion Detection and Prevention System (IDS/IPS) organized around the **DIKW (Data, Information, Knowledge, Wisdom)** hierarchy for CIC-IDS2017 flow data[cite: 1, 2, 3]. It cleans and balances flow datasets, trains supervised and anomaly-detection models, enforces `iptables` `DROP` rules on high-confidence attack sources, and records every action in a tamper-evident SHA-256 hash-chained log[cite: 1, 2, 3].

## DIKW Architecture

* **Data (`src/feature_pipeline.py`):** Loads CSV flow files with encoding fallbacks, removes invalid/infinite/missing numeric rows (and optional duplicates), normalizes attack labels (`BENIGN`, `DoS/DDoS`, `Web Attack`, `Brute-Force`, `PortScan`, `Bot`, `Infiltration`, `Heartbleed`), performs stratified train/test splitting, and applies leak-free training-set class balancing (`cap_and_upsample`, `undersample_cap`, or `none`)[cite: 1].
* **Information (`src/feature_pipeline.py` & `src/training.py`):** Fits `StandardScaler` on balanced training data, saves `preprocessor_bundle.joblib` and processed `.npy` arrays, and trains an unsupervised `IsolationForest` on `BENIGN` flows to flag anomalous traffic patterns[cite: 1, 2].
* **Knowledge (`src/training.py`):** Trains a multi-class `RandomForestClassifier` and an optional PyTorch `IDSNet` feed-forward MLP (`BatchNorm1d`, `ReLU`, `Dropout`, `CrossEntropyLoss`, `AdamW`), evaluates Weighted and Macro precision/recall/F1 metrics, generates confusion matrix plots, and saves `hybrid_ids_model.joblib` and `evaluation_metrics.json`.
* **Wisdom (`src/ips_and_audit.py`):** Scores flow features with `HybridIDSPredictor`, applies safe `iptables` baseline rules (`lo` and `ESTABLISHED,RELATED`), blocks qualifying non-allowlisted attack source IPs with `iptables` `DROP` rules when `--live` is enabled, and writes SHA-256 hash-chained JSONL records (`audit_chain.jsonl`) with integrity verification (`--verify-log`).

## Project Structure

* `src/feature_pipeline.py` — Data cleaning, label normalization, train/test split, training-set balancing, and feature scaling[cite: 1].
* `src/training.py` — `IsolationForest`, `RandomForestClassifier`, optional PyTorch `IDSNet` MLP + 50/50 probability blending, metrics, and confusion matrices[cite: 2].
* `src/ips_and_audit.py` — `HybridIDSPredictor`, `AutomatedIPS` (`iptables` enforcement & allowlist guards), and `TamperEvidentAuditLogger` (SHA-256 hash chain & verification).
* `data/raw/` — Raw CIC-IDS2017 CSV files (ignored in Git)[cite: 1].
* `data/processed/` — Generated `X_train.npy`, `X_test.npy`, `y_train.npy`, `y_test.npy`, and `preprocessor_bundle.joblib` (ignored in Git)[cite: 1].
* `artifacts/` — Saved model bundles (`hybrid_ids_model.joblib` / compatible bundles), `evaluation_metrics.json`, and confusion matrix images[cite: 2, 3].
* `logs/` — Hash-chained audit logs such as `audit_chain.jsonl`[cite: 3].

## Workflow & Usage

### 1. Preprocess Dataset (`Data` & `Information`)

```bash
python src/feature_pipeline.py --raw-dir data/raw --out-dir data/processed --drop-duplicates
```[cite: 1]

### 2. Train Models (`Information` & `Knowledge`)

Train Random Forest and Isolation Forest (with optional PyTorch MLP via `--train-mlp`):

```bash
python src/training.py --data-dir data/processed --out-dir artifacts --train-mlp --epochs 10
```[cite: 2]

### 3. Run IPS & Verify Audit Log (`Wisdom`)

Dry-run replay on test samples (no live `iptables` changes):

```bash
python src/ips_and_audit.py --samples 15
```[cite: 3]

Live `iptables` enforcement on Linux/Kali (requires `sudo` and proper `--allowlist` entries):

```bash
sudo .venv/bin/python src/ips_and_audit.py \
  --model-bundle artifacts/ips_rf_iso_bundle.joblib \
  --samples 10 \
  --allowlist 127.0.0.1 192.168.105.128 192.168.105.1 \
  --live
```

### 2. Verify hash-chain integrity:

```
.venv/bin/python src/ips_and_audit.py --verify-log --log-path logs/audit_chain.jsonl
```

Flush test iptables rules after live testing:

```
sudo iptables -F
```

### Safety & Operational Notes
- Always include loopback (127.0.0.1), host/VM management, and gateway addresses in --allowlist before running --live so active sessions are not blocked[cite: 3].

- AutomatedIPS inserts safe INPUT baseline rules for lo and ESTABLISHED,RELATED connections before adding DROP rules[cite: 3].

- Because class counts in network intrusion datasets are imbalanced, inspect both Weighted F1-Score (overall traffic volume) and Macro F1-Score (equal weight across all classes) when comparing models[cite: 2].
