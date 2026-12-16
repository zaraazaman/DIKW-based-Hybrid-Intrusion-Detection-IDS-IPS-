import argparse
import hashlib
import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional, Set, Tuple

import joblib
import numpy as np
import pandas as pd

IPV4_RE = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")
GENESIS_HASH = "0" * 64

#Checks that ip is a string matching four dot-separated numbers where each number is between 0 and 255.
def is_valid_ipv4(ip: str) -> bool:
    if not isinstance(ip, str) or not IPV4_RE.match(ip.strip()):
        return False
    return all(0 <= int(part) <= 255 for part in ip.strip().split("."))

#converts a dictioanry into consisten json string
def canonical_json(obj: Dict) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))

#joins prev_hash with new line so calcaulte entry_hash of the nezxt line
def compute_entry_hash(prev_hash: str, record_without_hash: Dict) -> str:
    payload = prev_hash + canonical_json(record_without_hash)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class TamperEvidentAuditLogger:
    """SHA-256 hash-chained JSONL audit log for DIKW Wisdom accountability."""

    def __init__(self, log_path: str = os.path.join("logs", "audit_chain.jsonl")):
        self.log_path = log_path
        parent = os.path.dirname(self.log_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._last_hash = self._load_last_hash()

    def _load_last_hash(self) -> str:
        if not os.path.exists(self.log_path):
            return GENESIS_HASH
        last_hash = GENESIS_HASH
        with open(self.log_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                last_hash = entry.get("entry_hash", GENESIS_HASH)
        return last_hash

    def append_event(self, event_type: str, payload: Dict) -> Dict:
        self._last_hash = self._load_last_hash()
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "event_type": event_type,
            "payload": payload,
            "prev_hash": self._last_hash,
        }
        entry_hash = compute_entry_hash(self._last_hash, record)
        full_record = dict(record)
        full_record["entry_hash"] = entry_hash

        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(canonical_json(full_record) + "\n")
            f.flush()
            os.fsync(f.fileno())

        self._last_hash = entry_hash
        return full_record

    @staticmethod
    def verify_log(log_path: str) -> Tuple[bool, str]:
        if not os.path.exists(log_path):
            return False, f"Audit log not found: {log_path}"

        expected_prev = GENESIS_HASH
        count = 0
        with open(log_path, "r", encoding="utf-8") as f:
            for idx, raw in enumerate(f, start=1):
                line = raw.strip()
                if not line:
                    continue
                count += 1
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError as exc:
                    return False, f"Line {idx}: Corrupt JSON ({exc})"

                prev_hash = entry.get("prev_hash")
                stored_hash = entry.get("entry_hash")
                if prev_hash != expected_prev:
                    return False, f"Line {idx}: Hash chain broken (prev_hash mismatch)"

                without_hash = {k: v for k, v in entry.items() if k != "entry_hash"}
                recomputed = compute_entry_hash(prev_hash, without_hash)
                if recomputed != stored_hash:
                    return False, f"Line {idx}: Content tampered with (entry_hash mismatch)"

                expected_prev = stored_hash

        return True, f"VERIFIED OK: {count} hash-chained records intact."


class HybridIDSPredictor:
    """Loads saved Random Forest + IsolationForest bundle and scores feature rows."""

    def __init__(self, bundle_path: str = os.path.join("artifacts", "hybrid_ids_model.joblib")):
        self.bundle = joblib.load(bundle_path)
        self.feature_cols: List[str] = self.bundle["feature_cols"]
        self.id_to_label: Dict[int, str] = self.bundle["id_to_label"]
        self.rf_model = self.bundle["rf_model"]
        self.iso_forest = self.bundle["iso_forest"]

    def predict_row(self, scaled_row: np.ndarray) -> Tuple[str, float, bool]:
        x_2d = np.asarray(scaled_row, dtype=np.float32).reshape(1, -1)
        pred_id = int(self.rf_model.predict(x_2d)[0])
        probs = self.rf_model.predict_proba(x_2d)[0]
        confidence = float(np.max(probs))
        label = self.id_to_label.get(pred_id, str(pred_id))
        anomaly_flag = bool(self.iso_forest.predict(x_2d)[0] == -1)
        return label, confidence, anomaly_flag


class AutomatedIPS:
    """Enforces safe iptables rules when high-confidence attacks are detected."""

    def __init__(
        self,
        logger: TamperEvidentAuditLogger,
        allowlist: Optional[Set[str]] = None,
        confidence_threshold: float = 0.80,
        dry_run: bool = True,
    ):
        self.logger = logger
        self.allowlist = allowlist or {"127.0.0.1"}
        self.confidence_threshold = confidence_threshold
        self.dry_run = dry_run
        self.blocked_ips: Set[str] = set()

    def _run(self, cmd: List[str]) -> Tuple[bool, str]:
        if self.dry_run:
            return True, f"[DRY-RUN] {' '.join(cmd)}"
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode == 0:
                return True, proc.stdout.strip() or "OK"
            return False, proc.stderr.strip() or f"Exit {proc.returncode}"
        except FileNotFoundError:
            return False, f"Executable not found: {cmd[0]}"

    def ensure_safe_baseline(self) -> None:
        baseline_pairs = [
            (
                ["iptables", "-C", "INPUT", "-i", "lo", "-j", "ACCEPT"],
                ["iptables", "-I", "INPUT", "1", "-i", "lo", "-j", "ACCEPT"],
            ),
            (
                [
                    "iptables",
                    "-C",
                    "INPUT",
                    "-m",
                    "conntrack",
                    "--ctstate",
                    "ESTABLISHED,RELATED",
                    "-j",
                    "ACCEPT",
                ],
                [
                    "iptables",
                    "-I",
                    "INPUT",
                    "2",
                    "-m",
                    "conntrack",
                    "--ctstate",
                    "ESTABLISHED,RELATED",
                    "-j",
                    "ACCEPT",
                ],
            ),
        ]
        for check_cmd, insert_cmd in baseline_pairs:
            exists, _ = self._run(check_cmd)
            if not exists:
                ok, info = self._run(insert_cmd)
                self.logger.append_event(
                    "BASELINE_RULE",
                    {"cmd": " ".join(insert_cmd), "success": ok, "info": info},
                )

    def evaluate_and_act(
        self,
        src_ip: str,
        label: str,
        confidence: float,
        anomaly_flag: bool,
    ) -> str:
        is_attack = label.upper() != "BENIGN"
        should_block = is_attack and (
            confidence >= self.confidence_threshold or (anomaly_flag and confidence >= 0.60)
        )

        if not should_block:
            self.logger.append_event(
                "FLOW_OBSERVED",
                {
                    "src_ip": src_ip,
                    "predicted_class": label,
                    "confidence": round(confidence, 4),
                    "anomaly_flag": anomaly_flag,
                    "action": "ALLOW_OR_MONITOR",
                },
            )
            return "ALLOW_OR_MONITOR"

        if not is_valid_ipv4(src_ip):
            self.logger.append_event(
                "BLOCK_SKIPPED_INVALID_IP",
                {
                    "src_ip": src_ip,
                    "predicted_class": label,
                    "confidence": round(confidence, 4),
                },
            )
            return "SKIPPED_INVALID_IP"

        if src_ip in self.allowlist:
            self.logger.append_event(
                "BLOCK_SKIPPED_ALLOWLIST",
                {
                    "src_ip": src_ip,
                    "predicted_class": label,
                    "confidence": round(confidence, 4),
                },
            )
            return "SKIPPED_ALLOWLIST"

        if src_ip in self.blocked_ips:
            return "ALREADY_BLOCKED"

        cmd = [
            "iptables",
            "-I",
            "INPUT",
            "3",
            "-s",
            src_ip,
            "-m",
            "comment",
            "--comment",
            f"DIKW_IPS:{label}",
            "-j",
            "DROP",
        ]
        ok, info = self._run(cmd)
        if ok:
            self.blocked_ips.add(src_ip)

        self.logger.append_event(
            "IPS_DROP_ACTION",
            {
                "src_ip": src_ip,
                "predicted_class": label,
                "confidence": round(confidence, 4),
                "anomaly_flag": anomaly_flag,
                "cmd": " ".join(cmd),
                "success": ok,
                "info": info,
            },
        )
        return "DROPPED" if ok else "DROP_FAILED"


def main() -> None:
    parser = argparse.ArgumentParser(description="DIKW Automated IPS + Hash-Chained Audit Logger")
    parser.add_argument("--model-bundle", default=os.path.join("artifacts", "hybrid_ids_model.joblib"))
    parser.add_argument("--data-dir", default=os.path.join("data", "processed"))
    parser.add_argument("--log-path", default=os.path.join("logs", "audit_chain.jsonl"))
    parser.add_argument("--samples", type=int, default=15, help="Number of test flows to replay")
    parser.add_argument("--threshold", type=float, default=0.80, help="Confidence threshold for DROP")
    parser.add_argument("--allowlist", nargs="*", default=["127.0.0.1", "192.168.56.1"])
    parser.add_argument("--live", action="store_true", help="Execute real iptables commands (Linux/Kali + sudo)")
    parser.add_argument("--verify-log", action="store_true", help="Verify hash chain integrity and exit")
    args = parser.parse_args()

    logger = TamperEvidentAuditLogger(log_path=args.log_path)

    if args.verify_log:
        ok, msg = TamperEvidentAuditLogger.verify_log(args.log_path)
        print(msg)
        logger.append_event("LOG_INTEGRITY_CHECK", {"verified": ok, "message": msg})
        raise SystemExit(0 if ok else 1)

    predictor = HybridIDSPredictor(bundle_path=args.model_bundle)
    ips = AutomatedIPS(
        logger=logger,
        allowlist=set(args.allowlist),
        confidence_threshold=args.threshold,
        dry_run=not args.live,
    )
    ips.ensure_safe_baseline()

    X_test = np.load(os.path.join(args.data_dir, "X_test.npy"))
    y_test = np.load(os.path.join(args.data_dir, "y_test.npy"))

    n = min(args.samples, len(X_test))
    for i in range(n):
        label, conf, anom = predictor.predict_row(X_test[i])
        # Assign synthetic test source IPs for replay demonstration; replace with real flow src IPs in live mode
        sim_ip = "192.168.56.10" if label == "BENIGN" else f"192.168.56.{101 + (i % 40)}"
        outcome = ips.evaluate_and_act(sim_ip, label, conf, anom)
        actual_label = predictor.id_to_label.get(int(y_test[i]), str(y_test[i]))
        print(
            f"[{i+1:02d}] Actual={actual_label:<14} | Pred={label:<14} "
            f"| Conf={conf:.3f} | Anom={str(anom):<5} | IP={sim_ip:<15} -> {outcome}"
        )

    ok, msg = TamperEvidentAuditLogger.verify_log(args.log_path)
    print(f"\nAudit chain status: {msg}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()