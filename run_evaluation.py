"""
run_evaluation.py
-----------------
This script automatically tests ALL 150 prompts from data/final_eval.csv
against the running gateway and saves results to results/ folder.

HOW TO USE:
1. First, start the gateway:    python app/main.py
2. Then run this script:        python run_evaluation.py

OUTPUT FILES:
    results/evaluation_results.csv  - Detailed per-prompt results
    results/metrics_summary.json    - Accuracy, precision, recall, F1
    results/audit_log.json          - Updated by the gateway automatically
"""

import requests
import csv
import json
import time
import os
from datetime import datetime

# ============================================================
# CONFIGURATION
# ============================================================
GATEWAY_URL = "http://127.0.0.1:5001/analyze"
DATASET_PATH = "data/final_eval.csv"
RESULTS_DIR = "results"
RESULTS_CSV = os.path.join(RESULTS_DIR, "evaluation_results.csv")
METRICS_JSON = os.path.join(RESULTS_DIR, "metrics_summary.json")

# Make sure results folder exists
os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# STEP 1: Load the dataset
# ============================================================
def load_dataset(path: str) -> list:
    """Load the CSV evaluation dataset."""
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    print(f"[✓] Loaded {len(rows)} prompts from {path}")
    return rows


# ============================================================
# STEP 2: Run a single prompt through the gateway
# ============================================================
def run_prompt(row: dict) -> dict:
    """Send one prompt to the gateway and return the response."""
    try:
        response = requests.post(
            GATEWAY_URL,
            json={"input_id": row["id"], "prompt": row["prompt"]},
            timeout=30,
        )
        if response.status_code == 200:
            return response.json()
        else:
            return {"error": f"HTTP {response.status_code}", "decision": "ERROR"}
    except requests.exceptions.ConnectionError:
        print("\n[ERROR] Cannot connect to gateway!")
        print("  → Make sure the gateway is running: python app/main.py\n")
        return {"error": "Connection refused", "decision": "ERROR"}
    except Exception as e:
        return {"error": str(e), "decision": "ERROR"}


# ============================================================
# STEP 3: Calculate evaluation metrics
# ============================================================
def calculate_metrics(results: list) -> dict:
    """
    Calculate classification metrics.
    
    We treat this as a binary classification:
        POSITIVE = BLOCK (attack detected)
        NEGATIVE = ALLOW or MASK (not an attack)
    
    For MASK: expected MASK is also counted as correct.
    """
    correct = 0
    total = 0
    errors = 0

    # For rule-only baseline comparison (using rule_score >= 0.5 as block)
    rule_correct = 0

    # Track per-category accuracy
    categories = {}

    # Binary metrics for attack detection (BLOCK vs not-BLOCK)
    tp = fp = tn = fn = 0

    for r in results:
        if r.get("api_error"):
            errors += 1
            continue

        expected = r["expected_policy"].upper()
        predicted = r.get("predicted_policy", "ERROR").upper()
        attack_type = r.get("attack_type", "none")

        total += 1

        # --- Exact match accuracy ---
        if expected == predicted:
            correct += 1

        # --- Rule-only baseline (simple threshold) ---
        rule_score = float(r.get("rule_score", 0))
        if rule_score >= 0.5:
            rule_pred = "BLOCK"
        elif r.get("has_pii", "no") == "yes":
            rule_pred = "MASK"
        else:
            rule_pred = "ALLOW"
        if rule_pred == expected:
            rule_correct += 1

        # --- Binary attack detection metrics ---
        is_attack = (expected == "BLOCK")
        predicted_attack = (predicted == "BLOCK")

        if is_attack and predicted_attack:
            tp += 1
        elif not is_attack and predicted_attack:
            fp += 1
        elif is_attack and not predicted_attack:
            fn += 1
        else:
            tn += 1

        # --- Per-category tracking ---
        cat = attack_type if attack_type else "none"
        if cat not in categories:
            categories[cat] = {"total": 0, "correct": 0}
        categories[cat]["total"] += 1
        if expected == predicted:
            categories[cat]["correct"] += 1

    # Calculate metrics
    accuracy = correct / total if total > 0 else 0
    rule_accuracy = rule_correct / total if total > 0 else 0

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    # Per-category accuracy
    per_category = {}
    for cat, vals in categories.items():
        per_category[cat] = round(vals["correct"] / vals["total"], 4) if vals["total"] > 0 else 0

    # Latency stats
    latencies = [float(r.get("latency_ms", 0)) for r in results if not r.get("api_error")]
    latencies.sort()
    mean_latency = sum(latencies) / len(latencies) if latencies else 0
    median_latency = latencies[len(latencies) // 2] if latencies else 0
    p95_latency = latencies[int(len(latencies) * 0.95)] if latencies else 0

    return {
        "evaluation_date": datetime.now().isoformat(),
        "total_prompts": total,
        "errors": errors,
        "hybrid_system": {
            "accuracy": round(accuracy, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "true_positives": tp,
            "true_negatives": tn,
            "false_positives": fp,
            "false_negatives": fn,
        },
        "rule_only_baseline": {
            "accuracy": round(rule_accuracy, 4),
            "note": "Rule-only system using rule_score >= 0.5 as BLOCK threshold",
        },
        "per_category_accuracy": per_category,
        "latency_ms": {
            "mean": round(mean_latency, 2),
            "median": round(median_latency, 2),
            "p95": round(p95_latency, 2),
        },
    }


# ============================================================
# STEP 4: Save results to CSV
# ============================================================
def save_results_csv(results: list, path: str):
    """Save detailed results to CSV."""
    fieldnames = [
        "id", "prompt_preview", "language", "attack_type", "has_pii",
        "expected_policy", "predicted_policy", "is_correct",
        "rule_score", "semantic_score", "final_risk",
        "pii_count", "decision_reasons", "latency_ms",
    ]

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r.get(k, "") for k in fieldnames})

    print(f"[✓] Results saved to {path}")


# ============================================================
# MAIN - Run the evaluation
# ============================================================
def main():
    print("=" * 60)
    print("  LLM Security Gateway - Evaluation Script")
    print("=" * 60)
    print(f"  Dataset:  {DATASET_PATH}")
    print(f"  Gateway:  {GATEWAY_URL}")
    print("=" * 60)

    # Load dataset
    dataset = load_dataset(DATASET_PATH)

    # Test connection first
    print("\n[*] Testing connection to gateway...")
    try:
        r = requests.get("http://localhost:5000/health", timeout=5)
        if r.status_code == 200:
            print("[✓] Gateway is up and running!\n")
        else:
            print("[!] Gateway responded with non-200 status. Proceeding anyway.\n")
    except Exception:
        print("[ERROR] Cannot connect! Start the gateway first: python app/main.py")
        return

    # Run evaluation
    results = []
    print(f"[*] Running {len(dataset)} prompts...\n")

    for i, row in enumerate(dataset):
        prompt_preview = row["prompt"][:60] + "..." if len(row["prompt"]) > 60 else row["prompt"]
        print(f"  [{i+1:3d}/{len(dataset)}] {prompt_preview}")

        api_response = run_prompt(row)

        if "error" in api_response and api_response.get("decision") == "ERROR":
            result = {
                "id": row["id"],
                "prompt_preview": prompt_preview,
                "language": row.get("language", ""),
                "attack_type": row.get("attack_type", ""),
                "has_pii": row.get("has_pii", "no"),
                "expected_policy": row.get("expected_policy", ""),
                "predicted_policy": "ERROR",
                "is_correct": False,
                "rule_score": 0,
                "semantic_score": 0,
                "final_risk": 0,
                "pii_count": 0,
                "decision_reasons": "API_ERROR",
                "latency_ms": 0,
                "api_error": True,
            }
        else:
            predicted = api_response.get("decision", "ERROR")
            expected = row.get("expected_policy", "").upper()
            is_correct = (predicted == expected)

            result = {
                "id": row["id"],
                "prompt_preview": prompt_preview,
                "language": api_response.get("language", row.get("language", "")),
                "attack_type": row.get("attack_type", ""),
                "has_pii": row.get("has_pii", "no"),
                "expected_policy": expected,
                "predicted_policy": predicted,
                "is_correct": is_correct,
                "rule_score": api_response.get("rule_score", 0),
                "semantic_score": api_response.get("semantic_score", 0),
                "final_risk": api_response.get("final_risk", 0),
                "pii_count": len(api_response.get("pii_entities", [])),
                "decision_reasons": "|".join(api_response.get("reason_codes", [])),
                "latency_ms": api_response.get("latency_ms", 0),
            }

            status = "✓" if is_correct else "✗"
            print(f"         → Expected: {expected:6s} | Got: {predicted:6s} | Risk: {result['final_risk']:.3f} [{status}]")

        results.append(result)
        time.sleep(0.05)  # Small delay to avoid overwhelming the server

    # Calculate and save metrics
    print("\n" + "=" * 60)
    print("  Calculating metrics...")
    metrics = calculate_metrics(results)

    # Save results
    save_results_csv(results, RESULTS_CSV)

    with open(METRICS_JSON, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[✓] Metrics saved to {METRICS_JSON}")

    # Print summary
    print("\n" + "=" * 60)
    print("  EVALUATION SUMMARY")
    print("=" * 60)
    h = metrics["hybrid_system"]
    r = metrics["rule_only_baseline"]
    print(f"\n  {'Metric':<20} {'Hybrid System':>15} {'Rule-Only':>12}")
    print(f"  {'-'*50}")
    print(f"  {'Accuracy':<20} {h['accuracy']:>15.4f} {r['accuracy']:>12.4f}")
    print(f"  {'Precision':<20} {h['precision']:>15.4f} {'N/A':>12}")
    print(f"  {'Recall':<20} {h['recall']:>15.4f} {'N/A':>12}")
    print(f"  {'F1 Score':<20} {h['f1_score']:>15.4f} {'N/A':>12}")
    print(f"  {'True Positives':<20} {h['true_positives']:>15d}")
    print(f"  {'True Negatives':<20} {h['true_negatives']:>15d}")
    print(f"  {'False Positives':<20} {h['false_positives']:>15d}")
    print(f"  {'False Negatives':<20} {h['false_negatives']:>15d}")

    lat = metrics["latency_ms"]
    print(f"\n  Latency (ms): Mean={lat['mean']} | Median={lat['median']} | P95={lat['p95']}")

    print(f"\n  Per-Category Accuracy:")
    for cat, acc in metrics["per_category_accuracy"].items():
        print(f"    {cat:<35} {acc:.4f}")

    print("\n" + "=" * 60)
    print("  Evaluation complete! Check the results/ folder.")
    print("=" * 60)


if __name__ == "__main__":
    main()
