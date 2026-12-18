"""Standalone tests for the Corporate Partnership Alignment Engine.

Loads the safe JSON/NPZ model bundle. This file does NOT import train.py.
Run from the project root:
    python3 model/Corporate-Partnership-Alignment-Engine-ML-Algorithm-test.py
"""
import time
from pathlib import Path
import sys

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODEL_METADATA_PATH = Path(__file__).resolve().parent / ("corporate-partnership-alignment-engine-ml-algorithm-model.json")
MODEL_ARRAYS_PATH = Path(__file__).resolve().parent / ("corporate-partnership-alignment-engine-ml-algorithm-model.npz")
PREFIX = "corporate-partnership-alignment-engine-ml-algorithm-"
CONFIG = {
    "partnerships_csv": ROOT / "data" / (PREFIX + "synthetic-partnership-history.csv"),
    "p_company": "company_id",
    "p_uni": "university_id",
    "p_outcome": "synthetic_outcome_label",
}
from model.inference import MatchingModel


def print_recommendations(title, recommendations):
    print(f"\n{title}")
    if not recommendations:
        print("  No recommendations returned.")
        return False
    previous_score = float("inf")
    for rank, item in enumerate(recommendations, 1):
        score = float(item["score"])
        if not 0.0 <= score <= 1.0 or score > previous_score + 1e-8:
            raise AssertionError("Scores must be between 0 and 1 and sorted descending.")
        previous_score = score
        print(f"  {rank}. {item['university_name']} | ID={item['university_id']} | Score={score:.4f}")
        print(f"     Text={item['text_similarity']:.4f} | Skill coverage={item['skill_coverage']:.4f} | Graph={item['graph_score']:.4f}")
        print(f"     Shared skills: {item.get('shared_skills', [])}")
    print(f"  [PASS] {len(recommendations)} recommendations; scores valid and sorted.")
    return True


def main():
    if not MODEL_METADATA_PATH.exists() or not MODEL_ARRAYS_PATH.exists():
        print("Safe model bundle not found. Train the model first.")
        return 1

    model = MatchingModel.load_safe(MODEL_METADATA_PATH, MODEL_ARRAYS_PATH)

    print("=" * 76)
    print("CORPORATE PARTNERSHIP ALIGNMENT ENGINE - TESTS")
    print(f"Loaded model embedder: {model.meta['embedder']}")
    print(f"Companies: {len(model.cids)} | Universities: {len(model.uids)}")
    print("=" * 76)
    passed = failed = 0

    company_strength = model.score.max(axis=1)
    ordered = list(company_strength.argsort())
    chosen = [("LOWEST-SCORE COMPANY", int(ordered[0])),
              ("AVERAGE COMPANY", int(ordered[len(ordered) // 2])),
              ("BEST-SCORE COMPANY", int(ordered[-1]))]
    for label, index in chosen:
        company_id = model.cids[index]
        started = time.perf_counter()
        try:
            recs = model.recommend(company_id, k=5)
            print(f"\n{label}: {model.cnames[index]} (ID={company_id})")
            print(f"  Response time: {time.perf_counter() - started:.6f} seconds")
            print_recommendations("  Top recommendations", recs)
            passed += 1
        except Exception as exc:
            failed += 1
            print(f"[FAIL] {label}: {type(exc).__name__}: {exc}")

    custom_cases = [
        ("BEST-ALIGNED PROFILE", "AI and machine learning research, data science, software development and analytics", ["python", "machine learning", "data science", "statistics"]),
        ("AVERAGE PROFILE", "Corporate training and applied research collaboration for business analytics and programming", ["programming", "data analysis", "sql"]),
        ("UNRELATED SKILLS", "Specialized collaboration needs in unrelated fields", ["underwater basket weaving", "ancient manuscript restoration"]),
        ("MINIMAL VALID PROFILE", "University partnership for research and workforce training", []),
    ]
    for label, description, skills in custom_cases:
        started = time.perf_counter()
        try:
            result = model.recommend_custom(description=description, required_skills=skills, k=5)
            print(f"\nCUSTOM PROFILE: {label}")
            print(f"  Response time: {time.perf_counter() - started:.6f} seconds")
            print(f"  Skill mapping: {result['skill_mapping']}")
            print(f"  Unmapped skills: {result['unmapped_skills']}")
            print_recommendations("  Top recommendations", result["recommendations"])
            passed += 1
        except Exception as exc:
            failed += 1
            print(f"[FAIL] CUSTOM PROFILE: {label}: {type(exc).__name__}: {exc}")

    for description, skills, k, expected, label in [
        (None, None, 5, KeyError, "unknown company ID rejected"),
        ("", [], 5, ValueError, "empty custom profile rejected"),
    ]:
        try:
            if label.startswith("unknown"):
                model.recommend("__UNKNOWN_COMPANY_ID__", k=k)
            else:
                model.recommend_custom(description=description, required_skills=skills, k=k)
            raise AssertionError("Expected validation error was not raised")
        except expected:
            print(f"[PASS] {label}")
            passed += 1
        except Exception as exc:
            print(f"[FAIL] {label}: {exc}")
            failed += 1

    try:
        model.recommend(model.cids[0], k=0)
        raise AssertionError("k=0 should be rejected")
    except ValueError:
        print("[PASS] invalid k rejected")
        passed += 1
    except Exception as exc:
        print(f"[FAIL] invalid k check: {exc}")
        failed += 1

    partnership_path = CONFIG["partnerships_csv"]
    if partnership_path.exists():
        history = pd.read_csv(partnership_path)
        required = [CONFIG["p_company"], CONFIG["p_uni"]]
        missing = [column for column in required if column not in history.columns]
        if missing:
            print(f"[WARN] Partnership-history sanity check skipped; missing columns: {missing}")
        else:
            valid = history[CONFIG["p_company"]].astype(str).isin(set(model.cids)) & history[CONFIG["p_uni"]].astype(str).isin(set(model.uids))
            print(f"\nPartnership history rows: {len(history)}; rows referencing known IDs: {int(valid.sum())}")
            if CONFIG["p_outcome"] in history.columns:
                print("Note: outcome labels are synthetic, not real-world predictive accuracy.")
    else:
        print(f"\n[INFO] Partnership-history CSV not found; skipped: {partnership_path}")

    print("\n" + "=" * 76)
    print(f"TEST SUMMARY: {passed} passed, {failed} failed")
    print("These tests check code behavior and ranking consistency, not real-world partnership success.")
    print("=" * 76)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
