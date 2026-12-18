"""
EXPLAINABLE LEARNING PATH - MODEL TEST

Loads model/explainable-learning-path-model.pkl and runs five different learner payloads through
the full pipeline (BKT -> neural sequence network + LightGBM ensemble -> prerequisite layer ->
factor attribution -> natural-language explanations).
Everything is printed to the terminal; nothing is written to disk.

Run:  python model/explainable-learning-path-test.py
"""
import pickle
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import app as service  # noqa: E402  (same code path the REST API uses)

MODEL_FILE = ROOT / "model" / "explainable-learning-path-model.pkl"

PAYLOADS = [
    {
        "name": "1. Strong learner - finished Ordering Positive Decimals with a long correct streak",
        "history": [
            {"skill_id": 49, "responses": [0, 1, 1, 0, 1, 1, 1, 1],
             "attempts": [1, 1, 1, 2, 1, 1, 1, 1], "hints": [0, 0, 0, 1, 0, 0, 0, 0],
             "response_times_sec": [14, 11, 9, 20, 8, 10, 7, 9]},
        ],
    },
    {
        "name": "2. Struggling learner - Addition/Subtraction of Integers, many hints and wrong answers",
        "history": [
            {"skill_id": 51, "responses": [1, 0, 1, 1, 0, 1, 1, 1],
             "attempts": [1, 3, 1, 1, 2, 1, 1, 1], "hints": [0, 2, 0, 0, 1, 0, 0, 0],
             "response_times_sec": [22, 48, 25, 18, 40, 20, 19, 17]},
            {"skill_id": 277, "responses": [0, 0, 1, 0, 0, 1, 0, 0, 1, 0],
             "attempts": [3, 4, 2, 5, 3, 2, 4, 3, 2, 6], "hints": [3, 3, 1, 3, 2, 1, 3, 3, 0, 3],
             "response_times_sec": [75, 90, 40, 120, 85, 33, 100, 70, 38, 140]},
        ],
    },
    {
        "name": "3. Multi-topic history - decimals then fractions, now on Addition/Subtraction of Fractions",
        "history": [
            {"skill_id": 278, "responses": [1, 1, 0, 1, 1, 1],
             "attempts": [1, 1, 2, 1, 1, 1], "hints": [0, 0, 1, 0, 0, 0],
             "response_times_sec": [18, 15, 30, 14, 12, 13]},
            {"skill_id": 280, "responses": [1, 0, 1, 1, 1, 1, 1],
             "attempts": [1, 2, 1, 1, 1, 1, 1], "hints": [0, 1, 0, 0, 0, 0, 0],
             "response_times_sec": [26, 44, 21, 19, 17, 18, 15]},
        ],
    },
    {
        "name": "4. New learner - one short Scatter Plot session, optional fields omitted (defaults used)",
        "history": [
            {"skill_id": 8, "responses": [1, 1, 1]},
        ],
    },
    {
        "name": "5. Long mixed history - weak on Absolute Value, strong earlier on Ordering Integers",
        "history": [
            {"skill_id": 49, "responses": [1, 1, 1, 1, 1],
             "attempts": [1, 1, 1, 1, 1], "hints": [0, 0, 0, 0, 0],
             "response_times_sec": [9, 8, 8, 7, 9]},
            {"skill_id": 51, "responses": [1, 1, 0, 1, 1, 1],
             "attempts": [1, 1, 2, 1, 1, 1], "hints": [0, 0, 1, 0, 0, 0],
             "response_times_sec": [12, 10, 25, 11, 9, 10]},
            {"skill_id": 85, "responses": [0, 1, 0, 0, 1, 0, 0, 1, 0],
             "attempts": [2, 1, 3, 2, 1, 4, 2, 1, 3], "hints": [1, 0, 2, 2, 0, 3, 1, 0, 2],
             "response_times_sec": [45, 30, 60, 55, 28, 80, 50, 31, 66]},
        ],
    },
]


def wrap(text, indent="    "):
    return textwrap.fill(text, width=100, initial_indent=indent, subsequent_indent=indent)


def main():
    if not MODEL_FILE.exists():
        raise SystemExit(f"Model not found: {MODEL_FILE}\nRun model/explainable-learning-path-train.py first.")
    with open(MODEL_FILE, "rb") as fh:
        bundle = pickle.load(fh)

    m = bundle["metrics"]
    print("=" * 100)
    print("EXPLAINABLE LEARNING PATH - PICKLE TEST")
    print("=" * 100)
    print(f"Loaded {MODEL_FILE.name}: neural sequence net ({bundle['ensemble_weight']:.0%}) + "
          f"{bundle['model_name']} ({1 - bundle['ensemble_weight']:.0%}) | {len(bundle['classes'])} recommendable topics "
          f"| {len(bundle['skill_index'])} tracked skills | "
          f"{sum(len(v) for v in bundle['prerequisites'].values())} inferred prerequisite links")
    print(f"Stored held-out results: top-1 {m['top1']:.3f} | top-3 {m['top3']:.3f} | "
          f"BKT AUC {m['bkt_auc']:.3f} | unseen-class top-1 {m['unseen_class_top1']:.3f}")

    passed = 0
    for case in PAYLOADS:
        print("\n" + "-" * 100)
        print(case["name"])
        print("-" * 100)
        request = service.RecommendRequest(history=case["history"])      # same validation as the API
        result = service.recommend(bundle, [e.to_dict() for e in request.history])
        trail = " -> ".join(f"{bundle['skill_names'][e['skill_id']]} ({len(e['responses'])} answers, "
                            f"{sum(e['responses'])} correct)" for e in case["history"])
        print(f"  Input history : {trail}")
        print(f"  Current topic : {result['current_topic']}")
        print(f"  Mastery       : {result['mastery_probability']:.3f} ({result['mastery_level']})")
        print(f"  Recommended   : {result['recommended_topic']}  [{result['recommendation_type']}]")
        print(f"  Confidence    : {result['confidence']:.3f}")
        print(f"  P(first answer correct on recommended topic): "
              f"{result['predicted_first_answer_correct_probability']:.3f}")
        for alt in result["alternatives"]:
            print(f"  Alternative   : {alt['topic']} ({alt['confidence']:.3f})")
        for blocked in result["filtered_by_prerequisites"]:
            miss = ", ".join(f"{u['topic']} (mastery {u['mastery']:.2f}"
                             f"{'' if u['practice_recorded'] else ', no practice recorded'})"
                             for u in blocked["missing_prerequisites"])
            print(f"  Filtered out  : {blocked['topic']} (p={blocked['model_probability']:.3f}) needs {miss}")
        expl = result["explanation"]
        print(f"  Decision drivers for '{expl['explained_topic']}' (effect on model probability):")
        for d in expl["drivers"]:
            print(f"    {d['label']:40s} {d['effect_percentage_points']:+6.1f} pp  [{d['direction']}]")
        print("  Student explanation:")
        print(wrap(result["explanation"]["student"]))
        print("  Educator explanation:")
        for line in result["explanation"]["educator"]:
            print(wrap(line if line.startswith("  ") else "- " + line, indent="    " if not line.startswith("  ") else "      "))

        checks = {
            "probabilities in [0,1]": 0 <= result["mastery_probability"] <= 1 and 0 <= result["confidence"] <= 1,
            "recommendation differs from current topic or is a deliberate 'continue_current'":
                result["recommended_skill_id"] != result["current_skill_id"]
                or result["recommendation_type"] == "continue_current",
            "explanation present": len(result["explanation"]["student"]) > 40,
            "all 5 factors attributed": len(result["explanation"]["drivers"]) == 5,
            "explanation names a reason": ("Main reason:" in result["explanation"]["student"]
                                           or "No single factor" in result["explanation"]["student"]),
            "no template placeholders / nan": not any(tok in result["explanation"]["student"]
                                                      for tok in ("{", "}", "nan", "None")),
            "quoted accuracy matches input":
                f"{sum(case['history'][-1]['responses'])} of {len(case['history'][-1]['responses'])}"
                in result["explanation"]["student"],
        }
        ok = all(checks.values())
        passed += ok
        print("  Checks        : " + ("PASS" if ok else "FAIL " + str([k for k, v in checks.items() if not v])))

    print("\n" + "=" * 100)
    print(f"SUMMARY: {passed}/{len(PAYLOADS)} payloads passed")
    print("=" * 100)


if __name__ == "__main__":
    main()
