"""Deterministic regression and safety tests; uses no fitted model or student records."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "model"))
import app
import evaluation_tools as evals


class TestBKTAndFeatures(unittest.TestCase):
    def test_bkt_golden_correct_and_incorrect(self):
        params = {"p_init": 0.3, "p_learn": 0.15, "p_slip": 0.1, "p_guess": 0.2}
        self.assertAlmostEqual(app.bkt_step(0.3, 1, params), 0.7097560975609756, places=12)
        self.assertAlmostEqual(app.bkt_step(0.3, 0, params), 0.19322033898305086, places=12)
        self.assertAlmostEqual(app.bkt_p_correct(0.3, params), 0.41, places=12)

    def test_bkt_rejects_invalid_probabilities(self):
        with self.assertRaises(ValueError):
            app.bkt_step(0.3, 1, {"p_learn": 1.2, "p_slip": 0.1, "p_guess": 0.2})

    def test_golden_missingness_and_step_vector(self):
        state = app.LearnerState({1: {"p_init": 0.3, "p_learn": 0.15, "p_slip": 0.1, "p_guess": 0.2}}, {1: 0})
        f = state.update(1, [1, 1, 1], [1, 1, 1], [0, 0, 0], [10, 10, 10],
                         {"attempts": True, "hints": True, "response_times_sec": True})
        self.assertEqual(f["cur_n_responses"], 3.0)
        self.assertAlmostEqual(f["cur_accuracy"], 1.0)
        self.assertTrue(f["attempts_missing"] and f["hints_missing"] and f["response_times_missing"])
        self.assertEqual(len(app.step_vector(f)), app.sequencer.STEP_CHANNELS)
        self.assertAlmostEqual(app.step_vector(f)[0], 0.03)

    def test_training_time_nan_measurements_are_imputed_and_marked(self):
        state = app.LearnerState({}, {1: 0})
        f = state.update(1, [1, 0], [1.0, float("nan")], [float("nan"), 0.0],
                         [float("nan"), 15.0])
        self.assertTrue(f["attempts_missing"] and f["hints_missing"] and f["response_times_missing"])
        self.assertTrue(np.isfinite([f["cur_avg_attempts"], f["cur_avg_hints"], f["cur_log_median_time"]]).all())


class TestPredictionSafety(unittest.TestCase):
    def test_probability_class_reordering_is_explicit(self):
        aligned = app.align_probabilities(np.array([[0.8, 0.2]]), np.array([1, 0]), 2)
        np.testing.assert_allclose(aligned, [[0.2, 0.8]])
        with self.assertRaises(ValueError):
            app.align_probabilities(np.array([[0.8, 0.2]]), np.array([1, 1]), 2)
        with self.assertRaises(ValueError):
            app.align_probabilities(np.array([[np.nan, 0.2]]), np.array([0, 1]), 2)
        with self.assertRaises(ValueError):
            app.align_probabilities(np.array([[1.2, 0.2]]), np.array([0, 1]), 2)

    def test_inferred_prerequisites_never_block(self):
        state = app.LearnerState({}, {1: 0, 2: 1})
        state.update(1, [0], [1], [0], [10])
        bundle = {"prerequisites": {2: [{"skill_id": 1, "verified": False}]}}
        self.assertEqual(app.unmet_prerequisites(bundle, state, 2), [])
        bundle["prerequisites"][2][0]["verified"] = True
        self.assertEqual(len(app.unmet_prerequisites(bundle, state, 2)), 1)

    def test_abstention_has_consistent_schema(self):
        r = app.abstention("insufficient_evidence", "No history.", "Provide a learning activity.")
        self.assertFalse(r["recommendation_available"])
        self.assertIsNone(r["recommended_skill_id"])
        self.assertEqual(r["status"], "insufficient_evidence")
        self.assertTrue(r["next_action"])

    def test_manifest_detects_artifact_tampering_before_load(self):
        with tempfile.TemporaryDirectory() as d:
            model = Path(d) / "model.pkl"
            manifest = Path(d) / "manifest.json"
            model.write_bytes(b"fixture artifact")
            digest = hashlib.sha256(model.read_bytes()).hexdigest()
            manifest.write_text(json.dumps({"model_name": "explainable-learning-path", "model_version": app.APP_VERSION,
                                            "application_version": app.APP_VERSION, "format": "pickle",
                                            "feature_columns": app.FEATURE_COLUMNS, "sha256": digest,
                                            "dataset_version": "a" * 64,
                                            "training_code_version": "unknown_for_existing_artifact",
                                            "created_at": "test fixture"}), encoding="utf-8")
            app.verify_model_artifact(model, manifest)
            model.write_bytes(b"tampered artifact")
            with self.assertRaises(RuntimeError):
                app.verify_model_artifact(model, manifest)

    def test_missing_artifact_and_malformed_manifest_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            model, manifest = root / "model.pkl", root / "manifest.json"
            manifest.write_text("not-json", encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                app.verify_model_artifact(model, manifest)
            model.write_bytes(b"artifact")
            with self.assertRaises(ValueError):
                app.verify_model_artifact(model, manifest)

    def test_api_empty_unknown_and_malformed_inputs(self):
        app.load_bundle()
        self.assertEqual(app.health()["status"], "ok")
        empty = app.recommend_endpoint(app.RecommendRequest(history=[]))
        self.assertEqual(empty["status"], "insufficient_evidence")
        unknown = app.recommend_endpoint(app.RecommendRequest(history=[{"skill_id": 999999,
                                                                          "responses": [1]}]))
        self.assertEqual(unknown["status"], "invalid_input")
        with self.assertRaises(ValueError):
            app.RecommendRequest.model_validate({"history": [{"skill_id": 1, "responses": [2]}]})

    def test_identical_input_is_reproducible(self):
        bundle = app.load_bundle()
        history = [{"skill_id": 49, "responses": [1, 1, 0, 1], "attempts": [1, 1, 2, 1],
                    "hints": [0, 0, 1, 0], "response_times_sec": [12, 9, 35, 11]}]
        a, b = app.recommend(bundle, history), app.recommend(bundle, history)
        self.assertEqual(a, b)

    def test_student_context_not_a_model_feature(self):
        self.assertNotIn("student_class_id", app.FEATURE_COLUMNS)

    def test_bundle_rejects_duplicate_recommendation_vocabulary(self):
        component = SimpleNamespace(classes_=np.array([0, 1]))
        bundle = {"model": component, "sequence_net": component, "classes": [10, 10],
                  "skill_index": {10: 0}, "skill_names": {10: "Topic"}, "bkt": {},
                  "prerequisites": {}, "baseline": {}, "ensemble_weight": 0.5}
        with self.assertRaises(RuntimeError):
            app.validate_bundle_metadata(bundle)

    def test_strict_input_types_and_duplicate_activity_ids(self):
        with self.assertRaises(ValueError):
            app.LearningEntry.model_validate({"skill_id": 1, "responses": [True]})
        with self.assertRaises(ValueError):
            app.RecommendRequest.model_validate({"history": [
                {"skill_id": 1, "activity_id": "evt-1", "responses": [1]},
                {"skill_id": 1, "activity_id": "evt-1", "responses": [0]}]})


class TestEvaluationTools(unittest.TestCase):
    def test_student_and_temporal_leakage_checks(self):
        self.assertTrue(evals.validate_student_splits([1], [2], [3])["valid"])
        self.assertFalse(evals.validate_student_splits([1], [1], [3])["valid"])
        self.assertTrue(evals.validate_temporal_rows([{"user_id": 1, "order_id": 2},
                                                      {"user_id": 1, "order_id": 3}])["valid"])
        self.assertFalse(evals.validate_temporal_rows([{"user_id": 1, "order_id": 3},
                                                       {"user_id": 1, "order_id": 2}])["valid"])

    def test_curriculum_graph_cycles_and_approval_difference(self):
        report = evals.curriculum_graph_report([{"skill_id": 1, "target_skill_id": 2},
                                                {"skill_id": 2, "target_skill_id": 1}], [(1, 2)])
        self.assertFalse(report["valid"])
        self.assertTrue(report["cycles"])
        self.assertTrue(report["inferred_not_approved"])

    def test_fairness_small_sample_and_no_threshold_claim(self):
        report = evals.evaluate_fairness([{"group": "A", "correct_next_topic": True,
                                           "recommended": 1, "confidence": .8}], "group", min_group_n=5)
        self.assertTrue(report["groups"]["A"]["small_sample"])
        self.assertEqual(report["threshold_status"], "not_approved")
        self.assertEqual(report["status"], "INSUFFICIENT_DATA")

    def test_fairness_can_pass_only_with_sample_and_complete_approved_criteria(self):
        rows = ([{"group": "A", "correct_next_topic": True, "recommended": 1, "confidence": .8} for _ in range(40)] +
                [{"group": "B", "correct_next_topic": True, "recommended": 1, "confidence": .8} for _ in range(40)])
        thresholds = {"max_accuracy_gap": .1, "max_coverage_gap": .1, "max_confidence_gap": .1,
                      "max_missing_rate_gap": .1, "max_unknown_skill_rate_gap": .1}
        result = evals.evaluate_fairness(rows, "group", 30, thresholds, True)
        self.assertEqual(result["status"], "PASS")
        self.assertIn("top1_accuracy_95pct_ci", result["groups"]["A"])

    def test_mastery_requires_independent_assessment(self):
        report = evals.compare_mastery_assessments([], [])
        self.assertEqual(report["status"], "pending_independent_assessments")

    def test_calibration_fixture_includes_probability_one(self):
        self.assertAlmostEqual(evals.expected_calibration_error([1, 0], [1.0, 0.0], bins=10), 0.0)

    def test_annotation_and_review_require_reasons(self):
        with self.assertRaises(ValueError):
            evals.validate_annotation({"decision": "approve"})
        with self.assertRaises(ValueError):
            evals.create_review_record({}, None, "teacher", "override", " ")

    def test_review_ledger_keeps_history(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "reviews.jsonl"
            first = evals.create_review_record({"recommended_skill_id": 7}, 7, "teacher-a", "approve", "Reviewed")
            second = evals.create_review_record({"recommended_skill_id": 7}, 8, "teacher-b", "override", "Course map")
            evals.append_review_record(path, first)
            evals.append_review_record(path, second)
            self.assertEqual(len(evals.read_review_history(path)), 2)

    def test_review_idempotency(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "reviews.jsonl"
            record = evals.create_review_record({"recommended_skill_id": 7}, 7, "teacher-a", "approve", "Reviewed")
            record["idempotency_key"] = "request-key-001"
            evals.append_review_record(path, record)
            with self.assertRaises(evals.DuplicateReviewError):
                evals.append_review_record(path, record)

    def test_long_history_limit_and_unbalanced_responses(self):
        with self.assertRaises(Exception):
            app.RecommendRequest(history=[{"skill_id": 1, "responses": [1]}] * 301)
        p = {"p_init": 0.2, "p_learn": 0.15, "p_slip": 0.1, "p_guess": 0.2}
        mastery = 0.2
        for response in [0] * 500:
            mastery = app.bkt_step(mastery, response, p)
        self.assertTrue(np.isfinite(mastery) and 0 <= mastery <= 1)


if __name__ == "__main__":
    unittest.main()
