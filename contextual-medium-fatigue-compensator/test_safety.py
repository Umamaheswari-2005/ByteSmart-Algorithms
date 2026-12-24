"""Deterministic software-safety tests; these do not load the supplied pickle."""
import importlib.util
import argparse
import json
import os
import socket
import threading
import time
import urllib.error
import urllib.request
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi import HTTPException

import app
import uvicorn
from feature_contract import FEATURE_COLUMNS, canonical_feature_frame
from integrations import AlternativeContent, Principal, SessionEvent, eligible_alternatives, validate_history
from datetime import datetime, timedelta, timezone


class FakeBinary:
    def __init__(self, values=(0.1, 0.9)):
        self.values = values
        self.classes_ = np.asarray([0, 1])

    def predict_proba(self, _features):
        return np.asarray([self.values])


class FakeRecommender:
    def __init__(self, values=(0.1, 0.4, 0.3, 0.2)):
        self.values = values
        self.classes_ = np.asarray(["video", "text", "audio", "interactive"])

    def predict_proba(self, _features):
        return np.asarray([self.values])


def bundle(binary=(0.1, 0.9), recommender=(0.1, 0.4, 0.3, 0.2), threshold=0.5):
    return {
        "fatigue_model": FakeBinary(binary),
        "recommender_model": FakeRecommender(recommender),
        "medium_classes": ["video", "text", "audio", "interactive"],
        "threshold": threshold,
        "feature_columns": FEATURE_COLUMNS,
        "quiz_fill_values": {},
        "trained_at": "test-model",
    }


def request(**overrides):
    data = dict(app.EXAMPLE_INPUT)
    data.update({
        "available_media": ["video", "text", "audio", "interactive"],
        "objective_equivalent_media": ["video", "text", "audio", "interactive"],
        "accessibility_supported_media": ["video", "text", "audio", "interactive"],
    })
    data.update(overrides)
    return app.PredictRequest(**data)


class SafetyTests(unittest.TestCase):
    def test_nan_input_rejected(self):
        with self.assertRaises(ValueError):
            request(active_time_seconds=float("nan"))

    def test_infinity_input_rejected(self):
        with self.assertRaises(ValueError):
            request(response_time_seconds=float("inf"))

    def test_invalid_threshold_rejected(self):
        with self.assertRaises(ValueError):
            app.validate_bundle(bundle(threshold=1.2))

    def test_wrong_probability_vector_dimensions_rejected(self):
        with self.assertRaises(HTTPException) as error:
            app.run_prediction(request(), bundle(recommender=(1.0, 0.0)))
        self.assertEqual(error.exception.status_code, 503)

    def test_non_normalized_probability_vector_rejected(self):
        with self.assertRaises(HTTPException):
            app.run_prediction(request(), bundle(recommender=(0.2, 0.2, 0.2, 0.2)))

    def test_non_normalized_fatigue_probabilities_rejected(self):
        with self.assertRaises(HTTPException):
            app.run_prediction(request(), bundle(binary=(0.2, 0.2)))

    def test_class_vocabulary_rejected(self):
        bad = bundle()
        bad["medium_classes"] = ["video", "text", "audio", "unknown"]
        with self.assertRaises(ValueError):
            app.validate_bundle(bad)

    def test_model_class_order_mismatch_rejected(self):
        bad = bundle()
        bad["recommender_model"].classes_ = np.asarray(["text", "video", "audio", "interactive"])
        with self.assertRaisesRegex(ValueError, "class ordering"):
            app.validate_bundle(bad)

    def test_unavailable_alternative_abstains(self):
        result = app.run_prediction(request(available_media=["video"]), bundle())
        self.assertEqual(result["recommendation_status"], "abstained")
        self.assertIsNone(result["suggested_medium"])

    def test_tie_breaking_is_deterministic_and_prefers_learner_preference(self):
        result = app.run_prediction(
            request(student_medium_preference="audio"),
            bundle(recommender=(0.0, 0.4, 0.4, 0.2)),
        )
        self.assertEqual(result["suggested_medium"], "audio")

    def test_learner_override_must_be_available(self):
        with self.assertRaises(ValueError):
            request(available_media=["text"], learner_override="audio")

    def test_production_authentication_fails_closed(self):
        with patch.dict(os.environ, {"CMFC_ENV": "production"}, clear=True):
            with self.assertRaises(HTTPException) as error:
                app.require_prediction_auth("wrong")
        self.assertEqual(error.exception.status_code, 503)

    def test_production_request_fails_closed_without_authoritative_integrations(self):
        with patch.dict(os.environ, {"CMFC_ENV": "production", "CMFC_API_KEY": "secret"}, clear=True):
            with self.assertRaises(HTTPException) as error:
                app.require_prediction_auth("secret")
        self.assertEqual(error.exception.status_code, 503)
        self.assertEqual(error.exception.detail["code"], "INTEGRATIONS_UNAVAILABLE")

    def test_generator_rejects_conflicting_duplicate_sessions(self):
        generator_path = Path(__file__).parent / "data" / "contextual-medium-fatigue-compensator-synthetic-dataset-generator.py"
        spec = importlib.util.spec_from_file_location("cmfc_generator", generator_path)
        generator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(generator)
        import pandas as pd
        frame = pd.DataFrame({"session_id": ["s1", "s1"], "changed": [1, 2]})
        with self.assertRaisesRegex(ValueError, "Conflicting duplicate session_id"):
            generator.preprocess(frame)
        with self.assertRaisesRegex(ValueError, "Exact duplicate session_id"):
            generator.preprocess(pd.DataFrame({"session_id": ["s2", "s2"], "same": [1, 1]}))

    def test_generator_invalid_parameters_rejected(self):
        generator_path = Path(__file__).parent / "data" / "contextual-medium-fatigue-compensator-synthetic-dataset-generator.py"
        spec = importlib.util.spec_from_file_location("cmfc_generator_validation", generator_path)
        generator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(generator)
        with self.assertRaisesRegex(ValueError, "--students"):
            generator.validate_args(argparse.Namespace(students=0, courses=6, days=1, start_date="2026-01-01"))

    def test_shared_feature_contract_has_canonical_order_and_rejects_unknown_category(self):
        frame = app.build_features(request(subject_area="science"), bundle())
        self.assertEqual(list(frame.columns), FEATURE_COLUMNS)
        self.assertEqual(frame.shape, (1, len(FEATURE_COLUMNS)))
        frame.loc[0, "subject_area"] = "unsupported"
        with self.assertRaisesRegex(ValueError, "unsupported category"):
            canonical_feature_frame(frame)

    def test_history_provider_boundary_rejects_future_and_cross_tenant_events(self):
        principal = Principal("tenant-a", "learner-a", frozenset({"predict"}))
        now = datetime.now(timezone.utc)
        future = SessionEvent("tenant-a", "learner-a", "e1", now + timedelta(seconds=1), {}, "s1")
        with self.assertRaisesRegex(ValueError, "after prediction cutoff"):
            validate_history([future], principal, now, 3600)
        foreign = SessionEvent("tenant-b", "learner-a", "e2", now, {}, "s1")
        with self.assertRaisesRegex(ValueError, "identity"):
            validate_history([foreign], principal, now, 3600)

    def test_history_contract_requires_session_identity_and_rejects_duplicate_stale_or_unordered_events(self):
        principal = Principal("tenant-a", "learner-a", frozenset({"predict"}))
        now = datetime.now(timezone.utc)
        valid = SessionEvent("tenant-a", "learner-a", "e1", now - timedelta(seconds=2), {}, "s1")
        latest = SessionEvent("tenant-a", "learner-a", "e2", now - timedelta(seconds=1), {}, "s1")
        self.assertEqual(validate_history([valid, latest], principal, now, 3600), [valid, latest])
        with self.assertRaisesRegex(ValueError, "session identity"):
            validate_history([SessionEvent("tenant-a", "learner-a", "e3", now, {}, "")], principal, now, 3600)
        with self.assertRaisesRegex(ValueError, "duplicate event IDs"):
            validate_history([valid, valid], principal, now, 3600)
        with self.assertRaisesRegex(ValueError, "stale"):
            validate_history([valid], principal, now, 1)
        with self.assertRaisesRegex(ValueError, "not deterministically ordered"):
            validate_history([latest, valid], principal, now, 3600)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            validate_history([], principal, now, 0)
        with self.assertRaisesRegex(ValueError, "timestamp must be a datetime"):
            validate_history([SessionEvent("tenant-a", "learner-a", "e4", None, {}, "s1")], principal, now, 3600)

    def test_content_contract_excludes_unavailable_or_non_equivalent_content(self):
        principal = Principal("tenant-a", "learner-a", frozenset({"predict"}))
        items = [
            AlternativeContent("ok", "tenant-a", "text", frozenset({"obj-1"}), True, True, True, "v1"),
            AlternativeContent("unavailable", "tenant-a", "audio", frozenset({"obj-1"}), False, True, True, "v1"),
            AlternativeContent("inaccessible", "tenant-a", "audio", frozenset({"obj-1"}), True, False, True, "v1"),
            AlternativeContent("wrong-objective", "tenant-a", "interactive", frozenset({"obj-2"}), True, True, True, "v1"),
        ]
        accepted = eligible_alternatives(items, principal, frozenset({"obj-1"}), "video")
        self.assertEqual([item.content_id for item in accepted], ["ok"])
        foreign = AlternativeContent("foreign", "tenant-b", "text", frozenset({"obj-1"}), True, True, True, "v1")
        with self.assertRaisesRegex(ValueError, "outside the authenticated tenant"):
            eligible_alternatives([foreign], principal, frozenset({"obj-1"}), "video")


class EndpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_bundle = app.state.get("bundle")
        app.state["bundle"] = bundle()
        cls.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        cls.sock.bind(("127.0.0.1", 0))
        cls.port = cls.sock.getsockname()[1]
        config = uvicorn.Config(app.app, host="127.0.0.1", port=cls.port, log_level="error", lifespan="off")
        cls.server = uvicorn.Server(config)
        cls.thread = threading.Thread(target=cls.server.run, kwargs={"sockets": [cls.sock]}, daemon=True)
        cls.thread.start()
        deadline = time.monotonic() + 5
        while not cls.server.started and time.monotonic() < deadline:
            time.sleep(0.01)
        if not cls.server.started:
            raise RuntimeError("test HTTP server did not start")

    @classmethod
    def tearDownClass(cls):
        cls.server.should_exit = True
        cls.thread.join(timeout=5)
        if cls.previous_bundle is None:
            app.state.pop("bundle", None)
        else:
            app.state["bundle"] = cls.previous_bundle

    def test_live_and_ready_endpoints(self):
        base = f"http://127.0.0.1:{self.port}"
        self.assertEqual(urllib.request.urlopen(base + "/live", timeout=2).status, 200)
        self.assertEqual(urllib.request.urlopen(base + "/ready", timeout=2).status, 200)

    def test_prediction_endpoint_returns_versioned_schema(self):
        data = dict(app.EXAMPLE_INPUT)
        data.update({
            "available_media": ["video", "text", "audio", "interactive"],
            "objective_equivalent_media": ["video", "text", "audio", "interactive"],
            "accessibility_supported_media": ["video", "text", "audio", "interactive"],
        })
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/predict", data=json.dumps(data).encode(),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(request, timeout=3) as response:
            result = json.load(response)
        self.assertEqual(result["api_version"], "1.1.0")
        self.assertEqual(result["automatic_switch_performed"], False)
        self.assertIn("feature_schema_version", result)

    def test_invalid_prediction_request_returns_422(self):
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/predict", data=b'{"current_medium":"private-invalid-value"}',
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request, timeout=3)
        body = error.exception.read().decode()
        self.assertNotIn("private-invalid-value", body)
        self.assertEqual(error.exception.code, 422)

    def test_unauthorized_prediction_returns_401(self):
        payload = dict(app.EXAMPLE_INPUT)
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/predict", data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "X-API-Key": "wrong"}, method="POST",
        )
        with patch.dict(os.environ, {"CMFC_ENV": "production", "CMFC_API_KEY": "expected"}):
            with self.assertRaises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(request, timeout=3)
        self.assertEqual(error.exception.code, 401)

    def test_oversized_payload_returns_413(self):
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/predict", data=b" " * (app.MAX_REQUEST_BYTES + 1),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request, timeout=3)
        self.assertEqual(error.exception.code, 413)

    def test_readiness_fails_without_model(self):
        current = app.state.get("bundle")
        try:
            app.state.pop("bundle", None)
            with self.assertRaises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/ready", timeout=3)
            self.assertEqual(error.exception.code, 503)
        finally:
            app.state["bundle"] = current


if __name__ == "__main__":
    unittest.main()
