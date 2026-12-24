"""Model tests for the Proactive Mental Health Resource Router (no FastAPI, no app.py needed).

Run (from anywhere):
    python model/Proactive-Mental-Health-Resource-Router-test.py

What it does
  * Loads the saved model/Proactive-Mental-Health-Resource-Router-model.pkl (ResourceRouter.load),
    the same way the API will later.
  * Checks matching, ranking, input validation, regional eligibility, fallback, duplicates and the
    safety of the .pkl itself.
  * Measures model performance: file size, load time, memory while loading, per-call latency, throughput.
  * Runs hand-written text-ranking sanity checks (see the note in that test: NOT an accuracy estimate).
A few edge-case tests need a DIFFERENT catalogue (duplicates, missing resources, bad files). Those build
throw-away models in a temporary folder and never touch the real .pkl.
"""
from __future__ import annotations

import importlib.util
import io
import json
import os
import pickle
import shutil
import statistics
import sys
import tempfile
import time
import tracemalloc
import unittest
from unittest.mock import patch
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent
PREFIX = "proactive-mental-health-resource-router-"
RECOMMENDER_FILE = MODEL_DIR / f"{PREFIX}recommender.py"
_MODULE_NAME = "resource_router_recommender"


def load_recommender_module():
    """The recommender file name has hyphens, so a normal `import` is impossible. Load it by path."""
    if _MODULE_NAME in sys.modules:
        return sys.modules[_MODULE_NAME]
    spec = importlib.util.spec_from_file_location(_MODULE_NAME, RECOMMENDER_FILE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[_MODULE_NAME] = module  # register first (dataclasses need it)
    spec.loader.exec_module(module)
    return module


rec = load_recommender_module()
MODEL, CATALOGUE, RULES = rec.MODEL_PATH, rec.CATALOGUE_PATH, rec.RULES_PATH
ROWS: list[dict] = []
PERF: dict = {}
SANITY: list[dict] = []


def ids(result: dict) -> list[str]:
    return [r["resource_id"] for r in result["recommendations"]]


def urls(result: dict) -> list[str]:
    return [r["url"] for r in result["recommendations"]]


def summ(result: dict) -> dict:
    return {"status": result["status"], "resource_ids": ids(result),
            "scores": [r["relevance_score"] for r in result["recommendations"]]}


def real_catalogue() -> dict:
    return json.loads(CATALOGUE.read_text(encoding="utf-8"))


def engine_from_catalogue(catalogue: dict, tmp: Path):
    """Build a throw-away model from a modified catalogue (temp folder only) and load it."""
    cat_path, pkl_path = tmp / "catalogue.json", tmp / "model.pkl"
    cat_path.write_text(json.dumps(catalogue), encoding="utf-8")
    rec.build_model(cat_path, RULES, pkl_path)
    return rec.ResourceRouter.load(pkl_path, cat_path, RULES)


def pct(values: list[float], p: float) -> float:
    return round(sorted(values)[max(0, int(len(values) * p) - 1)], 3)


class Base(unittest.TestCase):
    """Each test sets self.case_input / self.expected / self.observed for the report."""
    case_input: object = None
    expected: str = ""
    observed: object = None

    @classmethod
    def setUpClass(cls):
        cls.engine = rec.ResourceRouter.load()  # the real .pkl from model/


# ------------------------------------------------------------------ matching, ranking, validation
class LogicTests(Base):
    def test_01_normal_input(self):
        self.case_input = {"needs": ["stress_management"], "difficulty_relaxing": "nearly_every_day", "region": "us"}
        self.expected = "status 'no_available_verified_resources'; stress_management first; availability unknown"
        r = self.engine.recommend(self.case_input)
        self.observed = summ(r)
        self.assertEqual(r["status"], "no_available_verified_resources")
        self.assertEqual(r["recommendations"][0]["category"], "stress_management")
        for item in r["recommendations"]:
            self.assertTrue(item["url"].startswith("https://"))
            self.assertTrue(item["why_recommended"])
        self.assertIn("not a diagnosis", r["disclaimer"].lower())

    def test_02_high_academic_workload(self):
        self.case_input = {"needs": ["academic_workload"], "academic_overwhelm": "nearly_every_day"}
        self.expected = "top results are academic_support resources"
        r = self.engine.recommend(self.case_input)
        self.observed = summ(r)
        self.assertEqual(r["status"], "no_available_verified_resources")
        self.assertTrue(all(x["category"] == "academic_support" for x in r["recommendations"]))

    def test_03_sleep_difficulties(self):
        self.case_input = {"sleep_difficulty": "more_than_half_the_days"}
        self.expected = "RULE-FREQ-SLEEP fires; RES-001 (sleep) is ranked first"
        r = self.engine.recommend(self.case_input)
        self.observed = summ(r)
        self.assertEqual(ids(r)[0], "RES-001")
        self.assertIn("sleep_support", [c["category"] for c in r["matched_categories"]])

    def test_04_stress_management_request(self):
        self.case_input = {"needs": ["stress_management"]}
        self.expected = "RES-003 or RES-004 (stress_management) recommended"
        r = self.engine.recommend(self.case_input)
        self.observed = summ(r)
        self.assertTrue({"RES-003", "RES-004"} & set(ids(r)))

    def test_05_professional_support_and_regional_eligibility(self):
        self.case_input = [{"wants_professional_support": True, "region": "in"}, {"wants_professional_support": True},
                           {"wants_professional_support": True, "region": "uk"}]
        self.expected = "India-only Tele-MANAS (RES-006) is shown only when region='in'"
        r_in, r_none, r_uk = (self.engine.recommend(c) for c in self.case_input)
        self.observed = {"in": ids(r_in), "no_region": ids(r_none), "uk": ids(r_uk)}
        self.assertIn("RES-006", ids(r_in))
        self.assertNotIn("RES-006", ids(r_none))
        self.assertNotIn("RES-006", ids(r_uk))
        self.assertTrue(all(x["category"] == "professional_support" for x in r_none["recommendations"]))

    def test_06_missing_required_input(self):
        self.case_input = {}
        self.expected = "InputValidationError: at least one field required"
        with self.assertRaises(rec.InputValidationError) as ctx:
            rec.validate_input({})
        self.observed = ctx.exception.problems
        with self.assertRaises(rec.InputValidationError):
            rec.validate_input({"needs": [], "free_text": "   "})

    def test_07_invalid_values(self):
        self.case_input = {"needs": ["magic"], "sleep_difficulty": "often", "wants_professional_support": "yes",
                           "region": "mars", "free_text": 123, "unknown_field": 1}
        self.expected = "InputValidationError listing every problem"
        with self.assertRaises(rec.InputValidationError) as ctx:
            rec.validate_input(self.case_input)
        self.observed = ctx.exception.problems
        self.assertGreaterEqual(len(ctx.exception.problems), 6)
        with self.assertRaises(rec.InputValidationError):
            rec.validate_input({"free_text": "x" * 501})
        with self.assertRaises(rec.InputValidationError):
            rec.validate_input("not a dict")

    def test_08_empty_or_ambiguous_input(self):
        self.case_input = [{"sleep_difficulty": "not_at_all"}, {"free_text": "hello"}]
        self.expected = "status fallback_*; clarifying question; no invented relevance score"
        a, b = (self.engine.recommend(c) for c in self.case_input)
        self.observed = {"answers_below_threshold": a["status"], "vague_text": b["status"]}
        for r in (a, b):
            self.assertTrue(r["status"].startswith("fallback"))
            self.assertTrue(r["clarifying_question"])
            self.assertTrue(all(x["relevance_score"] is None for x in r["recommendations"]))
        self.assertEqual(a["status"], "fallback_insufficient_input")
        self.assertEqual(a["resource_state"], "unverified")

    def test_09_no_sufficiently_relevant_resource(self):
        self.case_input = [{"free_text": "quantum entanglement xyzzy"}, "model built from a catalogue with only RES-001"]
        self.expected = "fallback_no_strong_match; with no general resources the list is empty and says so"
        r = self.engine.recommend(self.case_input[0])
        self.assertEqual(r["status"], "fallback_no_strong_match")
        cat = real_catalogue()
        cat["resources"] = [x for x in cat["resources"] if x["resource_id"] == "RES-001"]
        with tempfile.TemporaryDirectory() as tmp:
            r2 = engine_from_catalogue(cat, Path(tmp)).recommend({"needs": ["academic_workload"]})
        self.observed = {"status": r2["status"], "count": len(r2["recommendations"]), "message": r2["message"]}
        self.assertEqual(r2["status"], "fallback_no_strong_match")
        self.assertEqual(r2["recommendations"], [])
        self.assertIn("No general-wellbeing resources", r2["message"])

    def test_10_duplicates_removed(self):
        self.case_input = "catalogue with RES-001 repeated, plus the same URL under a new id"
        self.expected = "conflicting catalogue entries are rejected before an index is built"
        cat = real_catalogue()
        first = cat["resources"][0]
        cat["resources"] += [dict(first), dict(first, resource_id="RES-DUP", url=first["url"] + "/")]
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(rec.ResourceLoadError):
                engine_from_catalogue(cat, Path(tmp))
        self.observed = "both duplicate identifier and conflicting URL were rejected"

    def test_11_catalogue_and_rules_build_failures(self):
        self.case_input = ["missing catalogue", "invalid JSON", "entry missing url", "http (non-https) url", "missing rules"]
        self.expected = "ResourceLoadError each time (nothing is saved)"
        outcomes = {}
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            out = tmp / "m.pkl"
            with self.assertRaises(rec.ResourceLoadError) as c1:
                rec.build_model(tmp / "nope.json", RULES, out)
            outcomes["missing_catalogue"] = str(c1.exception)
            bad = tmp / "bad.json"
            bad.write_text("{not json", encoding="utf-8")
            with self.assertRaises(rec.ResourceLoadError):
                rec.build_model(bad, RULES, out)
            duplicate_keys = tmp / "duplicate-keys.json"
            duplicate_keys.write_text('{"resources": [], "resources": []}', encoding="utf-8")
            with self.assertRaises(rec.ResourceLoadError):
                rec.build_model(duplicate_keys, RULES, out)
            cat = real_catalogue()
            del cat["resources"][0]["url"]
            nourl = tmp / "nourl.json"
            nourl.write_text(json.dumps(cat), encoding="utf-8")
            with self.assertRaises(rec.ResourceLoadError):
                rec.build_model(nourl, RULES, out)
            cat = real_catalogue()
            cat["resources"][0]["url"] = "http://example.com"
            http = tmp / "http.json"
            http.write_text(json.dumps(cat), encoding="utf-8")
            with self.assertRaises(rec.ResourceLoadError):
                rec.build_model(http, RULES, out)
            with self.assertRaises(rec.ResourceLoadError):
                rec.build_model(CATALOGUE, tmp / "no_rules.json", out)
            self.assertFalse(out.exists())
        self.observed = outcomes

    def test_12_catalogue_is_consistent(self):
        self.case_input = "real catalogue inside the saved model"
        self.expected = "no duplicates; every need maps to at least one resource"
        self.observed = {"resources": len(self.engine.resources), "warnings": self.engine.load_warnings}
        self.assertEqual(self.engine.load_warnings, [])
        for need in rec.SUPPORTED_NEEDS:
            cat = self.engine.rules_cfg["needs"][need]["category"]
            self.assertTrue(any(cat in r["_categories"] for r in self.engine.resources), need)

    def test_13_output_has_required_fields_and_never_claims_risk(self):
        self.case_input = "5 different inputs"
        self.expected = "every result has disclaimer, safety notice, score note; scores are within 0..1 or None"
        inputs = [{"needs": ["sleep_difficulties"]}, {"free_text": "hello"}, {"wants_professional_support": True, "region": "in"},
                  {"academic_overwhelm": "nearly_every_day", "free_text": "deadlines"}, {"needs": ["general_wellbeing"]}]
        for i in inputs:
            r = self.engine.recommend(i)
            for key in ("status", "resource_state", "message", "disclaimer", "choice_note", "score_note", "safety_notice", "recommendations"):
                self.assertIn(key, r)
            self.assertIn("not a diagnosis", r["disclaimer"].lower())
            self.assertIn("findahelpline", r["safety_notice"]["directory_url"])
            for item in r["recommendations"]:
                self.assertTrue(item["relevance_score"] is None or 0.0 <= item["relevance_score"] <= 1.0)
                self.assertEqual(item["verification_status"], "unverified")
                self.assertEqual(item["content_verification_status"], "unverified")
                self.assertEqual(item["owner_verification_status"], "unknown")
                self.assertEqual(item["source_authority_status"], "unknown")
                self.assertEqual(item["url_reachability_status"], "unknown")
                self.assertEqual(item["availability_status"], "unknown")
                self.assertEqual(item["individual_eligibility"], "unknown")
                self.assertEqual(item["service_availability"], "unknown")
                self.assertEqual(item["resource_type"], "unknown")
                self.assertEqual(item["intended_audience"], "unknown")
                self.assertIn("current service availability", item["availability_notes"])
                detail = item["scoring_details"]
                self.assertAlmostEqual(detail["raw_total"], sum(detail[k] for k in ("rule", "text_similarity", "regional_bonus")), places=5)
                if item["relevance_score"] is not None:
                    self.assertAlmostEqual(detail["final_score"], item["relevance_score"], places=3)
        self.observed = "all 5 results OK"

    def test_20_neutral_checkin_returns_no_support_indicated(self):
        answers = {field: "not_at_all" for field in rec.FREQUENCY_FIELDS}
        result = self.engine.recommend(answers)
        self.case_input = answers
        self.expected = "no recommendations, no follow-up question, and a non-clinical explanation"
        self.observed = {"status": result["status"], "recommendations": result["recommendations"],
                         "clarifying_question": result["clarifying_question"], "message": result["message"]}
        self.assertEqual(result["status"], "no_support_indicated")
        self.assertEqual(result["recommendations"], [])
        self.assertIsNone(result["clarifying_question"])
        self.assertIn("not an assessment", result["message"])

    def test_21_partial_or_other_signal_does_not_use_neutral_contract(self):
        partial = {field: "not_at_all" for field in rec.FREQUENCY_FIELDS[:-1]}
        partial_result = self.engine.recommend(partial)
        requested = {**{field: "not_at_all" for field in rec.FREQUENCY_FIELDS}, "wants_professional_support": True}
        requested_result = self.engine.recommend(requested)
        self.case_input = [partial, requested]
        self.expected = "partial check-in uses fallback; explicit support request is matched"
        self.observed = [partial_result["status"], requested_result["status"]]
        self.assertEqual(partial_result["status"], "fallback_insufficient_input")
        self.assertEqual(partial_result["resource_state"], "unverified")
        self.assertEqual(requested_result["status"], "no_available_verified_resources")

    def test_22_negated_hypothetical_and_third_party_text_abstains(self):
        samples = ["I sleep fine", "I do not have trouble sleeping", "what if I cannot sleep?",
                   "my friend is overwhelmed"]
        results = [self.engine.recommend({"free_text": text}) for text in samples]
        self.case_input = samples
        self.expected = "ambiguous or third-party text does not produce recommendations"
        self.observed = [{"status": r["status"], "ids": ids(r)} for r in results]
        self.assertTrue(all(r["status"] == "fallback_ambiguous_input" and not r["recommendations"] for r in results))


class EvidenceGateTests(unittest.TestCase):
    def test_unlabelled_and_incomplete_evaluation_is_blocked(self):
        from evaluation import EvaluationBlocked, evaluate_rankings, validate_labels
        with self.assertRaises(EvaluationBlocked):
            validate_labels([])
        labels = validate_labels([{
            "query_id": "q1", "resource_id": "r1", "label": "relevant", "reviewer_id": reviewer,
            "annotated_at": "2026-01-01T00:00:00Z", "provenance": "independent_review",
            "evidence_ref": f"record-{reviewer}", "adjudication_status": "no_disagreement",
        } for reviewer in ("rev-01", "rev-02")])
        with self.assertRaises(EvaluationBlocked):
            evaluate_rankings({"q1": ["r1"]}, labels, {"q1": {"r1", "r2"}})
        self.assertEqual(labels["q1"]["r1"]["label"], "relevant")

    def test_fully_judged_metrics_and_unknown_values(self):
        from evaluation import evaluate_rankings, validate_labels
        rows = []
        for resource, label in (("r1", "relevant"), ("r2", "not_relevant")):
            for reviewer in ("rev-01", "rev-02"):
                rows.append({"query_id": "q1", "resource_id": resource, "label": label, "reviewer_id": reviewer,
                             "annotated_at": "2026-01-01T00:00:00Z", "provenance": "independent_review",
                             "evidence_ref": f"record-{resource}-{reviewer}", "adjudication_status": "no_disagreement"})
        metrics = evaluate_rankings({"q1": ["r1", "r2"]}, validate_labels(rows), {"q1": {"r1", "r2"}}, k=2)
        self.assertEqual(metrics["precision_at_k"], 0.5)
        self.assertEqual(metrics["recall_at_k"], 1.0)
        self.assertEqual(metrics["ndcg_at_k"], 1.0)
        self.assertEqual(metrics["judged_query_count"], 1)

    def test_disagreements_are_explicit_and_block_metrics(self):
        from evaluation import EvaluationBlocked, evaluate_rankings, validate_labels
        rows = []
        for reviewer, label in (("rev-01", "relevant"), ("rev-02", "not_relevant")):
            rows.append({"query_id": "q1", "resource_id": "r1", "label": label, "reviewer_id": reviewer,
                         "annotated_at": "2026-01-01T00:00:00Z", "provenance": "independent_review",
                         "evidence_ref": f"record-{reviewer}", "adjudication_status": "pending"})
        labels = validate_labels(rows)
        self.assertEqual(labels["q1"]["r1"]["adjudication_status"], "unresolved")
        self.assertEqual(labels["q1"]["r1"]["reviewer_agreement"], 0.0)
        with self.assertRaises(EvaluationBlocked):
            evaluate_rankings({"q1": ["r1"]}, labels, {"q1": {"r1"}})

    def test_rule_and_catalogue_configuration_are_strict(self):
        with self.assertRaises(ValueError):
            rec.verify_resource_url("https://127.0.0.1/")
        with self.assertRaises(ValueError):
            rec.verify_resource_url("https://[::1]/")
        cat = real_catalogue()
        cat["resources"][0]["url"] = "https://user:pass@example.org/path"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "catalogue.json"
            path.write_text(json.dumps(cat), encoding="utf-8")
            with self.assertRaises(rec.ResourceLoadError):
                rec.build_model(path, RULES, Path(tmp) / "out.pkl")
            cat = real_catalogue()
            cat["resources"][0]["verified_on"] = "not-a-date"
            path.write_text(json.dumps(cat), encoding="utf-8")
            with self.assertRaises(rec.ResourceLoadError):
                rec.build_model(path, RULES, Path(tmp) / "out.pkl")
            cat = real_catalogue()
            cat["resources"][0]["unreviewed_status"] = "available"
            path.write_text(json.dumps(cat), encoding="utf-8")
            with self.assertRaises(rec.ResourceLoadError):
                rec.build_model(path, RULES, Path(tmp) / "out.pkl")
            cfg = json.loads(Path(RULES).read_text(encoding="utf-8"))
            cfg["combination"]["w_rule"] = 4
            rules = Path(tmp) / "rules.json"
            rules.write_text(json.dumps(cfg), encoding="utf-8")
            with self.assertRaises(rec.ResourceLoadError):
                rec.build_model(CATALOGUE, rules, Path(tmp) / "out.pkl")

    def test_url_verifier_rejects_private_redirect_target(self):
        class FakeSocket:
            def settimeout(self, value): pass
            def connect(self, address): pass
            def close(self): pass

        class FakeContext:
            def wrap_socket(self, sock, server_hostname): return sock

        class FakeResponse:
            status = 302
            def getheader(self, name): return "https://internal.example/secret" if name == "Location" else None

        class FakeConnection:
            _context = FakeContext()
            def __init__(self, *args, **kwargs): pass
            def request(self, *args, **kwargs): pass
            def getresponse(self): return FakeResponse()
            def close(self): pass

        def resolve(host, port, type):
            address = "93.184.216.34" if host == "example.org" else "127.0.0.1"
            return [(rec.socket.AF_INET, rec.socket.SOCK_STREAM, 6, "", (address, port))]

        with patch.object(rec.socket, "getaddrinfo", side_effect=resolve), \
                patch.object(rec.socket, "socket", return_value=FakeSocket()), \
                patch.object(rec.http.client, "HTTPSConnection", FakeConnection):
            with self.assertRaises(ValueError):
                rec.verify_resource_url("https://example.org/start")

    def test_expired_resource_is_not_ranked_as_current(self):
        cat = real_catalogue()
        cat["resources"][0].update({
            "verification_status": "verified", "content_verification_status": "verified",
            "last_verified_at": "2020-01-01T00:00:00Z", "verification_method": "controlled test fixture",
            "verification_evidence_ref": "fixture-only", "expires_at": "2020-01-02T00:00:00Z",
        })
        with tempfile.TemporaryDirectory() as tmp:
            engine = engine_from_catalogue(cat, Path(tmp))
            result = engine.recommend({"needs": ["sleep_difficulties"]})
        self.assertNotIn("RES-001", ids(result))
        self.assertEqual(result["status"], "no_available_verified_resources")


class ApiContractTests(unittest.TestCase):
    def test_health_recommendation_and_redacted_validation(self):
        from fastapi.testclient import TestClient
        spec = importlib.util.spec_from_file_location("resource_router_api_test", MODEL_DIR.parent / "app.py")
        api = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = api
        spec.loader.exec_module(api)
        client = TestClient(api.create_app())
        health = client.get("/health")
        self.assertEqual(health.status_code, 503)
        self.assertEqual(health.json()["status"], "degraded")
        self.assertTrue(health.json()["model_loaded"])
        home = client.get("/")
        self.assertEqual(home.status_code, 503)
        self.assertNotIn("model_path", home.text)
        good = client.post("/recommend", json={"needs": ["sleep_difficulties"]})
        self.assertEqual(good.status_code, 200)
        self.assertEqual(good.json()["status"], "no_available_verified_resources")
        self.assertIn("scoring_details", good.json()["recommendations"][0])
        self.assertEqual(good.headers["cache-control"], "no-store")
        normalized = client.post("/recommend", json={"needs": [" SLEEP_DIFFICULTIES "], "region": " IN "})
        self.assertEqual(normalized.status_code, 200)
        nullable = client.post("/recommend", json={"needs": None, "sleep_difficulty": "several_days"})
        self.assertEqual(nullable.status_code, 200)
        bad = client.post("/recommend", json={"free_text": "private test content", "unexpected": True})
        self.assertEqual(bad.status_code, 422)
        self.assertNotIn("private test content", bad.text)
        self.assertEqual(bad.json()["detail"][0]["field"], "body")
        missing_model = api.create_app(model_path=MODEL.parent / "absent-model.pkl")
        missing_client = TestClient(missing_model)
        unavailable = missing_client.post("/recommend", json={"needs": ["sleep_difficulties"]})
        self.assertEqual(unavailable.status_code, 503)
        self.assertNotIn(str(MODEL.parent), unavailable.text)


# ------------------------------------------------------------------ the saved .pkl itself
class ModelFileTests(Base):
    def test_14_pickle_matches_catalogue_and_rules(self):
        self.case_input = "model/...-model.pkl vs data/ catalogue + rules"
        self.expected = "same resource ids; recorded SHA-256 equals the current files"
        art = self.engine.artifact
        cat_ids = [r["resource_id"] for r in real_catalogue()["resources"]]
        self.observed = {"pkl_ids": [r["resource_id"] for r in art["resources"]], "built": art["built_at_utc"]}
        self.assertEqual([r["resource_id"] for r in art["resources"]], cat_ids)
        self.assertEqual(art["source_sha256"]["catalogue"], rec.file_sha256(CATALOGUE))
        self.assertEqual(art["source_sha256"]["rules"], rec.file_sha256(RULES))
        self.assertTrue(self.engine.info()["model_matches_catalogue"])

    def test_15_pickle_gives_same_answers_as_fresh_build(self):
        self.case_input = "5 inputs: saved pkl vs a fresh build in a temp folder"
        self.expected = "identical recommendations (the saved model is not stale relative to the code)"
        inputs = [{"needs": ["sleep_difficulties"]}, {"needs": ["academic_workload"], "region": "au"},
                  {"free_text": "I cannot sleep and I keep worrying about deadlines", "worry_control": "nearly_every_day"},
                  {"wants_professional_support": True, "region": "in"}, {"free_text": "hello"}]
        with tempfile.TemporaryDirectory() as tmp:
            fresh = engine_from_catalogue(real_catalogue(), Path(tmp))
            same = []
            for item in inputs:
                fresh_result, saved_result = fresh.recommend(item), self.engine.recommend(item)
                same.append((fresh_result["status"], ids(fresh_result), [r["relevance_score"] for r in fresh_result["recommendations"]])
                            == (saved_result["status"], ids(saved_result), [r["relevance_score"] for r in saved_result["recommendations"]]))
        self.observed = same
        self.assertTrue(all(same))

    def test_16_stale_missing_and_corrupt_pickle_are_rejected(self):
        self.case_input = ["catalogue edited after build", "pkl missing", "pkl corrupt", "pkl wrong structure"]
        self.expected = "ResourceLoadError mentioning how to rebuild; never silently used"
        outcomes = {}
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cat_path, pkl = tmp / "catalogue.json", tmp / "model.pkl"
            shutil.copy(CATALOGUE, cat_path)
            rec.build_model(cat_path, RULES, pkl)
            rec.ResourceRouter.load(pkl, cat_path, RULES)  # fresh pkl loads fine
            cat = real_catalogue()
            cat["resources"][0]["description"] += " (edited)"
            cat_path.write_text(json.dumps(cat), encoding="utf-8")
            with self.assertRaises(rec.ResourceLoadError) as stale:
                rec.ResourceRouter.load(pkl, cat_path, RULES)
            outcomes["stale"] = str(stale.exception)
            self.assertIn("out of date", str(stale.exception))
            with self.assertRaises(rec.ResourceLoadError) as missing:
                rec.ResourceRouter.load(tmp / "gone.pkl", CATALOGUE, RULES)
            outcomes["missing"] = str(missing.exception)
            corrupt = tmp / "corrupt.pkl"
            corrupt.write_bytes(b"this is not a pickle")
            with self.assertRaises(rec.ResourceLoadError) as bad:
                rec.ResourceRouter.load(corrupt, CATALOGUE, RULES)
            outcomes["corrupt"] = str(bad.exception)
            wrong = tmp / "wrong.pkl"
            wrong.write_bytes(pickle.dumps({"hello": 1}))
            with self.assertRaises(rec.ResourceLoadError):
                rec.ResourceRouter.load(wrong, CATALOGUE, RULES)
        for text in outcomes.values():
            self.assertIn("recommender.py", text)
        self.observed = outcomes


# ------------------------------------------------------------------ quality sanity checks
SANITY_CASES = [  # (free text only, categories that would be a sensible answer; empty set = expect fallback)
    ("I cannot sleep at night and feel tired all day", {"sleep_support"}),
    ("trouble falling asleep, my bedtime routine is a mess", {"sleep_support"}),
    ("too many assignments and deadlines, I need a study plan", {"academic_support"}),
    ("how do I manage my time and plan my weekly study schedule", {"academic_support"}),
    ("my exams are overwhelming me", {"academic_support"}),
    ("I feel very stressed and cannot relax", {"stress_management"}),
    ("I keep worrying and need coping techniques", {"stress_management"}),
    ("I want to talk to a counsellor or therapist", {"professional_support"}),
    ("where can I find a helpline to talk to someone", {"professional_support"}),
    ("looking for general tips to improve my mood and wellbeing", {"general_wellbeing"}),
    ("I get no sleep because of assignment deadlines", {"sleep_support", "academic_support"}),
    ("xyzzy quantum entanglement", set()),
]


class RankingSanityTests(Base):
    def test_17_text_ranking_sanity_checks(self):
        self.case_input = f"{len(SANITY_CASES)} hand-written free-text sentences (no needs ticked, rules not involved)"
        self.expected = ("REPORT ONLY. hit@1 / hit@3 = a recommended resource belongs to a sensible category. "
                         "These are my own hand-written expectations, NOT ground-truth labels and NOT an accuracy estimate.")
        by_id = {r["resource_id"]: r for r in self.engine.resources}
        for text, expected in SANITY_CASES:
            r = self.engine.recommend({"free_text": text})
            got = [set(by_id[i]["_categories"]) for i in ids(r)]
            if not expected:
                hit1 = hit3 = r["status"].startswith("fallback")
            else:
                hit1 = bool(got) and bool(got[0] & expected)
                hit3 = any(g & expected for g in got[:3])
            SANITY.append({"text": text, "expected": sorted(expected) or "fallback", "status": r["status"],
                           "top3": ids(r)[:3], "hit@1": hit1, "hit@3": hit3})
        n = len(SANITY)
        self.observed = {"cases": n, "hit@1": sum(s["hit@1"] for s in SANITY), "hit@3": sum(s["hit@3"] for s in SANITY),
                         "misses": [s["text"] for s in SANITY if not s["hit@3"]]}
        self.assertEqual(n, len(SANITY_CASES))  # structural check only: the hit rate is reported, not asserted


# ------------------------------------------------------------------ performance
class PerformanceTests(Base):
    def test_18_file_size_and_load_time(self):
        self.case_input = "load the .pkl 20 times (includes SHA-256 check of both JSON files)"
        self.expected = "reports size, median load time, peak memory while loading; median load < 2 s"
        times = []
        for _ in range(20):
            t0 = time.perf_counter()
            rec.ResourceRouter.load()
            times.append((time.perf_counter() - t0) * 1000)
        tracemalloc.start()
        rec.ResourceRouter.load()
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        PERF["model_file_kb"] = round(os.path.getsize(MODEL) / 1024, 1)
        PERF["load_ms"] = {"median": round(statistics.median(times), 2), "max": round(max(times), 2)}
        PERF["peak_python_memory_while_loading_mb"] = round(peak / 1024 / 1024, 2)
        self.observed = {k: PERF[k] for k in ("model_file_kb", "load_ms", "peak_python_memory_while_loading_mb")}
        self.assertLess(statistics.median(times), 2000)

    def test_19_recommendation_latency_and_throughput(self):
        self.case_input = "1,000 calls each of 3 input types after 50 warm-up calls (single thread)"
        self.expected = "reports median/p95/p99/max per call and calls per second; median < 50 ms (generous bound)"
        payloads = {
            "rules_only": {"needs": ["sleep_difficulties", "academic_workload"], "sleep_difficulty": "nearly_every_day", "region": "in"},
            "long_free_text": {"free_text": ("I have been unable to sleep because of assignment deadlines and I keep worrying about "
                                             "my exams. I need a study plan, some coping techniques and maybe someone to talk to. " * 3)[:480],
                               "worry_control": "more_than_half_the_days", "region": "au"},
            "fallback": {"free_text": "hello"},
        }
        report = {}
        for name, payload in payloads.items():
            for _ in range(50):
                self.engine.recommend(payload)
            times = []
            start = time.perf_counter()
            for _ in range(1000):
                t0 = time.perf_counter()
                self.engine.recommend(payload)
                times.append((time.perf_counter() - t0) * 1000)
            total = time.perf_counter() - start
            report[name] = {"median_ms": round(statistics.median(times), 3), "p95_ms": pct(times, .95),
                            "p99_ms": pct(times, .99), "max_ms": round(max(times), 3), "calls_per_second": round(1000 / total)}
            self.assertLess(statistics.median(times), 50)
        PERF["latency"] = report
        self.observed = report


# ------------------------------------------------------------------ runner
class RecordingResult(unittest.TextTestResult):
    def _record(self, test, status):
        ROWS.append({"name": test.id().split(".")[-1], "input": getattr(test, "case_input", None),
                     "expected": getattr(test, "expected", ""), "observed": getattr(test, "observed", None), "status": status})

    def addSuccess(self, test):
        super().addSuccess(test)
        self._record(test, "PASS")

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self._record(test, "FAIL")

    def addError(self, test, err):
        super().addError(test, err)
        self._record(test, "ERROR")


def short(value, limit=260) -> str:
    text = json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[:limit] + "..."


if __name__ == "__main__":
    try:
        rec.ResourceRouter.load()
    except rec.ResourceLoadError as exc:
        sys.exit(f"ERROR: {exc}\nThe tests need the saved model. Build it first with:\n  {rec.BUILD_COMMAND}")

    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules["__main__"])
    result = unittest.TextTestRunner(resultclass=RecordingResult, verbosity=0, stream=io.StringIO()).run(suite)
    print("=" * 100)
    for row in sorted(ROWS, key=lambda r: r["name"]):
        print(f"[{row['status']}] {row['name']}\n   input:    {short(row['input'])}\n"
              f"   expected: {row['expected']}\n   observed: {short(row['observed'])}")
    print("=" * 100)
    passed = sum(r["status"] == "PASS" for r in ROWS)
    print(f"{passed}/{result.testsRun} tests passed; failures={len(result.failures)} errors={len(result.errors)}")

    if SANITY:
        print("\nTEXT-RANKING SANITY CHECKS (hand-written; NOT ground truth, NOT an accuracy estimate)")
        for s in SANITY:
            mark = "ok  " if s["hit@3"] else "MISS"
            print(f"  [{mark}] hit@1={'Y' if s['hit@1'] else 'n'} hit@3={'Y' if s['hit@3'] else 'n'} "
                  f"expected={s['expected']} got={s['status']} {s['top3']}  <- \"{s['text']}\"")
        n = len(SANITY)
        print(f"  hit@1 = {sum(s['hit@1'] for s in SANITY)}/{n}, hit@3 = {sum(s['hit@3'] for s in SANITY)}/{n}")
    if PERF:
        print("\nPERFORMANCE (this machine only; single thread; tiny 11-resource catalogue)")
        print(json.dumps(PERF, indent=2))
    for _, tb in result.failures + result.errors:
        print(tb)
    raise SystemExit(0 if result.wasSuccessful() else 1)
