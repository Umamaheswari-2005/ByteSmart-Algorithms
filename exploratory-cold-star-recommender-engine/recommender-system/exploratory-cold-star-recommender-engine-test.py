"""Regression, ranking, data and HTTP tests. Run with python3 -m pytest -q."""
import importlib.util
from pathlib import Path
import sys
import time

import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("recommender", Path(__file__).with_name("exploratory-cold-star-recommender-engine-recommender-system.py"))
r = importlib.util.module_from_spec(spec); sys.modules[spec.name] = r; spec.loader.exec_module(r)
sys.path.insert(0, str(ROOT))
import app

@pytest.fixture(scope="module")
def bundle():
    return r.load_recommender()

def clear_rate_limiter():
    with app.rate_limit_lock:
        app.rate_limit_buckets.clear()

def test_catalog_identity_duplicates_entities_and_subject_normalization(bundle):
    courses = bundle["courses"]
    assert courses.course_id.is_unique
    assert courses.subject.str.fullmatch(r"[A-Z0-9]+", na=True).all()
    assert not courses.course_title.str.contains("&amp;", case=False).any()
    assert courses.course_id.notna().all()
    assert bundle["model_version"].startswith("tfidf-cosine-v2:")

def test_catalog_integrity_manifest_rejects_changes(tmp_path):
    import hashlib, json
    catalog = tmp_path / "catalog.csv"
    catalog.write_text("Name,Subject,Description\nBiology,BIOL,Cells and genetics\n")
    catalog.with_suffix(".manifest.json").write_text(json.dumps({"catalog_sha256": hashlib.sha256(catalog.read_bytes()).hexdigest()}))
    assert r.load_recommender(csv_path=catalog)["courses"].iloc[0].course_title == "Biology"
    catalog.write_text(catalog.read_text() + "Physics,PHYS,Motion\n")
    with pytest.raises(ValueError, match="integrity"):
        r.load_recommender(csv_path=catalog)

def test_same_title_distinct_catalog_records_remain_distinct(tmp_path):
    catalog = tmp_path / "catalog.csv"
    catalog.write_text("Name,Subject,Year,Term,Description\nSeminar,CS,2026,Fall,Algorithms and complexity\nSEMINAR,CS,2026,Fall, algorithms AND complexity \nSeminar,CS,2026,Fall,Ethics and computing\n")
    courses = r.prepare_courses(catalog)
    assert len(courses) == 2
    assert courses.course_id.nunique() == 2

def test_aliases_plural_and_concept_query_rankings(bundle):
    assert r.normalize_text("studies policies") == "study policy"
    result = r.recommend_courses("Intro to ML", "CS", "models and predictions", 5, bundle)
    titles = [x["course_title"].casefold() for x in result["related_courses"]]
    assert titles and all("intro to ml" not in t for t in titles)
    ranked = r.recommend_courses("Introduction to machine learning", "CS", "models, prediction and data", 5, bundle)
    assert ranked["related_courses"][0]["course_title"] == "Machine Learning"
    climate = r.recommend_courses("Climate Change and Sustainability", "ENVS", "climate systems conservation global warming", 5, bundle)
    assert "climate" in climate["related_courses"][0]["course_title"].casefold()
    assert len({x["course_id"] for x in result["related_courses"]}) == len(titles)
    assert {x["course_id"] for x in result["related_courses"]}.issubset(set(bundle["courses"].course_id))
    assert all(x["similarity_score"] >= result["similarity_threshold"] for x in result["related_courses"])

def test_same_title_distinct_course_is_filtered_and_delivery_metadata(bundle):
    title = bundle["courses"].iloc[0].course_title
    out = r.recommend_courses(title, "", "", 20, bundle)
    assert all(x["course_title"].casefold() != title.casefold() for x in out["related_courses"])
    assert all(isinstance(x["delivery_types"], list) for x in out["related_courses"])
    with pytest.raises(ValueError, match="not present"):
        r.recommend_courses("Climate", "", "climate", 5, bundle, delivery_type="Not a real mode")

def test_explanations_strength_and_threshold(bundle):
    out = r.recommend_courses("Climate Change", "ENVS", "climate systems global warming", 10, bundle)
    assert all(x["strength"] in {"weak", "moderate", "strong"} and x["explanation"] for x in out["related_courses"])
    assert not r.recommend_courses("zzzxqv", "", "", 5, bundle)["related_courses"]

def test_human_precision_metric():
    assert r.precision_at_k(["a", "b", "c"], {"b", "c"}, 2) == 0.5
    assert r.recall_at_k(["a", "b", "c"], {"b", "c"}, 2) == 0.5
    assert r.ndcg_at_k(["b", "a", "c"], {"b", "c"}, 2) > 0.6

def test_human_label_evaluation_and_bm25_comparison(tmp_path):
    labels = tmp_path / "labels.jsonl"
    labels.write_text('{"query":"q","ranked_ids":["a","b","c"],"relevant_ids":["a","c"],"bm25_ranked_ids":["c","b","a"]}\n')
    metrics = r.evaluate_labels(labels, k=2)
    assert metrics["precision_at_k"] == 0.5 and metrics["recall_at_k"] == 0.5
    assert "bm25_ndcg_at_k" in metrics and metrics["labelled_queries"] == 1

def test_bm25_comparison_baseline(bundle):
    tfidf = r.recommend_courses("machine learning", "CS", "predictive models", 5, bundle)
    bm25 = r.compare_bm25("machine learning predictive models", bundle, 5)
    assert bm25["baseline"] == "BM25" and len(bm25["ranked_course_ids"]) == 5
    assert len({x["course_id"] for x in tfidf["related_courses"]}) == tfidf["recommendations_found"]

def test_input_validation(bundle):
    for params in [("", "", "", 5), ("x" * 201, "", "", 5), ("valid", "", "", 21)]:
        with pytest.raises(ValueError): r.recommend_courses(*params, model_bundle=bundle)

def test_recommendation_deadline_interrupts_scoring(bundle, monkeypatch):
    def delayed_similarity(*args, **kwargs):
        time.sleep(.02)
        from sklearn.metrics.pairwise import cosine_similarity
        return cosine_similarity(*args, **kwargs)
    monkeypatch.setattr(r, "cosine_similarity", delayed_similarity)
    with pytest.raises(TimeoutError, match="time limit"):
        r.recommend_courses("Climate Change", "ENVS", "climate systems", 5, bundle, timeout_seconds=.005)

def test_rate_limiter_enforces_burst_and_refill(monkeypatch):
    monkeypatch.setattr(app, "RATE_LIMIT_PER_MINUTE", 60)
    monkeypatch.setattr(app, "RATE_LIMIT_BURST", 2)
    app.rate_limit_buckets.clear()
    assert app.consume_recommendation_token("unit-client", now=100) == (True, 0)
    assert app.consume_recommendation_token("unit-client", now=100) == (True, 0)
    allowed, retry_after = app.consume_recommendation_token("unit-client", now=100)
    assert not allowed and retry_after == 1
    assert app.consume_recommendation_token("unit-client", now=101) == (True, 0)

def test_api_returns_429_when_per_client_bucket_is_empty(monkeypatch):
    monkeypatch.setattr(app, "RATE_LIMIT_PER_MINUTE", 1)
    monkeypatch.setattr(app, "RATE_LIMIT_BURST", 1)
    app.rate_limit_buckets.clear()
    with TestClient(app.app) as client:
        assert client.post("/recommend", json={"course_title": "Climate Change"}).status_code == 200
        limited = client.post("/recommend", json={"course_title": "Climate Change"})
        assert limited.status_code == 429
        assert int(limited.headers["Retry-After"]) >= 1

def test_api_returns_504_for_recommendation_timeout(monkeypatch):
    monkeypatch.setattr(app, "recommend_courses", lambda *args, **kwargs: (_ for _ in ()).throw(TimeoutError("deadline")))
    clear_rate_limiter()
    with TestClient(app.app) as client:
        assert client.post("/recommend", json={"course_title": "Climate Change"}).status_code == 504

def test_service_health_validation_and_actual_failure():
    clear_rate_limiter()
    with TestClient(app.app) as client:
        assert client.get("/live").status_code == 200
        health = client.get("/health").json()
        assert health["model_loaded"] and health["courses_indexed"] > 0
        assert health["model_version"].startswith("tfidf-cosine-v2:")
        metrics_before = client.get("/metrics").json()
        assert metrics_before["requests_total"] > 0
        assert client.post("/recommend", json={"course_title": "AI", "top_n": 0}).status_code == 422
        assert client.post("/recommend", json={"course_title": "AI", "unexpected": True}).status_code == 422
        assert client.post("/recommend", json={"course_title": "AI", "description": "x" * 5001}).status_code == 422
        assert client.post("/recommend", json={"course_title": "AI"}, headers={"Content-Length": "12001"}).status_code == 413
        observed = client.get("/metrics").json()
        assert observed["client_rejections_total"] >= metrics_before["client_rejections_total"] + 1
        assert observed["server_errors_total"] == metrics_before["server_errors_total"]
        assert client.post("/recommend", json={"course_title": "Climate change", "subject": "ENVS"}).status_code == 200

def test_service_surfaces_recommendation_failure_as_500(monkeypatch):
    monkeypatch.setattr(app, "recommend_courses", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("injected failure")))
    clear_rate_limiter()
    with TestClient(app.app) as client:
        assert client.post("/recommend", json={"course_title": "Climate change"}).status_code == 500

def test_failed_catalogue_refresh_retains_previous_model(monkeypatch):
    previous = {"courses": pd.DataFrame([{"course_id": "old"}]), "catalog_sha256": "old"}
    app.model_bundle = previous
    monkeypatch.setenv("RECOMMENDER_ADMIN_TOKEN", "test-token")
    monkeypatch.setattr(app, "load_recommender", lambda: (_ for _ in ()).throw(ValueError("bad catalog")))
    with TestClient(app.app) as client:
        # Lifespan reloads app bundle; test the refresh's atomic replacement behavior separately.
        app.model_bundle = previous
        response = client.post("/admin/refresh", headers={"X-Admin-Token": "test-token"})
        assert response.status_code == 503
        assert app.model_bundle is previous

def test_configured_api_authentication(monkeypatch):
    monkeypatch.setenv("RECOMMENDER_API_TOKEN", "secret")
    clear_rate_limiter()
    with TestClient(app.app) as client:
        payload = {"course_title": "Climate Change", "subject": "ENVS"}
        assert client.post("/recommend", json=payload).status_code == 401
        assert client.post("/recommend", json=payload, headers={"Authorization": "Bearer secret"}).status_code == 200

def test_production_mode_fails_closed_without_api_token(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.delenv("RECOMMENDER_API_TOKEN", raising=False)
    with TestClient(app.app) as client:
        health = client.get("/health").json()
        assert not health["model_loaded"]
        assert "requires RECOMMENDER_API_TOKEN" in health["detail"]
        assert client.post("/recommend", json={"course_title": "AI"}).status_code == 503
