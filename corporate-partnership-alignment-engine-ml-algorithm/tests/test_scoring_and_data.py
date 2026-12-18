import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from model.artifacts import load_bundle, save_bundle
from model.inference import MatchingModel
from model.scoring import score_pair


ROOT = Path(__file__).resolve().parents[1]


def test_shared_pair_scoring_is_independent_of_other_candidates():
    weights = {"embed": 0.5, "skill": 0.3, "graph": 0.2}
    idf = {"rare skill": 2.0, "common skill": 0.5}
    pair = score_pair(0.4, {"rare skill", "common skill"}, {"rare skill"}, idf, weights)
    # Scores accept only pair inputs; adding/reordering unrelated records cannot change them.
    reordered = score_pair(0.4, set(["common skill", "rare skill"]), set(["rare skill"]), idf, weights)
    assert pair == reordered
    assert pair["score"] == pytest.approx(0.5 * 0.4 + 0.3 * 0.5 + 0.2 * (2 / 2.5))


def test_safe_artifact_rejects_checksum_and_version_errors(tmp_path):
    vectorizer = __import__("sklearn.feature_extraction.text", fromlist=["TfidfVectorizer"]).TfidfVectorizer()
    matrix = vectorizer.fit_transform(["one two", "two three"]).toarray().astype("float32")
    meta = {
        "model_version": "2.0.0", "embedder": "tfidf", "weights": {"embed": 0.5, "skill": 0.3, "graph": 0.2},
        "company_ids": ["c1"], "university_ids": ["u1", "u2"], "company_names": ["C"], "university_names": ["U1", "U2"],
        "company_skills": [[]], "university_skills": [[], []], "skill_vocab": [], "skill_weight": {},
    }
    score = __import__("numpy").array([[0.5, 0.25]], dtype="float32")
    component = __import__("numpy").array([[0.2, 0.1]], dtype="float32")
    arrays = {"sim": score, "cov": component, "aa": component, "score": 0.5 * score + 0.3 * component + 0.2 * component, "uni_emb": matrix}
    metadata_path = tmp_path / "model.json"
    arrays_path = tmp_path / "model.npz"
    save_bundle(metadata_path, arrays_path, meta, arrays, vectorizer)
    loaded_meta, loaded_arrays, loaded_vectorizer = load_bundle(metadata_path, arrays_path)
    assert loaded_meta["model_version"] == "2.0.0"
    assert loaded_vectorizer.transform(["one"]).shape == (1, len(vectorizer.vocabulary_))
    with arrays_path.open("ab") as target:
        target.write(b"modified")
    with pytest.raises(ValueError, match="checksum"):
        load_bundle(metadata_path, arrays_path)

    meta["model_version"] = "1.0.0"
    save_bundle(metadata_path, arrays_path, meta, arrays, vectorizer)
    with pytest.raises(ValueError, match="Incompatible model version"):
        load_bundle(metadata_path, arrays_path)


def test_herd_field_aggregation_reconciles_official_all_rows(tmp_path):
    path = tmp_path / "herd.csv"
    rows = []
    definitions = {
        "Federal expenditures by field and agency": [
            ("Computer and information sciences, all", "100", "i"),
            ("Engineering, all", "90", ""),
            ("Engineering, civil", "20", ""),
            ("Engineering, mechanical", "70", ""),
            ("All", "190", ""),
        ],
        "Nonfederal expenditures by field and source": [
            ("Computer and information sciences, all", "30", ""),
            ("Engineering, all", "50", ""),
            ("Engineering, civil", "10", ""),
            ("Engineering, mechanical", "40", ""),
            ("All", "80", ""),
        ],
    }
    for question, fields in definitions.items():
        for field, value, status in fields:
            rows.append({"inst_id": "000001", "ncses_inst_id": "U0000001", "year": "2024", "question": question, "row": field, "column": "Total", "data": value, "status": status})
    pd.DataFrame(rows).to_csv(path, index=False)
    spec = importlib.util.spec_from_file_location("herd_features", ROOT / "data" / "herd_research_fields.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    aggregated, report = module.aggregate(path)
    assert aggregated.inst_id.eq("000001").all()
    assert report["question_reconciliation"]["federal"]["exact_matches"] == 1
    civil = aggregated[aggregated.research_field.eq("Engineering, civil")].iloc[0]
    assert civil.total_expenditures_thousands == 30
    assert civil.total_status == "reported"
    computer = aggregated[aggregated.research_field.eq("Computer and information sciences, all")].iloc[0]
    assert computer.federal_expenditures_thousands == 100
    assert computer.federal_status == "imputed"
    assert computer.total_status == "imputed"
    assert not aggregated.research_field.eq("Engineering, all").any()


def test_importance_filter_uses_im_scale_and_excludes_suppressed_or_irrelevant():
    spec = importlib.util.spec_from_file_location("onet_preprocess", ROOT / "data" / "corporate-partnership-alignment-engine-ml-algorithm-company-dataset-preprocess.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = pd.DataFrame({
        "Scale ID": ["IM", "IM", "LV", "IM", "IM"],
        "Data Value": [3.0, 4.0, 5.0, 4.0, 2.9],
        "Recommend Suppress": ["N", "Y", "N", "N", "N"],
        "Not Relevant": [pd.NA, "N", "N", "Y", "N"],
    })
    assert len(module.filter_important_ratings(rows)) == 1


def test_only_sourced_reviewed_aliases_are_activated(tmp_path):
    train_path = ROOT / "model" / "corporate-partnership-alignment-engine-ml-algorithm-train.py"
    spec = importlib.util.spec_from_file_location("alignment_train", train_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path = tmp_path / "aliases.csv"
    pd.DataFrame([
        {"alias": "js", "canonical_skill": "programming", "source_name": "Review", "source_url": "https://example.org/source", "source_version": "1", "verification_status": "verified", "reviewer_id": "reviewer-1"},
        {"alias": "bad alias", "canonical_skill": "programming", "source_name": "", "source_url": "", "source_version": "", "verification_status": "pending", "reviewer_id": ""},
    ]).to_csv(path, index=False)
    aliases, provenance, pending = module.load_verified_skill_aliases({"programming"}, path)
    assert aliases == {"js": ["programming"]}
    assert provenance["js"]["verification_status"] == "verified"
    assert pending == 1


def test_company_ingest_requires_sources_and_explicit_replacement(tmp_path):
    spec = importlib.util.spec_from_file_location("company_importer", ROOT / "data" / "import_verified_companies.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = tmp_path / "source.csv"
    row = {
        "company_id": "SEC-0000001", "company_name": "Example Corp", "industry": "Manufacturing",
        "company_location": "US", "company_description": "Source-quoted business description",
        "required_skills": "", "research_areas": "", "training_needs": "", "collaboration_interests": "",
        "source_name": "Official company filing", "source_url": "https://example.org/filing",
        "source_license": "Public filing", "source_version": "2026-Q4", "collection_date": "2026-12-18",
        "verification_scope": "legal name and listed business description", "verification_status": "verified",
        "reviewer_id": "reviewer-1", "review_status": "approved", "replaces_company_id": "SYN-C0001",
    }
    pd.DataFrame([row]).to_csv(source, index=False)
    staged = tmp_path / "staged.csv"
    module.validate_and_stage(source, staged)
    synthetic = tmp_path / "synthetic.csv"
    pd.DataFrame([{"record_type": "SYNTHETIC", "company_id": "SYN-C0001", "company_name": "Fictional Company 0001"}, {"record_type": "SYNTHETIC", "company_id": "SYN-C0002", "company_name": "Fictional Company 0002"}]).to_csv(synthetic, index=False)
    active = tmp_path / "active.csv"
    result = module.activate_reviewed_profiles(staged, active, synthetic)
    profiles = pd.read_csv(active, dtype=str, keep_default_na=False)
    assert result["verified_records"] == 1
    assert result["synthetic_records"] == 1
    assert set(profiles.company_id) == {"SEC-0000001", "SYN-C0002"}
    assert profiles.loc[profiles.company_id.eq("SEC-0000001"), "verification_status"].item() == "verified"


def test_exact_software_example_does_not_become_generic_skill_mapping():
    metadata_path = ROOT / "model" / "corporate-partnership-alignment-engine-ml-algorithm-model.json"
    arrays_path = ROOT / "model" / "corporate-partnership-alignment-engine-ml-algorithm-model.npz"
    if not metadata_path.exists():
        pytest.skip("Run training to build the safe model before model-catalog checks")
    model = MatchingModel.load_safe(metadata_path, arrays_path)
    example = next(iter(model._software_example_lookup))
    mapping = model.map_skills([example])[example]
    assert mapping["method"] == "none"
    assert mapping["matched"] == []
    assert mapping["contextual_candidates"]["mapping_note"].startswith("O*NET links examples")


def test_profiles_have_explicit_source_and_verification_state():
    companies = pd.read_csv(ROOT / "data" / "corporate-partnership-alignment-engine-ml-algorithm-synthetic-company-dataset.csv", dtype=str, keep_default_na=False)
    universities = pd.read_csv(ROOT / "data" / "corporate-partnership-alignment-engine-ml-algorithm-synthetic-university-dataset.csv", dtype=str, keep_default_na=False)
    required = {"source_attribution", "source_license", "source_version", "source_collection_date", "verification_status"}
    assert len(companies) == 120
    assert required.issubset(companies.columns)
    assert companies.verification_status.eq("synthetic_not_verified").all()
    assert len(universities) == 60
    assert universities.identity_verification_status.eq("official_source_identity").all()
    assert universities.capability_verification_status.eq("synthetic_not_verified").all()
    assert universities.herd_research_expenditures_by_field.ne("").all()


def test_fixed_vectorizer_scores_do_not_depend_on_candidate_batch_or_order():
    model = MatchingModel.load_safe(
        ROOT / "model" / "corporate-partnership-alignment-engine-ml-algorithm-model.json",
        ROOT / "model" / "corporate-partnership-alignment-engine-ml-algorithm-model.npz",
    )
    app_spec = importlib.util.spec_from_file_location("alignment_app_for_stability", ROOT / "app.py")
    api = importlib.util.module_from_spec(app_spec)
    app_spec.loader.exec_module(api)
    frame, texts, _ = api.load_company_dataset()
    query = texts[0]
    query_vector = model.vectorizer.transform([query])
    candidate_vector = model.vectorizer.transform([texts[1]])
    original = float((candidate_vector @ query_vector.T).toarray()[0, 0])
    extended = model.vectorizer.transform([*texts[1:], "A newly added unrelated company profile"])
    reordered = model.vectorizer.transform(list(reversed(texts[1:])))
    assert float((extended[0] @ query_vector.T).toarray()[0, 0]) == pytest.approx(original, abs=1e-8)
    assert float((reordered[-1] @ query_vector.T).toarray()[0, 0]) == pytest.approx(original, abs=1e-8)
