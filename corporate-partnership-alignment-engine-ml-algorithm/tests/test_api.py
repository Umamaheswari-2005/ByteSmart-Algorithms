from fastapi.testclient import TestClient

import app
import pandas as pd
import json


def test_readiness_and_bidirectional_recommendations():
    with TestClient(app.app) as client:
        ready = client.get("/ready")
        assert ready.status_code == 200
        assert ready.json()["status"] == "ready"

        company_id = str(app.model.cids[0])
        existing = client.get(f"/recommend/{company_id}")
        assert existing.status_code == 200
        assert existing.json()["count"] == 5
        assert existing.json()["data_provenance"]["company_profiles"] == "synthetic_development"

        custom = client.post(
            "/recommend",
            json={"description": "machine learning research", "required_skills": ["machine learning"]},
        )
        assert custom.status_code == 200
        assert custom.json()["recommendations"]
        assert "skill_mapping" in custom.json()
        assert custom.json()["score_interpretation"].endswith("probability.")

        reverse = client.post(
            "/match",
            json={"research_interests": ["machine learning"], "graduate_skills": ["machine learning"]},
        )
        assert reverse.status_code == 200
        assert reverse.json()["recommendations"]
        assert "unmapped_skills" in reverse.json()


def test_api_rejects_unknown_company_and_silent_fields():
    with TestClient(app.app) as client:
        assert client.get("/recommend/UNKNOWN-COMPANY").status_code == 404
        response = client.post("/recommend", json={"description": "x", "silently_dropped": True})
        assert response.status_code == 422


def test_objective_aware_matching_uses_explicit_objective_and_explanations():
    with TestClient(app.app) as client:
        company_id = str(app.model.cids[0])
        for objective in ("research_sponsorship", "corporate_training", "hiring_pipeline"):
            response = client.get(f"/recommend/{company_id}?k=3&partnership_objective={objective}")
            assert response.status_code == 200
            result = response.json()
            assert result["partnership_objective"] == objective
            assert result["recommendations"]
            expected_weights = {
                "research_sponsorship": {"embed": 0.55, "skill": 0.2, "graph": 0.25},
                "corporate_training": {"embed": 0.4, "skill": 0.4, "graph": 0.2},
                "hiring_pipeline": {"embed": 0.3, "skill": 0.5, "graph": 0.2},
            }[objective]
            for rec in result["recommendations"]:
                assert rec["partnership_objective"] == objective
                assert rec["explanation"]["objective_rationale"]
                assert rec["explanation"]["confidence"].startswith("uncalibrated")
                assert rec["explanation"]["weights"] == expected_weights

        training = client.post("/recommend", json={
            "partnership_objective": "corporate_training",
            "training_needs": ["graduate training in data analysis and engineering"],
            "job_titles": ["data scientist"], "k": 3,
        })
        assert training.status_code == 200, training.text
        assert training.json()["partnership_objective"] == "corporate_training"

        reverse = client.post("/match", json={
            "partnership_objective": "hiring_pipeline",
            "graduate_skills": ["programming"],
            "academic_programs": ["computer science"],
            "graduation_outcomes": ["graduates employed in software engineering"],
            "k": 3,
        })
        assert reverse.status_code == 200, reverse.text
        assert reverse.json()["partnership_objective"] == "hiring_pipeline"

        invalid = client.post("/recommend", json={"description": "test", "partnership_objective": "job_search"})
        assert invalid.status_code == 422


def test_equivalent_pair_scores_agree_across_all_recommendation_routes():
    with TestClient(app.app) as client:
        company_index, university_index = 0, 0
        company_id = str(app.model.cids[company_index])
        university_id = str(app.model.uids[university_index])
        stored_company = client.get(f"/recommend/{company_id}?k=60").json()["recommendations"]
        expected = next(item["score"] for item in stored_company if item["university_id"] == university_id)

        custom_company = client.post("/recommend", json={
            "description": app.company_texts[company_index],
            "required_skills": sorted(app.model.c_skills[company_index]),
            "k": 60,
        })
        assert custom_company.status_code == 200
        company_pair = next(item["score"] for item in custom_company.json()["recommendations"] if item["university_id"] == university_id)

        university = pd.read_csv(app.DATA_DIR / "corporate-partnership-alignment-engine-ml-algorithm-synthetic-university-dataset.csv", dtype=str, keep_default_na=False)
        row = university[university.university_id.eq(university_id)].iloc[0]
        herd_fields = [item["field"] for item in json.loads(row.herd_research_expenditures_by_field) if item.get("total_usd") and item.get("total_status") in {"reported", "imputed", "estimated", "partial"}]
        reverse = client.post("/match", json={
            "research_interests": [row.research_areas],
            "faculty_expertise": [row.faculty_expertise],
            "academic_programs": [row.academic_programs],
            "herd_research_fields": herd_fields,
            "research_capability_summary": row.research_capability_summary,
            "graduate_skills": sorted(app.model.u_skills[university_index]),
            "k": 120,
        })
        assert reverse.status_code == 200
        reverse_pair = next(item["score"] for item in reverse.json()["recommendations"] if item["company_id"] == company_id)
        assert abs(expected - company_pair) < 0.0001
        assert abs(expected - reverse_pair) < 0.0001
