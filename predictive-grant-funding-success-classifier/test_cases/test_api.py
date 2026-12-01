"""
Operational Validation Script for Predictive Grant Funding Success Classifier API
Tests GET /health and POST /predict endpoints on port 9103 (or specified port).
"""
import sys
import json
import urllib.request
import urllib.error

BASE_URL = "http://127.0.0.1:9103"

SAMPLE_PAYLOAD = {
    "proposal_length": 3200,
    "requested_budget": 180000,
    "methodology_type": "mixed_methods",
    "agency": "NSF",
    "strategic_alignment_score": 0.85,
    "team_size": 5,
    "avg_team_experience_years": 12.0,
    "prior_grants_won": 3,
    "avg_publication_count": 30,
    "reviewer_focus_match": 0.80
}

def test_health():
    url = f"{BASE_URL}/health"
    print(f"[TEST] Calling GET {url}...")
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read().decode())
            print(f"[SUCCESS] Health check response: {data}")
            assert data.get("status") == "ok", "Status is not ok"
            return True
    except Exception as e:
        print(f"[ERROR] Health check failed: {e}")
        return False

def test_predict():
    url = f"{BASE_URL}/predict"
    print(f"[TEST] Calling POST {url} with sample payload...")
    json_data = json.dumps(SAMPLE_PAYLOAD).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=json_data,
        headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read().decode())
            print(f"[SUCCESS] Prediction response: {json.dumps(data, indent=2)}")
            assert "funded_prediction" in data, "Missing funded_prediction"
            assert "funding_probability" in data, "Missing funding_probability"
            return True
    except Exception as e:
        print(f"[ERROR] Prediction failed: {e}")
        return False

if __name__ == "__main__":
    print("=" * 60)
    print("      GRANT FUNDING CLASSIFIER API VALIDATION SERVICE      ")
    print("=" * 60)
    h_ok = test_health()
    p_ok = test_predict()
    
    if h_ok and p_ok:
        print("\n[ALL TESTS PASSED SUCCESSFULLY!]")
        sys.exit(0)
    else:
        print("\n[TEST FAILURES DETECTED!]")
        sys.exit(1)
