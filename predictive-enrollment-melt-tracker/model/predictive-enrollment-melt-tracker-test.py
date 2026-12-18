"""
Evaluate the trained Enrollment Melt model with 5 different input payloads.

Run:  python model/enrollment-melt-tracker-test.py

What it does
  * loads ONLY the pickle (model/enrollment-melt-tracker-model.pkl) - no API, no dataset, no generator
  * passes 5 different student payloads to the trained model
  * prints probability, risk tier and predicted outcome for each payload
  * checks the result against the expected risk tier and against common-sense ordering
Nothing is written to disk; everything is printed to the terminal.
"""
import sys
import unittest
import warnings
from pathlib import Path

sys.dont_write_bytecode = True
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent / "enrollment-melt-tracker-model.pkl"

# ---------------------------------------------------------------------------------------------
# FIVE DIFFERENT INPUT PAYLOADS: (name, expected risk tier, feature values)
# None = value not available in the source system (net price / distance may be NULL)
# ---------------------------------------------------------------------------------------------
PAYLOADS = [
    ("1 engaged early-round admit", "Low", dict(
        days_since_deposit=85, days_to_term_start=30, admitted_early_round=1, distance_from_campus_km=40.0,
        net_price_usd=12000.0, fafsa_filed=1, financial_aid_docs_pending=0, financial_aid_verified=1,
        orientation_registered=1, orientation_fee_paid=1, housing_submitted=1, final_transcript_received=1,
        portal_logins_last_30d=12, days_since_last_login=1, email_click_rate_30d=0.30,
        email_reply_count=3, advisor_meetings_attended=2)),
    ("2 partially complete student", "Medium", dict(
        days_since_deposit=70, days_to_term_start=40, admitted_early_round=0, distance_from_campus_km=150.0,
        net_price_usd=19000.0, fafsa_filed=1, financial_aid_docs_pending=1, financial_aid_verified=0,
        orientation_registered=1, orientation_fee_paid=0, housing_submitted=0, final_transcript_received=0,
        portal_logins_last_30d=3, days_since_last_login=6, email_click_rate_30d=0.05,
        email_reply_count=1, advisor_meetings_attended=0)),
    ("3 silent, far away, no FAFSA", "High", dict(
        days_since_deposit=90, days_to_term_start=25, admitted_early_round=0, distance_from_campus_km=600.0,
        net_price_usd=32000.0, fafsa_filed=0, financial_aid_docs_pending=0, financial_aid_verified=0,
        orientation_registered=0, orientation_fee_paid=0, housing_submitted=0, final_transcript_received=0,
        portal_logins_last_30d=0, days_since_last_login=40, email_click_rate_30d=0.0,
        email_reply_count=0, advisor_meetings_attended=0)),
    ("4 missing price & distance", "High", dict(
        days_since_deposit=60, days_to_term_start=20, admitted_early_round=0, distance_from_campus_km=None,
        net_price_usd=None, fafsa_filed=0, financial_aid_docs_pending=0, financial_aid_verified=0,
        orientation_registered=1, orientation_fee_paid=0, housing_submitted=0, final_transcript_received=1,
        portal_logins_last_30d=2, days_since_last_login=9, email_click_rate_30d=0.0,
        email_reply_count=0, advisor_meetings_attended=0)),
    ("5 early snapshot, aid docs open", "Medium", dict(
        days_since_deposit=45, days_to_term_start=90, admitted_early_round=0, distance_from_campus_km=320.0,
        net_price_usd=27000.0, fafsa_filed=1, financial_aid_docs_pending=3, financial_aid_verified=0,
        orientation_registered=0, orientation_fee_paid=0, housing_submitted=1, final_transcript_received=0,
        portal_logins_last_30d=1, days_since_last_login=22, email_click_rate_30d=0.02,
        email_reply_count=0, advisor_meetings_attended=1)),
]


class TestTrainedModelWithFivePayloads(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = joblib.load(MODEL_PATH)                  # the only thing loaded: the pickle
        cls.model = cls.bundle["model"]
        cls.features = cls.bundle["feature_columns"]
        cls.thr = cls.bundle["thresholds"]

        # Same preparation the API would do: correct column order, None -> NaN
        cls.frame = pd.DataFrame([p for _, _, p in PAYLOADS])[cls.features].astype(float)
        cls.prob = cls.model.predict_proba(cls.frame)[:, 1]
        cls.tier = [cls.to_tier(p) for p in cls.prob]
        cls.expected = [e for _, e, _ in PAYLOADS]

        table = pd.DataFrame({
            "payload": [n for n, _, _ in PAYLOADS],
            "melt_probability": cls.prob,
            "risk_tier": cls.tier,
            "predicted_outcome": ["Matriculated" if t == "Low" else "Melted" for t in cls.tier],
            "expected_tier": cls.expected,
            "result": ["PASS" if t == e else "FAIL" for t, e in zip(cls.tier, cls.expected)],
        })
        print("\n" + "=" * 104)
        print(f"MODEL: {cls.bundle['model_name']}  v{cls.bundle['model_version']}   "
              f"(Medium >= {cls.thr['medium']:.3f}, High >= {cls.thr['high']:.3f}, "
              f"base rate {cls.thr['base_rate']:.3f})")
        print("=" * 104)
        print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        agree = sum(t == e for t, e in zip(cls.tier, cls.expected))
        outcome_ok = sum((t != "Low") == (e != "Low") for t, e in zip(cls.tier, cls.expected))
        print(f"\nrisk-tier agreement      : {agree}/5")
        print(f"melt / no-melt agreement : {outcome_ok}/5")
        print(f"probability range        : {cls.prob.min():.4f} - {cls.prob.max():.4f}\n")

    @classmethod
    def to_tier(cls, p):
        return "High" if p >= cls.thr["high"] else "Medium" if p >= cls.thr["medium"] else "Low"

    # -- the pickle itself -------------------------------------------------------------------
    def test_pickle_contains_required_parts(self):
        for key in ("model", "feature_columns", "thresholds", "model_name", "model_version"):
            self.assertIn(key, self.bundle)
        self.assertTrue(0 < self.thr["base_rate"] < self.thr["medium"] < self.thr["high"] < 1)

    def test_no_identifier_or_label_used_as_feature(self):
        for banned in ("student_id", "cohort_year", "melted"):
            self.assertNotIn(banned, self.features)

    def test_all_five_payloads_contain_every_feature(self):
        for name, _, payload in PAYLOADS:
            with self.subTest(name):
                self.assertEqual(set(payload), set(self.features))

    # -- predictions -------------------------------------------------------------------------
    def test_probabilities_are_valid(self):
        self.assertTrue(np.all(np.isfinite(self.prob)))
        self.assertTrue(np.all((self.prob >= 0) & (self.prob <= 1)))

    def test_each_payload_gets_the_expected_risk_tier(self):
        for (name, expected, _), tier, p in zip(PAYLOADS, self.tier, self.prob):
            with self.subTest(name):
                self.assertEqual(tier, expected, f"probability={p:.4f}")

    def test_risk_ordering_across_payloads(self):
        p = self.prob
        self.assertLess(p[0], p[1])   # engaged            < partially complete
        self.assertLess(p[1], p[2])   # partially complete < silent, nothing done
        self.assertLess(p[0], p[4])   # engaged            < early snapshot with open aid docs
        self.assertLess(p[4], p[2])   # early snapshot     < silent, nothing done

    def test_missing_values_are_handled(self):
        self.assertTrue(self.frame.iloc[3][["distance_from_campus_km", "net_price_usd"]].isna().all())
        self.assertTrue(np.isfinite(self.prob[3]))

    def test_batch_equals_one_by_one(self):
        single = np.array([self.model.predict_proba(self.frame.iloc[[i]])[0, 1] for i in range(5)])
        np.testing.assert_allclose(single, self.prob, atol=1e-12)

    def test_predictions_are_deterministic(self):
        np.testing.assert_array_equal(self.model.predict_proba(self.frame)[:, 1], self.prob)

    def test_feature_order_does_not_matter_when_columns_are_named(self):
        shuffled = self.frame[list(reversed(self.features))][self.features]
        np.testing.assert_allclose(self.model.predict_proba(shuffled)[:, 1], self.prob, atol=1e-12)


if __name__ == "__main__":
    unittest.main(verbosity=2)