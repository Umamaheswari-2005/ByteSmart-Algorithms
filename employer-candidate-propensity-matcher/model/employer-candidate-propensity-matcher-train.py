#!/usr/bin/env python3
"""
Employer-candidate propensity matcher - training
================================================

Predicts P(candidate is hired) for one (resume, job description) application.

This file is the *single source of truth* for parsing and feature engineering.
``app.py`` and ``employer-candidate-propensity-matcher-test.py`` import it, so
training and serving can never drift apart (no train/serve skew).

Pipeline
    1. load the ATS export, drop every post-outcome column (``final_stage``) from the
       feature path
    2. time-and-group split: job-description groups are ordered by first application date (70 / 15 / 15), so
       the model is always tested on the *future* and on *jobs it has never seen*
    3. parse free text -> features (skill lexicon, required/preferred split,
       experience range, education level, title match, TF-IDF cosine)
    4. grouped cross-validation on the training period to choose between
       logistic regression, XGBoost and XGBoost with monotonic constraints
    5. refit the winner, early-stop and Platt-calibrate on the validation period
    6. evaluate ONCE on the untouched test period; print everything to the terminal
    7. save only the model bundle (.pkl)

Features and how they are calculated (all collectable from a normal ATS)
    weighted_coverage        sum_k w_k [k in resume] / sum_k w_k     (w=2 required, 1 preferred)
    must_coverage            |required ∩ resume| / |required|
    pref_coverage            |preferred ∩ resume| / |preferred|
    related_weighted_coverage  same as weighted_coverage but a substitute skill earns 0.5
    must_related_coverage      required-only version of the above
    must_missing_count       |required \\ resume|
    matched_count, jd_skill_count, resume_skill_count
    experience_years         form field, else parsed from the resume
    req_min_years / req_max_years   parsed from the JD ("3-5 years", "3+ years", "minimum 3")
    experience_gap           experience_years - req_min_years
    over_qualification       max(0, experience_years - req_max_years)
    education_level / req_education_level / education_gap = max(0, req - candidate)
    title_coverage           max over resume title lines of |JD title tokens ∩ title tokens| / |JD title tokens|
    tfidf_cosine             cosine(tfidf(resume), tfidf(JD)), vocabulary fitted on the training period only
    salary_ratio             expected_salary / salary_budget_max      (NaN when either is unknown)
    notice_period_days
    src_referral / src_recruiter / src_company_site     (job_board = baseline)

Deliberately NOT used: names, gender, age, photo, address, college, text length
(a length proxy was the #3 feature of the old model and only encoded the template).
"""
from __future__ import annotations

import argparse
import math
import re
import sys
import warnings
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA_CSV = ROOT / "data" / "employer-candidate-propensity-matcher-dataset.csv"
MODEL_PKL = HERE / "employer-candidate-propensity-matcher-model.pkl"
SEED = 42
SCHEMA_VERSION = 2

# Columns that exist only AFTER the outcome is known, or identify a row. Never features.
LEAKAGE_COLUMNS = ("final_stage", "hired", "application_id", "applied_date")

# --------------------------------------------------------------------------
# 1. Skill lexicon  (canonical | alias | alias ...)   - parser knowledge
# --------------------------------------------------------------------------
_LEXICON = """
Python|py
Django
Flask
FastAPI
Java
Spring Boot|springboot|spring
Node.js|nodejs|node
Express|expressjs|express.js
Golang|go lang
gRPC
Microservices|micro services|microservice
REST APIs|rest api|restful apis|restful api|restful|rest
GraphQL
JavaScript|js|ecmascript
TypeScript
React|reactjs|react.js
Vue.js|vue|vuejs
Angular|angularjs
Next.js|nextjs
Redux
Jest
Webpack
HTML|html5
CSS|css3
Responsive Design|responsive web design
Accessibility|wcag
C++
C#
.NET|dotnet
PHP
Laravel
Ruby on Rails|rails
Kotlin
Swift
Scala
Rust
Android
iOS
PostgreSQL|postgres|psql
MySQL
MongoDB|mongo
SQL|structured query language|t-sql|pl/sql
SQL Server|mssql
Oracle
Redis
Elasticsearch
Cassandra
Kafka|apache kafka
RabbitMQ
Git|github
Docker|containerization
Kubernetes|k8s
Helm
Terraform
Ansible
Jenkins
GitLab CI
Azure DevOps
CI/CD|ci-cd|ci cd|cicd|continuous integration|continuous delivery|continuous deployment
Linux
Bash|shell scripting
Nginx
Monitoring|observability
Prometheus
Grafana
AWS|amazon web services
Azure|microsoft azure
GCP|google cloud|google cloud platform
Unit Testing|unit tests|unit test|pytest|junit
Selenium
Cypress
Playwright
Automation Testing|test automation
Manual Testing
API Testing
Performance Testing
JMeter
Postman
Test Cases|test case
Bug Tracking|defect tracking
Software Testing|qa testing
Jira
Asana
Scikit-learn|sklearn|scikit learn
XGBoost
PyTorch|torch
TensorFlow
Keras
Deep Learning
Machine Learning|ml
NLP|natural language processing
Computer Vision|opencv
LLM|large language models
Generative AI|genai
LangChain
Hugging Face|huggingface
Feature Engineering
MLOps
MLflow
Model Deployment
Airflow
Spark|pyspark|apache spark
Hadoop
Databricks
dbt
Pandas
NumPy
Statistics|statistical analysis
A/B Testing|ab testing|a/b tests|split testing
R Programming
Tableau
Power BI|powerbi
DAX
Looker
Data Visualization|data visualisation|dashboarding
Data Modeling|data modelling
ETL
BigQuery
Snowflake
Redshift
Excel|microsoft excel|ms excel
Google Analytics|ga4
Analytics
SIEM
Splunk
Penetration Testing|pentesting|pen testing
Vulnerability Assessment
Nessus
SOC
Threat Hunting
Network Security
Risk Assessment
Incident Response
Cybersecurity|cyber security|information security
CISSP
CEH
ISO 27001
Product Strategy
Roadmap|roadmapping
Stakeholder Management
Agile
Scrum
Kanban
User Research
PRD
Prioritization|prioritisation
Go-to-Market|gtm
OKRs|okr
MS Project|microsoft project
Waterfall
PMP
Project Planning
Risk Management
Stakeholder Communication
Timeline Management
Reporting
KPIs|kpi
Supply Chain
Inventory Management
Lean
Six Sigma
Process Improvement
Cross-functional Coordination|cross functional coordination
Budgeting
Vendor Management
Figma
Sketch
Adobe XD|xd
Wireframing|wireframes
Prototyping
Visual Design
Design Systems|design system
Usability Testing
Motion Design
Google Ads|adwords
Meta Ads|facebook ads
SEM
SEO
Landing Pages|landing page
Email Marketing
Marketing Analytics
Conversion Optimization|conversion optimisation|cro
Copywriting
HubSpot
CRM
Content Marketing
Content Strategy
Social Media|social media marketing
WordPress
Canva
Video Editing
Salesforce
Discovery Calls|discovery call
Outbound Outreach|outbound
Lead Generation
Account Management
Pipeline Management
Negotiation
Prospecting
Closing
Forecasting
SaaS Sales
LinkedIn Sales Navigator|sales navigator
Contract Negotiation
Zendesk
Intercom
Freshdesk
SLA
Root Cause Analysis|rca
Ticketing
Troubleshooting
Escalations
Customer Satisfaction|csat
Documentation
Live Chat
Valuation
Accounting
FP&A|fpa|financial planning and analysis
SAP
Financial Modeling|financial modelling
Variance Analysis
Cash Flow
Financial Reporting
Tally
GST
QuickBooks
Accounts Payable
IFRS
Tax Compliance
Auditing
Reconciliation
CPA
Payroll
HRIS
Workday
Talent Acquisition
ATS|applicant tracking system
Compensation and Benefits|compensation & benefits
Recruitment
Employee Relations
Performance Management
Onboarding
HR Policies
Labor Law|labour law
Learning and Development|l&d
"""
SKILL_ALIASES: dict[str, list[str]] = {}
for _line in _LEXICON.strip().splitlines():
    _parts = [p.strip() for p in _line.split("|") if p.strip()]
    SKILL_ALIASES[_parts[0]] = list(dict.fromkeys([_parts[0].lower()] + [p.lower() for p in _parts[1:]]))

# Substitutes: owning one earns half credit for the other.
SUBSTITUTE_GROUPS = [
    {"Django", "Flask", "FastAPI"}, {"AWS", "Azure", "GCP"}, {"React", "Vue.js", "Angular"},
    {"Selenium", "Cypress", "Playwright"}, {"Tableau", "Power BI", "Looker"}, {"PostgreSQL", "MySQL", "SQL Server", "Oracle"},
    {"Jenkins", "GitLab CI", "Azure DevOps"}, {"PyTorch", "TensorFlow", "Keras"}, {"Zendesk", "Intercom", "Freshdesk"},
    {"Jira", "Asana"}, {"Google Ads", "Meta Ads"}, {"Figma", "Sketch", "Adobe XD"}, {"Salesforce", "HubSpot"},
    {"Java", "Golang", "C#", "Kotlin"}, {"SIEM", "Splunk"}, {"Tally", "QuickBooks", "SAP"}, {"Scrum", "Agile", "Kanban"},
    {"Redshift", "BigQuery", "Snowflake"}, {"Kafka", "RabbitMQ"}, {"Spark", "Hadoop", "Databricks"},
]
SIBLINGS: dict[str, set[str]] = {}
for _g in SUBSTITUTE_GROUPS:
    for _s in _g:
        SIBLINGS.setdefault(_s, set()).update(_g - {_s})

_ALIAS_TO_CANON: dict[str, str] = {}
for _canon, _als in SKILL_ALIASES.items():
    for _a in _als:
        _ALIAS_TO_CANON.setdefault(_a, _canon)
_ALT = "|".join(re.escape(a) for a in sorted(_ALIAS_TO_CANON, key=len, reverse=True))
# boundary: not glued to letters/digits/+/#, and not a suffix of "node.js"-like tokens
_SKILL_RE = re.compile(rf"(?<![a-z0-9+#.])(?:{_ALT})(?![a-z0-9+#])")

# --------------------------------------------------------------------------
# 2. Text parsers
# --------------------------------------------------------------------------
_PREF_MARK = re.compile(r"\b(preferred|nice[- ]to[- ]have|good[- ]to[- ]have|bonus|desirable|a plus|is a plus|advantage|optional)\b")
_HEADING = re.compile(r"^\s*[a-z][a-z /&-]{2,40}:\s*$")
_INLINE_LABEL = re.compile(r"^\s*([a-z][a-z /&-]{2,30}):\s*\S")


def _norm(text: str) -> str:
    return str(text or "").replace("–", "-").replace("—", "-").replace("’", "'").lower()


# Text that merely *names* something is not evidence of a skill: job titles ("Machine Learning
# Engineer"), employers ("Bright Analytics"), degree fields ("B.Sc in Statistics") and company blurbs
# ("a growing cybersecurity company").  Titles are scored separately by title_coverage.
_WORK_HEADER_RX = re.compile(r"^.+?\s+at\s+[^\n(]+\(\s*\d{4}\s*-\s*\d{4}\s*\)[ \t]*$", re.M | re.I)
_DEGREE_CTX = r"(?:bachelor'?s?|master'?s?|degree|b\.?\s?tech|b\.\s?e\b|b\.?\s?sc|m\.?\s?tech|m\.?\s?sc|mba|phd|ph\.d|diploma|bca|mca|bba|b\.?\s?com|m\.?\s?com|/)"
_FIELDS = ("computer science|statistics|mathematics|data science|information technology|information security|business administration|"
           "business|design|marketing|commerce|economics|finance|engineering|human resource management")
_EDU_FIELD_RX = re.compile(rf"({_DEGREE_CTX}[^\n|]{{0,40}}?)\b(?:in|of)\s+(?:{_FIELDS})\b", re.I)
_BLURB_RX = re.compile(r"\bis (?:a|an) (?:growing|leading|fast-growing|global)\b")
_SKIP_LABELS = {"company", "education", "about", "job title", "title", "location"}


def skill_text(resume_text: str) -> str:
    """Resume text with titles, employers and degree fields removed before skill matching."""
    t = _WORK_HEADER_RX.sub("", str(resume_text or ""))
    lines = t.split("\n")
    if len(lines) >= 3 and len(lines[0]) < 80 and ":" not in lines[0] and "," not in lines[0]:
        lines = lines[1:]                                    # headline is a title
    return _EDU_FIELD_RX.sub(r"\1", "\n".join(lines))


def find_skills(text: str) -> set[str]:
    return {_ALIAS_TO_CANON[m.group(0)] for m in _SKILL_RE.finditer(_norm(text))}


@lru_cache(maxsize=8192)
def parse_job(jd_text: str) -> dict:
    """Split JD skills into required / preferred and extract experience & education demands."""
    text = _norm(jd_text)
    title = _norm(derive_job_title(jd_text)).strip()
    if len(title) >= 4:
        text = text.replace(title, " ")
    text = _EDU_FIELD_RX.sub(r"\1", text)
    segments: list[str] = []
    for line in text.split("\n"):
        for part in line.split("|"):
            segments.extend(s for s in re.split(r"(?<=[a-z0-9\)])\.\s+", part) if s.strip())
    required: set[str] = set()
    preferred: set[str] = set()
    state = "req"
    for seg in segments:
        if _HEADING.match(seg):
            state = "pref" if _PREF_MARK.search(seg) else "req"
            continue
        seg_state = state
        m = _INLINE_LABEL.match(seg)
        if (m and m.group(1).strip() in _SKIP_LABELS) or _BLURB_RX.search(seg):
            continue
        if m:
            state = seg_state = "pref" if _PREF_MARK.search(m.group(1)) else "req"
        elif _PREF_MARK.search(seg):
            seg_state = "pref"
        (preferred if seg_state == "pref" else required).update(find_skills(seg))
    preferred -= required

    req_min = req_max = math.nan
    if m := re.search(r"(\d+)\s*(?:-|to)\s*(\d+)\s*\+?\s*(?:years?|yrs?)", text):
        req_min, req_max = float(m.group(1)), float(m.group(2))
    elif m := re.search(r"(\d+)\s*\+\s*(?:years?|yrs?)", text):
        req_min = float(m.group(1))
    elif m := re.search(r"(?:minimum|min\.?|at least)\s*(?:of\s*)?(\d+)\s*(?:years?|yrs?)", text):
        req_min = float(m.group(1))
    elif m := re.search(r"(\d+)\s*(?:years?|yrs?)\s+(?:of\s+)?(?:[a-z]+\s+){0,2}experience", text):
        req_min = float(m.group(1))
    elif re.search(r"\b(fresher|freshers|entry[- ]level|no experience (?:required|needed))\b", text):
        req_min = 0.0

    levels = _education_levels(text)
    return dict(required=frozenset(required), preferred=frozenset(preferred), req_min=req_min, req_max=req_max,
                req_edu=float(min(levels)) if levels else math.nan)


def _education_levels(text: str) -> list[int]:
    t = _norm(text)
    lv: list[int] = []
    if re.search(r"\bph\.?\s?d\b|doctorate", t):
        lv.append(4)
    if re.search(r"\bmaster|\bm\.?\s?tech\b|\bm\.?\s?sc\b|\bmba\b|\bmca\b|\bm\.?\s?com\b", t):
        lv.append(3)
    if re.search(r"\bbachelor|\bb\.?\s?tech\b|\bb\.\s?e\b|\bb\.?\s?sc\b|\bbca\b|\bb\.?\s?com\b|\bbba\b", t):
        lv.append(2)
    if re.search(r"(?<!school )\bdiploma\b|associate degree", t):
        lv.append(1)
    if re.search(r"high school|\bhsc\b|12th", t):
        lv.append(0)
    return lv


_RESUME_EXP = (
    re.compile(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b(?:\s+of)?\s+(?:[a-z]+\s+){0,2}experience"),
    re.compile(r"experience\s*[:\-]?\s*(?:of\s+)?(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)"),
)


def parse_resume_experience(text: str) -> float:
    t = _norm(text)
    for rx in _RESUME_EXP:
        if m := rx.search(t):
            return float(m.group(1))
    return 0.0 if re.search(r"\bfresher\b", t) else math.nan


def parse_resume_education(text: str) -> float:
    lv = _education_levels(text)
    return float(max(lv)) if lv else math.nan


_LEVEL_WORDS = {"junior", "senior", "lead", "sr", "jr", "associate", "principal", "staff", "intern", "head", "ii", "iii"}
_STOP = {"and", "of", "the", "a", "an", "at", "in", "for", "with"}
_SYN = {"developer": "engineer", "programmer": "engineer", "engineers": "engineer", "developers": "engineer"}


def title_tokens(s: str) -> set[str]:
    toks = re.findall(r"[a-z]+", _norm(s))
    return {_SYN.get(t, t) for t in toks if t not in _LEVEL_WORDS and t not in _STOP and len(t) > 1}


def derive_job_title(jd_text: str) -> str:
    t = str(jd_text or "").strip()
    if m := re.search(r"job title:\s*(.+)", t, re.I):
        return m.group(1).strip()
    if m := re.search(r"hiring (?:an? )?([A-Za-z/ \-]{3,60}?)[\.,\n:]", t):
        return m.group(1).strip()
    first = re.split(r"[\n|]", t, maxsplit=1)[0].strip()
    return first if 3 <= len(first) <= 70 else ""


def resume_title_lines(resume_text: str) -> list[str]:
    lines = [l.strip() for l in str(resume_text or "").splitlines() if l.strip()]
    out = lines[:1]
    out += [m.group(1) for l in lines if (m := re.match(r"^(.+?)\s+at\s+\S", l, re.I))]
    return out


def title_coverage(job_title: str, resume_text: str) -> float:
    jt = title_tokens(job_title)
    if not jt:
        return math.nan
    best = 0.0
    for line in resume_title_lines(resume_text):
        best = max(best, len(jt & title_tokens(line)) / len(jt))
    return best


# --------------------------------------------------------------------------
# 3. Feature builder (shared by training, tests and the API)
# --------------------------------------------------------------------------
FEATURES = [
    "weighted_coverage", "must_coverage", "pref_coverage", "related_weighted_coverage", "must_related_coverage",
    "must_missing_count", "matched_count", "jd_skill_count", "resume_skill_count",
    "experience_years", "req_min_years", "req_max_years", "experience_gap", "over_qualification", "exp_req_found",
    "education_level", "req_education_level", "education_gap",
    "title_coverage", "tfidf_cosine", "salary_ratio", "notice_period_days",
    "src_referral", "src_recruiter", "src_company_site",
]
# +1: more is never worse for hiring odds, -1: more is never better, 0: free
MONOTONE = {"weighted_coverage": 1, "must_coverage": 1, "pref_coverage": 1, "related_weighted_coverage": 1, "must_related_coverage": 1,
            "must_missing_count": -1, "title_coverage": 1, "tfidf_cosine": 1, "salary_ratio": -1, "notice_period_days": -1, "education_gap": -1}
RAW_COLUMNS = ["resume_text", "job_description", "job_title", "experience_years", "expected_salary", "salary_budget_max",
               "notice_period_days", "application_source"]


def _num(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return math.nan
    return v if math.isfinite(v) else math.nan


def _coverage(items: frozenset, have: set[str], related: bool = False) -> float:
    if not items:
        return math.nan
    tot = 0.0
    for s in items:
        if s in have:
            tot += 1.0
        elif related and SIBLINGS.get(s, set()) & have:
            tot += 0.5
    return tot / len(items)


def analyse_row(rec: dict) -> tuple[dict, dict]:
    """Return (numeric features without tfidf, human-readable details) for one application."""
    resume, jd = str(rec.get("resume_text") or ""), str(rec.get("job_description") or "")
    job = parse_job(jd)
    have = find_skills(skill_text(resume))
    req, pref = job["required"], job["preferred"]
    wsum = 2.0 * len(req) + len(pref)
    inter_req, inter_pref = req & have, pref & have
    weighted = (2.0 * len(inter_req) + len(inter_pref)) / wsum if wsum else math.nan
    rel_w = math.nan
    if wsum:
        rel_w = (2.0 * sum(_coverage(frozenset([s]), have, True) for s in req) + sum(_coverage(frozenset([s]), have, True) for s in pref)) / wsum
    yrs = _num(rec.get("experience_years"))
    if math.isnan(yrs):
        yrs = parse_resume_experience(resume)
    edu = parse_resume_education(resume)
    title = str(rec.get("job_title") or "").strip() or derive_job_title(jd)
    req_min, req_max = job["req_min"], job["req_max"]
    salary_ratio = math.nan
    es, sb = _num(rec.get("expected_salary")), _num(rec.get("salary_budget_max"))
    if not math.isnan(es) and not math.isnan(sb) and sb > 0:
        salary_ratio = es / sb
    src = str(rec.get("application_source") or "").strip().lower()
    feats = dict(
        weighted_coverage=weighted, must_coverage=_coverage(req, have), pref_coverage=_coverage(pref, have),
        related_weighted_coverage=rel_w, must_related_coverage=_coverage(req, have, True),
        must_missing_count=float(len(req - have)), matched_count=float(len(inter_req) + len(inter_pref)),
        jd_skill_count=float(len(req) + len(pref)), resume_skill_count=float(len(have)),
        experience_years=yrs, req_min_years=req_min, req_max_years=req_max,
        experience_gap=yrs - req_min if not (math.isnan(yrs) or math.isnan(req_min)) else math.nan,
        over_qualification=max(0.0, yrs - req_max) if not (math.isnan(yrs) or math.isnan(req_max)) else math.nan,
        exp_req_found=0.0 if math.isnan(req_min) else 1.0,
        education_level=edu, req_education_level=job["req_edu"],
        education_gap=max(0.0, job["req_edu"] - edu) if not (math.isnan(edu) or math.isnan(job["req_edu"])) else math.nan,
        title_coverage=title_coverage(title, resume), salary_ratio=salary_ratio, notice_period_days=_num(rec.get("notice_period_days")),
        src_referral=float(src == "referral"), src_recruiter=float(src == "recruiter"), src_company_site=float(src == "company_site"),
    )
    details = dict(resume_skills=sorted(have), required_skills=sorted(req), preferred_skills=sorted(pref),
                   matched_required=sorted(inter_req), matched_preferred=sorted(inter_pref),
                   missing_required=sorted(req - have), missing_preferred=sorted(pref - have),
                   substitutes={s: sorted(SIBLINGS[s] & have) for s in sorted(req - have) if SIBLINGS.get(s, set()) & have},
                   job_title=title, experience_years=None if math.isnan(yrs) else yrs,
                   required_experience_min=None if math.isnan(req_min) else req_min,
                   required_experience_max=None if math.isnan(req_max) else req_max)
    return feats, details


def _tfidf_cosine(tfidf: TfidfVectorizer, resumes: list[str], jds: list[str]) -> np.ndarray:
    r = tfidf.transform(resumes)
    j = tfidf.transform(jds)
    return np.asarray(r.multiply(j).sum(axis=1)).ravel()   # rows are L2-normalised -> dot product = cosine


def build_feature_frame(df: pd.DataFrame, tfidf: TfidfVectorizer) -> tuple[pd.DataFrame, list[dict]]:
    for col in RAW_COLUMNS:
        if col not in df.columns:
            df = df.assign(**{col: np.nan})
    rows, details = [], []
    for rec in df[RAW_COLUMNS].to_dict("records"):
        f, d = analyse_row(rec)
        rows.append(f)
        details.append(d)
    X = pd.DataFrame(rows)
    X["tfidf_cosine"] = _tfidf_cosine(tfidf, df["resume_text"].fillna("").astype(str).tolist(), df["job_description"].fillna("").astype(str).tolist())
    return X[FEATURES].astype(float), details


def fit_tfidf(resumes: pd.Series, jds: pd.Series) -> TfidfVectorizer:
    tf = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2), min_df=3, max_features=8000, sublinear_tf=True)
    tf.fit(list(resumes.fillna("").astype(str)) + list(jds.fillna("").astype(str).drop_duplicates()))
    return tf


# --------------------------------------------------------------------------
# 4. Inference helpers (used by app.py and the tests)
# --------------------------------------------------------------------------
def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def predict_proba_bundle(bundle: dict, X: pd.DataFrame) -> np.ndarray:
    raw = bundle["model"].predict_proba(X[bundle["features"]])[:, 1]
    return bundle["calibrator"].predict_proba(_logit(raw).reshape(-1, 1))[:, 1]


def fit_band(prob: float, base_rate: float, bands: dict) -> str:
    lift = prob / base_rate
    for name, cut in bands.items():
        if lift >= cut:
            return name
    return "Low"


def load_bundle(path: Path = MODEL_PKL) -> dict:
    bundle = joblib.load(path)
    if bundle.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeError(f"Model schema {bundle.get('schema_version')} != code schema {SCHEMA_VERSION}; retrain the model.")
    for lib, mod in (("sklearn", sklearn), ("xgboost", xgb)):
        built, now = bundle["versions"].get(lib), mod.__version__
        if built != now:
            warnings.warn(f"{lib} {now} differs from the version the model was trained with ({built}); retrain if results look off.")
    return bundle


def score_records(bundle: dict, records: list[dict]) -> list[dict]:
    """Score raw application records (keys = RAW_COLUMNS). Returns probability, band, reasons and warnings."""
    df = pd.DataFrame(records)
    X, details = build_feature_frame(df, bundle["tfidf"])
    probs = predict_proba_bundle(bundle, X)
    out = []
    for (_, row), prob, det in zip(X.iterrows(), probs, details):
        out.append(dict(probability=float(prob), lift_vs_average=float(prob / bundle["base_rate"]),
                        fit_band=fit_band(float(prob), bundle["base_rate"], bundle["bands"]),
                        features={k: (None if math.isnan(v) else round(float(v), 4)) for k, v in row.items()},
                        details=det, reasons=explain(row, det), warnings=collect_warnings(row, det)))
    return out


def explain(row: pd.Series, det: dict) -> list[str]:
    r: list[str] = []
    if det["required_skills"]:
        r.append(f"Matches {len(det['matched_required'])} of {len(det['required_skills'])} required skills.")
    if det["missing_required"]:
        subs = det["substitutes"]
        txt = ", ".join(f"{s} (has similar: {', '.join(subs[s])})" if s in subs else s for s in det["missing_required"][:6])
        r.append(f"Missing required skills: {txt}.")
    gap = row["experience_gap"]
    if not math.isnan(gap):
        r.append(f"Experience is {abs(gap):g} year(s) {'above' if gap >= 0 else 'below'} the minimum.")
    if row["over_qualification"] and row["over_qualification"] > 3:
        r.append("Experience is well above the stated range (retention / seniority-fit risk).")
    if row["education_gap"] and row["education_gap"] > 0:
        r.append("Education level is below the stated requirement.")
    if not math.isnan(row["salary_ratio"]) and row["salary_ratio"] > 1.05:
        r.append(f"Expected salary is {100 * (row['salary_ratio'] - 1):.0f}% above the budget (offer-decline risk).")
    if not math.isnan(row["notice_period_days"]) and row["notice_period_days"] >= 60:
        r.append(f"Long notice period ({row['notice_period_days']:.0f} days).")
    if row["title_coverage"] is not None and not math.isnan(row["title_coverage"]) and row["title_coverage"] < 0.4:
        r.append("Previous job titles differ from the advertised role.")
    return r


def collect_warnings(row: pd.Series, det: dict) -> list[str]:
    w: list[str] = []
    if row["resume_skill_count"] == 0:
        w.append("No recognised skills were found in the resume; the score is low-confidence.")
    if row["jd_skill_count"] == 0:
        w.append("No recognised skills were found in the job description; the score is low-confidence.")
    if math.isnan(row["experience_years"]):
        w.append("Experience could not be determined; provide experience_years.")
    if math.isnan(row["req_min_years"]):
        w.append("The job description does not state a minimum experience.")
    return w


# --------------------------------------------------------------------------
# 5. Training / evaluation
# --------------------------------------------------------------------------
def load_dataset(path: Path = DATA_CSV) -> pd.DataFrame:
    if not path.exists():
        sys.exit(f"Dataset not found: {path}\nRun: python data/employer-candidate-propensity-matcher-synthetic-dataset-generator.py")
    df = pd.read_csv(path)
    need = set(RAW_COLUMNS) | set(LEAKAGE_COLUMNS) - {"applied_date"} | {"applied_date"}
    missing = need - set(df.columns)
    if missing:
        sys.exit(f"Dataset is missing columns: {sorted(missing)}")
    df["applied_date"] = pd.to_datetime(df["applied_date"])
    return df


def job_group_keys(df: pd.DataFrame) -> pd.Series:
    """Build internal job groups from job descriptions, without a job ID column.

    Applications with the same normalized job title and description are treated
    as belonging to the same job for splitting and grouped evaluation.
    """
    titles = df.get("job_title", pd.Series("", index=df.index)).fillna("").astype(str)
    descriptions = df.get("job_description", pd.Series("", index=df.index)).fillna("").astype(str)
    keys = (titles.str.strip().str.lower().str.replace(r"\s+", " ", regex=True)
            + "||" + descriptions.str.strip().str.lower().str.replace(r"\s+", " ", regex=True))
    empty = keys.eq("||")
    if empty.any():
        keys.loc[empty] = [f"__missing_description_row_{i}" for i in keys.index[empty]]
    return keys


def split_by_job_time(df: pd.DataFrame, frac=(0.70, 0.15, 0.15)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    groups = job_group_keys(df)
    first = df.assign(_job_group=groups).groupby("_job_group")["applied_date"].min().sort_values(kind="stable")
    jobs = first.index.to_numpy()
    n = len(jobs)
    a, b = int(n * frac[0]), int(n * (frac[0] + frac[1]))
    sets = [set(jobs[:a]), set(jobs[a:b]), set(jobs[b:])]
    return tuple(groups.isin(s).to_numpy() for s in sets)  # type: ignore[return-value]


def make_xgb(params: dict, monotone: bool, **extra) -> xgb.XGBClassifier:
    cfg = dict(n_estimators=300, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, min_child_weight=10,
               objective="binary:logistic", eval_metric="logloss", tree_method="hist", random_state=SEED, n_jobs=-1)
    cfg.update(params)
    cfg.update(extra)
    if monotone:
        cfg["monotone_constraints"] = "(" + ",".join(str(MONOTONE.get(f, 0)) for f in FEATURES) + ")"
    return xgb.XGBClassifier(**cfg)


def make_logreg() -> object:
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         LogisticRegression(C=0.5, max_iter=3000, random_state=SEED))


def metrics(y, p) -> dict:
    return dict(roc_auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p), log_loss=log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)), brier=brier_score_loss(y, p))


def grouped_cv(make_model, X, y, groups, n_splits=4) -> dict:
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        m = make_model()
        m.fit(X.iloc[tr], y[tr])
        oof[te] = m.predict_proba(X.iloc[te])[:, 1]
    return metrics(y, oof)


def ranking_metrics(df: pd.DataFrame, score: np.ndarray, k: int = 3) -> dict:
    """Per-job-description: is a hired applicant inside the group's top-k?"""
    d = pd.DataFrame({"job_group": job_group_keys(df), "hired": df["hired"].to_numpy(), "score": score})
    hits, mrr, rnd, n_jobs = [], [], [], 0
    for _, g in d.groupby("job_group"):
        h = int(g["hired"].sum())
        if h == 0:
            continue
        n_jobs += 1
        rank = g["score"].rank(ascending=False, method="first")
        best = rank[g["hired"] == 1].min()
        hits.append(best <= k)
        mrr.append(1 / best)
        n = len(g)
        rnd.append(1.0 if n <= k else 1 - math.comb(n - h, k) / math.comb(n, k))
    return dict(jobs_with_hire=n_jobs, hit_at_k=float(np.mean(hits)), random_hit_at_k=float(np.mean(rnd)), mrr=float(np.mean(mrr)), k=k)


def calibration_table(y, p, bins=10) -> tuple[pd.DataFrame, float]:
    q = pd.qcut(pd.Series(p).rank(method="first"), bins, labels=False)
    t = pd.DataFrame({"bin": q, "pred": p, "obs": y}).groupby("bin").agg(n=("obs", "size"), mean_pred=("pred", "mean"), observed=("obs", "mean"))
    ece = float((t["n"] * (t["mean_pred"] - t["observed"]).abs()).sum() / t["n"].sum())
    return t, ece


def bootstrap_ci(df: pd.DataFrame, p: np.ndarray, n_boot: int = 200) -> dict:
    rng = np.random.default_rng(SEED)
    groups = job_group_keys(df)
    jobs = groups.unique()
    idx_by_job = {j: np.flatnonzero((groups == j).to_numpy()) for j in jobs}
    y = df["hired"].to_numpy()
    roc, pr = [], []
    for _ in range(n_boot):
        pick = np.concatenate([idx_by_job[j] for j in rng.choice(jobs, size=len(jobs), replace=True)])
        if y[pick].sum() == 0:
            continue
        roc.append(roc_auc_score(y[pick], p[pick]))
        pr.append(average_precision_score(y[pick], p[pick]))
    return dict(roc_auc=(np.percentile(roc, 2.5), np.percentile(roc, 97.5)), pr_auc=(np.percentile(pr, 2.5), np.percentile(pr, 97.5)))


def banner(t: str) -> None:
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


def fmt(m: dict) -> str:
    return "  ".join(f"{k}={v:.4f}" for k, v in m.items())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smaller grid for a fast smoke run")
    args = ap.parse_args()
    np.random.seed(SEED)

    banner("1. DATA")
    df = load_dataset()
    print(f"applications={len(df):,}  jobs={job_group_keys(df).nunique():,}  hired={int(df.hired.sum()):,}  base_rate={df.hired.mean():.3%}")
    print(f"period {df.applied_date.min().date()} -> {df.applied_date.max().date()}")
    assert not set(FEATURES) & set(LEAKAGE_COLUMNS), "leakage column in feature list"

    tr_m, va_m, te_m = split_by_job_time(df)
    tr, va, te = df[tr_m].reset_index(drop=True), df[va_m].reset_index(drop=True), df[te_m].reset_index(drop=True)
    for name, part in (("train", tr), ("valid", va), ("test", te)):
        print(f"{name:5s}: rows={len(part):6,} jobs={job_group_keys(part).nunique():4d} hired={int(part.hired.sum()):4d} "
              f"rate={part.hired.mean():.3%}  {part.applied_date.min().date()} -> {part.applied_date.max().date()}")

    banner("2. FEATURES (parsed from raw text; TF-IDF fitted on the training period only)")
    tfidf = fit_tfidf(tr["resume_text"], tr["job_description"])
    Xtr, _ = build_feature_frame(tr, tfidf)
    Xva, _ = build_feature_frame(va, tfidf)
    Xte, _ = build_feature_frame(te, tfidf)
    ytr, yva, yte = tr["hired"].to_numpy(), va["hired"].to_numpy(), te["hired"].to_numpy()
    print(f"{len(FEATURES)} features; missing share (train):")
    print(Xtr.isna().mean().round(3)[lambda s: s > 0].to_string())

    banner("3. MODEL SELECTION  (4-fold CV grouped by job description, training period only)")
    candidates: dict[str, tuple] = {"Logistic regression": (make_logreg, None)}
    grid = [dict(max_depth=3, min_child_weight=20)] if args.quick else [dict(max_depth=d, min_child_weight=w) for d in (2, 3, 4) for w in (10, 30)]
    for g in grid:
        tag = f"d{g['max_depth']}/mcw{g['min_child_weight']}"
        candidates[f"XGB unconstrained {tag}"] = ((lambda g=g: make_xgb(g, False)), g)
        candidates[f"XGB monotone {tag}"] = ((lambda g=g: make_xgb(g, True)), g)
    cv_scores = {}
    for name, (mk, _) in candidates.items():
        cv_scores[name] = grouped_cv(mk, Xtr, ytr, job_group_keys(tr).to_numpy())
        print(f"{name:34s} {fmt(cv_scores[name])}")
    best_name = min(cv_scores, key=lambda n: cv_scores[n]["log_loss"])
    print(f"\nselected by lowest CV log-loss: {best_name}")
    best_params = candidates[best_name][1]
    use_xgb = best_name != "Logistic regression"

    banner("4. FINAL FIT + PROBABILITY CALIBRATION (validation period)")
    if use_xgb:
        model = make_xgb(best_params, "monotone" in best_name, n_estimators=800, early_stopping_rounds=40)
        model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        print(f"early-stopped at {model.best_iteration + 1} trees")
    else:
        model = make_logreg().fit(Xtr, ytr)
    raw_va = model.predict_proba(Xva)[:, 1]
    calibrator = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(raw_va).reshape(-1, 1), yva)
    print(f"Platt calibration: slope={calibrator.coef_[0][0]:.3f} intercept={calibrator.intercept_[0]:.3f} (1.0 / 0.0 = already calibrated)")
    base_rate = float(ytr.mean())
    bundle = dict(schema_version=SCHEMA_VERSION, created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), model_name=best_name,
                  model=model, calibrator=calibrator, tfidf=tfidf, features=FEATURES, base_rate=base_rate,
                  bands={"Strong": 5.0, "Good": 2.5, "Moderate": 1.0},   # lift vs the average applicant
                  versions=dict(sklearn=sklearn.__version__, xgboost=xgb.__version__, numpy=np.__version__, pandas=pd.__version__),
                  train_period=(str(tr.applied_date.min().date()), str(tr.applied_date.max().date())))

    banner("5. TEST PERIOD (untouched until now: future job-description groups, never seen)")
    p_te = predict_proba_bundle(bundle, Xte)
    p_va = predict_proba_bundle(bundle, Xva)
    m_te, m_va = metrics(yte, p_te), metrics(yva, p_va)
    ci = bootstrap_ci(te, p_te)
    print("validation:", fmt(m_va))
    print("test      :", fmt(m_te))
    print(f"test 95% CI (bootstrap over job-description groups): ROC-AUC {ci['roc_auc'][0]:.3f}-{ci['roc_auc'][1]:.3f} | PR-AUC {ci['pr_auc'][0]:.3f}-{ci['pr_auc'][1]:.3f}")
    print(f"reference: PR-AUC of a random scorer = base rate = {yte.mean():.4f}; constant-prior log-loss = "
          f"{log_loss(yte, np.full(len(yte), base_rate)):.4f}")
    base_cov = Xte["must_related_coverage"].fillna(0).to_numpy()
    print("keyword-only baseline (must_related_coverage):", fmt({k: v for k, v in metrics(yte, np.clip(base_cov, 0.001, 0.999)).items() if k in ('roc_auc', 'pr_auc')}))
    rk = ranking_metrics(te, p_te)
    rk_base = ranking_metrics(te, base_cov + np.random.default_rng(SEED).random(len(te)) * 1e-6)
    print(f"per-job-description ranking over {rk['jobs_with_hire']} test jobs with a hire: hit@3 model={rk['hit_at_k']:.3f} | keyword baseline={rk_base['hit_at_k']:.3f} "
          f"| random={rk['random_hit_at_k']:.3f} | MRR model={rk['mrr']:.3f} baseline={rk_base['mrr']:.3f}")

    tab, ece = calibration_table(yte, p_te)
    print(f"\ncalibration by score decile (ECE={ece:.4f}):")
    print(tab.round(4).to_string())
    top = pd.DataFrame({"p": p_te, "y": yte})
    for frac in (0.05, 0.10, 0.20):
        cut = top["p"].quantile(1 - frac)
        sel = top[top["p"] >= cut]
        print(f"top {int(frac*100):2d}% of applicants: hire rate {sel['y'].mean():.3f} ({sel['y'].mean() / yte.mean():.1f}x lift), captures {sel['y'].sum() / yte.sum():.0%} of hires")

    banner("6. STABILITY BY SEGMENT (test period)")
    seg = te.assign(p=p_te)
    for col, label in (("application_source", "source"), (te["applied_date"].dt.to_period("Q").astype(str).rename("quarter"), "quarter")):
        key = col if isinstance(col, pd.Series) else seg[col]
        rows = []
        for v, g in seg.groupby(key):
            if g["hired"].sum() >= 3 and g["hired"].nunique() == 2:
                rows.append((v, len(g), int(g["hired"].sum()), g["hired"].mean(), g["p"].mean(), roc_auc_score(g["hired"], g["p"])))
        print(f"by {label}:")
        print(pd.DataFrame(rows, columns=[label, "n", "hires", "observed_rate", "mean_pred", "roc_auc"]).round(4).to_string(index=False))

    banner("7. LEAKAGE & SANITY CHECKS")
    shuf = make_xgb(best_params or dict(max_depth=3), False, n_estimators=150).fit(Xtr, np.random.default_rng(SEED).permutation(ytr))
    print(f"label-shuffle test AUC (must be ~0.5): {roc_auc_score(yte, shuf.predict_proba(Xte)[:, 1]):.3f}")
    single = {f: roc_auc_score(ytr, Xtr[f].fillna(Xtr[f].median())) for f in FEATURES}
    top_single = sorted(((max(a, 1 - a), f) for f, a in single.items()), reverse=True)[:5]
    print("strongest single-feature AUCs (>0.90 would signal leakage): " + ", ".join(f"{f}={a:.3f}" for a, f in top_single))
    print(f"job-description groups shared between train and test: {len(set(job_group_keys(tr)) & set(job_group_keys(te)))}")
    print(f"exact resume duplicates between train and test: {len(set(tr.resume_text) & set(te.resume_text))}")
    print(f"forbidden columns in features: {sorted(set(FEATURES) & set(LEAKAGE_COLUMNS))}")
    if use_xgb:
        imp = pd.Series(model.get_booster().get_score(importance_type="total_gain")).reindex(FEATURES).fillna(0)
        print("\nfeature importance (share of total gain):")
        print((imp / imp.sum()).sort_values(ascending=False).round(3).head(12).to_string())

    joblib.dump(bundle | dict(test_metrics=m_te, validation_metrics=m_va, test_ranking=rk), MODEL_PKL, compress=3)
    banner("DONE")
    print(f"model saved -> {MODEL_PKL.name} ({MODEL_PKL.stat().st_size / 1e6:.2f} MB)")
    print("Next: python model/employer-candidate-propensity-matcher-test.py   |   python app.py  (port 9201)")


if __name__ == "__main__":
    main()
