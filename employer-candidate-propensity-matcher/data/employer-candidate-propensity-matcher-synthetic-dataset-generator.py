#!/usr/bin/env python3
"""
Synthetic ATS (applicant tracking system) dataset generator
===========================================================

Writes ``employer-candidate-propensity-matcher-dataset.csv`` next to this file.

Why synthetic?  No real hiring outcomes are available, and the public datasets
that were previously used (katsufu/recruitment_data, michaelozon/candidate-
matching-synthetic, job-board-applications-and-interviews) are themselves
synthetic with hard-coded label rules (e.g. "keyword overlap >= 4 of 6 AND
experience >= requirement  ->  ~85 % accepted").  A model trained on those only
re-discovers the rule.  This generator instead simulates the *process* that
produces hiring outcomes in a real ATS:

    job posted -> applicants arrive -> recruiter screen (capacity limited)
               -> interviews (noisy, hidden skills/proficiency matter)
               -> offers go to the best interviewees, one opening at a time
               -> candidates may decline (salary / notice period)
               -> hired

What was taken from the three original datasets (the "combine" step)
    * 21 role families, skill vocabularies and substitute-skill groups
    * funnel shape  screened -> interview_1 -> interview_2 -> offer -> hired
      (~6.6 % of applications hired in the job-board sample)
    * application source mix (job_board 61 %, company_site 18 %, referral 14 %,
      recruiter 7 %)
    * resume / JD style variation (the originals had one template per role)

Latent formulas (none of them is written to the CSV)
    skill credit of a JD skill k for a candidate
        m_k = proficiency_k                    if candidate has k
            = 0.5 * proficiency_sibling        if candidate has a substitute (AWS <-> Azure)
            = 0                                otherwise
    skill_fit = sum_k w_k m_k / sum_k w_k      (w = 2 required, 1 preferred)
    must_fit  = mean over required skills of m_k
    exp_term  = -2.2 * shortfall / max(req_min, 1) - 0.10 * overqualification + 0.3 * in_range
    edu_term  = -0.6 * degree_levels_below_requirement   (halved when experience compensates)
    q         = 3.0 skill_fit + 2.0 must_fit + exp_term + edu_term + 0.9 role_fit + hidden_trait
    screen    s1 = same formula on *listed* skills (proficiency unseen) + 0.4 referral + N(0, .6)
    interview s2 = q + 0.5 referral + N(0, .8)        (proficiency / soft skills only visible here)
    offer     best s2 above a market-dependent bar; waterfall to the next one if declined
    accept    P = sigmoid(2.2 - 4.0 max(0, salary_ratio - 1) - 0.012 notice_days + 0.3 referral)

Hidden by design (never in the CSV, so they cannot be learned and they cap the
achievable accuracy exactly as in real life): true proficiency, interview noise,
soft skills, the other candidates in the pool, the true salary budget when it was
not disclosed, and keyword stuffing.

Run:  python data/employer-candidate-propensity-matcher-synthetic-dataset-generator.py
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT_CSV = HERE / "employer-candidate-propensity-matcher-dataset.csv"

# --------------------------------------------------------------------------
# World knowledge: roles -> stacks / common / nice skills
# --------------------------------------------------------------------------
ROLES = {
    "Backend Developer": dict(family="eng", base=70, edu=(0.25, 0.60, 0.15),
        stacks=[["Python", "Django", "PostgreSQL", "REST APIs"], ["Python", "Flask", "MySQL", "REST APIs"],
                ["Python", "FastAPI", "PostgreSQL", "REST APIs"], ["Java", "Spring Boot", "MySQL", "REST APIs"],
                ["Node.js", "Express", "MongoDB", "REST APIs"], ["Golang", "gRPC", "PostgreSQL", "Microservices"]],
        common=["Git", "SQL", "Docker", "Unit Testing"],
        nice=["AWS", "Kubernetes", "Redis", "Kafka", "CI/CD", "Microservices", "GraphQL"]),
    "Frontend Developer": dict(family="eng", base=62, edu=(0.25, 0.60, 0.15),
        stacks=[["JavaScript", "React", "HTML", "CSS", "TypeScript"], ["JavaScript", "Vue.js", "HTML", "CSS"],
                ["TypeScript", "Angular", "HTML", "CSS"]],
        common=["Git", "REST APIs", "Responsive Design"],
        nice=["Redux", "Jest", "Webpack", "Next.js", "Figma", "GraphQL", "Accessibility"]),
    "Full Stack Developer": dict(family="eng", base=72, edu=(0.25, 0.60, 0.15),
        stacks=[["JavaScript", "React", "Node.js", "MongoDB"], ["Python", "Django", "React", "PostgreSQL"],
                ["Java", "Spring Boot", "Angular", "MySQL"]],
        common=["Git", "REST APIs", "HTML", "CSS", "SQL"],
        nice=["Docker", "AWS", "TypeScript", "CI/CD", "Redis"]),
    "DevOps Engineer": dict(family="eng", base=80, edu=(0.3, 0.58, 0.12),
        stacks=[["AWS", "Terraform", "Kubernetes", "Docker", "Jenkins"], ["Azure", "Terraform", "Kubernetes", "Docker", "Azure DevOps"],
                ["GCP", "Kubernetes", "Docker", "GitLab CI"]],
        common=["Linux", "CI/CD", "Git", "Bash", "Monitoring"],
        nice=["Ansible", "Prometheus", "Grafana", "Python", "Helm"]),
    "Data Scientist": dict(family="data", base=85, edu=(0.05, 0.40, 0.55),
        stacks=[["Scikit-learn", "XGBoost", "Feature Engineering"], ["PyTorch", "NLP", "Deep Learning"], ["TensorFlow", "Deep Learning", "Computer Vision"]],
        common=["Python", "SQL", "Statistics", "Machine Learning", "Pandas"],
        nice=["Spark", "A/B Testing", "Tableau", "Airflow", "MLflow", "AWS"]),
    "Machine Learning Engineer": dict(family="data", base=95, edu=(0.05, 0.40, 0.55),
        stacks=[["PyTorch", "MLOps", "Deep Learning"], ["TensorFlow", "MLOps", "Kubernetes"], ["Scikit-learn", "Model Deployment", "FastAPI"]],
        common=["Python", "Machine Learning", "Docker", "Git", "SQL"],
        nice=["AWS", "Airflow", "MLflow", "Spark", "Kafka", "CI/CD"]),
    "Data Analyst": dict(family="data", base=52, edu=(0.1, 0.70, 0.20),
        stacks=[["Tableau", "Python", "Pandas"], ["Power BI", "DAX"], ["Looker", "Python"]],
        common=["SQL", "Excel", "Data Visualization", "Statistics"],
        nice=["ETL", "A/B Testing", "R", "BigQuery", "Google Analytics"]),
    "BI Analyst": dict(family="data", base=58, edu=(0.1, 0.70, 0.20),
        stacks=[["Power BI", "DAX", "Data Modeling"], ["Tableau", "Data Modeling"], ["Looker", "BigQuery"]],
        common=["SQL", "Data Visualization", "ETL", "Excel"],
        nice=["Python", "Snowflake", "Statistics"]),
    "QA Engineer": dict(family="qa", base=55, edu=(0.25, 0.62, 0.13),
        stacks=[["Selenium", "Automation Testing", "Java"], ["Cypress", "Automation Testing", "JavaScript"],
                ["Playwright", "Automation Testing", "Python"], ["Manual Testing", "SQL", "API Testing"]],
        common=["Test Cases", "Bug Tracking", "Jira", "Software Testing", "Git"],
        nice=["Jenkins", "CI/CD", "Postman", "Performance Testing", "JMeter"]),
    "Security Analyst": dict(family="sec", base=80, edu=(0.1, 0.65, 0.25),
        stacks=[["SIEM", "Splunk", "Penetration Testing"], ["Vulnerability Assessment", "Nessus", "Penetration Testing"], ["SOC", "SIEM", "Threat Hunting"]],
        common=["Network Security", "Risk Assessment", "Incident Response", "Cybersecurity"],
        nice=["CISSP", "CEH", "Linux", "Python", "ISO 27001"]),
    "Product Manager": dict(family="prod", base=92, edu=(0.03, 0.55, 0.42),
        stacks=[["Jira", "Analytics", "A/B Testing"], ["Scrum", "PRD", "Prioritization"]],
        common=["Product Strategy", "Roadmap", "Stakeholder Management", "Agile", "User Research"],
        nice=["SQL", "Figma", "Go-to-Market", "OKRs"]),
    "Project Manager": dict(family="prod", base=75, edu=(0.05, 0.62, 0.33),
        stacks=[["Jira", "Agile", "Scrum"], ["MS Project", "Waterfall", "PMP"], ["Asana", "KPIs"]],
        common=["Project Planning", "Risk Management", "Stakeholder Communication", "Timeline Management", "Reporting"],
        nice=["PMP", "Budgeting", "Process Improvement", "Six Sigma"]),
    "Operations Manager": dict(family="prod", base=65, edu=(0.1, 0.60, 0.30),
        stacks=[["Project Planning", "Jira"], ["Supply Chain", "Inventory Management"], ["Lean", "Six Sigma"]],
        common=["Process Improvement", "KPIs", "Reporting", "Cross-functional Coordination", "Budgeting"],
        nice=["SQL", "Excel", "Vendor Management"]),
    "UX/UI Designer": dict(family="design", base=64, edu=(0.1, 0.68, 0.22),
        stacks=[["Figma", "Design Systems"], ["Sketch", "Adobe XD"], ["Figma", "Usability Testing"]],
        common=["Wireframing", "Prototyping", "User Research", "Visual Design"],
        nice=["HTML", "CSS", "Accessibility", "Motion Design", "A/B Testing"]),
    "Performance Marketer": dict(family="mkt", base=56, edu=(0.08, 0.65, 0.27),
        stacks=[["Google Ads", "Meta Ads"], ["Google Ads", "SEM", "Landing Pages"], ["Meta Ads", "Email Marketing"]],
        common=["SEO", "Google Analytics", "Conversion Optimization", "A/B Testing", "Marketing Analytics"],
        nice=["Copywriting", "HubSpot", "CRM", "Looker"]),
    "Content Marketer": dict(family="mkt", base=46, edu=(0.08, 0.68, 0.24),
        stacks=[["Email Marketing", "WordPress"], ["Google Analytics", "Social Media Marketing"]],
        common=["Content Marketing", "Copywriting", "SEO", "Content Strategy", "Social Media"],
        nice=["Canva", "HubSpot", "Video Editing", "Landing Pages"]),
    "Account Executive": dict(family="sales", base=62, edu=(0.1, 0.72, 0.18),
        stacks=[["Salesforce", "Discovery Calls"], ["HubSpot", "Outbound Outreach"], ["Lead Generation", "Account Management"]],
        common=["CRM", "Pipeline Management", "Negotiation", "Prospecting", "Closing", "Forecasting"],
        nice=["SaaS Sales", "LinkedIn Sales Navigator", "Contract Negotiation"]),
    "Customer Support Specialist": dict(family="support", base=38, edu=(0.2, 0.65, 0.15),
        stacks=[["Zendesk", "SLA"], ["Intercom", "Root Cause Analysis"], ["Freshdesk", "SLA"]],
        common=["Ticketing", "Troubleshooting", "Escalations", "Customer Satisfaction", "Documentation"],
        nice=["SQL", "API Testing", "Jira", "Live Chat"]),
    "Financial Analyst": dict(family="fin", base=60, edu=(0.02, 0.62, 0.36),
        stacks=[["Valuation", "Accounting"], ["FP&A", "KPIs"], ["SAP", "Power BI"]],
        common=["Excel", "Financial Modeling", "Forecasting", "Variance Analysis", "Reporting", "Budgeting"],
        nice=["SQL", "Python", "Tableau", "Cash Flow"]),
    "Accountant": dict(family="fin", base=45, edu=(0.05, 0.75, 0.20),
        stacks=[["Tally", "GST"], ["QuickBooks", "Accounts Payable"], ["SAP", "IFRS"]],
        common=["Accounting", "Tax Compliance", "Auditing", "Financial Reporting", "Reconciliation"],
        nice=["Excel", "Cash Flow", "CPA", "Payroll"]),
    "HR Manager": dict(family="hr", base=55, edu=(0.03, 0.55, 0.42),
        stacks=[["HRIS", "Workday"], ["Talent Acquisition", "ATS"], ["Payroll", "Compensation and Benefits"]],
        common=["Recruitment", "Employee Relations", "Performance Management", "Onboarding", "HR Policies"],
        nice=["Labor Law", "Learning and Development", "Excel"]),
}
ROLE_NAMES = list(ROLES)
FAMILY_OF = {r: v["family"] for r, v in ROLES.items()}
FAMILIES: dict[str, list[str]] = {}
for _r, _f in FAMILY_OF.items():
    FAMILIES.setdefault(_f, []).append(_r)

# Substitute skills (a candidate with one gets partial credit for the other).
SUBSTITUTE_GROUPS = [
    {"Django", "Flask", "FastAPI"}, {"AWS", "Azure", "GCP"}, {"React", "Vue.js", "Angular"},
    {"Selenium", "Cypress", "Playwright"}, {"Tableau", "Power BI", "Looker"}, {"PostgreSQL", "MySQL"},
    {"Jenkins", "GitLab CI", "Azure DevOps"}, {"PyTorch", "TensorFlow"}, {"Zendesk", "Intercom", "Freshdesk"},
    {"Jira", "Asana"}, {"Google Ads", "Meta Ads"}, {"Figma", "Sketch", "Adobe XD"}, {"Salesforce", "HubSpot"},
    {"Java", "Golang"}, {"SIEM", "Splunk"}, {"Tally", "QuickBooks", "SAP"}, {"Scrum", "Agile"},
]
SIBLINGS: dict[str, set[str]] = {}
for _g in SUBSTITUTE_GROUPS:
    for _s in _g:
        SIBLINGS.setdefault(_s, set()).update(_g - {_s})

# How a skill might be *written* on a resume / JD (the parser knows most, not all).
SURFACE = {
    "PostgreSQL": ["PostgreSQL", "Postgres", "PostgreSQL"], "Kubernetes": ["Kubernetes", "K8s", "Kubernetes"],
    "JavaScript": ["JavaScript", "JS", "Javascript"], "Machine Learning": ["Machine Learning", "ML"],
    "REST APIs": ["REST APIs", "RESTful APIs", "REST API", "REST"], "Node.js": ["Node.js", "NodeJS", "Node"],
    "CI/CD": ["CI/CD", "CI-CD", "CI CD pipelines"], "Power BI": ["Power BI", "PowerBI"], "Golang": ["Golang", "Go (Golang)"],
    "Google Analytics": ["Google Analytics", "GA4"], "AWS": ["AWS", "Amazon Web Services", "AWS"],
    "SQL": ["SQL", "SQL", "Structured Query Language"], "Data Visualization": ["Data Visualization", "Data Visualisation"],
    "Unit Testing": ["Unit Testing", "Unit Tests", "pytest/JUnit"], "Spring Boot": ["Spring Boot", "SpringBoot"],
    "Vue.js": ["Vue.js", "VueJS", "Vue"],
}
LONG_TAIL = ["Confluence", "Bitbucket", "Slack", "MS Office", "Teamwork", "Time Management", "Problem Solving",
             "Presentation Skills", "Mentoring", "Notion", "Trello", "Miro"]
GENERIC = ["Git", "Excel", "SQL", "Jira"]

LEVELS = {"junior": ((0, 2), "Junior "), "mid": ((2, 5), ""), "senior": ((5, 8), "Senior "), "lead": ((8, 12), "Lead ")}
LEVEL_P = [0.25, 0.40, 0.25, 0.10]
SOURCES = ["job_board", "company_site", "referral", "recruiter"]
SOURCE_P = [0.612, 0.179, 0.140, 0.069]                       # from the job-board dataset
# P(candidate home role == job role, same family) by source; remainder = unrelated role
SOURCE_ROLE_ALIGN = {"job_board": (0.34, 0.20), "company_site": (0.48, 0.24), "referral": (0.78, 0.14), "recruiter": (0.66, 0.20)}
SOURCE_STUFFING = {"job_board": 0.22, "company_site": 0.14, "referral": 0.03, "recruiter": 0.08}
SOURCE_REFERRAL_BONUS = {"job_board": 0.0, "company_site": 0.05, "referral": 1.0, "recruiter": 0.25}
MARKET_BAR_SHIFT = {2022: 0.0, 2023: 0.35, 2024: 0.20, 2025: 0.10}   # 2023 slowdown -> higher bar (concept drift)
INDUSTRIES = ["FinTech", "SaaS", "E-commerce", "Healthcare", "EdTech", "Logistics", "Gaming", "Cybersecurity", "Retail", "Travel", "Consulting", "Manufacturing"]
CO_A = ["Nimbus", "Apex", "Bright", "Vertex", "Cobalt", "Lumen", "Orbit", "Pioneer", "Sable", "Zenith", "Quantum", "Harbor", "Atlas", "Ember", "Summit"]
CO_B = ["Labs", "Systems", "Technologies", "Solutions", "Works", "Digital", "Group", "Analytics", "Networks", "Industries"]
DEGREES = {
    0: ["12th grade (HSC)", "High School Diploma"],
    1: ["Diploma in {f}", "Associate Degree in {f}"],
    2: ["B.Tech in {f}", "B.E. in {f}", "B.Sc in {f}", "Bachelor of {f}", "BCA", "B.Com", "Bachelor's degree in {f}", "BBA"],
    3: ["M.Tech in {f}", "M.Sc in {f}", "MBA", "MCA", "Master of {f}", "Master's degree in {f}", "M.Com"],
    4: ["PhD in {f}", "Ph.D. in {f}"],
}
FIELDS = {"eng": "Computer Science", "data": "Statistics", "qa": "Information Technology", "sec": "Information Security",
          "prod": "Business Administration", "design": "Design", "mkt": "Marketing", "sales": "Business", "support": "Information Technology",
          "fin": "Commerce", "hr": "Human Resource Management"}

FAMILY_RESP = {
    "eng": ["Design, build and maintain services using {a} and {b}", "Write clean, tested and reviewed code in {a}", "Own the delivery of features end to end with {a}",
            "Troubleshoot production issues and improve performance of {b}", "Collaborate with product and QA teams on releases"],
    "data": ["Analyse large datasets using {a} and {b}", "Build and validate models or dashboards in {a}", "Translate business questions into measurable analyses with {b}",
             "Present insights to stakeholders", "Maintain reliable data pipelines"],
    "qa": ["Design and execute test plans using {a}", "Automate regression suites with {a} and {b}", "Log and triage defects", "Work with developers to improve quality"],
    "sec": ["Monitor and investigate security events with {a}", "Run assessments using {a} and {b}", "Document incidents and recommend fixes", "Maintain security policies"],
    "prod": ["Own planning and delivery using {a} and {b}", "Align stakeholders around priorities", "Track progress and risks", "Communicate status to leadership"],
    "design": ["Create flows, wireframes and prototypes in {a}", "Run research sessions and usability tests with {b}", "Partner with engineers on implementation", "Maintain the design system"],
    "mkt": ["Plan and optimise campaigns with {a} and {b}", "Report on funnel performance", "Create and test content and web pages", "Manage budgets and channels"],
    "sales": ["Prospect and qualify leads using {a}", "Run customer conversations and demos", "Manage the pipeline in {b}", "Negotiate and close deals"],
    "support": ["Resolve customer issues through {a}", "Meet response-time and satisfaction targets with {b}", "Escalate and document recurring problems", "Keep the knowledge base current"],
    "fin": ["Prepare reports and models using {a} and {b}", "Support month-end close and planning cycles", "Analyse variances and forecast", "Ensure compliance with policies"],
    "hr": ["Manage the employee lifecycle with {a}", "Support hiring and onboarding using {b}", "Advise managers on policy", "Run performance and engagement cycles"],
}
FAMILY_ACH = {
    "eng": ["Built and maintained services using {a} and {b}", "Reduced response time of key endpoints by {n}% with {a}", "Shipped features across the stack with {a}"],
    "data": ["Analysed customer data with {a} and {b}", "Built models and dashboards in {a} that improved decisions by {n}%", "Automated weekly MIS packs using {a}"],
    "qa": ["Automated {n}% of regression tests using {a}", "Raised and tracked defects with {a} and {b}"],
    "sec": ["Investigated incidents using {a} and {b}", "Closed {n}% of critical vulnerabilities with {a}"],
    "prod": ["Delivered releases using {a} and {b}", "Coordinated {n} cross-functional stakeholders with {a}"],
    "design": ["Designed flows and prototypes in {a} and {b}", "Improved task completion by {n}% after user sessions"],
    "mkt": ["Ran campaigns with {a} and {b} lifting sign-ups by {n}%", "Grew organic traffic by {n}% using {a}"],
    "sales": ["Exceeded quota by {n}% using {a} and {b}", "Built a healthy pipeline in {a} through cold calling"],
    "support": ["Resolved tickets in {a} with {n}% satisfaction", "Reduced repeat tickets using {a} and {b}"],
    "fin": ["Built models in {a} and {b} for annual planning", "Cut close time by {n}% through better MIS packs"],
    "hr": ["Hired {n} employees through {a} and {b}", "Improved retention by {n}% with structured programs"],
}


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def market_salary(base: float, years: float) -> float:
    """Annual market pay (USD thousands) for a role base and years of experience."""
    return base * (0.62 + 0.085 * min(years, 10.0))


def credit(skill: str, have: dict[str, float]) -> float:
    if skill in have:
        return have[skill]
    sib = [have[s] for s in SIBLINGS.get(skill, ()) if s in have]
    return 0.5 * max(sib) if sib else 0.0


def pick(rng: np.random.Generator, seq):
    return seq[int(rng.integers(len(seq)))]


def surface(rng: np.random.Generator, skill: str, typo_p: float = 0.0) -> str:
    forms = SURFACE.get(skill)
    s = pick(rng, forms) if forms else skill
    if typo_p and rng.random() < typo_p and len(s) > 5:      # keystroke-swap typo
        i = int(rng.integers(1, len(s) - 2))
        s = s[:i] + s[i + 1] + s[i] + s[i + 2:]
    return s


# --------------------------------------------------------------------------
# Jobs
# --------------------------------------------------------------------------
def make_job(rng: np.random.Generator, posted: pd.Timestamp) -> dict:
    role = pick(rng, ROLE_NAMES)
    spec = ROLES[role]
    level = str(rng.choice(list(LEVELS), p=LEVEL_P))
    (lo, hi), prefix = LEVELS[level]
    req_min = int(rng.integers(lo, hi + 1))
    req_max = req_min + int(rng.integers(2, 5))
    stack = list(pick(rng, spec["stacks"]))
    n_stack = int(rng.integers(min(3, len(stack)), len(stack) + 1))
    n_common = int(rng.integers(1, min(4, len(spec["common"])) + 1))
    required = list(dict.fromkeys(stack[:n_stack] + [str(s) for s in rng.choice(spec["common"], size=n_common, replace=False)]))[:8]
    nice_pool = [s for s in spec["nice"] if s not in required]
    preferred = [str(s) for s in rng.choice(nice_pool, size=min(len(nice_pool), int(rng.integers(1, 4))), replace=False)] if nice_pool else []
    req_edu = int(rng.choice([-1, 2, 3], p=[0.15, 0.50, 0.35] if spec["family"] == "data" else [0.30, 0.55, 0.15]))
    title_word = role if rng.random() < 0.65 else role.replace("Developer", "Engineer")
    budget_max = market_salary(spec["base"], req_max) * 1.08 * float(rng.lognormal(0, 0.08))
    return dict(role=role, family=spec["family"], level=level, title=f"{prefix}{title_word}".strip(),
                req_min=req_min, req_max=req_max, required=required, preferred=preferred, req_edu=req_edu,
                budget_max=budget_max, budget_disclosed=bool(rng.random() < 0.65), exp_unspecified=bool(rng.random() < 0.08),
                posted=posted, company=f"{pick(rng, CO_A)} {pick(rng, CO_B)}", industry=pick(rng, INDUSTRIES),
                openings=int(rng.choice([1, 2, 3], p=[0.80, 0.15, 0.05])))


def exp_phrase(rng, req_min, req_max):
    return pick(rng, [f"{req_min}-{req_max} years", f"{req_min}+ years", f"minimum {req_min} years", f"at least {req_min} years",
                      f"{req_min} to {req_max} years", f"{req_min}-{req_max} yrs"])


def edu_phrase(rng, job):
    if job["req_edu"] < 0:
        return ""
    f = FIELDS[job["family"]]
    if job["req_edu"] == 2:
        return pick(rng, [f"Bachelor's degree in {f} or related field", f"B.Tech/B.E./B.Sc in {f} or equivalent", f"Bachelor's degree in {f}"])
    return pick(rng, [f"Master's degree in {f} preferred", f"Master's degree in {f}", f"M.Tech/M.Sc/MBA in {f} or related field"])


def render_jd(rng: np.random.Generator, job: dict) -> str:
    req = [surface(rng, s) for s in job["required"]]
    pref = [surface(rng, s) for s in job["preferred"]]
    fam = job["family"]
    resp = [str(r) for r in rng.choice(FAMILY_RESP[fam], size=3, replace=False)]
    a, b = req[0], req[min(1, len(req) - 1)]
    resp = [r.format(a=a, b=b) for r in resp]
    exp = "" if job["exp_unspecified"] else exp_phrase(rng, job["req_min"], job["req_max"])
    edu = edu_phrase(rng, job)
    about = f"{job['company']} is a growing {job['industry']} company."
    tail = pick(rng, ["We are an equal opportunity employer.", "Competitive salary, health insurance and flexible work.", "Join a collaborative, fast-moving team.", ""])
    style = str(rng.choice(["sections", "prose", "compact"], p=[0.5, 0.3, 0.2]))
    if style == "sections":
        lines = [f"Job Title: {job['title']}", f"Company: {job['company']} ({job['industry']})"]
        if exp:
            lines.append(f"Experience Required: {exp}")
        lines += ["", "Responsibilities:"] + [f"- {r}" for r in resp] + ["", pick(rng, ["Required Skills:", "Requirements:", "Must have:"])]
        lines += [f"- {s}" for s in req]
        if pref:
            lines += ["", pick(rng, ["Preferred Skills:", "Nice to have:", "Good to have:"])] + [f"- {s}" for s in pref]
        if edu:
            lines += ["", f"Education: {edu}"]
        lines += ["", tail]
    elif style == "prose":
        t = f"{about} We are hiring a {job['title']}. " + (f"The ideal candidate has {exp} of experience and " if exp else "The ideal candidate has ")
        t += "hands-on experience with " + (", ".join(req[:-1]) + " and " if len(req) > 1 else "") + req[-1] + ". "
        t += " ".join(r + "." for r in resp) + " "
        if pref:
            t += f"Familiarity with {' and '.join(pref)} is a plus. "
        if edu:
            t += edu + ". "
        lines = [t + tail]
    else:
        parts = [job["title"]] + ([exp] if exp else []) + ["Must have: " + ", ".join(req)]
        if pref:
            parts.append("Good to have: " + ", ".join(pref))
        if edu:
            parts.append(edu)
        lines = [" | ".join(parts)]
    return "\n".join(lines).strip()


# --------------------------------------------------------------------------
# Candidates
# --------------------------------------------------------------------------
def make_candidate(rng: np.random.Generator, job: dict, source: str) -> dict:
    p_same, p_fam = SOURCE_ROLE_ALIGN[source]
    u = rng.random()
    siblings_roles = [r for r in FAMILIES[job["family"]] if r != job["role"]]
    if u < p_same:
        home = job["role"]
    elif u < p_same + p_fam and siblings_roles:
        home = pick(rng, siblings_roles)
    else:
        home = pick(rng, [r for r in ROLE_NAMES if FAMILY_OF[r] != job["family"]])
    spec = ROLES[home]
    # years: applicants self-select around the requirement, plus a broad tail
    if rng.random() < 0.55:
        years = max(0.0, float(rng.normal((job["req_min"] + job["req_max"]) / 2, 2.5)))
    else:
        years = float(rng.lognormal(math.log(4.5), 0.75))
    years = round(min(years, 22.0) * 2) / 2
    years = int(years) if years == int(years) else years
    # candidates prefer the JD's stack when roles match
    stacks = spec["stacks"]
    same = [s for s in stacks if set(s) & set(job["required"])] if home == job["role"] else []
    stack = list(pick(rng, same)) if same and rng.random() < 0.55 else list(pick(rng, stacks))
    p_known = float(np.clip(0.22 + 0.68 * (1 - math.exp(-(years + 0.5) / 3.5)), 0.2, 0.93))
    have: dict[str, float] = {}
    for s in stack:
        if rng.random() < min(0.97, p_known + 0.10):
            have[s] = float(rng.beta(2 + years / 3, 2))
    for s in spec["common"]:
        if rng.random() < p_known:
            have[s] = float(rng.beta(2 + years / 3, 2))
    for s in spec["nice"]:
        if rng.random() < 0.55 * p_known:
            have[s] = float(rng.beta(2 + years / 3, 2.5))
    for s in list(have):                                              # knows Azure rather than AWS
        if s in SIBLINGS and rng.random() < 0.15:
            alt = pick(rng, sorted(SIBLINGS[s]))
            have[alt] = have.pop(s)
    listed = {s: 1.0 for s in have if rng.random() < 0.94}            # a few real skills are omitted
    stuffed: list[str] = []
    if rng.random() < SOURCE_STUFFING[source]:                        # tailoring / keyword stuffing
        cand = [s for s in job["required"] + job["preferred"] if s not in have]
        if cand:
            for s in rng.choice(cand, size=min(len(cand), int(rng.integers(1, 4))), replace=False):
                have[str(s)] = float(rng.beta(1, 5))                  # listed but weak
                listed[str(s)] = 1.0
                stuffed.append(str(s))
    e2, e3 = spec["edu"][1], spec["edu"][2]
    pe = np.array([0.02, 0.06, e2 * 0.97, e3 * 0.97, 0.0])
    pe[4] = max(0.0, 1 - pe[:4].sum())
    edu_level = int(rng.choice([0, 1, 2, 3, 4], p=pe / pe.sum()))
    degree = pick(rng, DEGREES[edu_level]).format(f=FIELDS[spec["family"]])
    expected_salary = market_salary(spec["base"], years) * float(rng.lognormal(0.02, 0.15))
    notice = int(rng.choice([0, 15, 30, 60, 90], p=[0.12, 0.13, 0.35, 0.22, 0.18] if years >= 3 else [0.30, 0.20, 0.30, 0.12, 0.08]))
    cand_ = dict(home=home, family=spec["family"], years=years, have=have, listed=listed, stuffed=stuffed, edu_level=edu_level,
                 degree=degree, expected_salary=expected_salary, notice=notice, hidden_trait=float(rng.normal(0, 0.5)), stack=stack)
    cand_["resume"] = render_resume(rng, cand_)
    return cand_


def render_resume(rng: np.random.Generator, c: dict) -> str:
    skills = [surface(rng, s, typo_p=0.04) for s in c["listed"]]
    extra = [pick(rng, LONG_TAIL) for _ in range(int(rng.integers(0, 3)))]
    if rng.random() < 0.4:
        extra.append(pick(rng, GENERIC))
    c["extras"] = list(extra)
    allsk = [str(s) for s in rng.permutation(skills + extra)]
    fam, y = c["family"], c["years"]
    ytxt = ("Fresher" if y == 0 and rng.random() < 0.5 else
            pick(rng, [f"{y} years of experience", f"{y}+ years of experience", f"{y} yrs experience", f"Experience: {y} years", f"over {y} years of experience"]))
    headline = c["home"] if rng.random() > 0.15 else f"{pick(rng, ['Professional', 'Candidate'])} ({c['home']})"
    companies = [f"{pick(rng, CO_A)} {pick(rng, CO_B)}" for _ in range(3)]
    n_roles = 1 if y < 2 else (2 if y < 6 else 3)
    exp_lines, end = [], 2025
    for i in range(n_roles):
        start = end - max(1, int(round(y / n_roles)))
        a = pick(rng, skills) if skills else "internal tools"
        b = pick(rng, skills) if skills else "teams"
        ach = pick(rng, FAMILY_ACH[fam]).format(a=a, b=b, n=int(rng.integers(10, 60)))
        title = pick(rng, [c["home"], "Associate " + c["home"], c["home"].replace("Developer", "Engineer")])
        exp_lines.append(f"{title} at {companies[i]} ({start}-{end})\n  - {ach}")
        end = start
    summary = ""
    if rng.random() > 0.1:     # ~10 % of resumes never state total experience in text
        summary = pick(rng, [f"{ytxt}.", f"Results-driven professional. {ytxt}.", f"Motivated {c['home']} with {ytxt}."])
    style = str(rng.choice(["plain", "bullets", "pipe"], p=[0.5, 0.3, 0.2]))
    if style == "plain":
        sk = "Skills: " + ", ".join(allsk)
    elif style == "bullets":
        sk = "Skills:\n" + "\n".join(f"* {s}" for s in allsk)
    else:
        sk = "Core Skills: " + " | ".join(allsk)
    parts = [headline, summary, sk, "Work Experience:\n" + "\n".join(exp_lines), f"Education: {c['degree']}"]
    return "\n".join(p for p in parts if p).strip()


# --------------------------------------------------------------------------
# Suitability and the hiring funnel
# --------------------------------------------------------------------------
def fit_components(job: dict, have: dict[str, float], years: float, edu: int, home: str):
    req, pref = job["required"], job["preferred"]
    wsum = 2.0 * len(req) + 1.0 * len(pref)
    skill_fit = (2.0 * sum(credit(s, have) for s in req) + sum(credit(s, have) for s in pref)) / wsum
    must_fit = sum(credit(s, have) for s in req) / len(req)
    shortfall = max(0.0, job["req_min"] - years)
    over = max(0.0, years - (job["req_max"] + 4))
    in_range = 1.0 if job["req_min"] <= years <= job["req_max"] else 0.0
    exp_term = max(-3.0, -2.2 * shortfall / max(job["req_min"], 1)) - 0.10 * over + 0.3 * in_range
    edu_gap = max(0, job["req_edu"] - edu) if job["req_edu"] > 0 else 0
    edu_term = -0.6 * edu_gap * (0.5 if years >= job["req_min"] + 2 else 1.0)
    role_fit = 1.0 if home == job["role"] else (0.6 if FAMILY_OF[home] == job["family"] else 0.0)
    return skill_fit, must_fit, exp_term, edu_term, role_fit


def simulate_job(rng: np.random.Generator, job: dict, n_cand: int, counter: list[int]) -> list[dict]:
    shift = MARKET_BAR_SHIFT[job["posted"].year]
    pool = []
    for _ in range(n_cand):
        source = str(rng.choice(SOURCES, p=SOURCE_P))
        c = make_candidate(rng, job, source)
        ref = SOURCE_REFERRAL_BONUS[source]
        sf, mf, et, ed, rf = fit_components(job, c["have"], c["years"], c["edu_level"], c["home"])
        q = 3.0 * sf + 2.0 * mf + et + ed + 0.9 * rf + c["hidden_trait"]
        lsf, lmf, _, _, _ = fit_components(job, c["listed"], c["years"], c["edu_level"], c["home"])
        q_obs = 3.0 * lsf + 2.0 * lmf + et + ed + 0.9 * rf + 0.4 * ref + float(rng.normal(0, 0.6))
        s2 = q + 0.5 * ref + float(rng.normal(0, 0.8))
        sal_ratio = c["expected_salary"] / job["budget_max"]
        p_acc = sigmoid(2.2 - 4.0 * max(0.0, sal_ratio - 1.0) - 0.012 * c["notice"] + 0.3 * ref)
        pool.append(dict(c=c, source=source, q_obs=q_obs, s2=s2, p_acc=p_acc, delay=min(45, int(rng.exponential(6))), stage="screen_rejected"))
    # recruiter screen: capacity limited (~30 % of the pool) and a minimum credible fit
    order = sorted(range(n_cand), key=lambda i: -pool[i]["q_obs"])
    n_short = max(3, int(round(0.30 * n_cand * (1 - 0.5 * shift))))
    shortlisted = [i for i in order[:n_short] if pool[i]["q_obs"] > 1.8 + shift]
    for i in shortlisted:
        pool[i]["stage"] = "interview_rejected"
    bar = 3.6 + shift
    passed = sorted((i for i in shortlisted if pool[i]["s2"] > bar), key=lambda i: -pool[i]["s2"])
    hired = 0
    for i in passed:
        if hired >= job["openings"]:
            pool[i]["stage"] = "position_filled"
        elif rng.random() < pool[i]["p_acc"]:
            pool[i]["stage"] = "hired"
            hired += 1
        else:
            pool[i]["stage"] = "offer_declined"
    rows = []
    for p in pool:
        c = p["c"]
        counter[0] += 1
        applied = job["posted"] + pd.Timedelta(days=p["delay"])
        salary_known, notice_known = rng.random() < 0.68, rng.random() < 0.75
        rows.append(dict(
            application_id=f"APP-{counter[0]:06d}", applied_date=applied.date().isoformat(),
            application_source=p["source"], job_title=job["title"], job_description=job["jd"],
            salary_budget_max=round(job["budget_max"] * 1000, -2) if job["budget_disclosed"] else np.nan,
            resume_text=c["resume"], experience_years=c["years"],
            expected_salary=round(c["expected_salary"] * 1000, -2) if salary_known else np.nan,
            notice_period_days=c["notice"] if notice_known else np.nan,
            final_stage=p["stage"], hired=int(p["stage"] == "hired"),
            # ground truth for parser audits only (underscore columns are never written to the CSV)
            _job_role=job["role"], _home_role=c["home"], _listed=sorted(c["listed"]) + sorted(set(c["extras"])), _stuffed=c["stuffed"],
            _required=job["required"], _preferred=job["preferred"], _req_min=job["req_min"], _req_edu=job["req_edu"],
            _edu_level=c["edu_level"],
        ))
    return rows


def generate(n_jobs: int = 1000, median_pool: int = 20, seed: int = 7, start="2022-01-01", end="2025-09-30") -> pd.DataFrame:
    """Return the full frame including underscore ground-truth columns."""
    rng = np.random.default_rng(seed)
    t0, t1 = pd.Timestamp(start), pd.Timestamp(end)
    span = (t1 - t0).days
    counter, rows = [0], []
    for j in range(1, n_jobs + 1):
        job = make_job(rng, t0 + pd.Timedelta(days=int(rng.integers(0, span + 1))))
        job["jd"] = render_jd(rng, job)
        n = int(np.clip(round(rng.lognormal(math.log(median_pool), 0.6)), 6, 120))
        rows.extend(simulate_job(rng, job, n, counter))
    return pd.DataFrame(rows).sort_values(["applied_date", "application_id"]).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--jobs", type=int, default=1000)
    ap.add_argument("--median-pool", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=OUT_CSV)
    args = ap.parse_args()
    df = generate(args.jobs, args.median_pool, args.seed)
    public = df[[c for c in df.columns if not c.startswith("_")]]
    public.to_csv(args.out, index=False)
    print(f"rows={len(public):,} jobs={args.jobs:,} hired={int(public.hired.sum()):,} hire_rate={public.hired.mean():.3%}")
    print("hire rate by source:\n" + public.groupby("application_source").hired.mean().round(4).to_string())
    print("hire rate by year:\n" + public.groupby(public.applied_date.str[:4]).hired.mean().round(4).to_string())
    print("final_stage mix:\n" + public.final_stage.value_counts(normalize=True).round(3).to_string())
    print("missing share:\n" + public[["salary_budget_max", "expected_salary", "notice_period_days"]].isna().mean().round(3).to_string())
    print(f"saved -> {args.out.name} ({args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
