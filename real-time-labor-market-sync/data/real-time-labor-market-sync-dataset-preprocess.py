"""Build labor-market-sync-dataset.csv from real Jobicy postings (+ OEWS wages).
Every column is copied from a source or extracted from posting text. Unknown stays empty.
  python data/labor-market-sync-dataset-preprocessing.py            # use local raw files
  python data/labor-market-sync-dataset-preprocessing.py --refresh  # also pull live Jobicy + BLS
No synthetic rows. Only the final dataset CSV is written; summaries go to the terminal.
OEWS is an annual release: replace data/oews-national-raw.csv when BLS publishes a new one."""
import argparse, html, re, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup

DIR = Path(__file__).resolve().parent
OUT = DIR / "labor-market-sync-dataset.csv"

# Only verifiable tools/knowledge areas (no "communication", "leadership", etc.).
# Ambiguous words need context: "excel at", "react to", "agile mindset" must not match.
SKILLS = {
 "Python": r"\bpython\b", "Java": r"\bjava\b", "JavaScript": r"\bjavascript\b", "TypeScript": r"\btypescript\b",
 "C++": r"\bc\+\+", "C#": r"\bc#", "Go": r"\bgolang\b", "Rust": r"(?-i:\bRust\b)", "PHP": r"\bphp\b",
 "SQL": r"\bsql\b", "PostgreSQL": r"\bpostgres(?:ql)?\b", "MySQL": r"\bmysql\b", "MongoDB": r"\bmongo ?db\b",
 "React": r"(?-i:\bReact(?:\.?js| Native)?\b(?! to\b))", "Angular": r"(?-i:\bAngular(?:JS)?\b)",
 "Vue.js": r"\bvue(?:\.js|js)\b|(?-i:\bVue\b)", "Node.js": r"\bnode(?:\.js|js)\b", "Django": r"\bdjango\b",
 "FastAPI": r"\bfast ?api\b", "HTML": r"\bhtml5?\b", "CSS": r"\bcss3?\b",
 "Machine Learning": r"\bmachine learning\b", "Deep Learning": r"\bdeep learning\b|\bneural networks?\b",
 "NLP": r"\bnatural language processing\b|(?-i:\bNLP\b)", "LLM": r"\bllms?\b|\blarge language models?\b",
 "PyTorch": r"\bpytorch\b", "TensorFlow": r"\btensorflow\b",
 "Data Analysis": r"\bdata analy(?:sis|tics)\b", "Data Engineering": r"\bdata (?:engineering|pipelines?)\b",
 "Power BI": r"\bpower ?bi\b", "Tableau": r"\btableau\b",
 "Excel": r"\b(?:microsoft|ms|advanced) excel\b|(?-i:\bExcel\b)(?=\s*(?:spreadsheets?|skills|,|\)|/| and (?:Google|PowerPoint|Word)))",
 "AWS": r"\baws\b|\bamazon web services\b", "Azure": r"\bazure\b", "Google Cloud": r"\bgoogle cloud\b|\bgcp\b",
 "Docker": r"\bdocker\b", "Kubernetes": r"\bkubernetes\b|\bk8s\b", "Terraform": r"\bterraform\b",
 "Linux": r"\blinux\b", "Git": r"\bgit\b|\bgithub\b|\bgitlab\b",
 "CI/CD": r"\bci ?/ ?cd\b|\bcontinuous (?:integration|delivery|deployment)\b",
 "Spark": r"\b(?:apache spark|pyspark|spark sql)\b", "Kafka": r"\bkafka\b", "Airflow": r"\bairflow\b",
 "REST API": r"\brest(?:ful)? apis?\b", "GraphQL": r"\bgraphql\b", "Microservices": r"\bmicro-?services?\b",
 "Information Security": r"\b(?:cyber ?security|information security)\b",
 "Network Security": r"\bnetwork security\b", "Penetration Testing": r"\b(?:penetration|pen) testing\b",
 "Agile/Scrum": r"\bscrum\b|\bagile (?:methodolog\w+|development|framework|practices|teams?|environment)\b",
 "Jira": r"\bjira\b", "Salesforce": r"\bsalesforce\b", "HubSpot": r"\bhubspot\b", "CRM": r"(?-i:\bCRM\b)",
 "SEO": r"(?-i:\bSEO\b)", "Google Analytics": r"\bgoogle analytics\b", "Google Ads": r"\bgoogle ads\b",
 "Figma": r"\bfigma\b", "Zendesk": r"\bzendesk\b", "Accounting": r"\baccounting\b",
 "GAAP": r"(?-i:\bGAAP\b)", "SAP": r"(?-i:\bSAP\b)", "NetSuite": r"\bnetsuite\b",
}
SKILL_RE = {k: re.compile(v, re.I) for k, v in SKILLS.items()}

# Title keyword -> detailed SOC code (first match wins). Unmatched titles get no wage.
SOC_RULES = [
 (r"data scien|machine learning|\bml engineer", "15-2051"), (r"secur|cyber", "15-1212"),
 (r"quality assurance|\bqa\b|test engineer", "15-1253"), (r"\bux\b|\bui\b|product designer|web designer", "15-1255"),
 (r"graphic design", "27-1024"), (r"database admin|\bdba\b", "15-1242"),
 (r"devops|site reliability|\bsre\b|system administrator|infrastructure engineer", "15-1244"),
 (r"software|developer|backend|back-end|frontend|front-end|full.?stack|data engineer", "15-1252"),
 (r"technical support|help ?desk|support engineer", "15-1232"), (r"accountant|auditor", "13-2011"),
 (r"financial (?:analyst|planning)|fp&a", "13-2051"), (r"recruit|talent|human resources|\bhr\b", "13-1071"),
 (r"(?:project|program) manager", "13-1082"), (r"marketing (?:manager|director)|(?:head|director) of marketing", "11-2021"),
 (r"marketing", "13-1161"), (r"sales (?:manager|director)|(?:head|director) of sales", "11-2022"),
 (r"account executive|sales rep|sales development|business development rep", "41-3091"),
 (r"customer (?:service|support) (?:rep|specialist|agent|associate)", "43-4051"),
 (r"counsel\b|attorney|lawyer", "23-1011"),
]

def text_of(v):
    if pd.isna(v): return ""
    return re.sub(r"\s+", " ", html.unescape(BeautifulSoup(str(v), "html.parser").get_text(" "))).strip()

def extract_skills(text):
    return [k for k, r in SKILL_RE.items() if r.search(text)]

def extract_experience(text):
    """Required years: lower bound of each 'N[-M]+ years ... experience'; the largest is the overall bar."""
    found = []
    pat = r"\b(\d{1,2})\s*\+?\s*(?:(?:-|–|—|to)\s*\d{1,2}\s*\+?\s*)?(?:years?|yrs?)\b['’]?(?:\s+[\w/&,’'()-]+){0,7}?\s+experience"
    pat2 = r"\bexperience\s*(?:of|:)?\s*(?:at least|minimum(?: of)?)?\s*(\d{1,2})\s*\+?\s*(?:years?|yrs?)\b"
    for m in list(re.finditer(pat, text, re.I)) + list(re.finditer(pat2, text, re.I)):
        before = text[max(0, m.start() - 40):m.start()].lower()
        if re.search(r"\b(we|our|company|founded)\b[^.]*$", before): continue  # employer's own age
        if int(m.group(1)) <= 20: found.append(int(m.group(1)))
    return float(max(found)) if found else np.nan

DEGREES = {  # abbreviations are case-sensitive so the verb "be" can never read as B.E.
 1: r"(?i:\bassociate(?:'|’)?s? degree\b)",
 2: r"(?i:\bbachelor(?:'|’)?s?\b|\b(?:undergraduate|college|university|4-year|four-year) degree\b)|\bB\.(?:S|A|E)\.|\bB\.?Tech\b|\b(?:BS|BA|BSc)(?=\s*(?:/|degree\b|in [A-Z]))",
 3: r"(?i:\bmaster(?:'|’)s\b|\bmasters degree\b)|\bMBA\b|\bMSc\b|\bM\.S\.|\bMS(?=\s+(?:degree\b|in (?:Computer|Data|Statistics)))",
 4: r"(?i:\bph\.?d\b|\bdoctorate\b|\bdoctoral degree\b)",
}

def extract_education(text):
    levels = [lvl for lvl, p in DEGREES.items() if re.search(p, text)]
    return float(min(levels)) if levels else np.nan

def seniority(title, declared):
    """Title first: the feed's 'Director' label also covers many ordinary managers."""
    t, d = title.lower(), str(declared)
    if re.search(r"\b(director|head of|vp|vice president|chief)\b", t): return 4.0
    if re.search(r"\b(senior|sr|lead|principal|staff)\b", t): return 3.0
    if re.search(r"\b(intern|internship|junior|jr|entry|graduate|trainee)\b", t): return 1.0
    if re.search(r"\bmanager\b", t) and d != "Entry-Level, Junior": return 3.0  # not an entry role
    return {"Entry-Level, Junior": 1.0, "Midweight": 2.0, "Senior": 3.0, "Director": 3.0}.get(d, np.nan)

def fetch_live(jobs):
    import requests
    rows, cursor = [], None
    while True:
        r = requests.get("https://jobicy.com/api/v2/remote-jobs", timeout=30,
                         params={"count": 100, **({"cursor": cursor} if cursor else {})})
        r.raise_for_status(); data = r.json(); now = datetime.now(timezone.utc).isoformat()
        keys = {"job_id": "id", "job_title": "jobTitle", "company_name": "companyName", "job_url": "url",
                "industry": "jobIndustry", "job_type": "jobType", "location": "jobGeo", "job_level": "jobLevel",
                "job_excerpt": "jobExcerpt", "job_description": "jobDescription", "salary_min": "salaryMin",
                "salary_max": "salaryMax", "salary_currency": "salaryCurrency", "salary_period": "salaryPeriod",
                "published_date": "pubDate"}
        for j in data.get("jobs", []):
            row = {k: j.get(v) for k, v in keys.items()}
            for k in ("industry", "job_type"):
                if isinstance(row[k], list): row[k] = ", ".join(row[k])
            rows.append({**row, "collected_at": now, "data_source": "Jobicy"})
        cursor = data.get("nextCursor")
        if not cursor: break
        time.sleep(1)
    print(f"Fetched {len(rows)} live postings")
    return pd.concat([jobs, pd.DataFrame(rows)], ignore_index=True)

def market_context(refresh):
    b = pd.read_csv(DIR / "bls-series-raw.csv")
    if refresh:
        import requests
        year = datetime.now(timezone.utc).year
        r = requests.post("https://api.bls.gov/publicAPI/v1/timeseries/data/", timeout=60,
              json={"seriesid": ["CES0000000001", "LNS14000000"], "startyear": str(year - 2), "endyear": str(year)})
        r.raise_for_status()
        b = pd.DataFrame([{"series_id": s["seriesID"], "year": o["year"], "period": o["period"], "value": o["value"]}
                          for s in r.json()["Results"]["series"] for o in s["data"]])
    b = b[b.period.astype(str).str.match(r"M(0[1-9]|1[0-2])$")].copy()
    b["date"] = pd.to_datetime(b.year.astype(str) + "-" + b.period.str[1:] + "-01")
    b["value"] = pd.to_numeric(b.value, errors="coerce")
    for sid, name in [("LNS14000000", "US unemployment rate %"), ("CES0000000001", "US nonfarm jobs (thousands)")]:
        s = b[b.series_id == sid].set_index("date").value.dropna().sort_index()
        last, year_ago = s.index[-1], s.index[-1] - pd.DateOffset(years=1)  # by date: months can be missing
        if year_ago in s.index:
            diff = s[last] - s[year_ago]
            change = f"{diff:+.1f} points" if sid.startswith("LNS") else f"{diff / s[year_ago] * 100:+.2f}%"
        else: change = "n/a"
        print(f"{name}: {s[last]:,} ({last:%b %Y}), 12-month change {change}")

def build(refresh=False):
    j = pd.read_csv(DIR / "jobicy-jobs-raw.csv")
    if refresh: j = fetch_live(j)
    raw = len(j)
    j = j.dropna(subset=["job_id", "job_title"]).drop_duplicates("job_id", keep="last")
    j["description"] = (j.job_excerpt.map(text_of) + " " + j.job_description.map(text_of)).str.strip()
    j["title"], j["company"] = j.job_title.map(text_of), j.company_name.map(text_of)
    for c in ("industry", "job_type"):
        j[c] = j[c].fillna("").astype(str).str.replace(r'[\[\]"]', "", regex=True).map(html.unescape)
    j = j.drop_duplicates(["company", "title", "location", "description"], keep="last").reset_index(drop=True)
    full = j.title + ". " + j.description
    j["skills"] = full.map(lambda t: "|".join(extract_skills(t)))
    j["min_experience_years"] = full.map(extract_experience)
    j["education_level"] = full.map(extract_education)
    j["seniority_level"] = [seniority(t, d) for t, d in zip(j.title, j.job_level)]
    mult = j.salary_period.str.lower().map({"yearly": 1, "monthly": 12, "hourly": 2080})
    for src, dst in (("salary_min", "salary_annual_min"), ("salary_max", "salary_annual_max")):
        v = pd.to_numeric(j[src], errors="coerce") * mult
        j[dst] = v.where(v > 0)
    j.loc[j.salary_annual_max < j.salary_annual_min, ["salary_annual_min", "salary_annual_max"]] = np.nan
    o = pd.read_csv(DIR / "oews-national-raw.csv", dtype=str)
    o = o[o.occupation_group == "detailed"].drop_duplicates("occupation_code").set_index("occupation_code")
    soc = j.title.map(lambda t: next((c for p, c in SOC_RULES if re.search(p, t, re.I)), None))
    us = j.location.str.contains(r"USA|Anywhere", na=False)  # OEWS wages are US-only
    j["soc_code"] = soc
    j["soc_title"] = soc.map(o.occupation_title)
    j["us_median_wage"] = pd.to_numeric(soc.map(o.annual_median_wage), errors="coerce").where(us)
    j = j.rename(columns={"published_date": "published_at"})
    cols = ["job_id", "job_url", "title", "company", "industry", "job_type", "location", "published_at",
            "collected_at", "seniority_level", "skills", "min_experience_years", "education_level",
            "salary_annual_min", "salary_annual_max", "salary_currency", "soc_code", "soc_title",
            "us_median_wage", "description"]
    j[cols].to_csv(OUT, index=False)
    print(f"Postings: {raw} raw -> {len(j)} after cleaning; written to {OUT.name}")
    print("Coverage %:", {c: round(float(j[c].replace('', np.nan).notna().mean()) * 100, 1) for c in
          ["skills", "min_experience_years", "education_level", "seniority_level", "salary_annual_min", "us_median_wage"]})
    print("Seniority (1 entry..4 director):", j.seniority_level.value_counts().sort_index().to_dict())
    market_context(refresh)

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--refresh", action="store_true")
    build(p.parse_args().refresh)
