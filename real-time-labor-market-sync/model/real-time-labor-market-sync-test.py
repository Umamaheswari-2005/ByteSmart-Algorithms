"""Checks + a sample recommendation, all printed to the terminal.
  python model/labor-market-sync-test.py
  python model/labor-market-sync-test.py --skills Python,SQL --experience 1 --education 2 --country India --role "data analyst" """
import argparse, importlib.util, sys
from pathlib import Path

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent.parent / path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod

prep = load("data/real-time-labor-market-sync-dataset-preprocess.py", "prep")
lms = load("model/real-time-labor-market-sync-train.py", "lms")
a = argparse.ArgumentParser()
a.add_argument("--skills", default="Python,SQL,Data Analysis"); a.add_argument("--experience", type=float, default=1)
a.add_argument("--education", type=int, default=2); a.add_argument("--country", default="India")
a.add_argument("--role", default="data analyst")
args = a.parse_args()
model, failed = lms.load_model(), 0

def check(name, ok):
    global failed
    failed += not ok
    print("PASS" if ok else "FAIL", name)

check("'be' is not a degree", str(prep.extract_education("You will be great. MS Office.")) == "nan")
check("B.S. / bachelor's detected", prep.extract_education("B.S. in CS") == prep.extract_education("Bachelor's degree") == 2)
check("'excel at' / 'react to' are not skills", prep.extract_skills("You excel at work and react to change") == [])
check("Microsoft Excel detected", "Excel" in prep.extract_skills("Strong Microsoft Excel"))
check("experience takes the overall bar", prep.extract_experience("7+ years of sales experience and 3+ years of management experience") == 7)
check("company age is not experience", str(prep.extract_experience("We have 15 years of experience.")) == "nan")
check("EMEA includes Germany, not India", lms.eligible("EMEA", "Germany") and not lms.eligible("EMEA", "India"))

skills = [s.strip() for s in args.skills.split(",") if s.strip()]
out = lms.recommend(model, skills, args.experience, args.education, args.country, args.role)
res = out["results"]
check("scores in [0,1] and sorted", all(0 <= r["score"] <= 1 for r in res) and res == sorted(res, key=lambda r: -r["score"]))
check("no job asks for > experience+2", all((r["required_experience_years"] or 0) <= args.experience + 2 for r in res))
check("all jobs location-eligible", all(lms.eligible(r["location"], args.country) for r in res))
sugg = lms.next_skills(model, skills)
check("never suggests a skill you have", not {s["skill"].lower() for s in sugg} & {s.lower() for s in skills})

print(f"\nProfile: {args}\nEligible postings: {out['eligible_postings']}  unrecognised: {out['unrecognised_skills']}")
for i, r in enumerate(res[:5], 1):
    print(f"{i}. {r['score']:.3f} {r['title']} | {r['company']} | {r['location']}\n     have {r['matched_skills']} missing {r['missing_skills']} exp {r['required_experience_years']} age {r['posting_age_days']}d")
print("Next skills:", [s["skill"] for s in sugg])
print("Stored metrics:", model["metrics"])
sys.exit(1 if failed else 0)
