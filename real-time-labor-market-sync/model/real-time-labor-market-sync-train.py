"""Train and evaluate on REAL postings only, then save labor-market-sync-model.pkl.
1) Skill recommender: which skill co-occurs with the ones you have (supervised, labels = real skills).
2) Job ranker: transparent weighted score (hand-set weights; no application outcomes exist to learn them).
Split is by company so one employer's boilerplate never sits in both train and test.
Metrics are printed only. Also holds recommend()/next_skills() used by app.py and test.py."""
import pickle
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "labor-market-sync-dataset.csv"
MODEL = ROOT / "model" / "labor-market-sync-model.pkl"
WEIGHTS = {"skill": 0.45, "text": 0.30, "experience": 0.15, "education": 0.10}
REGIONS = {
 "europe": "uk germany france netherlands ireland spain italy poland portugal sweden belgium austria denmark finland norway switzerland czechia romania bulgaria greece croatia estonia latvia lithuania hungary ukraine cyprus",
 "apac": "india australia japan singapore philippines china malaysia thailand",
 "latam": "brazil mexico argentina colombia chile peru uruguay",
}

# ---------- skill recommender ----------
def skill_matrix(lists, vocab):
    ix = {s: i for i, s in enumerate(vocab)}
    X = np.zeros((len(lists), len(vocab)))
    for r, skills in enumerate(lists):
        for s in skills:
            if s in ix: X[r, ix[s]] = 1
    return X

def fit_skill_model(X, kind, C=1.0):
    n, k = X.shape
    prior = (X.sum(0) + 1) / (n + 2)
    W, b = np.zeros((k, k)), np.log(prior / (1 - prior))
    if kind == "cosine":
        norm = np.sqrt(X.sum(0)); norm[norm == 0] = 1
        W, b = (X.T @ X) / np.outer(norm, norm), prior * 1e-6
        np.fill_diagonal(W, 0)
    elif kind == "logistic":
        for c in range(k):
            if X[:, c].sum() < 10: continue  # too rare: keep prior
            A = X.copy(); A[:, c] = 0        # target column removed from inputs (no leakage)
            m = LogisticRegression(C=C, max_iter=2000).fit(A, X[:, c])
            W[c], b[c] = m.coef_[0], m.intercept_[0]
            W[c, c] = 0
    return {"kind": kind, "W": W, "b": b}

def skill_scores(m, have):
    z = m["W"] @ have + m["b"]
    return 1 / (1 + np.exp(-z)) if m["kind"] != "cosine" else z

def eval_skills(m, X, k=5):
    """Hide one real skill of a posting; can the model rank it in the top k?"""
    hits, rr = [], []
    for row in X:
        true = np.flatnonzero(row)
        if len(true) < 2: continue
        h, r = [], []
        for t in true:
            have = row.copy(); have[t] = 0
            s = skill_scores(m, have); s[have == 1] = -np.inf
            rank = 1 + int((s > s[t]).sum())
            h.append(rank <= k); r.append(1 / rank)
        hits.append(np.mean(h)); rr.append(np.mean(r))
    return float(np.mean(hits)), float(np.mean(rr)), len(hits)

# ---------- job ranker ----------
def eligible(location, country):
    parts = {p.strip().lower() for p in str(location).split(",")}
    c = country.strip().lower()
    c = {"united states": "usa", "us": "usa", "united kingdom": "uk"}.get(c, c)
    if "anywhere" in parts or c in parts: return True
    return any(c in names.split() and (reg in parts or (reg == "europe" and "emea" in parts))
               for reg, names in REGIONS.items())

def recommend(model, skills, experience_years, education_level, country,
              target_role="", max_seniority=None, top_k=10):
    jobs, vocab, idf = model["jobs"], model["vocab"], model["idf"]
    canon = {s.lower(): s for s in vocab}
    have = {canon[s.lower()] for s in skills if s.lower() in canon}
    unknown = [s for s in skills if s.lower() not in canon]
    if not have and not target_role.strip():
        raise ValueError("Give at least one recognised skill or a target_role.")
    if max_seniority is None:
        max_seniority = 2 if experience_years < 2 else 3 if experience_years < 6 else 4
    q = model["vectorizer"].transform([f"{target_role} {target_role} {' '.join(sorted(have))}"])
    sim = (model["matrix"] @ q.T).toarray().ravel()
    keep = (jobs.location.map(lambda l: eligible(l, country))
            & ~(jobs.seniority_level > max_seniority)
            & ~(jobs.min_experience_years > experience_years + 2)).to_numpy()
    idx = np.flatnonzero(keep)
    top_sim = sim[idx].max() if len(idx) and sim[idx].max() > 0 else 1.0
    shrink = float(np.mean(list(idf.values())))  # a one-skill posting cannot score 100%
    now, out = datetime.now(timezone.utc), []
    for i in idx:
        job = jobs.iloc[i]
        req = set(job.skill_list)
        match = req & have
        skill = sum(idf[s] for s in match) / (sum(idf[s] for s in req) + shrink)
        e, d = job.min_experience_years, job.education_level
        exp = 0.5 if pd.isna(e) else float(np.clip(1 - (e - experience_years) / 3, 0, 1))
        edu = 0.5 if pd.isna(d) else 1.0 if education_level >= d else 0.5 if education_level >= d - 1 else 0.0
        parts = {"skill": skill, "text": sim[i] / top_sim, "experience": exp, "education": edu}
        if not match and sim[i] <= 0: continue
        published = pd.to_datetime(job.published_at, utc=True, errors="coerce")
        out.append({
            "job_id": int(job.job_id), "title": job.title, "company": job.company, "url": job.job_url,
            "location": job.location, "score": round(float(sum(WEIGHTS[k] * v for k, v in parts.items())), 4),
            "matched_skills": sorted(match), "missing_skills": sorted(req - have),
            "required_experience_years": None if pd.isna(e) else float(e),
            "us_median_wage": None if pd.isna(job.us_median_wage) else float(job.us_median_wage),
            "posting_age_days": None if pd.isna(published) else (now - published).days,
        })
    out.sort(key=lambda r: -r["score"])
    seen, unique = set(), []
    for r in out:
        key = (r["company"], r["title"])
        if key not in seen: seen.add(key); unique.append(r)
    return {"unrecognised_skills": unknown, "eligible_postings": int(len(idx)), "results": unique[:top_k]}

def next_skills(model, skills, top_k=5):
    vocab = model["vocab"]
    canon = {s.lower(): i for i, s in enumerate(vocab)}
    have = np.zeros(len(vocab))
    for s in skills:
        if s.lower() in canon: have[canon[s.lower()]] = 1
    if not have.any(): raise ValueError("No recognised skills given.")
    sc = skill_scores(model["skill_model"], have)
    order = [i for i in np.argsort(-sc) if not have[i]][:top_k]
    return [{"skill": vocab[i], "association_score": round(float(sc[i]), 4)} for i in order]

# ---------- training ----------
def vectorize(texts):
    v = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2, max_df=0.6,
                        sublinear_tf=True, max_features=40000)
    return v, v.fit_transform(texts)

def split(df, size, seed):
    return next(GroupShuffleSplit(1, test_size=size, random_state=seed).split(df, groups=df.company))

def train():
    df = pd.read_csv(DATA)
    df["skill_list"] = df.skills.fillna("").map(lambda s: [x for x in s.split("|") if x])
    text = df.title + " " + df.description.fillna("")
    rest, te = split(df, 0.15, 42)
    tr_rel, va_rel = split(df.iloc[rest], 0.18, 7)
    tr, va = rest[tr_rel], rest[va_rel]
    vocab = sorted({s for i in tr for s in df.skill_list[i]})
    X = skill_matrix(df.skill_list, vocab)
    print(f"Rows train/val/test: {len(tr)}/{len(va)}/{len(te)} (no shared companies); skills: {len(vocab)}")

    candidates = [("popularity", 1), ("cosine", 1)] + [("logistic", c) for c in (0.1, 0.3, 1.0)]
    scored = []
    for kind, C in candidates:
        hit, mrr, n = eval_skills(fit_skill_model(X[tr], kind, C), X[va])
        scored.append((mrr, kind, C))
        print(f"  val {kind:<10} C={C:<4} hit@5={hit:.3f} MRR={mrr:.3f} (n={n})")
    _, kind, C = max(scored)
    metrics = {}
    for name, k, c in [("baseline_popularity", "popularity", 1), ("selected", kind, C)]:
        hit, mrr, n = eval_skills(fit_skill_model(X[rest], k, c), X[te])
        metrics[name] = {"model": k, "hit_at_5": round(hit, 3), "mrr": round(mrr, 3), "postings": n}
        print(f"TEST {name}: {metrics[name]}")

    # Ranker proxy: query = only the skills of an unseen posting; same industry in top 10?
    v, M = vectorize(text.iloc[rest])
    ind = df.industry.to_numpy()
    prec, base = [], []
    for i in te:
        if len(df.skill_list[i]) < 2: continue
        sims = (M @ v.transform([" ".join(df.skill_list[i])]).T).toarray().ravel()
        prec.append(np.mean(ind[rest][np.argsort(-sims)[:10]] == ind[i]))
        base.append(np.mean(ind[rest] == ind[i]))
    metrics["retrieval_proxy"] = {"industry_precision_at_10": round(float(np.mean(prec)), 3),
                                  "random_baseline": round(float(np.mean(base)), 3), "queries": len(prec)}
    print("TEST text retrieval proxy:", metrics["retrieval_proxy"])

    vocab = sorted({s for l in df.skill_list for s in l})
    X = skill_matrix(df.skill_list, vocab)
    idf = {s: float(np.log((1 + len(df)) / (1 + X[:, i].sum())) + 1) for i, s in enumerate(vocab)}
    v, M = vectorize(text)
    bundle = {"vocab": vocab, "idf": idf, "skill_model": fit_skill_model(X, kind, C), "vectorizer": v,
              "matrix": M, "jobs": df.drop(columns=["description"]), "metrics": metrics,
              "trained_at": datetime.now(timezone.utc).isoformat(), "data_collected_at": str(df.collected_at.max())}
    with open(MODEL, "wb") as f: pickle.dump(bundle, f)
    print(f"Saved {MODEL.name}")

def load_model():
    with open(MODEL, "rb") as f:  # only load a pickle you built yourself
        return pickle.load(f)

if __name__ == "__main__":
    train()
