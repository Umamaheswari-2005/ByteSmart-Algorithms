"""Reproducible descriptive TF-IDF/BM25 comparison; not a substitute for labels."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODULE_PATH = Path(__file__).with_name("exploratory-cold-star-recommender-engine-recommender-system.py")
QUERY_PATH = ROOT / "data" / "recommendation-evaluation-queries.jsonl"

def main():
    spec = importlib.util.spec_from_file_location("course_recommender_eval", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    bundle = module.load_recommender()
    courses = bundle["courses"]
    queries = [json.loads(line) for line in QUERY_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    all_ids, department_counts, overlaps, proxies = set(), {}, [], []
    results = []
    for query in queries:
        tfidf = module.recommend_courses(query["title"], query["subject"], query["description"], 5, bundle)["related_courses"]
        order = module.bm25_rank(" ".join((query["title"], query["subject"], query["description"])), courses["combined_text"].tolist())[:5]
        bm25 = courses.iloc[order]
        tfidf_ids = [row["course_id"] for row in tfidf]
        bm25_ids = bm25.course_id.tolist()
        overlap = len(set(tfidf_ids) & set(bm25_ids)) / 5
        flags = [any(keyword.casefold() in " ".join((row["course_title"], row["subject"], row["description"])).casefold() for keyword in query["proxy_keywords"]) for row in tfidf]
        proxy = sum(flags) / 5
        all_ids.update(tfidf_ids); overlaps.append(overlap); proxies.append(proxy)
        for row in tfidf:
            department_counts[row["subject"]] = department_counts.get(row["subject"], 0) + 1
        results.append({"query": query["name"], "tfidf_top5": [{"course_id": x["course_id"], "title": x["course_title"], "subject": x["subject"], "score": x["similarity_score"]} for x in tfidf], "bm25_top5": [{"course_id": row.course_id, "title": row.course_title, "subject": row.subject} for row in bm25.itertuples()], "tfidf_bm25_id_overlap_at_5": overlap, "keyword_proxy_at_5": proxy})
    print(json.dumps({"catalog_sha256": bundle["catalog_sha256"], "catalog_courses": len(courses), "queries": len(queries), "human_precision_at_5": None, "human_recall_at_5": None, "note": "No human labels supplied; keyword proxy and TF-IDF/BM25 overlap are descriptive only.", "mean_keyword_proxy_at_5": sum(proxies) / len(proxies), "mean_tfidf_bm25_id_overlap_at_5": sum(overlaps) / len(overlaps), "distinct_tfidf_courses_covered": len(all_ids), "catalog_coverage_fraction": len(all_ids) / len(courses), "department_impressions": department_counts, "query_results": results}, indent=2))

if __name__ == "__main__":
    main()
