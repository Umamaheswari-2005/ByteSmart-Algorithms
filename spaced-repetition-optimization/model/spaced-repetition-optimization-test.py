#!/usr/bin/env python3
"""Run stateless recommendation examples or monitor rotating JSON API logs."""
import argparse, concurrent.futures, json, sys, time, urllib.request
from datetime import date,datetime,timezone,timedelta
from pathlib import Path
import numpy as np
from catboost import CatBoostClassifier
ROOT=Path(__file__).resolve().parent.parent; sys.path.insert(0,str(ROOT))
from shared import FEATURES, load_verified_model, recommend
MODEL,META=load_verified_model(ROOT/'model'/'recall_classifier.cbm',ROOT/'model'/'model_metadata.json')

def make_case(name,success,difficulty=.4):
    topics=META['difficulty_lookup']; topic=next(iter(topics)); course=topics[topic]['course_id']; now=datetime(2026,12,22,18,tzinfo=timezone.utc)
    history=[{'review_timestamp':now-timedelta(days=21),'items_correct':8,'items_attempted':10,'hints_used':0},
             {'review_timestamp':now-timedelta(days=7),'items_correct':9 if success else 3,'items_attempted':10,'hints_used':0 if success else 1},
             {'review_timestamp':now,'items_correct':9 if success else 3,'items_attempted':10,'hints_used':0 if success else 1}]
    state={'student_id':'example-'+name,'topic_id':topic,'course_id':course,'learning_date':date(2026,11,1),'review_timestamp':now,'previous_interval_days':7.,'review_history':history,'topic_response_count':topics[topic]['response_count'],'empirical_difficulty':difficulty,'course_difficulty_prior':META['course_priors'][course],'institution_timezone':'America/Chicago'}
    return recommend(state,MODEL,.5)

def monitor(path):
    paths=[path]+[Path(str(path)+f'.{i}') for i in range(1,6)]
    rows=[]
    for p in paths:
        if p.exists():
            for line in p.read_text(encoding='utf-8').splitlines():
                try: rows.append(json.loads(line))
                except json.JSONDecodeError: continue
    predictions=[r for r in rows if r.get('kind')=='http' and r.get('realised_recall') is not None and r.get('actual_review_probability') is not None]
    output={'log_files_read':[str(p) for p in paths if p.exists()],'http_requests':sum(r.get('kind')=='http' for r in rows),'recommendation_events':len(predictions)}
    if predictions:
        y=np.array([r['realised_recall'] for r in predictions],float); p=np.array([r['actual_review_probability'] for r in predictions],float)
        output['realised_recall']={'rate':float(y.mean()),'mean_predicted_probability':float(p.mean()),'brier':float(np.mean((y-p)**2)),'calibration_gap':float(abs(y.mean()-p.mean()))}
        drift={}
        for feature,ref in META.get('feature_reference',{}).items():
            vals=[r.get('features',{}).get(feature) for r in predictions if r.get('features',{}).get(feature) is not None]
            if vals:
                z=abs((float(np.mean(vals))-ref['mean'])/max(ref['std'],1e-9)); drift[feature]={'mean':float(np.mean(vals)),'reference_mean':ref['mean'],'absolute_z_score':z,'alert':z>3}
        output['feature_drift']=drift
    lat=[r['latency_ms'] for r in rows if r.get('kind')=='http' and isinstance(r.get('latency_ms'),(int,float))]
    if lat: output['http_p95_ms']=float(np.percentile(lat,95))
    print(json.dumps(output,indent=2))

def load_test(base_url):
    topic,info=next(iter(META['difficulty_lookup'].items())); now=datetime.now(timezone.utc)
    payload={'student_id':'load-test','topic_id':topic,'course_id':info['course_id'],'learning_date':(now.date()-timedelta(days=60)).isoformat(),'review_timestamp':now.isoformat(),'previous_interval_days':7.0,'review_history':[{'review_timestamp':(now-timedelta(days=14)).isoformat(),'items_correct':9,'items_attempted':10,'hints_used':0},{'review_timestamp':(now-timedelta(days=7)).isoformat(),'items_correct':9,'items_attempted':10,'hints_used':0},{'review_timestamp':now.isoformat(),'items_correct':9,'items_attempted':10,'hints_used':0}],'target_recall':0.5}
    data=json.dumps(payload).encode()
    def one(_):
        started=time.perf_counter(); req=urllib.request.Request(base_url.rstrip('/')+'/recommend',data=data,headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=10) as response: json.load(response)
        return (time.perf_counter()-started)*1000
    with concurrent.futures.ThreadPoolExecutor(max_workers=50) as pool: ms=sorted(pool.map(one,range(50)))
    p95=float(ms[47]); print(json.dumps({'concurrent_requests':50,'p95_ms':p95,'max_ms':float(ms[-1]),'threshold_ms':200,'threshold_met':p95<200},indent=2))

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--monitor',action='store_true'); parser.add_argument('--load-test',action='store_true'); parser.add_argument('--base-url',default='http://127.0.0.1:9105'); parser.add_argument('--log-path',default=str(ROOT/'logs'/'api.jsonl')); args=parser.parse_args()
    if args.load_test: load_test(args.base_url); return
    if args.monitor: monitor(Path(args.log_path)); return
    cases=[('successful history',True),('failed history',False)]
    results=[{'case':name,'result':make_case(name,success)} for name,success in cases]
    print(json.dumps({'model':'CatBoostClassifier','results':results},indent=2))
if __name__=='__main__': main()
