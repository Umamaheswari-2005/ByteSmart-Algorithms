#!/usr/bin/env python3
"""Train and evaluate the sole CatBoost recall classifier with fixed schedule controls."""
import argparse, hashlib, json, platform, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, __version__ as catboost_version
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn import __version__ as sklearn_version
from fastapi import __version__ as fastapi_version
from uvicorn import __version__ as uvicorn_version
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from shared import FEATURES, MONOTONE_CONSTRAINTS, training_features, sha256, review_label, metadata_payload_sha256

ROOT=Path(__file__).resolve().parent.parent
MODEL_PATH=Path(__file__).resolve().parent/'recall_classifier.cbm'
META_PATH=Path(__file__).resolve().parent/'model_metadata.json'
SEED=42017
THREADS=1
PASS_THRESHOLDS={'max_calibration_error':0.10,'min_subgroup_size':30,'min_auc':0.60}

def calibration(y,p):
    bins=[]; ece=0.0
    edges=np.linspace(0,1,11)
    for i,(lo,hi) in enumerate(zip(edges[:-1],edges[1:])):
        mask=(p>=lo)&((p<hi) if i<9 else (p<=hi))
        if mask.any():
            observed=float(y[mask].mean()); predicted=float(p[mask].mean()); count=int(mask.sum())
            bins.append({'lower':float(lo),'upper':float(hi),'count':count,'mean_probability':predicted,'observed_rate':observed})
            ece += count/len(y)*abs(observed-predicted)
    return float(ece),bins

def schedule_recall_metrics(test):
    out={}
    for interval in (1,3,7,14,30):
        selected=test.days_since_last_review<=interval
        out[f'fixed_{interval}']={'interval_days':interval,'coverage':float(selected.mean()),'realised_recall':float(test.loc[selected,'recall_success'].mean()) if selected.any() else None,'count':int(selected.sum())}
    for name in ('leitner','sm2'):
        chosen=[]
        groups=test.sort_values(['student_id','topic_id','review_timestamp']).groupby(['student_id','topic_id'],sort=False)
        for _,g in groups:
            box=0; previous=1; ef=2.5; successes=0
            for row in g.itertuples():
                chosen.append((row.Index, (1,3,7,14,30)[box] if name=='leitner' else max(1,min(180,round(previous)))))
                success=int(row.recall_success)
                if name=='leitner': box=min(4,box+1) if success else 0
                else:
                    if success:
                        successes+=1; previous=1 if successes==1 else 6 if successes==2 else previous*ef
                    else: successes=0; previous=1
                    grade=5 if success else 2
                    ef=max(1.3,ef+0.1-(5-grade)*(0.08+(5-grade)*0.02))
        interval_map=dict(chosen)
        intervals=test.index.to_series().map(interval_map)
        selected=test.days_since_last_review<=intervals
        out[name]={'coverage':float(selected.mean()),'realised_recall':float(test.loc[selected,'recall_success'].mean()) if selected.any() else None,'count':int(selected.sum())}
    return out

def catboost_schedule_metrics(model,X,test,target=.5):
    gaps=np.array([1,3,7,14,30,60,90,120,150,180],dtype=float)
    base=X[FEATURES].to_numpy(dtype=float)
    rows=np.concatenate([base.copy() for _ in gaps],axis=0)
    n=len(test)
    for j,gap in enumerate(gaps): rows[j*n:(j+1)*n,FEATURES.index('elapsed_days')]+=gap
    probabilities=model.predict_proba(rows,thread_count=THREADS)[:,1].reshape(len(gaps),n)
    feasible=probabilities>=target
    selected=np.where(feasible.any(axis=0),gaps[np.maximum(feasible.shape[0]-1-feasible[::-1].argmax(axis=0),0)],0)
    selected=np.where(feasible.any(axis=0),selected,0)
    due=test.days_since_last_review.to_numpy(float)<=selected
    count=int(due.sum())
    return {'target_recall':target,'coverage':float(due.mean()),'realised_recall':float(test.loc[due,'recall_success'].mean()) if count else None,'count':count,'candidate_gaps_days':gaps.astype(int).tolist()}

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--data-path',default=str(ROOT/'data'/'training.csv')); args=parser.parse_args()
    data_path=Path(args.data_path); events=pd.read_csv(data_path,parse_dates=['learning_date','review_timestamp','previous_review_timestamp'])
    X,y,ordered=training_features(events)
    institutions=sorted(ordered.institution_id.dropna().astype(str).unique())
    if len(institutions)<2: raise ValueError('whole-institution holdout needs at least two institutions')
    held=institutions[-1]
    times=pd.to_datetime(ordered.review_timestamp,utc=True)
    cutoff=times.quantile(.8)
    train_mask=(ordered.institution_id.astype(str)!=held)&(times<=cutoff)
    test_mask=(ordered.institution_id.astype(str)==held)&(times>cutoff)
    if train_mask.sum()<100 or test_mask.sum()<100: raise ValueError('insufficient student/time/institution holdout rows')
    train_X=X.loc[train_mask].reset_index(drop=True); train_y=y[train_mask.to_numpy()]
    test_X=X.loc[test_mask].reset_index(drop=True); test_y=y[test_mask.to_numpy()]
    train_events=ordered.loc[train_mask].reset_index(drop=True); test_events=ordered.loc[test_mask].reset_index(drop=True)
    if set(train_events.student_id)&set(test_events.student_id): raise AssertionError('student leakage across split')
    model=CatBoostClassifier(loss_function='Logloss',eval_metric='Logloss',iterations=40,depth=4,learning_rate=.08,random_seed=SEED,thread_count=THREADS,verbose=False,allow_writing_files=False,monotone_constraints=MONOTONE_CONSTRAINTS,l2_leaf_reg=5,random_strength=.2)
    model.fit(train_X[FEATURES],train_y)
    probs=model.predict_proba(test_X[FEATURES])[:,1]
    preds=(probs>=.5).astype(int)
    ece,bins=calibration(test_y,probs)
    auc=float(roc_auc_score(test_y,probs)) if len(np.unique(test_y))==2 else None
    groups={}
    for col in ('institution_id','course_id'):
        for key,idx in test_events.groupby(col).groups.items():
            loc=np.asarray(list(idx),dtype=int)
            if len(loc)>=PASS_THRESHOLDS['min_subgroup_size']:
                groups[f'{col}:{key}']={'count':len(loc),'recall_rate':float(test_y[loc].mean()),'brier':float(brier_score_loss(test_y[loc],probs[loc]))}
    test_eval=test_events.copy(); test_eval['recall_success']=test_y
    baselines=schedule_recall_metrics(test_eval)
    baselines['catboost']=catboost_schedule_metrics(model,test_X,test_eval)
    MODEL_PATH.parent.mkdir(parents=True,exist_ok=True); model.save_model(str(MODEL_PATH),format='cbm')
    # Runtime difficulty lookup uses training rows only; holdout labels and metadata are excluded.
    course_priors=train_events.groupby('course_id').empirical_difficulty.mean().to_dict()
    topics=train_events[['topic_id','course_id','empirical_difficulty']].drop_duplicates('topic_id')
    observed_counts=train_events.groupby('topic_id').size().to_dict()
    topic_info={str(r.topic_id):{'course_id':str(r.course_id),'difficulty':float(r.empirical_difficulty) if observed_counts[r.topic_id]>=30 else float(course_priors[r.course_id]),'response_count':int(observed_counts[r.topic_id]),'course_prior':float(course_priors[r.course_id])} for r in topics.itertuples()}
    reference={feature:{'mean':float(train_X[feature].mean()),'std':float(train_X[feature].std(ddof=0) or 1.0)} for feature in FEATURES}
    metadata={'created_at_utc':datetime.now(timezone.utc).isoformat(),'model_type':'CatBoostClassifier','model_format':'cbm','model_sha256':sha256(MODEL_PATH),'data_sha256':sha256(data_path),'seed':SEED,'data_generation_seed':42,'thread_count':THREADS,'hardware':platform.platform(),'versions':{'python':sys.version,'catboost':catboost_version,'numpy':np.__version__,'pandas':pd.__version__,'scikit_learn':sklearn_version,'fastapi':fastapi_version,'uvicorn':uvicorn_version},'features':FEATURES,'monotone_constraints':MONOTONE_CONSTRAINTS,'training_rows':int(train_mask.sum()),'test_rows':int(test_mask.sum()),'held_out_institution':held,'time_cutoff_utc':cutoff.isoformat(),'student_overlap':0,'metrics':{'accuracy':float(accuracy_score(test_y,preds)),'auc':auc,'brier':float(brier_score_loss(test_y,probs)),'calibration_error':ece,'reliability_bins':bins,'subgroups':groups},'schedule_baselines':baselines,'predeclared_pass_thresholds':PASS_THRESHOLDS,'pass':bool(ece<=PASS_THRESHOLDS['max_calibration_error'] and auc is not None and auc>=PASS_THRESHOLDS['min_auc']),'feature_reference':reference,'difficulty_lookup':topic_info,'course_priors':{str(k):float(v) for k,v in course_priors.items()},'omitted_baselines':['logistic regression','half-life regression (CatBoost-only constraint)']}
    metadata['metadata_payload_sha256']=metadata_payload_sha256(metadata)
    META_PATH.write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(json.dumps({k:metadata[k] for k in ('model_type','training_rows','test_rows','held_out_institution','metrics','schedule_baselines','pass')},indent=2))
if __name__=='__main__': main()
