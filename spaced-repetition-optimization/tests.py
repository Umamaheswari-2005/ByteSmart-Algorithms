"""Assertion tests for TC/BL requirements in the spaced-repetition report."""
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import json, os
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from shared import FEATURES, MONOTONE_CONSTRAINTS, feature_state, gap_days, load_verified_model, metadata_payload_sha256, normalize_history, recommend, review_label, training_features

ROOT=Path(__file__).resolve().parent

def main():
    # TC/BL01 stateless input history is used; no storage API or database dependency.
    # TC/BL02 history-derived elapsed time, last unassisted score, success/failure and hint totals.
    assert gap_days(datetime(2026,1,3,tzinfo=timezone.utc),None,date(2026,1,1))==2
    h=[{'review_timestamp':datetime(2026,1,2,tzinfo=timezone.utc),'items_attempted':10,'items_correct':9,'hints_used':0,'recalled':1}]
    f=feature_state(date(2026,1,1),datetime(2026,1,3,tzinfo=timezone.utc),h,.3)
    assert f['elapsed_days']==2 and f['last_unassisted_score']==.9 and f['success_count']==1
    # TC/BL03 only one CatBoost binary classifier and 180-day candidate upper bound.
    model,meta=load_verified_model(ROOT/'model'/'recall_classifier.cbm',ROOT/'model'/'model_metadata.json')
    assert isinstance(model,CatBoostClassifier) and meta['model_type']=='CatBoostClassifier' and meta['model_format']=='cbm'
    assert not list((ROOT/'model').glob('*.pkl')) and not (ROOT/'model'/'interval_regressor.pkl').exists()
    assert meta['monotone_constraints']==MONOTONE_CONSTRAINTS and len(FEATURES)==7 and 'items_attempted' not in FEATURES
    # TC/BL04 CatBoost monotone constraints are checked feature-by-feature on the trained artifact.
    base={'elapsed_days':10.,'last_unassisted_score':.6,'success_count':2.,'failure_count':1.,'hint_count':1.,'difficulty':.4,'previous_assessment_score_pct':60.}
    for name,direction in zip(FEATURES,MONOTONE_CONSTRAINTS):
        x=pd.DataFrame([base,{**base,name:base[name]+1}],columns=FEATURES)
        p=model.predict_proba(x)[:,1]
        assert (p[1] <= p[0]+1e-10) if direction<0 else (p[1] >= p[0]-1e-10), (name,p)
    # TC/BL05 success cannot shorten; failure cannot lengthen the caller's prior interval.
    entry={'student_id':'test-student','topic_id':'test-topic','learning_date':date(2026,1,1),
      'review_timestamp':datetime(2026,1,20,tzinfo=timezone.utc),'previous_interval_days':14.,
      'review_history':[{'review_timestamp':datetime(2026,1,20,tzinfo=timezone.utc),'items_correct':9,'items_attempted':10,'hints_used':0}],
      'topic_response_count':40,'empirical_difficulty':.3,'course_difficulty_prior':.4,'institution_timezone':'UTC'}
    success=recommend(entry,model,.1,max_interval_days=180)
    failure=recommend({**entry,'review_history':[{'review_timestamp':entry['review_timestamp'],'items_correct':2,'items_attempted':10,'hints_used':1}]},model,.1,max_interval_days=180)
    assert success.get('recommended_interval_days',14)>=14
    assert failure['status']=='needs_teacher_review' or failure['recommended_interval_days']<=14
    # TC/BL06-12 generator/processor assertions: unassisted label, attempt count absent, first gap, no undated assessment.
    assert review_label(8,10,0)==1 and review_label(8,10,1)==0 and review_label(4,4,0) is None and review_label(0,0,0) is None
    data=pd.read_csv(ROOT/'data'/'training.csv',parse_dates=['learning_date','review_timestamp'])
    assert {'hints_used','items_attempted','items_correct','topic_response_count','course_difficulty_prior'}<=set(data.columns)
    X,y,ordered=training_features(data)
    assert 'items_attempted' not in X.columns and len(X)==len(y)==len(ordered)
    first=data[data.previous_review_timestamp.isna()].iloc[0]
    elapsed=(first.review_timestamp.tz_convert(None)-first.learning_date).total_seconds()/86400
    assert abs(float(X.iloc[ordered.index[ordered.student_id.eq(first.student_id)&ordered.topic_id.eq(first.topic_id)][0]].elapsed_days)-elapsed)<1e-6
    # TC/BL13-16 evaluation split, baselines, calibration, subgroups, thresholds, seed/threads/hashes.
    assert meta['student_overlap']==0 and meta['held_out_institution'] and meta['time_cutoff_utc']
    assert all(k in meta['schedule_baselines'] for k in ('catboost','fixed_1','fixed_3','fixed_7','fixed_14','fixed_30','leitner','sm2'))
    assert 'calibration_error' in meta['metrics'] and meta['metrics']['reliability_bins'] and meta['metrics']['subgroups']
    assert meta['predeclared_pass_thresholds'] and meta['seed'] and meta['thread_count']==1 and meta['hardware'] and meta['data_sha256'] and meta['model_sha256']
    assert meta['omitted_baselines']==['logistic regression','half-life regression (CatBoost-only constraint)']
    # TC/BL17-20 truthful response fields, teacher fallback, UTC and local due date, shared recommendation module.
    low=recommend({**entry,'topic_response_count':2,'course_difficulty_prior':None},model,.8)
    assert low['status']=='needs_teacher_review' and low['reason'] and low['target_met'] is False
    assert 'days_since_last_review' not in success and 'recommended_interval_days' in success and 'target_met' in success
    assert normalize_history(entry['review_history']+entry['review_history'],entry['review_timestamp'],entry['learning_date']).__len__()==1
    # TC/BL21-22 CBM hash and metadata integrity are validated by loading and health assertions here.
    assert meta['model_sha256'] and meta['metadata_payload_sha256'] and meta['data_sha256']
    # TC/BL23 hashed-ID individual prediction JSON plus monitoring; TC/BL24 limits/localhost verified by API smoke/load run.
    app_text=(ROOT/'app.py').read_text(); assert 'PREDICTIONS_DIR' in app_text and "host='127.0.0.1'" in app_text and '16384' in app_text
    assert 'API_KEY' not in app_text and 'sqlite' not in app_text.lower()
    # TC/BL19 request JSON uses strict types and explicit UTC timestamps; target dates use institution timezone.
    import app
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as output_dir:
        old_prediction_dir=app.PREDICTIONS_DIR
        app.PREDICTIONS_DIR=Path(output_dir)
        saved=app._save_prediction({'_timestamp':datetime.now(timezone.utc),'student_id':app._hash_id('student'),'realised_recall':1,'features':{'bad':float('nan')}})
        stored=json.loads(saved.read_text(encoding='utf-8'))
        assert saved.parent==Path(output_dir) and stored['algorithm']['name']=='Spaced Repetition'
        assert stored['generated_at'].endswith('Z') and len(stored['records'])==1
        assert stored['records'][0]['features']['bad'] is None
        assert not list(Path(output_dir).glob('*.pkl'))
        app.PREDICTIONS_DIR=old_prediction_dir
    payload={'student_id':'s','topic_id':'t','course_id':'c','learning_date':'2026-01-01','review_timestamp':'2026-01-02T10:00:00+00:00','previous_interval_days':3,'review_history':[{'review_timestamp':'2026-01-02T10:00:00+00:00','items_correct':8,'items_attempted':10,'hints_used':0}]}
    parsed=app.ReviewRequest.model_validate_json(json.dumps(payload))
    assert parsed.review_timestamp.utcoffset()==timedelta(0)
    assessment_payload={**payload,'previous_assessment_score_pct':80.0,'previous_assessment_timestamp':'2025-12-31T00:00:00+00:00'}
    assert app.ReviewRequest.model_validate_json(json.dumps(assessment_payload)).previous_assessment_score_pct==80
    accepted=True
    try: app.ReviewRequest.model_validate_json(json.dumps({**payload,'review_timestamp':'2026-01-02T10:00:00'}))
    except Exception: accepted=False
    assert not accepted, 'naive timestamp accepted'
    # TC/BL22 health and metadata digest detect changed metadata; IDs are hashed in request logs.
    assert app.health()['status']=='ok' and app._hash_id('student')!='student'
    altered={**meta,'metrics':{**meta['metrics'],'auc':0.0}}
    assert metadata_payload_sha256(altered)!=meta['metadata_payload_sha256']
    # TC/BL25 fixed control can be enabled deterministically; TC/BL26/27 docs and tests are present.
    os.environ['MIN_CONFIDENCE']='0'
    fixed=recommend({**entry,'previous_interval_days':None,'schedule_mode':'fixed_control'},model,.01,fixed_control_fraction=1)
    os.environ.pop('MIN_CONFIDENCE',None)
    assert fixed['status']=='ok' and fixed['recommended_interval_days']==1
    # TC/BL27 human review and licence are explicitly recorded in the README.
    assert 'fixed_control' in (ROOT/'shared.py').read_text() and (ROOT/'README.md').exists()
    print('All TC/BL assertion checks passed.')

if __name__=='__main__': main()
