"""Stateless CatBoost spaced-repetition API; binds to localhost only."""
from __future__ import annotations
import hashlib, json, logging, os, time
from contextlib import asynccontextmanager
from logging.handlers import QueueHandler, QueueListener, RotatingFileHandler
from queue import Queue
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, StrictStr, field_validator
import anyio
from shared import feature_state, load_verified_model, metadata_payload_sha256, normalize_history, recommend

ROOT=Path(__file__).resolve().parent
MODEL_PATH=ROOT/'model'/'recall_classifier.cbm'; META_PATH=ROOT/'model'/'model_metadata.json'
MODEL=None; METADATA={}; LOAD_ERROR=None
try: MODEL,METADATA=load_verified_model(MODEL_PATH,META_PATH)
except Exception as exc: LOAD_ERROR=f'{type(exc).__name__}: {exc}'
LOG_PATH=Path(os.getenv('API_LOG_PATH',str(ROOT/'logs'/'api.jsonl'))); LOG_PATH.parent.mkdir(parents=True,exist_ok=True)
class JsonFormatter(logging.Formatter):
    def format(self,record): return json.dumps(getattr(record,'payload',{'message':record.getMessage()}),separators=(',',':'),ensure_ascii=False)
handler=RotatingFileHandler(LOG_PATH,maxBytes=5_000_000,backupCount=5,encoding='utf-8'); handler.setFormatter(JsonFormatter())
log_queue=Queue(); log_listener=QueueListener(log_queue,handler,respect_handler_level=True); log_listener.start()
logger=logging.getLogger('spacing.api'); logger.setLevel(logging.INFO); logger.handlers=[QueueHandler(log_queue)]; logger.propagate=False
@asynccontextmanager
async def lifespan(_app):
    limiter=anyio.to_thread.current_default_thread_limiter()
    limiter.total_tokens=int(os.getenv('API_WORKER_THREADS','4'))
    try: yield
    finally: log_listener.stop()

app=FastAPI(title='Spaced Repetition Recommendation API',version='2.1.0',lifespan=lifespan)

class ReviewEvent(BaseModel):
    model_config=ConfigDict(strict=True,extra='forbid')
    review_timestamp: datetime
    items_correct: StrictInt=Field(ge=0,le=10000)
    items_attempted: StrictInt=Field(ge=0,le=10000)
    hints_used: StrictInt=Field(ge=0,le=10000)
    @field_validator('review_timestamp',mode='before')
    @classmethod
    def parse_timestamp(cls,v):
        return datetime.fromisoformat(v.replace('Z','+00:00')) if isinstance(v,str) else v
    @field_validator('review_timestamp')
    @classmethod
    def timestamp_has_offset(cls,v):
        if v.tzinfo is None or v.utcoffset()!=timedelta(0): raise ValueError('review timestamps must be UTC (+00:00)')
        return v

class ReviewRequest(BaseModel):
    model_config=ConfigDict(strict=True,extra='forbid')
    student_id: StrictStr=Field(min_length=1,max_length=128)
    topic_id: StrictStr=Field(min_length=1,max_length=128)
    course_id: StrictStr=Field(min_length=1,max_length=128)
    learning_date: date
    review_timestamp: datetime
    previous_assessment_score_pct: StrictFloat|StrictInt|None=Field(default=None,ge=0,le=100)
    previous_assessment_timestamp: datetime|None=None
    previous_interval_days: StrictFloat|StrictInt|None=Field(default=None,ge=1,le=3650)
    review_history: list[ReviewEvent]=Field(min_length=1,max_length=500)
    target_recall: StrictFloat=Field(default=.5,gt=0,lt=1)
    institution_timezone: str='UTC'
    @field_validator('learning_date',mode='before')
    @classmethod
    def parse_learning_date(cls,v): return date.fromisoformat(v) if isinstance(v,str) else v
    @field_validator('review_timestamp',mode='before')
    @classmethod
    def parse_timestamp(cls,v): return datetime.fromisoformat(v.replace('Z','+00:00')) if isinstance(v,str) else v
    @field_validator('previous_assessment_timestamp',mode='before')
    @classmethod
    def parse_assessment_timestamp(cls,v): return datetime.fromisoformat(v.replace('Z','+00:00')) if isinstance(v,str) else v
    @field_validator('review_timestamp')
    @classmethod
    def timestamp_has_offset(cls,v):
        if v.tzinfo is None or v.utcoffset()!=timedelta(0): raise ValueError('review_timestamp must be UTC (+00:00)')
        return v
    @field_validator('previous_assessment_timestamp')
    @classmethod
    def assessment_is_utc(cls,v):
        if v is not None and (v.tzinfo is None or v.utcoffset()!=timedelta(0)): raise ValueError('previous assessment timestamp must be UTC')
        return v
    @field_validator('institution_timezone')
    @classmethod
    def valid_timezone(cls,v): ZoneInfo(v); return v

@app.middleware('http')
async def size_and_timing(request:Request,call_next):
    start=time.perf_counter(); length=request.headers.get('content-length')
    if length:
        try: body_length=int(length)
        except ValueError: return JSONResponse(status_code=400,content={'detail':'invalid Content-Length'})
        if body_length>16384: return JSONResponse(status_code=413,content={'detail':'request exceeds 16 KB'})
    response=await call_next(request)
    payload={'kind':'http','method':request.method,'path':request.url.path,'status':response.status_code,'latency_ms':round((time.perf_counter()-start)*1000,3)}
    payload.update(getattr(request.state,'prediction_payload',{}))
    logger.info('request',extra={'payload':payload})
    return response

def _hash_id(value:str)->str: return hashlib.sha256(value.encode()).hexdigest()[:20]

@app.get('/')
def home(): return {'service':app.title,'version':app.version,'purpose':'recommend a review interval from the completed review history supplied on each request','users':'teachers and authorized learning teams','data_handling':'stateless requests; rotating JSON logs contain hashed IDs and recommendation/outcome metrics'}

@app.get('/health')
def health():
    model_hash=None; metadata_hash=None; data_hash=None; mismatch=LOAD_ERROR is not None
    try:
        model_hash=hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest(); metadata_hash=hashlib.sha256(META_PATH.read_bytes()).hexdigest()
        current=json.loads(META_PATH.read_text(encoding='utf-8'))
        data_path=ROOT/'data'/'training.csv'
        data_hash=hashlib.sha256(data_path.read_bytes()).hexdigest() if data_path.exists() else None
        mismatch = mismatch or model_hash != current.get('model_sha256') or current.get('model_type')!='CatBoostClassifier' or current.get('metadata_payload_sha256')!=metadata_payload_sha256(current) or data_hash!=current.get('data_sha256')
    except OSError: mismatch=True
    return {'status':'degraded' if mismatch else 'ok','version':app.version,'model_sha256':model_hash,'metadata_sha256':metadata_hash,'data_sha256':data_hash,'expected_model_sha256':METADATA.get('model_sha256'),'load_error':LOAD_ERROR}

@app.post('/recommend')
def recommend_route(request:ReviewRequest,http_request:Request):
    if MODEL is None: raise HTTPException(503,detail='verified CatBoost model is unavailable')
    history=[{'review_timestamp':e.review_timestamp,'items_correct':e.items_correct,'items_attempted':e.items_attempted,'hints_used':e.hints_used} for e in request.review_history]
    lookup=METADATA.get('difficulty_lookup',{}).get(request.topic_id,{})
    course_prior=METADATA.get('course_priors',{}).get(request.course_id)
    response_count=lookup.get('response_count',0)
    difficulty=lookup.get('difficulty') if response_count>=30 else course_prior
    state={'student_id':request.student_id,'topic_id':request.topic_id,'course_id':request.course_id,'learning_date':request.learning_date,'review_timestamp':request.review_timestamp,'previous_interval_days':request.previous_interval_days,'review_history':history,'topic_response_count':response_count,'empirical_difficulty':difficulty,'course_difficulty_prior':course_prior,'previous_assessment_score_pct':request.previous_assessment_score_pct,'previous_assessment_timestamp':request.previous_assessment_timestamp,'institution_timezone':request.institution_timezone,'schedule_mode':os.getenv('SCHEDULER_MODE','catboost')}
    try: result=recommend(state,MODEL,request.target_recall,fixed_control_fraction=float(os.getenv('FIXED_CONTROL_FRACTION','0')))
    except (ValueError,TypeError,KeyError,OverflowError) as exc: raise HTTPException(status_code=422,detail=str(exc))
    normal=normalize_history(history,request.review_timestamp,request.learning_date)
    latest=normal[-1] if normal else history[-1]
    outcome=int(latest['items_attempted']>=5 and latest['hints_used']==0 and latest['items_correct']>=__import__('math').ceil(.8*latest['items_attempted'])) if latest['items_attempted']>=5 else None
    actual_probability=result.get('completed_review_probability'); feature_values=None
    if difficulty is not None and 0<=float(difficulty)<=1:
        if normal: feature_values=feature_state(request.learning_date,request.review_timestamp,normal[:-1],float(difficulty))
    http_request.state.prediction_payload={'student_hash':_hash_id(request.student_id),'topic_hash':_hash_id(request.topic_id),'course_hash':_hash_id(request.course_id),'realised_recall':outcome,'actual_review_probability':actual_probability,'features':feature_values,'recommendation':result}
    return result

if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=int(os.getenv('PORT','9105')))
