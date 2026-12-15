from pathlib import Path
import sys, os, json, importlib.util
from functools import lru_cache
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/'vendor'))
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.gzip import GZipMiddleware
from pydantic import BaseModel, ConfigDict
DATA=BASE/'data'
app=FastAPI(title='US Traffic Accident Analytics',docs_url=None,redoc_url=None)
from replication_api import router as replication_router
app.include_router(replication_router)
from scenario_api import router as scenario_router
app.include_router(scenario_router)
app.add_middleware(GZipMiddleware,minimum_size=1000)
@app.get('/api/ready')
def ready():
    required=['frontend/dist/index.html','data/overview.json','data/states.json',
        'replication/ranking.json','replication/queue.json',
        'replication/Analysis/model_optimization/datasets/cohort.npy',
        'scenario_models/best_duration_model/artifacts/model.cbm',
        'scenario_models/best_duration_model/data/history.sqlite']
    missing=[p for p in required if not (BASE/p).is_file()]
    if missing:raise HTTPException(503,detail={'code':'ASSETS_NOT_READY','message':'运行资产尚未准备完成','missing_count':len(missing)})
    return {'status':'ready','revision':os.environ.get('APP_REVISION','local'),'models':'historical research only'}
@lru_cache(maxsize=32)
def read(name):
    p=DATA/name
    if not p.exists():raise HTTPException(503,detail={'code':'DATA_UNAVAILABLE','message':'数据资产尚未准备完成，请检查数据清单。'})
    return json.loads(p.read_text(encoding='utf-8'))
def delivery():
    p=Path(os.environ.get('TRAFFIC_RESEARCH_ROOT',str(BASE/'research_source')))/'Final_Delivery'
    return p
@lru_cache(maxsize=1)
def runtime():
    p=delivery()/'runtime.py'
    if not p.exists():raise HTTPException(503,detail={'code':'ASSET_MISSING','message':'未配置完整最终交付包。'})
    spec=importlib.util.spec_from_file_location('traffic_runtime',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
@app.get('/api/health')
def health():return {'status':'ok','scenario_ready':True,'aggregates_ready':(DATA/'manifest.json').exists(),'frozen_ready':(delivery()/'api_contract/platform_contract.json').exists()}
@app.get('/api/metadata')
def metadata():
    m=dict(read('manifest.json'));o=read('overview.json');p=delivery();m.update(states=[s['state'] for s in o['states']],months=[r['month'] for r in o['monthly'] if '2022-01'<=r['month']<='2023-03'],capabilities={k:(p/v).exists() for k,v in {'historical':'historical_statistics/index.json','ranking':'severity_ranking/ranking_full.json','queue':'simulation/outcomes.json','replay':'model_registry.json'}.items()});m['capabilities']['historical_reconstructed']=(BASE/'reconstruction/verification.json').exists();m['capabilities']['replication']=(BASE/'replication/release.json').exists();return m
@app.get('/api/overview')
def overview():return read('overview.json')
@app.get('/api/time')
def time():return {k:read('overview.json')[k] for k in ['monthly','hourly','heat']}
@app.get('/api/weather')
def weather():return {k:read('overview.json')[k] for k in ['weather','histograms']}
@app.get('/api/spatial/manifest')
def manifest():return read('manifest.json')
@app.get('/api/spatial/states')
def states():return read('states.json')
@app.get('/api/spatial/grids')
def grids(layer:str='grid20'):
    allowed=['grid20']+[w['id'] for w in read('manifest.json')['windows']]
    if layer not in allowed:raise HTTPException(422,detail='不支持的空间分片')
    return read(layer+'.json')
class Historical(BaseModel):
    model_config=ConfigDict(extra='forbid')
    state:str;month:str;day_type:str;hour_start:int
@app.post('/api/historical-exploration')
def historical_exploration(p:Historical):
    meta=metadata()
    if p.state not in meta['states'] or p.month not in meta['months'] or p.day_type not in ['weekday','weekend'] or p.hour_start not in [0,4,8,12,16,20]:raise HTTPException(422,detail='请选择支持的州、月份和当地四小时时段。')
    row=read('historical_exploration.json').get(f'{p.state}|{p.month}|{p.day_type}|{p.hour_start}')
    if row is None:raise HTTPException(404,detail='没有匹配的历史报告。')
    return {'data':row,'scope':'清洗表重新聚合；时长来自已有 duration_min，非最终 UTC 冻结统计。'}
@lru_cache(maxsize=1)
def reconstructed_historical_runtime():
    # Execute the unchanged committed runtime with only its file/data root isolated.
    source=BASE/'research_source/Final_Delivery/runtime.py'
    target=BASE/'reconstruction/Final_Delivery'
    verification=target.parent/'verification.json'
    if not verification.exists() or json.loads(verification.read_text(encoding='utf-8'))['status']!='passed':
        raise HTTPException(503,detail='源码重建历史统计未通过核验。')
    namespace={'__name__':'reconstructed_historical_runtime','__file__':str(target/'runtime.py')}
    exec(compile(source.read_text(encoding='utf-8'),str(source),'exec'),namespace)
    return namespace
@app.post('/api/historical-reconstructed')
def reconstructed_historical(payload:dict):
    result=reconstructed_historical_runtime()['request']('historical',payload)
    if not result['ok']:raise HTTPException(422,detail=result['error'])
    return {**result,'scope':'按仓库原函数重建；当地时间筛选，记录起止间隔按有效UTC计算（0–1440分钟）；非原冻结包逐字节恢复。'}
@app.post('/api/{action}')
def action(action:str,payload:dict):
    if action not in ['historical','ranking','queue','replay','observed']:raise HTTPException(404,detail='接口不存在')
    try:result=runtime().request(action,payload)
    except (FileNotFoundError,ImportError,KeyError):raise HTTPException(503,detail={'code':'ASSET_MISSING','message':'缺少最终冻结数据或模型依赖；该功能尚不可用。'})
    if not result['ok']:raise HTTPException(422,detail=result['error'])
    return result
@app.get('/api/models')
def models():
    p=delivery()/'model_registry.json'
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else {'models':{},'available':False,'message':'最终模型登记与验收表缺失，不推定验收等级。'}
@app.get('/api/evaluation')
def evaluation():return read('duration_evaluation.json')
@app.get('/api/catalog')
def catalog(task:str='severity_ranking'):
    if task not in ['severity_ranking','duration_research','duration_binary']:raise HTTPException(422,detail='任务不支持')
    try: data=runtime().replay_catalog(task)
    except (FileNotFoundError,ImportError):raise HTTPException(503,detail='真实案例目录尚未恢复')
    return [{'id':int(k),'display':v.get('display',{})} for k,v in data.items()]
if (BASE/'frontend/dist').exists():
    app.mount('/assets',StaticFiles(directory=BASE/'frontend/dist/assets'),name='assets')
    @app.get('/{path:path}')
    def frontend(path:str):
        if path.startswith('api/'):raise HTTPException(404,detail='接口不存在')
        return FileResponse(BASE/'frontend/dist/index.html')
if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=int(os.environ.get('TRAFFIC_PORT','8000')))
