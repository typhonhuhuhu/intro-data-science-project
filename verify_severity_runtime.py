"""Offline/online parity, malformed input and real loopback HTTP smoke checks."""
import json
import sys
import subprocess
from pathlib import Path
from threading import Thread
from urllib.request import Request,urlopen
from urllib.error import HTTPError
import joblib
import numpy as np
import pandas as pd
from severity_runtime import SeverityRuntime,ROOT,WEATHER,validate_record
from severity_local_service import create_server
from severity_stage234 import sha256

OUT=ROOT/'Analysis/severity_runtime'

def main():
    runtime=SeverityRuntime(); pack=runtime.bundle
    raw=pd.read_pickle(OUT/'raw_validation_examples.pkl')
    saved=np.load(OUT/'validation.npz'); positions=np.linspace(0,len(saved['true'])-1,30,dtype=int)
    prepared=pack['weather'].transform(raw)
    actual=pack['model'].predict_proba(pd.DataFrame(pack['inputs'].encode(prepared),columns=pack['inputs'].columns))
    np.testing.assert_allclose(actual,saved['probabilities'][positions],rtol=1e-10)
    request=[]; expected=[]
    for i,(_,row) in enumerate(raw.iterrows()):
        record={k:(v.item() if isinstance(v,np.generic) else v) for k,v in row.to_dict().items()}
        for c in WEATHER: record[c]=None if pd.isna(record[c]) else record[c]
        for c in ['start_time','weather_timestamp']: record[c]=str(record[c])
        try: validate_record(record)
        except ValueError: continue
        request.append(record); expected.append(actual[i])
    assert len(request)>=20
    result=runtime.predict(request)
    p=np.array([list(r['probabilities'].values()) for r in result['predictions']])
    np.testing.assert_allclose(p,expected,rtol=1e-10)
    # Single-request, reversed batch and offline chunk must agree, including imputation.
    reversed_result=runtime.predict(list(reversed(request)))['predictions'][::-1]
    assert result['predictions']==reversed_result
    for i,r in enumerate(request): assert runtime.predict([r])['predictions'][0]==result['predictions'][i]
    missing=dict(request[0]); missing['temperature_c']=None
    for c in WEATHER:
        if c!='temperature_c' and missing[c] is None: missing[c]=float(pack['weather'].global_medians[c]) if c in pack['weather'].global_medians else 'Unknown'
    solo=runtime.predict([missing])['predictions'][0]
    assert solo==runtime.predict([missing,request[1]])['predictions'][0]
    assert 'temperature_c' in solo['filled_weather_fields']
    base=request[0]; bad=[]
    for changes in [dict(temperature_c=None,humidity_pct=None),dict(amenity=None),dict(amenity=2),dict(humidity_pct=101),dict(start_lat=float('nan')),dict(timezone='invalid'),dict(zipcode='invalid'),dict(weather_timestamp='2099-01-01 00:00:00')]: bad.append({**base,**changes})
    removed=base.copy(); removed.pop('traffic_signal'); bad.append(removed)
    for r in bad:
        try: runtime.predict([r])
        except ValueError: pass
        else: raise AssertionError('Invalid input accepted')
    # Explicit UTC timestamps must produce the same local clock features.
    from datetime import datetime,timezone
    from zoneinfo import ZoneInfo
    utc=base.copy()
    for c in ['start_time','weather_timestamp']:
        utc[c]=datetime.fromisoformat(base[c]).replace(tzinfo=ZoneInfo(base['timezone'])).astimezone(timezone.utc).isoformat()
    assert runtime.predict([utc])['predictions']==runtime.predict([base])['predictions']
    changed={**base,'severity':4,'source':'Source99','end_time':'invalid','duration_min':99999}
    assert runtime.predict([changed])['predictions']==runtime.predict([base])['predictions']
    canonical=validate_record(base); canonical.pop('airport_code')
    payload={'records':[canonical]}
    (OUT/'request_example.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False,default=str),encoding='utf-8')
    target=OUT/'response_example.json'
    if not target.exists():
        subprocess.run([sys.executable,str(ROOT/'severity_runtime.py'),'--input',str(OUT/'request_example.json'),'--output',str(target)],check=True)
    assert json.loads(target.read_text(encoding='utf-8'))==runtime.predict([base])
    server=create_server(0); t=Thread(target=server.serve_forever,daemon=True); t.start(); url='http://127.0.0.1:'+str(server.server_port)
    try:
        with urlopen(url+'/health',timeout=10) as response: assert json.load(response)['status']=='research_only'
        req=Request(url+'/predict',data=json.dumps(payload,default=str).encode(),headers={'Content-Type':'application/json'})
        with urlopen(req,timeout=10) as response: assert json.load(response)==runtime.predict([base])
        try: urlopen(Request(url+'/predict',data=b'{"records":[]}',headers={'Content-Type':'application/json'}),timeout=10)
        except HTTPError as error: assert error.code==400
        else: raise AssertionError('ExpectedHTTP400')
    finally: server.shutdown(); server.server_close(); t.join(timeout=5)
    plan=json.loads((OUT/'protocol.json').read_text())
    for path,digest in plan['hashes'].items(): assert sha256(Path(path))==digest
    assert sha256(OUT/plan['build_runtime_source_snapshot'])==plan['build_runtime_source_sha256']
    (OUT/'verification.json').write_text(json.dumps({'offline_saved_probability_parity_rows':30,'raw_api_parity_rows':len(request),'single_batch_permutation_and_missing_imputation_invariance':True,'invalid_inputs_rejected':len(bad),'utc_local_timestamp_equivalence':True,'label_post_event_metadata_invariance':True,'CLI_parity':True,'HTTP_health_predict_400':True,'frozen_source_and_original_model_hashes':True,'server_stopped_after_test':True},indent=2),encoding='utf-8')
    print('PASS unified offline/online, JSON CLI and local HTTP')

if __name__=='__main__': main()
