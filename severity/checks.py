"""Consolidated command implementations."""
from severity import ROOT, source_path, historical_sha256


def runtime():
    from severity import ROOT, source_path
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
        subprocess.run([sys.executable,'-m','severity','run','runtime','--input',str(OUT/'request_example.json'),'--output',str(target)],check=True)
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
    before=json.loads((ROOT/'Analysis/code_layout_20261209/before.json').read_text())
    historical_runtime_hash_matches=True
    for path,digest in plan['hashes'].items():
        actual=historical_sha256(Path(path))
        if Path(path).name=='severity_runtime.py' and plan.get('runtime_amendment'):
            historical_runtime_hash_matches=actual==digest
            assert actual==before['severity_runtime.py']
        else:
            assert actual==digest
    assert historical_sha256(OUT/plan['build_runtime_source_snapshot'])==plan['build_runtime_source_sha256']
    (OUT/'verification.json').write_text(json.dumps({'offline_saved_probability_parity_rows':30,'raw_api_parity_rows':len(request),'single_batch_permutation_and_missing_imputation_invariance':True,'invalid_inputs_rejected':len(bad),'utc_local_timestamp_equivalence':True,'label_post_event_metadata_invariance':True,'CLI_parity':True,'HTTP_health_predict_400':True,'frozen_source_and_original_model_hashes':True,'historical_runtime_protocol_hash_matches':historical_runtime_hash_matches,'runtime_source_checked_against_pre_layout_snapshot':True,'server_stopped_after_test':True},indent=2),encoding='utf-8')
    print('PASS unified offline/online, JSON CLI and local HTTP')


def research_b():
    from severity import ROOT, source_path
    import json
    from threading import Thread
    from urllib.request import Request, urlopen
    import numpy as np
    from severity_local_service import create_server
    from severity_research_b import RESULTS, ROOT, SeverityResearchB
    from severity_stage234 import FACILITIES

    payload = json.loads((ROOT / "Analysis/severity_runtime/request_example.json").read_text())
    record = payload["records"][0]
    for name in FACILITIES:
        record.pop(name)
    row_id = 746592
    with np.load(ROOT / "Analysis/severity_separated_evaluation/2021_evaluation.npz") as saved:
        expected = saved["B_raw"][saved["base_row"] == row_id]
        assert expected.shape == (1, 4)

    runtime = SeverityResearchB()
    with create_server(port=0, runtime=runtime) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            with urlopen(url + "/health", timeout=10) as response:
                health = json.load(response)
            request = Request(url + "/predict", data=json.dumps(payload).encode(),
                              headers={"Content-Type": "application/json"})
            with urlopen(request, timeout=10) as response:
                result = json.load(response)
        finally:
            server.shutdown()
            worker.join(timeout=10)
    prediction = result["predictions"][0]
    assert health["model_version"] == result["model_version"] == runtime.model_version
    assert prediction["most_likely_grade"] == str(int(expected[0].argmax()) + 1)
    actual = [prediction["probabilities"][str(i)] for i in range(1, 5)]
    np.testing.assert_allclose(actual, expected[0], rtol=0, atol=1e-12)
    for name, obj in [
        ("request_example.json", payload), ("response_example.json", result),
        ("interface_verification.json", dict(http_parity=True, base_row=row_id,
              max_absolute_probability_difference=float(np.max(np.abs(expected[0] - actual))))),
    ]:
        (RESULTS / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Health and prediction endpoints matched the frozen offline B result.")


def priority123():
    from severity import ROOT, source_path
    import json
    from pathlib import Path
    import joblib
    import numpy as np
    import pandas as pd
    import severity_priority123 as task
    import catboost

    out=task.OUT
    plan=json.loads((out/"protocol.json").read_text(encoding="utf-8"))
    cpu=json.loads((out/"step3_protocol.json").read_text(encoding="utf-8"))
    gpu=json.loads((out/"step3_gpu_protocol.json").read_text(encoding="utf-8"))
    assert historical_sha256(out/"stage12_code_snapshot.py")==plan["code_sha256"]
    assert historical_sha256(out/"stage3_cpu_code_snapshot.py")==cpu["stage3_code_sha256"]
    assert historical_sha256(source_path('severity_priority123.py'))==gpu["stage3_gpu_code_sha256"]
    assert historical_sha256(task.REF/"lightgbm_full_none_facilities.joblib")==plan["reference_sha256"]
    with np.load(task.REF/"validation.npz") as data:
        selected=data["task_row"][:20].copy()
    parts=[]
    for chunk in pd.read_csv(task.ROOT/"Data_Preparation/08_Severity_Data.csv",chunksize=100_000,dtype={"zipcode":"string"}):
        take=chunk.index.isin(selected)
        if take.any():
            parts.append(chunk.loc[take])
        if chunk.index.max()>=selected.max():
            break
    raw=pd.concat(parts).sort_index()
    assert np.array_equal(raw.index,selected) and raw.split.eq("val").all()
    checked=[]
    for name in pd.read_csv(out/"full_results.csv").version:
        bundle=joblib.load(out/f"{name}.joblib")
        actual=bundle["inputs"].predict_proba(bundle["model"],raw)
        with np.load(out/f"{name}_validation.npz") as saved:
            assert np.array_equal(saved["task_row"][:20],selected)
            np.testing.assert_allclose(actual,saved["probabilities"][:20],rtol=1e-9,atol=1e-12)
        removed=getattr(bundle["inputs"],"removed",[])
        if removed:
            altered=raw.assign(**{col:"arbitrary" for col in removed})
            np.testing.assert_allclose(bundle["inputs"].predict_proba(bundle["model"],raw.drop(columns=removed)),
                                       bundle["inputs"].predict_proba(bundle["model"],altered),atol=1e-12)
        checked.append(name)
    verification=json.loads((out/"verification.json").read_text())
    verification.update({"stage_frozen_source_hashes_match":True,
        "saved_validation_probabilities_match_20_raw_rows_after_reload":checked,
        "validation_raw_removed_field_invariance":True})
    (out/"verification.json").write_text(json.dumps(verification,indent=2),encoding="utf-8")
    (out/"environment.json").write_text(json.dumps({"python":__import__('platform').python_version(),
        "numpy":np.__version__,"pandas":pd.__version__,"lightgbm":task.lgb.__version__,
        "catboost":catboost.__version__,"compute":{"LightGBM":"CPU6 threads","CatBoost":"RTX5060 Laptop GPU8GB"}},indent=2),encoding="utf-8")
    # Portable classifier export; input vocabulary/preprocessing remain in the joblib bundle.
    model=joblib.load(out/"step3_catboost_full.joblib")["model"]
    model.save_model(str(out/"step3_catboost_full.cbm"))
    print("PASS frozen-stage hashes and raw-validation-row probability parity for",len(checked),"models")


def rolling():
    from severity import ROOT, source_path
    import hashlib
    import json
    from pathlib import Path
    import numpy as np
    import pandas as pd
    from severity_rolling import refit_weather

    n = 40
    train = pd.DataFrame({"state": ["AA"]*n, "county": ["C"]*n, "airport_code": ["S"]*n,
        "timezone": ["US/Eastern"]*n,
        "start_time": pd.date_range("2019-04-01", periods=n, freq="min"),
        "weather_timestamp": pd.date_range("2019-04-01", periods=n, freq="min"),
        "temperature_c": [10.]*n, "humidity_pct": [50.]*n, "pressure_hpa": [1000.]*n,
        "visibility_km": [10.]*n, "wind_speed_kmh": [20.]*n,
        "wind_direction": ["N"]*n, "weather_condition": ["Clear"]*n})
    val = train.iloc[:2].copy().reset_index(drop=True)
    val["start_time"] = pd.date_range("2020-04-01", periods=2, freq="min")
    val["weather_timestamp"] = val.start_time
    val["temperature_c"] = [np.nan, 999.]
    _, filled, _ = refit_weather(train, val)
    assert filled.temperature_c.tolist() == [10., 999.]
    assert filled.temperature_c_was_missing.tolist() == [1, 0]
    # A future training observation must not fill an earlier training incident.
    train2 = train.iloc[:3].copy().reset_index(drop=True)
    train2["start_time"] = pd.to_datetime(["2019-04-01 09:50", "2019-04-01 10:00", "2019-04-01 10:05"])
    train2["weather_timestamp"] = train2.start_time
    train2["temperature_c"] = [19., np.nan, 999.]
    fitted, _, _ = refit_weather(train2, val)
    assert fitted.temperature_c.iloc[1] == 19.
    registry = json.loads((ROOT / "Analysis/severity_class1/baseline_registry.json").read_text())
    for model in registry["models"]:
        assert hashlib.sha256((ROOT / model["artifact"]).read_bytes()).hexdigest() == model["sha256"]
    out = ROOT / "Analysis/severity_rolling"
    results = pd.read_csv(out / "rolling_results.csv")
    assert len(results) == 6
    for row in results.itertuples():
        with np.load(out / f"{row.quarter}_{row.window}_validation.npz") as data:
            assert np.isfinite(data["probabilities"]).all()
            assert np.allclose(data["probabilities"].sum(axis=1), 1)
            assert len(data["true"]) == row.n_val
            assert np.sum(data["true"] == 1) == row.val_class1
    checks = {"validation_observations_cannot_fill_other_validation_rows": True,
        "future_station_observation_not_used_for_earlier_incident": True,
        "retained_baseline_artifact_hashes_unchanged": True,
        "six_prediction_files_finite_normalized_and_support_matches": True}
    (out / "verification.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(checks)


def conflict_probability():
    from severity import ROOT, source_path
    import json
    import subprocess
    import sys
    from pathlib import Path
    import joblib
    import numpy as np
    import pandas as pd
    from severity_stage234 import sha256
    from severity_probability import SeverityProbabilityPredictor, PATHS

    OUT=ROOT/'Analysis/severity_conflict_probability'

    plan=json.loads((OUT/'protocol.json').read_text())
    assert historical_sha256(source_path('severity_conflict_probability.py'))==plan['code_sha256']
    assert historical_sha256(PATHS['baseline_four'])==plan['reference_sha256']
    ids=np.load(ROOT/'Analysis/severity_class1/val_rowids.npy')
    ix=np.linspace(0,len(ids)-1,30,dtype=int); chosen=ids[ix]; parts=[]
    for ch in pd.read_csv(ROOT/'Data_Preparation/08_Severity_Data.csv',chunksize=100000,dtype={'zipcode':'string'}):
        selected=ch.index.isin(chosen)
        if selected.any(): parts.append(ch.loc[selected])
        if ch.index.max()>=chosen.max(): break
    raw=pd.concat(parts).sort_index(); assert np.array_equal(raw.index,chosen) and raw.split.eq('val').all()
    mapping={'baseline_four':'A_full','filtered_four':'B_remove_conflicts','random_four':'C_matched_random','direct_three':'D_direct_three'}
    tested=[]; examples=[]
    for version in PATHS:
        predictor=SeverityProbabilityPredictor(version); result=predictor.predict(raw)
        if version=='tuned_four': path=ROOT/'Analysis/severity_priority123/step1_tuned_full_validation.npz'
        else: path=OUT/f'{mapping.get(version,"A_full")}_validation.npz'
        with np.load(path) as saved: p=saved['probabilities'][ix]
        if version=='merged_three': p=np.column_stack([p[:,0]+p[:,1],p[:,2],p[:,3]])
        actual=np.array([list(r['probabilities'].values()) for r in result])
        np.testing.assert_allclose(actual,p,rtol=1e-9,atol=1e-12)
        assert all(not r['probability_calibrated'] and abs(sum(r['probabilities'].values())-1)<1e-10 for r in result)
        assert all(r['most_likely_grade']==max(r['probabilities'],key=r['probabilities'].get) for r in result)
        # Metadata and removed post-event values cannot alter model probabilities.
        changed=raw.assign(severity=99,source='arbitrary',duration_min=999999,end_time='invalid',description='arbitrary')
        assert predictor.predict(changed)==result
        assert predictor.predict(raw.iloc[:0])==[]
        for invalid in [raw.drop(columns=['amenity']),raw.assign(amenity=np.nan),raw.assign(amenity=2)]:
            try: predictor.predict(invalid)
            except ValueError: pass
            else: raise AssertionError('Invalid/missing facility accepted')
        examples.append({'task_row':int(chosen[0]),**result[0]}); tested.append(version)
    raw.to_csv(OUT/'prepared_input_examples.csv',index=False)
    (OUT/'probability_examples.json').write_text(json.dumps(examples,ensure_ascii=False,indent=2),encoding='utf-8')
    target=OUT/'cli_verified_predictions.jsonl'
    if not target.exists(): subprocess.run([sys.executable,'-m','severity','run','probability','--input',str(OUT/'prepared_input_examples.csv'),'--output',str(target)],check=True)
    cli=[json.loads(line) for line in target.read_text(encoding='utf-8').splitlines()]
    assert cli==SeverityProbabilityPredictor().predict(raw)
    flags=pd.read_csv(OUT/'training_removal_flags.csv.gz')
    assert int(flags.conflict_removed_B.sum())==int(flags.matched_random_removed_C.sum())
    strata=pd.read_csv(OUT/'matched_deletion_counts.csv'); assert strata.B_removed.eq(strata.C_removed).all()
    four=pd.read_csv(OUT/'four_and_subset_results.csv'); three=pd.read_csv(OUT/'same_target_three_comparison.csv')
    base=four.loc[four.version.eq('A_full')].set_index('subset')
    changes=[]
    for _,row in four.loc[four.target.eq('four') & four.version.ne('A_full')].iterrows():
        ref=base.loc[row['subset']]
        changes.append({'version':row.version,'subset':row['subset'],**{'delta_'+k:row[k]-ref[k] for k in ['macro_f1','accuracy','log_loss','multiclass_brier','class1_tp','class1_fp','class3_recall','class4_recall']}})
    pd.DataFrame(changes).to_csv(OUT/'conflict_gains_losses.csv',index=False)
    lines=['分歧敏感性实验、三分类和概率接口（2026-12-07）','',
      'A为原200轮40字段不加权模型；B删除训练中有等级分歧的保留事件；C按来源×月份×等级匹配删除同样数量的记录。训练词表和天气值保持相同，不重新拟合预处理。单一种子探索，不构成显著性结论。',
      (OUT/'cohorts.json').read_text(encoding='utf-8'),
      'C随机删除可碰巧包含分歧记录；本轮773条。此设计检验相同来源/月份/等级删减预算下的针对性效应，并非强制完全无分歧的随机对照。分歧只代表原报告不同，不证明错标。',
      '完整验证集及分组：',four.to_string(index=False),'',
      '相同三类目标比较；先合并四分类概率P1+P2，再argmax，三分类标签2表示1-2组：',three.to_string(index=False),
      '三分类与四分类指标不可直接比较；详见three_predictions_by_original_grade.csv，保留原1级与2级的去向。直接三分类采用全量训练，不同时删除分歧，隔离目标变化。','',
      '概率接口severity_probability.py：默认tuned_four，另外baseline_four/filtered_four/random_four/direct_three/merged_three。所有版本输出概率字典、最大概率等级和未校准标志。三类概率不能再拆成四类；不伪造组内1/2概率。',
      '模型原本已有predict_proba；此次提供可重用接口及JSONL CLI，不将改输出格式称作识别能力改善。四分类1级预测能力未因此改善，概率也非经过验证的真实频率。',
      '输入为已有天气准备后的项目字段（prepared_input_examples.csv），摄氏度/公里等原单位、缺失标记和真实0/1设施；不能把原CSV或仅地点天气直接喂入。天气处理和在线字段服务尚未打通。',
      '使用：python severity_probability.py --input Analysis/severity_conflict_probability/prepared_input_examples.csv --output 新文件.jsonl --version tuned_four',
      'Python调用：SeverityProbabilityPredictor("tuned_four").predict(prepared_dataframe)。输入中的severity/source/end_time/description/duration_min不影响概率。',
      '未拟合校准或调阈值：2021开发验证被反复查看，不在同一数据上拟合校准再汇报校准后效果；未来需独立时序校准及确认。可靠性分箱和Brier仅描述本验证集。',
      '测试未预测或用于选择；不自动提升新候选，原数据和基线保留。分歧报告缺少更新时间，历史冲突标记可能来自后续更新，不能解释为当时可获得的在线特征。']
    (OUT/'report.txt').write_text('\n'.join(lines),encoding='utf-8')
    (OUT/'verification.json').write_text(json.dumps({'protocol_code_hash_matches':True,'baseline_hash_unchanged':True,'matched_deletion_strata_exact':True,'raw_prepared_row_parity_versions':tested,'rows_per_version':30,'CLI_parity':True,'empty_batch_and_invalid_facilities_checked':True,'metadata_invariance':True,'probability_calibrated':False,'probability_interface_sha256':historical_sha256(source_path('severity_probability.py'))},indent=2),encoding='utf-8')
    print('PASS',tested)
    print(four.loc[four['subset'].eq('all'),['version','target','macro_f1','log_loss','class1_tp','class1_fp']].to_string(index=False))
    print(three[['version','macro_f1','log_loss','class3_recall','class4_recall']].to_string(index=False))
