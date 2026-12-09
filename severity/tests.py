"""Consolidated command implementations."""
from severity import ROOT, source_path, historical_sha256
from contextlib import redirect_stdout
from unittest.mock import patch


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
    assert historical_sha256('severity_priority123.py')==gpu["stage3_gpu_code_sha256"]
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
    assert historical_sha256('severity_conflict_probability.py')==plan['code_sha256']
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
    (OUT/'verification.json').write_text(json.dumps({'protocol_code_hash_matches':True,'baseline_hash_unchanged':True,'matched_deletion_strata_exact':True,'raw_prepared_row_parity_versions':tested,'rows_per_version':30,'CLI_parity':True,'empty_batch_and_invalid_facilities_checked':True,'metadata_invariance':True,'probability_calibrated':False,'probability_interface_sha256':historical_sha256('severity_probability.py')},indent=2),encoding='utf-8')
    print('PASS',tested)
    print(four.loc[four['subset'].eq('all'),['version','target','macro_f1','log_loss','class1_tp','class1_fp']].to_string(index=False))
    print(three[['version','macro_f1','log_loss','class3_recall','class4_recall']].to_string(index=False))


import io
import unittest
import numpy as np
import pandas as pd
from severity_followup import queue_metric
from severity_operational import validate_first_report
from severity_queue_choice_audit import choices
from severity_queue_replay import simulate
from severity_separated_evaluation import partition, freeze_selection, CANDIDATES, BASELINES


class DeadlineTests(unittest.TestCase):
    def test_exact_deadline_and_csv_round_trip(self):
        arrival = np.array([10.123456789, 90.333333333, 130.1])
        frame = pd.DataFrame(dict(grade=[4,4,4], arrival=arrival, stop=480.,
            completion=arrival+np.array([30.,30.000001,29.999999])))
        original = queue_metric(frame)
        restored = queue_metric(pd.read_csv(io.StringIO(frame.to_csv(index=False))))
        self.assertEqual(original['grade4_within30'], 2)
        self.assertEqual(restored, original)


class ConsolidatedCommandTests(unittest.TestCase):
    def test_original_inline_entry_runs_parser(self):
        import sys
        from severity_runtime import command
        with patch.object(sys,'argv',['severity runtime','--help']):
            with redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as result:
                    command()
        self.assertEqual(result.exception.code,0)

    def test_saved_encoder_class_identity_is_stable(self):
        import joblib
        from severity_class1 import CompactInputs
        stream=io.BytesIO()
        joblib.dump(CompactInputs(),stream)
        stream.seek(0)
        restored=joblib.load(stream)
        self.assertIs(type(restored),CompactInputs)
        self.assertEqual(type(restored).__module__,'severity_class1')


class FirstReportTests(unittest.TestCase):
    def setUp(self):
        self.record = dict(provider='test',schema_version='1',incident_id='synthetic-test',snapshot_id='1',
            first_received_at='2026-01-01T10:00:00Z',snapshot_received_at='2026-01-01T10:01:00Z',
            prediction_at='2026-01-01T10:02:00Z',target_published_at='2026-01-01T11:00:00Z',
            target_grade=4,label_definition_version='test-only',blocked_lanes='unknown',total_lanes='unknown',
            road_closed='unknown',vehicle_movable='unknown')

    def test_unknown_states_are_preserved(self):
        self.assertEqual(validate_first_report(self.record),[])
        self.assertEqual(self.record['blocked_lanes'],'unknown')

    def test_future_snapshot_is_rejected(self):
        self.record['snapshot_received_at']='2026-01-01T10:03:00Z'
        self.assertIn('input snapshot received after prediction',validate_first_report(self.record))

    def test_offset_is_required(self):
        self.record['prediction_at']='2026-01-01T10:02:00'
        self.assertTrue(any('UTC offset' in issue for issue in validate_first_report(self.record)))

    def test_lane_count_consistency(self):
        self.record.update(blocked_lanes=3,total_lanes=2)
        self.assertIn('blocked lanes exceed total lanes',validate_first_report(self.record))

    def test_boolean_lane_count_is_rejected(self):
        self.record['blocked_lanes']=True
        self.assertTrue(any('invalid blocked_lanes' in issue for issue in validate_first_report(self.record)))


class ChoiceAuditTest(unittest.TestCase):
    def test_pending_set_excludes_future_and_served_records(self):
        frame = pd.DataFrame(dict(base_row=[1, 2, 3, 4], arrival=[0., 1., 2., 100.],
            completion=[15., 30., 45., 115.], service_minutes=[15]*4,
            grade=[4, 2, 4, 4], model_score=[.1, .2, .7, .99], historical_score=[.1]*4))
        result = choices(frame)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['pending_ids'], [2, 3])
        self.assertEqual(result[0]['model_id'], 3)
        self.assertEqual(result[0]['historical_id'], 2)
        self.assertEqual(result[0]['random_hit'], .5)

    def test_simultaneous_arrivals_use_id_tie_break(self):
        frame = pd.DataFrame(dict(base_row=[2, 1], arrival=[.1, .1],
            completion=[30.1, 15.1], service_minutes=[15]*2,
            grade=[4, 2], model_score=[.5]*2, historical_score=[.5]*2))
        result = choices(frame)
        self.assertEqual(result[0]['model_id'], 1)
        self.assertEqual(result[0]['pending_ids'], [1, 2])
        self.assertEqual(result[0]['random_hit'], .5)


class QueueTests(unittest.TestCase):
    def test_future_high_priority_cannot_jump_first_arrival(self):
        completed, _, _ = simulate(np.array([0., 1., 2.]), np.array([0., .2, .9]),
                                   np.arange(3), 5, 30)
        np.testing.assert_array_equal(completed, [5, 15, 10])

    def test_idle_clock_and_horizon(self):
        completed, _, _ = simulate(np.array([10., 10., 20.]), np.zeros(3),
                                   np.array([3, 1, 2]), 5, 24)
        np.testing.assert_allclose(completed, [20, 15, np.nan])

    def test_priority_changes_order_but_not_capacity(self):
        arrival = np.arange(8, dtype=float)
        fifo, _, _ = simulate(arrival, np.zeros(8), np.arange(8), 5, 21)
        ranked, _, _ = simulate(arrival, np.arange(8), np.arange(8), 5, 21)
        self.assertEqual(np.isfinite(fifo).sum(), 4)
        self.assertEqual(np.isfinite(ranked).sum(), 4)
        self.assertEqual(ranked[0], fifo[0])


class SeparatedEvaluationTests(unittest.TestCase):
    def test_purge_and_label_ready_boundaries(self):
        meta=pd.DataFrame(dict(start_time=pd.to_datetime(['2021-02-01','2021-03-01','2021-04-01','2021-08-01','2021-08-02','2021-09-30','2021-11-01','2021-12-01']),
            event_group=[1,2,3,4,2,5,5,6]))
        ends=pd.Series(pd.to_datetime(['2021-02-02','2021-03-02','2021-07-01','2021-08-03','2021-08-03','2021-10-01','2023-01-01','2021-12-02']))
        masks=partition(meta,ends,dict(train_before='2021-01-01',selection_start='2021-07-01',evaluation_start='2021-10-01',stop='2022-01-01'))
        self.assertEqual(np.flatnonzero(masks['calibration']).tolist(),[0])
        self.assertEqual(np.flatnonzero(masks['selection']).tolist(),[3,4])
        # Long evaluation intervals stay included; no future-duration admission rule.
        self.assertEqual(np.flatnonzero(masks['evaluation']).tolist(),[6,7])

    def fixture(self):
        y=np.tile(np.arange(1,5),100)
        good=np.full((len(y),4),.1);good[np.arange(len(y)),y-1]=.7
        p={n:good.copy() for n in CANDIDATES}
        baselines={n:np.full_like(good,.25) for n in BASELINES}
        return y,p,baselines,np.array(['s1']*200+['s2']*200)

    def test_ties_prefer_fewer_features_then_raw(self):
        result=freeze_selection(*self.fixture())
        self.assertEqual(result['increment_candidate'],'B_raw')

    def test_no_forced_winner_when_strong_prior_wins(self):
        y,p,b,s=self.fixture()
        p={n:np.full_like(v,.25) for n,v in p.items()}
        good=np.full((len(y),4),.1);good[np.arange(len(y)),y-1]=.7
        b['calibration_prior']=good
        result=freeze_selection(y,p,b,s)
        self.assertIsNone(result['increment_candidate'])
        self.assertEqual(result['research_reference'],'B_raw')

    def test_subgroup_regression_rejects_correction_despite_overall_gain(self):
        y,p,b,s=self.fixture()
        raw=np.full((len(y),4),.2);raw[np.arange(len(y)),y-1]=.4
        correction=raw.copy()
        correction[:200]=.05;correction[np.arange(200),y[:200]-1]=.85
        correction[200:]=.21;correction[np.arange(200,400),y[200:]-1]=.37
        p['B_raw']=raw;p['B_temperature']=correction
        result=freeze_selection(y,p,b,s)
        self.assertLess(result['selection_losses']['B_temperature']['log_loss'],result['selection_losses']['B_raw']['log_loss'])
        self.assertFalse(result['gate_results']['B_temperature']['correction_pass'])

    def test_argmax_change_rejects_correction(self):
        y,p,b,s=self.fixture()
        p['B_temperature']=np.roll(p['B_temperature'],1,axis=1)
        result=freeze_selection(y,p,b,s)
        self.assertFalse(result['gate_results']['B_temperature']['preserves_own_raw_argmax'])
        self.assertNotIn('B_temperature',result['ranking'])


from severity import ROOT, source_path, historical_sha256


def build_runtime():
    from severity import ROOT, source_path
    import json
    import gc
    import time
    from pathlib import Path
    import joblib
    import lightgbm as lgb
    import numpy as np
    import pandas as pd
    from severity_runtime import FrozenWeather,ROOT,WEATHER
    from severity_stage234 import FACILITIES,sha256
    from severity_priority123 import predict_lgb
    from severity_calibration import score
    OUT=ROOT/'Analysis/severity_runtime'
    BASE=ROOT/'Analysis/severity_class1'; PRIOR=ROOT/'Analysis/severity_priority123'; FAC=ROOT/'Analysis/severity_facilities'
    BASE=ROOT/'Analysis/severity_class1'; PRIOR=ROOT/'Analysis/severity_priority123'; FAC=ROOT/'Analysis/severity_facilities'
    BASE=ROOT/'Analysis/severity_class1'; PRIOR=ROOT/'Analysis/severity_priority123'; FAC=ROOT/'Analysis/severity_facilities'

    OUT.mkdir(parents=True,exist_ok=True)
    original=joblib.load(PRIOR/'step1_tuned_full.joblib'); encoder=original['inputs']; params=original['model'].get_params()
    hashes={str(p):sha256(p) for p in [source_path('severity_runtime.py'),Path(__file__),PRIOR/'step1_tuned_full.joblib']}
    (OUT/'protocol.json').write_text(json.dumps({'date':'2026-12-07','hashes':hashes,'model_params':params,
       'weather':'frozen training region/month medians;one missing category->Unknown;no within-batch borrowing',
       'scope':'independent research candidate;source acceptance pending;no final test prediction','comparison':'same train/val IDs,40 columns,vocabulary,274-round config;only weather imputation changes'},indent=2),encoding='utf-8')
    trace=pd.read_csv(ROOT/'Analysis/severity_stage234/trace.csv.gz').set_index('task_row')
    index=json.loads((ROOT/'Analysis/severity_rolling/cache_index.json').read_text())
    parts=[]
    for names in index.values():
        for name in names: parts.append(pd.read_pickle(ROOT/'Analysis/severity_rolling/raw_cache'/name))
    raw=pd.concat(parts,ignore_index=True).set_index('base_row'); del parts; gc.collect()
    cohorts={}; labels={}; masks={}; rowids={}
    for split in ['train','val']:
        rowids[split]=np.load(BASE/f'{split}_rowids.npy'); rows=trace.loc[rowids[split]].base_row.to_numpy()
        f=raw.loc[rows].reset_index(); y=np.load(BASE/f'{split}_labels.npy')
        assert np.array_equal(f.severity,y)
        flags=np.load(FAC/f'{split}_features.npy',mmap_mode='r')
        for j,c in enumerate(FACILITIES): f[c]=flags[:,28+j].astype('int8')
        cohorts[split]=f; labels[split]=y
    del raw; gc.collect()
    print('Fit frozen training weather statistics',flush=True)
    weather=FrozenWeather().fit(cohorts['train']); arrays={}; sources=cohorts['val'].source.astype(str).to_numpy()
    examples=cohorts['val'].iloc[np.linspace(0,len(labels['val'])-1,30,dtype=int)].copy()
    examples.to_pickle(OUT/'raw_validation_examples.pkl')
    for split in ['train','val']:
        matrix=np.lib.format.open_memmap(OUT/f'{split}_features.npy',mode='w+',dtype='float64',shape=(len(labels[split]),40))
        for i in range(0,len(labels[split]),30000):
            prepared=weather.transform(cohorts[split].iloc[i:i+30000]); matrix[i:i+30000]=encoder.encode(prepared)
        matrix.flush(); arrays[split]=matrix
    del cohorts; gc.collect()
    model=lgb.LGBMClassifier(**params); begin=time.perf_counter()
    print('Fit274-round candidate with canonical weather',flush=True)
    model.fit(pd.DataFrame(arrays['train'],columns=encoder.columns,copy=False),labels['train'],categorical_feature=encoder.categorical)
    elapsed=time.perf_counter()-begin
    joblib.dump({'model':model,'inputs':encoder,'weather':weather,'status':'research_only','probability_calibrated':False},OUT/'runtime.joblib',compress=3)
    p=predict_lgb(model,arrays['val'],encoder.columns)
    np.savez_compressed(OUT/'validation.npz',task_row=rowids['val'],true=labels['val'],probabilities=p)
    old=np.load(PRIOR/'step1_tuned_full_validation.npz')['probabilities']; records=[]
    for name,prob in [('original_tuned',old),('runtime_frozen_region_v1',p)]:
        for source in ['all','Source1','Source2','Source3']:
            mask=np.ones(len(p),bool) if source=='all' else sources==source
            records.append({'model':name,'source':source,**score(labels['val'][mask],prob[mask])})
    pd.DataFrame(records).to_csv(OUT/'development_comparison.csv',index=False)
    for path,digest in hashes.items(): assert sha256(Path(path))==digest
    (OUT/'build_summary.json').write_text(json.dumps({'train_n':len(labels['train']),'val_n':len(p),'fit_seconds':elapsed,'hashes_unchanged':True,'no_test_prediction':True},indent=2),encoding='utf-8')
    print(pd.DataFrame(records)[['model','source','log_loss','macro_f1','class1_tp','class1_fp','class3_recall','class4_recall']].to_string(index=False),flush=True)


def download_catboost():
    from severity import ROOT, source_path
    import concurrent.futures
    import hashlib
    import json
    from pathlib import Path
    import time
    import urllib.request

    root=ROOT/"Analysis/model123_wheels"
    root.mkdir(parents=True,exist_ok=True)
    with urllib.request.urlopen("https://pypi.org/pypi/catboost/1.2.8/json",timeout=30) as response:
        metadata=json.load(response)
    name="catboost-1.2.8-cp312-cp312-win_amd64.whl"
    entry=next(row for row in metadata["urls"] if row["filename"]==name)
    size=entry["size"]
    block=2*1024*1024
    def fetch(index):
        start=index*block
        end=min(size,start+block)-1
        file=root/f"chunk_{index:03d}.part"
        if file.exists() and file.stat().st_size==end-start+1:
            return index
        for attempt in range(5):
            try:
                request=urllib.request.Request(entry["url"],headers={"Range":f"bytes={start}-{end}"})
                with urllib.request.urlopen(request,timeout=45) as response:
                    if response.status!=206:
                        raise RuntimeError("Expected206 for bounded download")
                    content=response.read()
                if len(content)!=end-start+1:
                    raise RuntimeError("Incomplete range")
                file.write_bytes(content)
                print(f"Wheel range {index+1}/{(size+block-1)//block} complete",flush=True)
                return index
            except Exception:
                if attempt==4:
                    raise
                time.sleep(1)
    count=(size+block-1)//block
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as executor:
        list(executor.map(fetch,range(count)))
    wheel=root/name
    with wheel.open("wb") as output:
        for i in range(count):
            output.write((root/f"chunk_{i:03d}.part").read_bytes())
    digest=hashlib.sha256(wheel.read_bytes()).hexdigest()
    assert digest==entry["digests"]["sha256"] and wheel.stat().st_size==size
    (root/"verification.json").write_text(json.dumps({"source":"official PyPI release metadata","filename":name,"sha256":digest,"bytes":size},indent=2))
    print("Official wheel SHA256 verified",flush=True)


def resume_catboost_gpu():
    from severity import ROOT, source_path
    import json
    from pathlib import Path
    import sys
    sys.path.insert(0,str(ROOT/"Analysis/model123_vendor"))
    import catboost
    import joblib
    import pandas as pd
    import severity_priority123 as task

    original=json.loads((task.OUT/"protocol.json").read_text(encoding="utf-8"))
    cpu=json.loads((task.OUT/"step3_protocol.json").read_text(encoding="utf-8"))
    assert task.sha256(task.OUT/"stage12_code_snapshot.py")==original["code_sha256"]
    assert task.sha256(task.OUT/"stage3_cpu_code_snapshot.py")==cpu["stage3_code_sha256"]
    results=pd.read_csv(task.OUT/"full_results.csv")
    assert len(results)==5 and not results.version.eq("step3_catboost_full").any()
    assert not (task.OUT/"step3_catboost_inner.csv").exists(),"Do not discard completed CPU search results"
    task.dump("step3_gpu_protocol.json",{"reason":"CPU first candidate cost about3 minutes per100 rounds; available GPU passed native categorical/4class smoke test. CPU exploratory fit interrupted before any search result/model selection.",
        "gpu":"NVIDIA GeForce RTX5060 Laptop GPU,8GB","catboost_version":catboost.__version__,
        "task_type":"GPU","devices":"0","gpu_ram_part":.75,"border_count":254,
        "same_budget":"depth6/8,max400 rounds,earlystop40 on inner logloss; same full inner cohorts,40 features,low-frequency pooling,seed and SkipTest",
        "stage3_gpu_code_sha256":task.sha256(source_path('severity_priority123.py')),
        "cpu_exploration_log":"Analysis/priority123_catboost_run.log",
        "limits":"GPU reductions may be nondeterministic; CPU/GPU algorithms differ. Wall time not a fair hardware-normalized algorithm speed comparison.",
        "test":"no predictions"})
    reference=joblib.load(task.REF/"lightgbm_full_none_facilities.joblib")
    task.catboost_challenge(reference["inputs"])
    assert task.sha256(task.REF/"lightgbm_full_none_facilities.joblib")==original["reference_sha256"]
    task.dump("verification.json",{"reference_model_unchanged":True,"same_full_cohort":True,
        "raw_reloaded_pipeline_checked_each_model":True,"removed_column_invariance_checked":True,
        "no_test_predictions":True,"step_order_123_completed":True,"stage12_snapshot_matches_frozen_hash":True,
        "catboost_validation_counter_statistics_excluded":True,"gpu_compatibility_checked":True})
    print("STEPS1/2/3 complete (documented GPU step3)",flush=True)


def resume_catboost_priority():
    from severity import ROOT, source_path
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(ROOT / "Analysis/model123_vendor"))
    import joblib
    import pandas as pd
    import catboost
    import severity_priority123 as task

    original=json.loads((task.OUT/"protocol.json").read_text(encoding="utf-8"))
    assert task.sha256(task.OUT/"stage12_code_snapshot.py")==original["code_sha256"]
    previous=pd.read_csv(task.OUT/"full_results.csv")
    required={"step1_tuned_full","step1_tuned_seed2","step2_drop_county","step2_drop_city","step2_drop_zipcode"}
    assert required.issubset(set(previous.version))
    task.dump("step3_protocol.json",{"reason":"Step1/2 completed while CatBoost package was downloading; resume only remaining stage",
        "completed_stage12_code_snapshot":"stage12_code_snapshot.py","completed_stage12_sha256":original["code_sha256"],
        "stage3_code_sha256":task.sha256(source_path('severity_priority123.py')),"catboost_version":catboost.__version__,
        "additional_control":"counter_calc_method=SkipTest: validation categories excluded from Counter statistics; no validation target encoding",
        "budget":"unchanged depth6/8 max400 earlystop40; same inner window,40 features and pooling",
        "test":"no predictions"})
    reference=joblib.load(task.REF/"lightgbm_full_none_facilities.joblib")
    task.catboost_challenge(reference["inputs"])
    assert task.sha256(task.REF/"lightgbm_full_none_facilities.joblib")==original["reference_sha256"]
    task.dump("verification.json",{"reference_model_unchanged":True,"same_full_cohort":True,
        "raw_reloaded_pipeline_checked_each_model":True,"removed_column_invariance_checked":True,
        "no_test_predictions":True,"step_order_123_completed":True,"stage12_snapshot_matches_frozen_hash":True,
        "catboost_validation_counter_statistics_excluded":True})
    print("STEPS1/2/3 complete (dependency-resumed step3)",flush=True)


def review_cards():
    from severity import ROOT, source_path
    import hashlib
    import json
    from pathlib import Path
    import pandas as pd
    OUT=ROOT/'Analysis/severity_source_audit'
    GROUPS={
     'shoulder': [0,32,36,83,84,113,121,124,126,130,133,143,162,180,183,190,202],
     'lane': [21,24,25,26,27,31,32,34,53,63,65,78,85,88,96,97,105,107,111,112,115,116,117,121,127,128,129,134,135,137,139,140,145,155,163,164,169,178,198,202,206,209,211,224],
     'stationary': [2,14,19],
     'slow': [15,44,57],
     'expected_delay': [5,24],
     'delay': [115],
     'restriction': [8,58,147,159],
     'caution': [3,16,23,38,47],
     'lane_location': [6],
     'obstruction': [39],
     'earlier': [120],
     'ramp_closed': [179],
    }
    EVIDENCE={
    0:'Right hand shoulder blocked',2:'Stationary traffic',3:'Drive with caution',5:'Expect delays',6:'in the middle lane',8:'Restrictions due to accident',
    14:'Stationary traffic',15:'Slow traffic',16:'Drive with caution',19:'Stationary traffic',21:'#1 lane blocked',23:'Drive with caution',24:'Right lane blocked. Expect delays.',
    25:'Lane blocked',26:'Lane blocked',27:'Right lane blocked',31:'Three lanes blocked',32:'Right lane blocked and right hand shoulder blocked',34:'Two lanes blocked',36:'Right hand shoulder blocked',38:'Drive with caution',
    39:'Obstruction on roadway {something that does block the road or part of it}',44:'Slow traffic',47:'Drive with caution',53:'Lane blocked',57:'Slow traffic',58:'Restrictions due to accident',63:'Lane blocked',65:'Lane blocked',78:'Lane blocked',
    83:'Hard shoulder blocked',84:'shoulder blocked',85:'Left lane blocked',88:'Lane blocked',96:'Right lane blocked',97:'Right lane blocked',105:'Left lane blocked',107:'Fast lane blocked',111:'Two lanes blocked due to recovery work and accident',112:'#4 lane blocked',113:'Hard shoulder blocked',115:'Delays and right lane blocked',116:'Lane blocked',117:'Lane blocked',120:'Earlier accident',
    121:'Right hand shoulder blocked and right and left lane blocked',124:'Right hand shoulder blocked',126:'Right hand shoulder blocked',127:'#1 lane blocked',128:'Lane blocked',129:'#2 lane blocked',130:'Right hand shoulder blocked',133:'Right hand shoulder blocked',134:'Left lane blocked',135:'Lane blocked',137:'#2 lane blocked',139:'Fast lane blocked',140:'#1 lane blocked',143:'shoulder closed',145:'#1 and #2 lane blocked',147:'Restrictions due to accident',155:'Left lane blocked',159:'Restrictions due to accident',162:'Right hand shoulder blocked',163:'Right lane blocked',164:'Lane blocked',169:'Two Right lane blocked',178:'Three lanes blocked',179:'Entry ramp to US-422 Westbound from US-222-BR Northbound closed due to accident.',180:'Right hand shoulder blocked',183:'Left hand shoulder blocked',190:'shoulder blocked',198:'Right lane closed',202:'Right lane blocked and shoulder blocked',206:'Left lane blocked',209:'#2 lane blocked',211:'Slow lane blocked',224:'Right lane blocked',
    }
    CN={'shoulder':'路肩受阻/关闭','lane':'行车道受阻/关闭','stationary':'交通停滞','slow':'交通缓慢','expected_delay':'预计延误提示','delay':'报告延误','restriction':'限制通行但范围未说明','caution':'仅谨慎驾驶提示','lane_location':'仅说明事故所在车道','obstruction':'道路障碍但范围未说明','earlier':'先前事故提示','ramp_closed':'入口匝道关闭'}
    SPECIAL={
    0:'文字中的Northbound与street字段末尾S方向提示不同，需核对道路方向；路肩受阻不等于行车道受阻。',
    6:'in the middle lane只说明事故位置，未明确阻断或关闭。',
    21:'#1是车道编号，不是事故等级。',
    39:'大括号内容是障碍术语解释，未说明整路关闭或受阻车道数。',
    84:'受阻对象是出口匝道的路肩，不能读成整个出口匝道关闭。',
    107:'Fast lane是车道称呼，不能据此认定车速快或影响轻。',
    111:'同时出现recovery work，可能含事故后的清障状态；无法确定是否首次报告。',
    112:'#4是车道编号，不是4条车道或Severity=4。',
    120:'Earlier accident表明先前事故，未明确说明当前已恢复通行。',
    121:'明确右侧路肩及左右车道受阻，总车道数和剩余通行能力未知。',
    139:'Fast lane是车道称呼，不是实时交通速度。',
    143:'closed修饰shoulder；关闭的是入口匝道路肩，非整个匝道。',
    145:'明确编号1和2两条车道受阻，不能把车道编号当成影响等级。',
    169:'Two Right lane存在单复数不规范，暂按两条右侧车道理解；需核对数量。',
    179:'明确关闭入口匝道，不代表主线道路完全关闭。',
    190:'受阻对象是出口匝道路肩，未说明整条匝道关闭。',
    198:'Right lane closed表示右侧车道关闭，不代表整路关闭。',
    211:'Slow lane是车道称呼；没有报告Slow traffic，不能据此标为交通缓慢。',
    }

    input_a=OUT/'blind_review_A.csv'; input_b=OUT/'blind_review_B.csv'
    before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [input_a,input_b]}
    a=pd.read_csv(input_a,keep_default_na=False)
    assert len(a)==225 and a.card_id.tolist()==[f'C{i:04d}' for i in range(225)]
    rows=[]
    for i,r in a.iterrows():
        tags=[k for k,v in GROUPS.items() if i in v]
        evidence=EVIDENCE.get(i,'')
        assert not evidence or evidence in r.description, (i,evidence)
        result=r.to_dict()
        factual=bool(set(tags)-{'caution','earlier','lane_location'})
        blocking=[]
        for t in ['lane','shoulder','ramp_closed','obstruction']:
            if t in tags: blocking.append(CN[t])
        result.update({
          'evidence_sufficient':'部分' if factual else '不足',
          'impact_grade_or_range':'无法判断',
          'blocked_lanes_evidence':('；'.join(blocking)+'；原文：'+evidence) if blocking else '未明确说明阻断；未提及不等于无阻断',
          'confidence':'不适用（无等级判断）',
          'note':SPECIAL.get(i,('仅有事故及位置描述，未提供交通影响状态。' if not tags else '有局部状态或提示，缺少统一等级映射及影响量化依据。')),
          'evidence_tags':'；'.join(CN[t] for t in tags) or '仅事故与位置',
          'evidence_quote':evidence or r.description,
          'lane_blockage':'明确存在' if 'lane' in tags else '未提及',
          'shoulder_blockage':'明确存在' if 'shoulder' in tags else '未提及',
          'ramp_closure':'明确存在' if 'ramp_closed' in tags else '未提及',
          'whole_main_road_closure':'未提及',
          'reopened':'未提及',
          'traffic_state':next((CN[t] for t in ['stationary','slow','delay','expected_delay'] if t in tags),'未提及'),
          'status_conflict':'未发现明确开放/关闭矛盾（仅本段文本）',
          'fact_extraction_confidence':'中' if i in [0,6,39,120,169] else '高',
          'review_origin':'AI辅助语义审核；非双人独立人工审核',
          'review_date':'2026-12-07',
          'grade_basis_status':'未取得统一提供商等级规则；不重标Severity',
          'recording_time_status':'描述快照时点未知，不能认定为事故初始信息',
        })
        rows.append(result)
    out=pd.DataFrame(rows)
    out.to_csv(OUT/'ai_assisted_review_225.csv',index=False,encoding='utf-8-sig')
    out.loc[out.card_id.isin([f'C{i:04d}' for i in SPECIAL])].to_csv(OUT/'ai_review_attention_cases.csv',index=False,encoding='utf-8-sig')
    saved=pd.read_csv(OUT/'ai_assisted_review_225.csv',keep_default_na=False)
    assert saved[a.columns[:6]].equals(a[a.columns[:6]])
    assert saved[['evidence_sufficient','impact_grade_or_range','blocked_lanes_evidence','confidence','note']].ne('').all().all()
    assert before=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [input_a,input_b]}
    summary={'reviewed_rows':len(out),'grade_assigned':0,'evidence_sufficient':out.evidence_sufficient.value_counts().to_dict(),'tags_nonexclusive':{CN[k]:len(v) for k,v in GROUPS.items()},'generic_accident_location':int(out.evidence_tags.eq('仅事故与位置').sum()),'attention_cases':len(SPECIAL),'reviewer':'single AI; semantic review with explicit card assignments','blind_source_label_key_read':False,'ab_input_sha256':before,'verification':'225 IDs aligned; original six context columns unchanged; all evidence quotes present verbatim; all five review fields filled; original A/B hashes unchanged','limits':'No inter-rater agreement, population prevalence estimate, label-error verdict, or model improvement claim.'}
    (OUT/'ai_review_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    notes='''AI辅助审核说明（2026-12-07）
    已逐条阅读225条Description，采用明确卡号的语义标记并输出结构化事实证据。审核者是单个AI，未模拟两位人类、未计算独立一致率。未读取review_key中的来源和原等级。
    evidence_sufficient表示针对原Severity精确等级的证据充分性：具体交通状态但缺少等级规则为“部分”；仅位置、注意驾驶、事故在某车道或先前事故提示为“不足”。所有等级均填“无法判断”，原因包括缺少统一等级映射；不能解释成225条原标签均错误或等级客观不可判。
    事实提取置信度与等级置信度不同：可高置信提取“右侧车道阻断”，仍无法可靠给Severity数值。
    未提及不等于明确否定。车道编号不等于车道数量；Slow lane不是Slow traffic；shoulder closed不是整条匝道关闭。开放/关闭矛盾结论仅针对单条文本，不否定之前成对报告中的状态变化。
    本轮全部225条为既有按来源/年份/1与2级分层抽样的报告。统计仅描述此样本，不估计全数据比例，不涉及97对跨源候选或82对精确键分歧的逐对裁决。
    原A/B表保持独立人工待填。若后续仅使用AI辅助审核，应在项目报告中明确说明，不能写成双人盲审。此结果可用于定位信息缺口、准备后续对照；不可直接重标训练集。
    '''
    (OUT/'ai_review_notes.txt').write_text(notes,encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))
