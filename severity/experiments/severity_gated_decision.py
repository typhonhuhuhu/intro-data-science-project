"""Calibration-only source acceptance gate for protected correction and explicit decision."""
from severity import ROOT, source_path
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from severity_protected_decision import OUT as BASE,REF,PREV,dump as unused,decisions
from severity_source_probability import ends_for_history
from severity_calibration import score
from severity_stage234 import sha256

def main():
    out=BASE/'gated'; out.mkdir(exist_ok=True)
    if (out/'verification.json').exists(): raise FileExistsError('Completed experiment exists')
    def dump(name,obj): (out/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')
    codehash=sha256(Path(__file__))
    dump('protocol.json',{'date':'2026-12-07','code_sha256':codehash,'gate':'calibration source n>=200,LL<=raw,Brier<=raw,decision MacroF1>=raw,grade3 recall>=raw when supported;grade4 flags structurally identical',
        'selection':'gate computed ONLY on earlier calibration labels;same fitted protected correction;no parameter search;unknown or failed source uses raw probabilities/decision',
        'limits':'gate proposed after observing earlier source3 degradation;development amendment, not independent confirmation or business acceptance;exact grade4 preservation not improved detection;no final test'})
    ends=ends_for_history(); gates=[]; results=[]; probability=[]; checks=[]
    for fold,cutoff in [('2020Q4','2020-12-01'),('2021','2021-07-01')]:
        meta=pd.read_csv(REF/f'{fold}_evaluation_rows.csv.gz',parse_dates=['start_time']); z=np.load(REF/f'{fold}_predictions.npz'); p=z['model']; y=z['true']; sources=meta.source.to_numpy()
        ev=meta.start_time.ge(cutoff).to_numpy()
        cal=meta.start_time.lt(cutoff).to_numpy()&ends.reindex(meta.base_row).lt(cutoff).to_numpy()&~meta.event_group.isin(meta.loc[ev,'event_group']).to_numpy()
        fit=joblib.load(BASE/f'{fold}_protected.joblib'); pc=p[cal]; yc=y[cal]; sc=sources[cal]; qc=fit.transform(pc,sc)
        rawcal=pc.argmax(axis=1)+1; guardedcal=np.where(rawcal==4,4,qc[:,:3].argmax(axis=1)+1)
        accepted=[]
        for s in sorted(set(sc)):
            m=sc==s; r=decisions(yc[m],rawcal[m]); c=decisions(yc[m],guardedcal[m]); rp=score(yc[m],pc[m]); cp=score(yc[m],qc[m])
            passed=bool(m.sum()>=200 and cp['log_loss']<=rp['log_loss'] and cp['brier']<=rp['brier'] and c['macro_f1']>=r['macro_f1'] and (r['class3_support']==0 or c['class3_recall']>=r['class3_recall']))
            if passed: accepted.append(s)
            gates.append({'fold':fold,'source':s,'n':int(m.sum()),'accepted':passed,'logloss_delta':cp['log_loss']-rp['log_loss'],'brier_delta':cp['brier']-rp['brier'],'macro_delta':c['macro_f1']-r['macro_f1'],'recall3_delta':c['class3_recall']-r['class3_recall']})
        pe=p[ev]; ye=y[ev]; se=sources[ev]; q=pe.copy(); use=np.isin(se,accepted)
        q[use]=fit.transform(pe[use],se[use])
        raw=pe.argmax(axis=1)+1; decision=raw.copy(); decision[use]=np.where(raw[use]==4,4,q[use,:3].argmax(axis=1)+1)
        assert np.array_equal(q[:,3],pe[:,3]) and np.array_equal(decision==4,raw==4)
        assert np.array_equal(q[~use],pe[~use]) and np.array_equal(decision[~use],raw[~use])
        assert np.isfinite(q).all() and np.allclose(q.sum(axis=1),1)
        for scope,mask in [('all',np.ones(len(ye),bool))]+[(s,se==s) for s in sorted(set(se))]:
            results.append({'fold':fold,'rule':'calibration_gate_keep4','scope':scope,**decisions(ye[mask],decision[mask])})
            probability.append({'fold':fold,'method':'calibration_gated','scope':scope,**score(ye[mask],q[mask])})
        joblib.dump({'correction':fit,'accepted_sources':accepted,'fallback':'raw','decision':'keep raw grade4 flags; conditional1-3 argmax for accepted source only','status':'development_only'},out/f'{fold}_gated.joblib',compress=3)
        np.savez_compressed(out/f'{fold}_evaluation.npz',base_row=meta.loc[ev,'base_row'].to_numpy(),probability=q,decision_grade=decision,true=ye)
        checks.append({'fold':fold,'probability_normalized':True,'P4_and_grade4_flags_identical':True,'failed_source_exact_fallback':True,'evaluation_labels_not_used_by_gate':True})
    pd.DataFrame(gates).to_csv(out/'calibration_gates.csv',index=False); pd.DataFrame(results).to_csv(out/'decision_scores.csv',index=False); pd.DataFrame(probability).to_csv(out/'probability_scores.csv',index=False)
    assert sha256(Path(__file__))==codehash
    dump('verification.json',{'checks':checks,'code_hash_matches':True,'test_used':False})
    print(pd.DataFrame(gates).to_string(index=False))
    print(pd.DataFrame(results).query("scope=='all'")[['fold','rule','accuracy','macro_f1','class1_tp','class3_recall','class4_recall','class4_fp']].to_string(index=False))

if __name__=='__main__': main()
