"""Probability interface for PREPARED project inputs, not a raw weather service.

CLI: python severity_probability.py --input prepared.csv --output result.jsonl
     [--version tuned_four|baseline_four|filtered_four|random_four|direct_three|merged_three]
"""
from severity import ROOT, source_path
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd


EXPERIMENT=ROOT/'Analysis/severity_conflict_probability'
PATHS={
 'tuned_four':ROOT/'Analysis/severity_priority123/step1_tuned_full.joblib',
 'baseline_four':ROOT/'Analysis/severity_facilities/lightgbm_full_none_facilities.joblib',
 'filtered_four':EXPERIMENT/'B_remove_conflicts.joblib',
 'random_four':EXPERIMENT/'C_matched_random.joblib',
 'direct_three':EXPERIMENT/'D_direct_three.joblib',
 'merged_three':ROOT/'Analysis/severity_facilities/lightgbm_full_none_facilities.joblib',
}

class SeverityProbabilityPredictor:
    def __init__(self,version='tuned_four'):
        if version not in PATHS: raise ValueError('Unknown version: '+version)
        self.version=version
        self.bundle=joblib.load(PATHS[version])

    def predict(self,prepared):
        """Accept a DataFrame after existing weather preparation; return JSON-safe dicts."""
        if not isinstance(prepared,pd.DataFrame): raise TypeError('prepared must be a pandas DataFrame')
        if prepared.empty: return []
        try:
            values=self.bundle['inputs'].encode(prepared)
        except (KeyError,AssertionError,ValueError) as error:
            raise ValueError('Prepared input fields are missing or invalid; supply existing weather/missing flags and observed0/1 facilities. '+str(error)) from error
        if not np.isfinite(values).all(): raise ValueError('Encoded inputs must be finite')
        model=self.bundle['model']
        p=model.predict_proba(pd.DataFrame(values,columns=self.bundle['inputs'].columns))
        classes=model.classes_.astype(int).tolist()
        if self.version=='merged_three':
            assert classes==[1,2,3,4]
            p=np.column_stack([p[:,0]+p[:,1],p[:,2],p[:,3]])
            names=['1-2','3','4']
        else: names=['1-2' if k==2 and len(classes)==3 else str(k) for k in classes]
        if not np.isfinite(p).all() or (p<0).any() or (p>1).any() or not np.allclose(p.sum(axis=1),1):
            raise ValueError('Invalid model probabilities')
        result=[]
        for row in p:
            best=int(np.argmax(row))
            result.append({'model_version':self.version,'probabilities':{k:float(v) for k,v in zip(names,row)},
                'most_likely_grade':names[best],'probability_calibrated':False,
                'prediction_scope':'reported_traffic_impact;prepared_inputs;research'})
        return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',required=True); parser.add_argument('--output',required=True)
    parser.add_argument('--version',choices=list(PATHS),default='tuned_four')
    args=parser.parse_args()
    source=Path(args.input).resolve(); target=Path(args.output).resolve()
    if source==target or target in [p.resolve() for p in PATHS.values()]: raise ValueError('Output must not overwrite input or model')
    if target.exists(): raise FileExistsError('Choose a new output path: '+str(target))
    predictor=SeverityProbabilityPredictor(args.version)
    with target.open('x',encoding='utf-8') as out:
        for frame in pd.read_csv(source,chunksize=5000,dtype={'zipcode':'string'}):
            for row in predictor.predict(frame): out.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')

if __name__=='__main__': main()
