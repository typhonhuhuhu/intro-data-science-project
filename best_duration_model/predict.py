"""Portable 77-feature CatBoost inference. No original training modules required."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier,Pool
BASE=Path(__file__).resolve().parent
def predict_features(x):
    schema=json.loads((BASE/'artifacts/feature_schema.json').read_text(encoding='utf-8'))
    cfg=json.loads((BASE/'artifacts/decision.json').read_text(encoding='utf-8'))
    x=np.asarray(x,dtype='float32')
    if x.ndim!=2 or x.shape[1]!=schema['n_features']:raise ValueError('Expected N x 77 matrix in schema order')
    frame=pd.DataFrame(x,columns=schema['features'],copy=True)
    for j in schema['categorical_indices']:
        values=x[:,j]
        if not np.isfinite(values).all() or not np.equal(values,np.floor(values)).all():raise ValueError('Category codes must be finite integers')
        frame[schema['features'][j]]=values.astype('int32')
    model=CatBoostClassifier();model.load_model(str(BASE/'artifacts/model.cbm'))
    p=np.asarray(model.predict_proba(Pool(frame,cat_features=schema['categorical_indices'],thread_count=4),thread_count=4))
    # Preserve float32 rounding from the model-selection experiment before weighting.
    p=p.astype('float32');prediction=(p*np.array(cfg['weights'])).argmax(1)
    return prediction,p
def main():
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group(required=True);group.add_argument('--features');group.add_argument('--input');parser.add_argument('--history',default=str(BASE/'data/history.sqlite'));parser.add_argument('--output',required=True);args=parser.parse_args()
    if args.features:x=np.load(args.features,allow_pickle=False)
    else:
        import joblib
        from history_features import features
        shared=joblib.load(BASE/'artifacts/preprocessing.joblib');frame=pd.read_csv(args.input,dtype={'zipcode':'string'});x=features(frame,shared,args.history)
    pred,p=predict_features(x);result=pd.DataFrame({'predicted_class':pred,'duration_group':np.array(['short','middle','long'])[pred],'score_short':p[:,0],'score_middle':p[:,1],'score_long':p[:,2]});result.to_csv(args.output,index=False)
if __name__=='__main__':main()
