"""Shared data selection and linear preprocessing for severity experiments."""
from severity import ROOT, source_path
import json

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from severity_retrain import CACHE, DATA
from severity_retrain import encode
from severity_binary import calibrated, logits, probability_metrics


def cached_history():
    index = json.loads((CACHE/'cache_index.json').read_text())
    return pd.concat(pd.read_pickle(CACHE/'raw_cache'/name)
        for year in ['2020','2021'] for name in index[year])


def cleaned_rows(row_ids, columns, chunksize=200000):
    wanted = set(row_ids)
    parts = [chunk.loc[chunk.index.isin(wanted)].rename_axis('base_row').reset_index()
        for chunk in pd.read_csv(DATA,usecols=columns,dtype={'zipcode':'string'},chunksize=chunksize)]
    return pd.concat(parts,ignore_index=True)


def rolling_roles(history, month):
    cutoff = pd.Timestamp(month)
    boundary = cutoff+pd.offsets.MonthBegin(1)
    finish = boundary+pd.offsets.MonthBegin(1)
    threshold = history[history.start_time.ge(cutoff)&history.start_time.lt(boundary)&history.end_time.lt(boundary)].copy()
    evaluation = history[history.start_time.ge(boundary)&history.start_time.lt(finish)].copy()
    threshold = threshold[~threshold.event_group.isin(evaluation.event_group)]
    train = history[history.start_time.lt(cutoff)&history.end_time.lt(cutoff)].copy()
    train = train[~train.event_group.isin(pd.concat([threshold,evaluation]).event_group)]
    return dict(train=train,threshold=threshold,evaluation=evaluation)


def linear_model(encoder, class_weight=None):
    numeric = [i for i in range(28) if i not in encoder.categorical]
    return make_pipeline(ColumnTransformer([
        ('numeric',StandardScaler(),numeric),
        ('category',OneHotEncoder(handle_unknown='ignore'),encoder.categorical)]),
        LogisticRegression(C=1,solver='lbfgs',max_iter=1000,tol=1e-4,class_weight=class_weight))


def calibrated_bundle(model, weather, encoder, calibration_rows, threshold_rows):
    calibration_p = model.predict_proba(encode(calibration_rows,weather,encoder))[:,1]
    calibrator = LogisticRegression(C=1e6,max_iter=1000).fit(logits(calibration_p),calibration_rows.severity.eq(4))
    raw_p = model.predict_proba(encode(threshold_rows,weather,encoder))[:,1]
    adjusted_p = calibrated(calibrator,raw_p)
    raw_loss = probability_metrics(threshold_rows.severity.eq(4),raw_p)
    adjusted_loss = probability_metrics(threshold_rows.severity.eq(4),adjusted_p)
    version = 'sigmoid' if all(adjusted_loss[key]<=raw_loss[key] for key in raw_loss) else 'raw'
    return dict(model=model,weather=weather,encoder=encoder,calibrator=calibrator,probability_version=version,
        raw_november_losses=raw_loss,calibrated_november_losses=adjusted_loss)
