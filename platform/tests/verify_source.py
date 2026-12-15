"""Independent streamed verification against original cleaned source, not API fixtures."""
from pathlib import Path
import pandas as pd
import json,sys,hashlib
base=Path(__file__).resolve().parents[1]
parts=[];total=0
for c in pd.read_csv(sys.argv[1],usecols=['state','start_time','severity','duration_min','source'],chunksize=500000):
    total+=len(c);t=pd.to_datetime(c.start_time,format='mixed',errors='coerce');mask=(c.state=='CA')&(t.dt.year==2023)&(t.dt.month==3)&(t.dt.dayofweek<5)&t.dt.hour.between(16,19);parts.append(c[mask])
frame=pd.concat(parts);dur=frame.duration_min;dur=dur[dur.gt(0)&dur.le(1440)]
expected=json.loads((base/'data/historical_exploration.json').read_text(encoding='utf-8'))['CA|2023-03|weekday|16'];overview=json.loads((base/'data/overview.json').read_text(encoding='utf-8'))
assert total==overview['n'];assert len(frame)==expected['n'];assert len(dur)==expected['duration_n'];assert abs(dur.median()-expected['median'])<1e-8
for k,v in frame.severity.value_counts().items():assert expected['severity_counts'][str(int(k))]==v
for k,v in frame.source.value_counts().items():assert expected['source_counts'][k]==v
evaluation=Path(sys.argv[2])/'best_duration_model/evaluation/selected_metrics.json'
assert evaluation.read_bytes()==(base/'data/duration_evaluation.json').read_bytes()
print(json.dumps({'status':'passed','source_rows':total,'query':'CA|2023-03|weekday|16','matching_n':len(frame),'duration_n':len(dur),'median':float(dur.median()),'evaluation_byte_identical':True},ensure_ascii=False,indent=2))
