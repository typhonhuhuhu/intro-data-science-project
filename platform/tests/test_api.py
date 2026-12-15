"""Integration tests against the running backend; no fabricated model responses."""
import unittest, json, urllib.request, urllib.error, os, time
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
URL=os.environ.get('TRAFFIC_TEST_URL','http://127.0.0.1:8000')
def request(path,body=None):
    req=urllib.request.Request(URL+'/api/'+path,data=json.dumps(body).encode() if body is not None else None,headers={'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(req) as r:return r.status,json.load(r)
    except urllib.error.HTTPError as e:return e.code,json.load(e)
class API(unittest.TestCase):
    def test_health(self):self.assertEqual(request('health')[1]['status'],'ok')
    def test_full_conservation(self):
        o=request('overview')[1]
        self.assertEqual(o['n'],sum(r['n'] for r in o['states']))
        self.assertEqual(o['n'],sum(r['n'] for r in o['monthly']))
        self.assertEqual(o['n'],sum(r['n'] for r in o['heat']))
        self.assertEqual(o['n'],sum(o['source_counts'].values()))
        self.assertEqual(o['severity_n'],sum(o['severity_counts'].values()))
        self.assertEqual(o['duration_n'],sum(o['duration_counts'].values()))
    def test_archive_evaluation(self):
        e=request('evaluation')[1];original=json.loads((BASE/'data/duration_evaluation.json').read_text(encoding='utf-8'));self.assertEqual(e,original)
        m=e['test']['selected'];self.assertEqual(sum(map(sum,m['confusion_matrix'])),sum(m['support']))
    def test_historical_exact_repeat(self):
        p={'state':'CA','month':'2023-03','day_type':'weekday','hour_start':16}
        a=request('historical-exploration',p);b=request('historical-exploration',p);self.assertEqual(a,b);self.assertEqual(a[0],200)
        original=json.loads((BASE/'data/historical_exploration.json').read_text(encoding='utf-8'))['CA|2023-03|weekday|16'];self.assertEqual(a[1]['data'],original)
    def test_invalid_historical(self):
        for p in [{'state':'CA','month':'2099-01','day_type':'weekday','hour_start':16},{'state':'CA','month':'2023-03','day_type':'weekday','hour_start':5},{'state':'CA','month':'2023-03','day_type':'weekday','hour_start':16,'label':4}]:self.assertEqual(request('historical-exploration',p)[0],422)
    def test_low_support(self):
        rows=json.loads((BASE/'data/historical_exploration.json').read_text(encoding='utf-8'));lows=[v for v in rows.values() if v['duration_n']<30];self.assertTrue(lows)
        for v in lows:self.assertIsNone(v['median']);self.assertIsNone(v['quartiles']);self.assertIsNone(v['long120_share'])
    def test_spatial_projection(self):
        import sys;sys.path.insert(0,str(BASE/'vendor'));from pyproj import Transformer
        inverse=Transformer.from_crs(4326,5070,always_xy=True)
        for name,size in [('grid20',20000),('los-angeles',5000)]:
            status,g=request('spatial/grids?layer='+name);self.assertEqual(status,200)
            for f in g['features'][::max(1,len(g['features'])//50)]:
                a,b=f['geometry']['coordinates'][0][:2];x,y=inverse.transform(*a);xx,yy=inverse.transform(*b);self.assertAlmostEqual(xx-x,size,places=2);self.assertAlmostEqual(yy-y,0,places=2);self.assertGreater(f['properties']['n'],0)
    def test_missing_assets_explicit(self):
        m=request('metadata')[1]
        if not m['capabilities']['ranking']:
            status,result=request('ranking',{'period':'2023Q1','cohort':'full','state':'ALL','budget':.1});self.assertEqual(status,503);self.assertEqual(result['detail']['code'],'ASSET_MISSING')
        self.assertEqual(request('catalog?task=invalid')[0],422)
    def test_unknown_layers(self):self.assertEqual(request('spatial/grids?layer=../../secret')[0],422)
    def test_reconstructed_historical(self):
        meta=request('metadata')[1]
        if not meta['capabilities'].get('historical_reconstructed'):self.skipTest('No reconstructed history installed')
        p={'state':'NJ','month':'2023-03','day_type':'weekday','hour_start':16}
        status,r=request('historical-reconstructed',p);self.assertEqual(status,200)
        direct=json.loads((BASE/'reconstruction/Final_Delivery/historical_statistics/NJ.json').read_text(encoding='utf-8'))['2023-03|weekday|16']
        self.assertEqual(r['data'],direct)
        self.assertEqual(request('historical-reconstructed',{**p,'hour_start':5})[0],422)
        self.assertEqual(request('historical-reconstructed',{**p,'label':4})[0],422)
    def test_cached_latency(self):
        request('overview');t=time.perf_counter();request('overview');elapsed=time.perf_counter()-t;self.assertLess(elapsed,1);print(f'Cached overview HTTP: {elapsed*1000:.1f} ms')
if __name__=='__main__':unittest.main(verbosity=2)
