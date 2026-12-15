import test from 'node:test';
import assert from 'node:assert/strict';
const base=process.env.TRAFFIC_TEST_URL||'http://127.0.0.1:8001';
test('Production deep routes serve the built application',async()=>{
  for(const route of ['overview','explorer','historical','ranking','simulation','research']){
    const r=await fetch(base+'/'+route);assert.equal(r.status,200);assert.match(await r.text(),/US Traffic Accident Analytics/);
  }
});
test('All production assets are local and accessible',async()=>{
  const text=await(await fetch(base+'/overview')).text();const urls=[...text.matchAll(/(?:src|href)="(\/assets\/[^\"]+)"/g)].map(x=>x[1]);assert.ok(urls.length>=2);
  for(const url of urls){const r=await fetch(base+url);assert.equal(r.status,200);assert.ok((await r.arrayBuffer()).byteLength>0)}
});
test('Metadata records provenance and unsupported capabilities',async()=>{
  const r=await fetch(base+'/api/metadata');assert.equal(r.status,200);const m=await r.json();assert.equal(m.rows,7186782);assert.match(m.source_sha256,/^[a-f0-9]{64}$/);assert.equal(m.windows.length,4);assert.equal(typeof m.capabilities.ranking,'boolean');
});
