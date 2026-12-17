import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {ldt22} from './campaign.mjs';
import {microCampaign} from './micro.mjs';
const read = p => readFileSync(new URL(p,import.meta.url));
const blob = b => createHash('sha1').update('blob '+b.length+'\0').update(b).digest('hex');
function close(a,b,path='root'){
 if(typeof a==='number'&&typeof b==='number'&&(!Number.isInteger(a)||!Number.isInteger(b))){
  assert.ok(Number.isFinite(a)&&Number.isFinite(b)&&Math.abs(a-b)<=1e-8*Math.max(1,Math.abs(b)),path);return;
 }
 if(a!==null&&b!==null&&typeof a==='object'&&typeof b==='object'){
  assert.deepEqual(Object.keys(a).sort(),Object.keys(b).sort(),path);
  for(const k of Object.keys(a))close(a[k],b[k],path+'.'+k);return;
 }
 assert.equal(a,b,path);
}
const base=blob(read('./campaign.mjs')),micro=blob(read('./micro.mjs'));
close({...ldt22(false).receipt,source_blob_sha:base},JSON.parse(read('./receipt.json')));
close({...microCampaign(false).receipt,source_blob_sha:micro,base_source_blob_sha:base},JSON.parse(read('./micro_receipt.json')));
assert.equal(JSON.parse(read('./timing.json')).source_blob_sha,base);
assert.equal(JSON.parse(read('./micro_timing.json')).source_blob_sha,micro);
console.log(JSON.stringify({verified:true,base,micro}));
