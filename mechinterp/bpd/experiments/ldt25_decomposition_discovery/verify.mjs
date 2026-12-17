import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {campaign} from './campaign.mjs';
import {fastDiscovery} from './fast.mjs';
const read=p=>readFileSync(new URL(p,import.meta.url));
const blob=b=>createHash('sha1').update('blob '+b.length+'\0').update(b).digest('hex');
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
const a=blob(read('./campaign.mjs')),b=blob(read('./fast.mjs'));
const {trace,...r}=campaign();
close({...r,source_blob_sha:a},JSON.parse(read('./receipt.json')));
close({...fastDiscovery(),source_blob_sha:b,base_source_blob_sha:a},JSON.parse(read('./fast_receipt.json')));
console.log(JSON.stringify({verified:true,base:a,fast:b}));
