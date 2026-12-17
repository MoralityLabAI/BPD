import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {orderingCampaign} from './ordering.mjs';
import {acquisitionCampaign} from './acquisition.mjs';
import {routingCampaign} from './routing.mjs';
import {cheapRoutingCampaign} from './cheap_routing.mjs';

function close(a,b,path='root'){
  if(typeof a==='number'&&typeof b==='number'&&(!Number.isInteger(a)||!Number.isInteger(b))){
    assert.ok(Number.isFinite(a)&&Number.isFinite(b)&&Math.abs(a-b)<=1e-8*Math.max(1,Math.abs(b)),path+': '+a+' != '+b);return;
  }
  if(a!==null&&b!==null&&typeof a==='object'&&typeof b==='object'){
    assert.deepEqual(Object.keys(a).sort(),Object.keys(b).sort(),path);
    for(const k of Object.keys(a))close(a[k],b[k],path+'.'+k);return;
  }
  assert.equal(a,b,path);
}
const campaigns=[['ordering',orderingCampaign],['acquisition',acquisitionCampaign],['routing',routingCampaign],['cheap_routing',cheapRoutingCampaign]];
for(const [name,run] of campaigns){
  const bytes=readFileSync(new URL('./'+name+'.mjs',import.meta.url));
  const blob=createHash('sha1').update('blob '+bytes.length+'\0').update(bytes).digest('hex');
  const expected=JSON.parse(readFileSync(new URL('./'+name+'_receipt.json',import.meta.url)));
  close({...run(),source_blob_sha:blob},expected,name);
  console.log(JSON.stringify({verified:name,source_blob_sha:blob}));
}
