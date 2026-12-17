import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {ldt20} from './campaign.mjs';
import {boundedCampaign} from './bounded.mjs';

const read = p => readFileSync(new URL(p,import.meta.url));
const blob = b => createHash('sha1').update('blob '+b.length+'\0').update(b).digest('hex');
const oldBytes = read('../ldt19_verification_planning/receipt.json');
const old = JSON.parse(oldBytes);
const result = ldt20();
let checks = 0;
for (let i=0;i<64;i++) {
  const a=result.ldt19.rows[i], b=old.rows[i].metrics.adaptive;
  assert.equal(a.root,old.rows[i].root);
  for (const k of ['sumCert','sumCalls','sumNet','sumPlanNet']) {assert.equal(a[k],b[k]);checks++}
}
assert.deepEqual({...result,source_blob_sha:blob(read('./campaign.mjs')),ldt19_receipt_blob_sha:blob(oldBytes),ldt19_prior_row_checks:checks},JSON.parse(read('./receipt.json')));
const bounds=boundedCampaign();
for (let i=0;i<64;i++) {assert.equal(bounds.rows[i].root,old.rows[i].root);assert.equal(bounds.rows[i].exact.lo,old.rows[i].metrics.adaptive.sumPlanNet)}
assert.deepEqual({...bounds,source_blob_sha:blob(read('./bounded.mjs')),ldt19_receipt_blob_sha:blob(oldBytes),prior_value_checks:64},JSON.parse(read('./bounded_receipt.json')));
console.log(JSON.stringify({verified:true,directChecks:result.directChecks,plannerChecks:result.plannerChecks,priorRowChecks:checks,inequalities:bounds.inequalities}));
