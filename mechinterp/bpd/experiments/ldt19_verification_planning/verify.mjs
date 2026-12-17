import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { campaign } from './campaign.mjs';

const expected = JSON.parse(readFileSync(new URL('./receipt.json', import.meta.url)));
const bytes = readFileSync(new URL('./campaign.mjs', import.meta.url));
const blob = createHash('sha1').update('blob ' + bytes.length + '\0').update(bytes).digest('hex');
assert.deepEqual({...campaign(), source_blob_sha:blob}, expected);
console.log(JSON.stringify({verified:true, roots:expected.rootCount, checks:expected.certificateTruthChecks, independentTreeChecks:expected.bruteChecks}));
