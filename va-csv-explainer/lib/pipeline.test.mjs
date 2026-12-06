import assert from 'node:assert/strict';
import { test } from 'node:test';
import { mkdtemp, writeFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import childProcess from 'node:child_process';
import { syncBuiltinESMExports } from 'node:module';

const scratch = await mkdtemp(path.join(tmpdir(), 'va-ui-tests-'));
const fakePython = path.join(scratch, 'python');
await writeFile(fakePython, `#!/usr/bin/env node
const fs = require('node:fs'); const path = require('node:path');
const args = process.argv.slice(2);
if (args[0] !== '-m' || args[1] !== 'va.cli') process.exit(13);
const out = args[args.indexOf('--out') + 1];
fs.mkdirSync(out, {recursive:true});
if(args.includes('predict')) {
 fs.writeFileSync(path.join(out, 'predictions.csv'), 'sid,predicted_cause\\nr1,Malaria\\n');
 fs.writeFileSync(path.join(out, 'manifest.json'), JSON.stringify({status:'succeeded', records:1, abstained:0}));
} else if (args.includes('fit-p3')) {
 fs.writeFileSync(path.join(out, 'model.json'), '{}');
} else { console.error('synthetic evaluation failure'); process.exit(7); }
console.log('finished synthetic subprocess');
`, {mode:0o700});
const originalSpawn = childProcess.spawn;
childProcess.spawn = (_python, args, options) => originalSpawn(process.execPath, [fakePython, ...args], options);
syncBuiltinESMExports();
process.env.VA_PYTHON = process.execPath;
process.env.VA_RUNS_DIR = path.join(scratch, 'runs');
const api = await import('./pipeline.ts');
function payload(op) {
 const form = new FormData(); form.set('operation', op); form.set('labelSpace','rakai_study34');
 form.set('CSV', new File(['sid\nr1\n'], 'input.csv')); form.set('model','/approved/model');
 return form;
}
async function wait(id) {
 for(let i=0;i<100;i++) {
  const value = await api.jobDetails(id);
  if(value.job.status !== 'running') return value;
  await new Promise(r=>setTimeout(r,30));
 }
 throw Error('subprocess did not finish');
}
await test('reject cross-origin mutations and non-loopback requests', () => {
 assert.throws(()=>api.localRequest(new Request('http://localhost:3000/api/pipeline',{headers:{origin:'https://evil.test'}}),true));
 assert.throws(()=>api.localRequest(new Request('http://localhost:3000/api/pipeline'),true));
 assert.throws(()=>api.localRequest(new Request('http://public.test/api/pipeline')));
 api.localRequest(new Request('http://localhost:3000/api/pipeline',{headers:{origin:'http://localhost:3000'}}),true);
});
await test('execute prediction, poll status, and download allow-listed outputs', async () => {
 const job = await api.startJob(payload('predict'));
 const details = await wait(job.id);
 assert.equal(details.job.status,'succeeded'); assert.equal(details.result.records,1);
 const download = await api.artifact(job.id,'predictions');
 assert.match(download.content.toString(),/r1,Malaria/);
 await assert.rejects(api.artifact(job.id,'../../secrets'));
 await assert.rejects(api.getJob('../anything'));
});
await test('evaluation failure reaches the UI with exit code and local log', async () => {
 const form = payload('evaluate'); form.append('arms','p3');
 const job = await api.startJob(form); const details = await wait(job.id);
 assert.equal(details.job.status,'failed'); assert.equal(details.job.exitCode,7);
 assert.match(details.log,/synthetic evaluation failure/);
 await assert.rejects(api.artifact(job.id,'manifest'));
});
await test('training requires paired fold artifacts and returns a saved model path', async () => {
 await assert.rejects(api.startJob(payload('fit')), /folds file/);
 const form = payload('fit');
 form.set('folds',new File(['folds'], 'folds.csv'));
 form.set('metadata',new File(['meta'], 'folds.meta.yaml'));
 const job=await api.startJob(form); const details=await wait(job.id);
 assert.equal(details.job.status,'succeeded'); assert.ok(details.model.endsWith(path.sep + 'model'));
});
await test('reject unsupported arms instead of executing arbitrary input', async () => {
 const form=payload('evaluate'); form.append('arms','p3; arbitrary-command');
 await assert.rejects(api.startJob(form), /supported arms/);
});
childProcess.spawn = originalSpawn;
syncBuiltinESMExports();
await rm(scratch,{recursive:true,force:true});
