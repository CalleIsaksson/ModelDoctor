import {readFile} from 'node:fs/promises';
import test from 'node:test';
import assert from 'node:assert/strict';
import {BrowserTelemetryModel, compareBrowserRuns} from '../dist/browser_diagnosis.mjs';
import {CURVES, normalizeUploadCsv, parseCsv} from '../dist/csv.mjs';

const file = path => readFile(new URL(path, import.meta.url), 'utf8');
const [model, referenceCsv, targetCsv] = await Promise.all([
  file('../dist/models/cpu-telemetry.json'),
  file('../dist/examples/rice-reference.csv'),
  file('../dist/examples/rice-loss.csv'),
]);
const modelState = new BrowserTelemetryModel(JSON.parse(model));
const reference = {csv:referenceCsv, config:{}};
const target = {csv:targetCsv, config:{}};

test('the published browser model and demo logs match the Python assets', async () => {
  assert.equal(model, await file('../../models/modeldoctor_cpu_telemetry_v1/model.json'));
  assert.equal(referenceCsv, await file('../../data/cpu_telemetry_holdout_v1/demo/reference.csv'));
  assert.equal(targetCsv, await file('../../data/cpu_telemetry_holdout_v1/demo/loss.csv'));
});

test('browser CPU inference reproduces the Python probabilities and measured evidence', () => {
  const result = compareBrowserRuns(modelState, reference, target);
  assert.equal(result.category, 'loss_fault');
  assert.equal(result.source, 'browser_cpu');
  // Frozen reference from CpuTelemetryModel on the same pair.
  const expected = [0.0505259030, 0.0273587085, 0.8764200283, 0.0226396843, 0.0028940060, 0.0201616699];
  assert.ok(result.probabilities.every((value, i) => Math.abs(value - expected[i]) < 1e-6));
  assert.deepEqual(result.explanation, {
    alternative_category:'no_injected_fault',
    signals:[
      {signal:'mean_grad_mean', reference:0.00017902, target:-0.017616},
      {signal:'mean_gradient_last', reference:0.02568, target:0.32494},
      {signal:'std_activation_mean', reference:3.6752, target:0.40219},
    ],
  });
});

test('browser CPU abstains for duplicate logs, missing measurements and incompatible settings', () => {
  const curves = ['epoch', ...CURVES];
  const reduced = [curves.join(','), ...parseCsv(targetCsv).map(row => curves.map(key => row[key]).join(','))].join('\n');
  const sparse = compareBrowserRuns(modelState, reference, {csv:normalizeUploadCsv(reduced).csv, config:{}});
  assert.equal(sparse.uncertainty_reason, 'missing_training_signals');
  assert.deepEqual(sparse.missing_signals_by_run.reference, []);
  assert.equal(sparse.missing_signals_by_run.target.length, 22);
  assert.equal(compareBrowserRuns(modelState, reference, reference).uncertainty_reason, 'identical_observations');
  assert.equal(compareBrowserRuns(modelState, reference, {...target, config:{learning_rate:.001}}).uncertainty_reason,
    'different_configuration');
});

test('browser separates seed metadata, a declared loss change and other changed settings', () => {
  const a = {...reference,config:{seed:11,loss:'cross_entropy',learning_rate:.01}};
  const b = {...target,config:{seed:12,loss:'l1_on_logits',learning_rate:.01}};
  assert.equal(compareBrowserRuns(modelState,a,b).uncertainty_reason,'different_configuration');
  assert.equal(compareBrowserRuns(modelState,a,{...b,config:{...b.config,loss:'cross_entropy'}}).category,'loss_fault');
  const declared = {...b,config:{...b.config,modeldoctor_investigate:'loss'}};
  assert.equal(compareBrowserRuns(modelState,a,declared).category,'loss_fault');
  assert.equal(compareBrowserRuns(modelState,a,{...declared,config:{...declared.config,learning_rate:.02}}).uncertainty_reason,
    'different_configuration');
});
