import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {test} from 'node:test';
import {analyzeCsv, normalizeUploadCsv, parseCsv, parseNumber, REQUIRED_COLUMNS} from '../dist/csv.mjs';

test('expanded upload preserves a measured zero separately from an absent step signal', () => {
  const upload = normalizeUploadCsv('epoch,train_loss,probe_steps,probe_update_fraction,reset_windows,reset_windows_with_gradients\n0,1,8,0,8,0\n1,1,0,,,\n');
  const rows = parseCsv(upload.csv);
  assert.deepEqual(rows.map(row => row.probe_update_fraction), ['0', '']);
  assert.deepEqual(rows.map(row => row.probe_steps), ['8', '0']);
  assert.deepEqual(rows.map(row => row.reset_windows), ['8', '']);
  assert.deepEqual(rows.map(row => row.reset_windows_with_gradients), ['0', '']);
});

const fixture = readFileSync(new URL('../dist/examples/rnn_training_log.csv', import.meta.url), 'utf8');
const missingLog = `${REQUIRED_COLUMNS.join(',')}\n0,${Array(27).fill('nan').join(',')}\n1,${Array(27).fill('nan').join(',')}`;

test('original demo CSV is usable without copying its published target into predictions', () => {
  const report = analyzeCsv(fixture, 'RNN');
  assert.equal(report.num_epochs, 50);
  assert.equal(report.diagnosis, null);
  assert.equal(report.mode, 'preview');
  assert.equal(report.final.train_loss, report.curves.train_loss.at(-1));
});
test('nulls, booleans and Tensor wrappers preserve measurement semantics', () => {
  assert.equal(parseNumber('inf'), null);
  assert.equal(parseNumber(''), null);
  assert.equal(parseNumber('True'), 1);
  assert.equal(parseNumber('tf.Tensor(False, shape=(), dtype=bool)'), 0);
  const report = analyzeCsv(missingLog);
  assert.deepEqual(report.curves.train_loss, [null, null]);
  assert.equal(report.data_quality.missing_rate, 1);
});
test('interleaved epochs, missing columns and malformed quotes are rejected', () => {
  assert.throws(() => analyzeCsv(missingLog.replace('\n1,', '\n0,')), /Epoknumren/);
  assert.throws(() => analyzeCsv('epoch,train_loss\n0,1'), /saknar/);
  assert.throws(() => analyzeCsv('"unterminated'), /inte avslutas/);
});
test('labels and identifiers in extra columns cannot become a prediction', () => {
  const csv = missingLog.split('\n').map((line, i) => `${line},${i === 0 ? 'diagnosis' : 'weight_fault'}`).join('\n');
  assert.equal(analyzeCsv(csv).diagnosis, null);
});

import {assessTraining} from '../dist/assessment.mjs';
import {compareBrowserRuns} from '../dist/browser_diagnosis.mjs';

test('single log flags first non-finite value and suppresses paired predictions', () => {
  for (const [raw, value] of [['NaN','nan'], ['+Infinity','inf'], ['-inf','-inf'], ['1e999','inf']]) {
    const {csv} = normalizeUploadCsv("epoch,train_loss,grad_norm\n12,.4281,2.31\n13,,\n14,"+raw+",1847.62\n15,NaN,\n");
    const report = analyzeCsv(csv);
    assert.deepEqual(report.numerical_issues, [{first_epoch:14, signal:'train_loss', value,
      last_finite:.4281, previous_grad_norm:2.31, grad_norm:1847.62}]);
    assert.match(assessTraining(report).summary, /2.31 → 1847.62/);
    assert.equal(compareBrowserRuns(null, {csv}, {csv}).status, 'critical');
  }
  assert.equal(analyzeCsv(normalizeUploadCsv("epoch,train_loss\n1,\n").csv).numerical_issues, undefined);
});

import {optimizerCheckText} from '../dist/workspace.mjs';

test('same curves with different weight updates show the measured difference', () => {
  const run = value => normalizeUploadCsv('epoch,train_loss,val_loss,probe_steps,probe_grad_fraction,probe_update_fraction,probe_initial_zero_fraction,probe_initial_std\n' +
    [1,2].map(epoch => [epoch,2,2,6,1,value,0,.2].join(',')).join('\n'));
  const result = compareBrowserRuns(null, run(1), run(0));
  assert.equal(result.uncertainty_reason, 'browser_telemetry_only');
  assert.match(optimizerCheckText(result), /A 100 %, B 0 %.*optimizer.step.*Python-servern/);
  assert.match(optimizerCheckText({optimizer_check:{status:'invalid_reference',
    zero_signals:['probe_update_fraction']}}), /0 % för ändrade viktvärden/);
});
