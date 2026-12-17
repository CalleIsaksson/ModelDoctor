import {numericalIssues, analyzeCsv, CURVES, normalizeUploadCsv, parseCsv, parseNumber, SIGNALS} from './csv.mjs';
import {sameRecordedSettings} from './workspace.mjs';

const LABELS = ['no_injected_fault', 'layer_fault', 'loss_fault', 'optimization_fault', 'weight_fault', 'regularization_fault'];
const STATISTICS = ['first', 'last', 'change', 'min', 'max'];
const FEATURES = ['num_epochs', ...CURVES.flatMap(name => STATISTICS.map(stat => `${name}_${stat}`)),
  'cons_mean_weight_count_mean', 'cons_std_weight_count_mean', 'gradient_vanish_mean',
  'mean_gradient_first', 'mean_gradient_last', 'gradient_std_mean', 'gradient_max_mean',
  'mean_grad_mean', 'std_grad_mean', 'mean_activation_mean', 'std_activation_mean',
  'loss_oscillation_mean', 'acc_gap_too_big_mean', 'final_metric_gap'];
const COMPARISON_SIGNALS = SIGNALS.filter(name => name !== 'adjusted_lr');
const compact = value => value === null ? null : Number(value.toPrecision(5));
const sum = values => values.reduce((total, value) => total + value, 0);

function roundEven(value) {
  const floor = Math.floor(value);
  return value - floor === .5 ? floor + floor % 2 : Math.round(value);
}

function observations(rows) {
  const count = rows.length;
  const points = Math.min(12, count);
  const indices = points === 1 ? [0] : Array.from({length:points}, (_, i) => roundEven(i * (count - 1) / (points - 1)));
  const curves = Object.fromEntries(CURVES.map(name => [
    name, indices.map(index => compact(parseNumber(rows[index][name]))),
  ]));
  const fields = {num_epochs:count};
  for (const [name, values] of Object.entries(curves)) {
    const finite = values.filter(Number.isFinite);
    const first = values[0] ?? NaN, last = values.at(-1) ?? NaN;
    const stats = [first, last, last - first, finite.length ? Math.min(...finite) : NaN,
      finite.length ? Math.max(...finite) : NaN];
    STATISTICS.forEach((key, index) => { fields[`${name}_${key}`] = stats[index]; });
  }
  fields.final_metric_gap = fields.train_acc_last - fields.val_acc_last;
  for (const name of SIGNALS) {
    const values = rows.map(row => parseNumber(row[name]));
    const finite = values.filter(Number.isFinite);
    fields[`${name}_first`] = compact(values[0]);
    fields[`${name}_last`] = compact(values.at(-1));
    fields[`${name}_mean`] = finite.length ? compact(sum(finite) / finite.length) : null;
    fields[`${name}_min`] = finite.length ? compact(Math.min(...finite)) : null;
    fields[`${name}_max`] = finite.length ? compact(Math.max(...finite)) : null;
    fields[`${name}_missing`] = count - finite.length;
  }
  return {curves, fields, epochs:indices.map(index => parseNumber(rows[index].epoch))};
}

function measurements(target, reference) {
  return FEATURES.map(name => {
    const a = target.fields[name] ?? NaN, b = reference.fields[name] ?? NaN;
    return [a, b, (a - b) / (Math.abs(a) + Math.abs(b) + 1e-8)];
  });
}

export class BrowserTelemetryModel {
  constructor(model) {
    const state = model.state ?? {};
    const count = FEATURES.length * 3, width = count * 3;
    const matrix = (values, size) => Array.isArray(values) && values.length === size && values.every(Number.isFinite);
    if (model.input_version !== 'paired_observed_differences_v1' || JSON.stringify(model.labels) !== JSON.stringify(LABELS)
        || !(model.threshold > 0 && model.threshold <= 1)
        || !matrix(state.observed_center, count) || !matrix(state.observed_scale, count)
        || !matrix(state.mean, width) || !matrix(state.scale, width) || !matrix(state.bias, LABELS.length)
        || state.weights?.length !== LABELS.length || !state.weights.every(row => matrix(row, width))
        || [...state.scale, ...state.observed_scale].some(value => value <= 0)) {
      throw new Error('Modellfilen är ogiltig. Ladda om sidan och försök igen.');
    }
    this.state = state;
    this.threshold = model.threshold;
  }

  standardized(triples) {
    const state = this.state;
    const observed = triples.flat().map(value => Math.sign(value) * Math.log1p(Math.abs(value)));
    const available = observed.map(Number.isFinite);
    const numeric = observed.map((value, i) => available[i]
      ? Math.max(-8, Math.min(8, (value - state.observed_center[i]) / state.observed_scale[i])) : 0);
    return [...numeric, ...numeric.map(Math.abs), ...available.map(value => Number(!value))]
      .map((value, i) => (value - state.mean[i]) / state.scale[i]);
  }

  infer(target, reference) {
    const triples = measurements(target, reference);
    const observed = this.standardized(triples);
    const logits = this.state.weights.map((row, i) => this.state.bias[i] + sum(row.map((weight, j) => weight * observed[j])));
    const order = logits.map((_, i) => i).sort((a, b) => logits[b] - logits[a]);
    const [winner, runnerUp] = order;
    const values = logits.map(value => Math.exp(value - logits[winner]));
    const probabilities = values.map(value => value / sum(values));
    const category = LABELS[winner];
    if (category === 'no_injected_fault' || probabilities[winner] < this.threshold)
      return {category:null, probabilities, explanation:null};

    const unchanged = this.standardized(measurements(reference, reference));
    const contributions = FEATURES.map(() => 0);
    const weights = this.state.weights;
    observed.forEach((value, index) => {
      const feature = Math.floor(index / 3) % FEATURES.length;
      contributions[feature] += (weights[winner][index] - weights[runnerUp][index]) * (value - unchanged[index]);
    });
    const signals = FEATURES.map((signal, i) => ({
      signal, target:triples[i][0], reference:triples[i][1], contribution:contributions[i],
    })).filter(({target:a, reference:b, contribution}) => Number.isFinite(a) && Number.isFinite(b) && a !== b && contribution > 0)
      .sort((a, b) => b.contribution - a.contribution).slice(0, 3)
      .map(({signal, target, reference}) => ({signal, target, reference}));
    return {category, probabilities, explanation:signals.length ? {alternative_category:LABELS[runnerUp], signals} : null};
  }
}

function uncertain(reason, details = {}) {
  return {status:'uncertain', category:null, uncertainty_reason:reason, ...details};
}

// Display direct measurements without implying that the browser CPU classifier saw them.
function probeEvidence(a, b) {
  const keys = ['probe_steps', 'probe_grad_fraction', 'probe_update_fraction',
    'probe_initial_zero_fraction', 'probe_initial_std', 'reset_windows', 'reset_windows_with_gradients'];
  const hasData = row => keys.some(key => row[key]?.trim());
  if (!a.some(hasData) && !b.some(hasData)) return null;
  const byEpoch = new Map(a.map(row => [parseNumber(row.epoch), row]));
  const differences = [];
  for (const key of keys) {
    for (const row of b) {
      const epoch = parseNumber(row.epoch), ref = byEpoch.get(epoch);
      if (!ref) continue;
      const count = key.startsWith('reset') ? 'reset_windows' : 'probe_steps';
      if (!(parseNumber(ref[count] ?? '') > 0 && parseNumber(row[count] ?? '') > 0)) continue;
      const before = parseNumber(ref[key] ?? ''), after = parseNumber(row[key] ?? '');
      if (before === null || after === null || before === after) continue;
      if (key.endsWith('_fraction') && [before, after].some(v => v < 0 || v > 1)) continue;
      differences.push({key, epoch, reference:before, target:after});
      break;
    }
  }
  return {status:'python_required', differences};
}

export function compareBrowserRuns(model, reference, target) {
  const a = parseCsv(reference.csv), b = parseCsv(target.csv);
  const issues = Object.fromEntries([['reference', numericalIssues(a)], ['target', numericalIssues(b)]]
    .filter(([, values]) => values.length));
  if (Object.keys(issues).length) return {status:'critical', category:null, source:'telemetry',
    uncertainty_reason:'non_finite_measurement', numerical_issues_by_run:issues};
  const evidence = probeEvidence(a, b);
  const result = compareTelemetry(model, reference, target, a, b);
  if (!evidence) return result;
  if (result.uncertainty_reason === 'identical_observations') result.uncertainty_reason = 'browser_telemetry_only';
  return {...result, optimizer_check:evidence};
}

function compareTelemetry(model, reference, target, a, b) {
  const ref = observations(a), observed = observations(b);
  if (JSON.stringify(ref) === JSON.stringify(observed)) return uncertain('identical_observations');
  const missing = (input, count) => COMPARISON_SIGNALS.filter(key => input.fields[`${key}_missing`] === count).sort();
  const missingByRun = {reference:missing(ref, a.length), target:missing(observed, b.length)};
  if (missingByRun.reference.length || missingByRun.target.length)
    return uncertain('missing_training_signals', {missing_signals_by_run:missingByRun});
  if (!sameRecordedSettings(reference.config, target.config)) return uncertain('different_configuration');
  if (a.length !== b.length) return uncertain('different_epoch_counts');
  if ([ref, observed].some(input => CURVES.some(key => input.curves[key].filter(Number.isFinite).length < 2)))
    return uncertain('insufficient_curve_points');
  const result = model.infer(observed, ref);
  if (!result.category) return {...uncertain('uncertain_model'), probabilities:result.probabilities};
  return {status:'suggestion', source:'browser_cpu', ...result};
}

export async function fetchBrowserAsset(path, kind) {
  const response = await fetch(new URL(path, import.meta.url));
  if (!response.ok) throw new Error('Demofilerna kunde inte hämtas. Ladda om sidan och försök igen.');
  return response[kind]();
}

export async function loadMeasuredDemo() {
  const [reference, target] = await Promise.all(['./examples/rice-reference.csv', './examples/rice-loss.csv']
    .map(path => fetchBrowserAsset(path, 'text')));
  const curveColumns = ['epoch', ...CURVES];
  const curves = [curveColumns.join(','), ...parseCsv(target).map(row => curveColumns.map(key => row[key]).join(','))].join('\n');
  const stamp = new Date().toISOString();
  return [['example-rice-reference', 'A - Reference', reference], ['example-rice-target', 'B - Investigate', target],
    ['example-rice-curves', 'C - Curves only', curves]].map(([run_id, name, log]) => {
    const {csv} = normalizeUploadCsv(log);
    return {run_id, name, csv, created_at:stamp, updated_at:stamp, source:'measured training example',
      project:'ModelDoctor demo', dataset:'UCI Rice', metric_name:'accuracy', architecture:'FNN',
      status:'completed', config:run_id === 'example-rice-reference' ? {loss:'cross_entropy'}
        : {loss:'l1_on_logits', modeldoctor_investigate:'loss'}, report:analyzeCsv(csv, 'FNN')};
  });
}
