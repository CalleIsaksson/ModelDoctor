export class BrowserRuns {
  async database() {
    return new Promise((resolve, reject) => {
      const request = indexedDB.open('modeldoctor-pilot-v1', 1);
      request.onupgradeneeded = () => request.result.createObjectStore('runs', {keyPath:'run_id'});
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(new Error('Webbläsaren kunde inte öppna historiken.'));
    });
  }
  async transaction(mode, operation) {
    const database = await this.database();
    return new Promise((resolve, reject) => {
      const transaction = database.transaction('runs', mode);
      const request = operation(transaction.objectStore('runs'));
      transaction.oncomplete = () => { database.close(); resolve(request?.result); };
      transaction.onerror = () => { database.close(); reject(new Error('Historiken kunde inte sparas. Kontrollera webbläsarens lagringsutrymme.')); };
      transaction.onabort = transaction.onerror;
    });
  }
  async list() { return (await this.transaction('readonly', store => store.getAll())).sort((a,b) => b.updated_at.localeCompare(a.updated_at)); }
  async get(id) { const run = await this.transaction('readonly', store => store.get(id)); if (!run) throw new Error('Körningen finns inte.'); return run; }
  async save(run) { await this.transaction('readwrite', store => store.put(run)); return run; }
  async saveExamples(runs) {
    await this.transaction('readwrite', store => runs.forEach(run => store.put(run)));
  }
  async delete(id) { await this.transaction('readwrite', store => store.delete(id)); }
}

export async function hybridServerReady(endpoint, fetcher = fetch) {
  try {
    const url = new URL(endpoint, globalThis.location?.href);
    url.pathname = '/healthz';
    url.search = '';
    const response = await fetcher(url.href, {signal: AbortSignal.timeout(5000), credentials:'omit', cache:'no-store'});
    if (!response.ok) return false;
    const health = await response.json();
    return health.api_version === 1 && health.ready === true && health.mode === 'hybrid';
  } catch {
    return false;
  }
}

const modelContextKey = 'modeldoctor_model_context';
const modelContextNames = {
  parameters: 'Antal parametrar',
  parameterized_modules: 'Moduler med parametrar',
  dropout_max: 'Högsta dropout',
  weight_decay_max: 'Högsta weight decay',
};

export function comparison(a, b) {
  const warnings = [];
  for (const [key, title] of [['dataset','dataset'],['architecture','arkitektur'],['metric_name','mått']]) {
    if (a[key] !== b[key]) warnings.push(`Körningarna har olika ${title}.`);
  }
  if ([a.dataset,b.dataset].some(value => !value || value === 'unspecified')) warnings.push('Dataset saknas i metadata. Kontrollera att samma data och valideringssplit används.');
  if (a.project !== b.project) warnings.push('Körningarna kommer från olika projekt.');
  const keys = [...new Set([...Object.keys(a.config || {}), ...Object.keys(b.config || {})])].sort();
  const settings = keys.filter(key => key !== modelContextKey
    && JSON.stringify(a.config?.[key]) !== JSON.stringify(b.config?.[key]))
    .map(key => ({key,a:a.config?.[key] ?? null,b:b.config?.[key] ?? null}));
  for (const [field, key] of Object.entries(modelContextNames)) {
    const before = a.config?.[modelContextKey]?.[field];
    const after = b.config?.[modelContextKey]?.[field];
    if (Number.isFinite(before) && Number.isFinite(after) && before !== after) {
      settings.push({key, a:before, b:after});
    }
  }
  const av = a.report.inspection.best_validation, bv = b.report.inspection.best_validation;
  const lossA = validationLossDefinition(a.config);
  const lossB = validationLossDefinition(b.config);
  const lossComparison = lossA === null || lossB === null ? 'unknown'
    : lossA === lossB ? 'matched' : 'different';
  const [splitA, splitB] = [a.config?.validation_split, b.config?.validation_split].map(value =>
    typeof value === 'string' ? value.trim() : '');
  const missingSplit = [splitA, splitB].some(split => ['', 'unknown', 'unspecified'].includes(split.toLowerCase()));
  const splitComparison = missingSplit ? 'unknown'
    : splitA === splitB ? 'matched' : 'different';
  if (splitComparison === 'different') warnings.push('Körningarna har olika angivna valideringssplittar.');
  return {warnings, settings, loss_comparison: lossComparison, split_comparison: splitComparison,
    best_delta:av && bv && lossComparison === 'matched' && a.dataset && a.dataset !== 'unspecified'
      && a.dataset === b.dataset && splitComparison === 'matched' ? bv.value - av.value : null,
    interpretation:'Skillnader beskriver körningarna. De bevisar inte att en ändrad inställning orsakade resultatet.'};
}

// Compare logged rates only at epochs measured in both runs.
export function firstRateDifference(reference, target) {
  const rates = new Map();
  for (const [i, epoch] of (reference.epochs || []).entries()) {
    const rate = reference.signals?.adjusted_lr?.[i];
    if (Number.isFinite(rate)) rates.set(epoch, rate);
  }
  for (const [i, epoch] of (target.epochs || []).entries()) {
    const a = rates.get(epoch), b = target.signals?.adjusted_lr?.[i];
    if (Number.isFinite(a) && Number.isFinite(b) &&
        Math.abs(a - b) > 1e-6 * Math.max(Math.abs(a), Math.abs(b))) {
      return {epoch, reference: a, target: b};
    }
  }
  return null;
}

const CONFIG_AREAS = {
  activation:['Aktiveringsfunktion','activation_fault'],
  output_activation:['Utgångens aktivering','activation_fault'],
  hidden_activation:['Dolda lagrens aktivering','activation_fault'],
  loss:['Lossfunktion','loss_fault'], loss_function:['Lossfunktion','loss_fault'],
  learning_rate:['Learning rate','hyperparameter_fault'], batch_size:['Batchstorlek','hyperparameter_fault'],
  epochs:['Antal epoker','hyperparameter_fault'],
  optimizer:['Optimizer','optimization_fault'], optimizer_step:['Optimizer-uppdatering','optimization_fault'],
  gradient_clipping:['Gradient clipping','optimization_fault'],
  initialization:['Viktinitialisering','weight_fault'], weight_init:['Viktinitialisering','weight_fault'],
  dropout:['Dropout','regularization_fault'], regularization:['Regularisering','regularization_fault'],
  width:['Lagerbredd','layer_fault'], depth:['Antal lager','layer_fault'], layers:['Lager','layer_fault'],
};

function canonical(value) {
  if (Array.isArray(value)) return value.map(canonical);
  if (value && typeof value === 'object') return Object.keys(value).sort().map(key=>[key,canonical(value[key])]);
  return value;
}

function validationLossDefinition(config) {
  const loss = config?.validation_loss ?? config?.loss ?? config?.loss_function;
  if (typeof loss !== 'string' || !loss.trim()) return null;
  return JSON.stringify(canonical([loss.trim(), config.validation_loss_options ?? config.loss_options ?? null]));
}

export function sameRecordedSettings(reference = {}, target = {}) {
  const metadata = [modelContextKey, 'seed', 'modeldoctor_investigate'];
  const settings = config => Object.fromEntries(Object.entries(config ?? {}).filter(([key]) => !metadata.includes(key)));
  const a = settings(reference);
  const b = settings(target);
  if (target?.modeldoctor_investigate === 'loss' && Object.hasOwn(a, 'loss') && Object.hasOwn(b, 'loss')
      && typeof a.loss === 'string' && a.loss.trim() && typeof b.loss === 'string' && b.loss.trim()) {
    delete a.loss;
    delete b.loss;
  }
  return JSON.stringify(canonical(a)) === JSON.stringify(canonical(b));
}

export function configurationChangeEvidence(reference, target) {
  if (!reference || !target || typeof reference !== 'object' || typeof target !== 'object'
      || Array.isArray(reference) || Array.isArray(target)) return [];
  const changes=[];
  for (const [key,[title,category]] of Object.entries(CONFIG_AREAS)) {
    if (!Object.hasOwn(reference,key) || !Object.hasOwn(target,key) || reference[key] == null || target[key] == null) continue;
    if (JSON.stringify(canonical(reference[key])) !== JSON.stringify(canonical(target[key]))) changes.push({key,title,category});
  }
  return changes;
}

export function pairedEligibility(a, b) {
  if (!a || !b || a.run_id === b.run_id) return {ready:false, reason:'Välj två olika körningar.'};
  if (a.status !== 'completed' || b.status !== 'completed') return {ready:false, reason:'Båda körningarna måste vara avslutade.'};
  for (const [key, title] of [['project','projekt'],['dataset','dataset'],['architecture','arkitektur'],['metric_name','mått']]) {
    if (!a[key] || ['unknown','unspecified'].includes(a[key]) || a[key] !== b[key])
      return {ready:false, reason:`Körningarna behöver samma angivna ${title}.`};
  }
  if (!['FNN','CNN','RNN'].includes(a.architecture)) return {ready:false, reason:'Ange en arkitektur för båda körningarna.'};
  return {ready:true, reason:''};
}

const uncertaintyMessages = new Map([
  ['different_configuration', 'Körningarna har olika registrerade inställningar. Granska skillnaderna nedan eller välj en jämförbar referens.'],
  ['different_epoch_counts', 'Körningarna har olika många loggade epoker. Välj en referens med lika många epoker.'],
  ['insufficient_curve_points', 'Båda körningarna behöver minst två uppmätta värden för varje tränings- och valideringskurva. Kontrollera särskilt train_acc och val_acc.'],
  ['missing_training_signals', 'Kurvorna är sparade. Öppna listan nedan för att se vilka mätningar som saknas för modellanalysen.'],
  ['browser_telemetry_only', 'Webbläsarens modell ser samma värden i sina egna indata.'],
  ['identical_observations', 'Körningarna har samma diagnostiska mätningar. Komplettera med fler mätningar eller välj en annan referens.'],
  ['invalid_reference', 'Välj en fungerande referens med uppmätta gradienter och viktuppdateringar.'],
  ['optimizer_insufficient_overlap', 'Mät optimerarstegen i båda körningarna under samma epoker.'],
  ['optimizer_epoch_mismatch', 'Optimerarproben behöver samma loggade epoker i A och B. Välj körningar med matchande epoker.'],
  ['optimizer_learning_rate_mismatch', 'Optimerarproben behöver samma uppmätta learning rate vid matchande epoker.'],
  ['optimizer_no_deviation_detected', 'Optimerarproben hittade ingen avvikelse som nådde gränsen för ett förslag. Granska kurvorna om problemet kvarstår.'],
]);

export function pairedUncertaintyText(reason) {
  return uncertaintyMessages.get(reason) ?? 'Modellen är osäker och ger inget kategoriförslag. Granska kurvorna och ändringarna nedan.';
}

export function optimizerCheckText(result) {
  const check = result.optimizer_check;
  if (!check || check.status === 'suggestion') return '';
  if (check.status === 'python_required') {
    const names = {probe_update_fraction:'Ändrade viktvärden', probe_grad_fraction:'Tensorer med gradient',
      probe_initial_zero_fraction:'Nollvärden vid start', probe_initial_std:'Standardavvikelse vid start',
      probe_steps:'Uppmätta steg', reset_windows:'Uppdateringsfönster', reset_windows_with_gradients:'Fönster med gradienter'};
    const evidence = check.differences.map(({key, epoch, reference, target}) => {
      const fmt = value => key.endsWith('_fraction') ? Number((100 * value).toPrecision(5)) + ' %' : value;
      return names[key] + ' vid epok ' + epoch + ': A ' + fmt(reference) + ', B ' + fmt(target) + '.';
    });
    if (check.differences.some(d => d.key === 'probe_update_fraction' && d.target === 0))
      evidence.push('Kontrollera att optimizer.step() körs i B och att gradienter finns vid steget.');
    evidence.push('För diagnos av optimerarsteg och gradientnollställning, starta den lokala Python-servern med python web_server.py och jämför filerna där.');
    return evidence.join(' ');
  }
  if (check.status === 'invalid_reference') {
    const names = {probe_grad_fraction:'parametertensorer med gradient', probe_update_fraction:'ändrade viktvärden'};
    return 'Referens A underkänd. Uppmätt andel var 0 % för ' + check.zero_signals.map(key => names[key]).join(' och ') + '.';
  }
  if (check.status === 'insufficient_overlap')
    return 'Gemensamma epoker med giltiga optimerarmätningar: ' + check.shared_epochs + '. Minst ' + check.required_epochs + ' krävs.';
  if (check.status === 'missing_measurements') {
    const runs = check.insufficient_runs.map(side => side === 'reference' ? 'A' : 'B').join(' och ');
    return `Tillräckliga mätningar av optimerarsteg saknas i ${runs}. Lägg till StepProbe runt de förväntade uppdateringarna.`;
  }
  const reason = `optimizer_${check.status}`;
  return reason === result.uncertainty_reason ? '' : uncertaintyMessages.get(reason) ?? '';
}

export function pairedMissingSignalRows(result) {
  const missing = result?.missing_signals_by_run;
  const rows = missing
    ? [['A · Referens', missing.reference], ['B · Undersökt körning', missing.target]]
    : [['Minst en körning', result?.missing_signals]];
  return rows.filter(([, signals]) => signals?.length);
}

const stepFollowUps = new Map([
  ['missing_gradients', 'Gradienter saknades vid de uppmätta stegen. Kontrollera att loss.backward() körs och att gradienterna finns kvar när du mäter.'],
  ['gradients_without_updates', 'Gradienter fanns vid mätningen. Urvalet av vikter stod still. Kontrollera att optimizer.step() körs och om gradskalningen hoppar över steget.'],
  ['constant_initialization', 'Alla uppmätta startvikter hade samma värde. Kontrollera hur modellen initialiserar vikterna före första träningssteget.'],
  ['gradients_carried_between_updates', 'Gradienter fanns kvar vid starten av uppdateringsfönster. Kontrollera att optimizer.zero_grad() körs före första backward i varje planerat fönster.'],
]);

export function stepFollowUpText(reason) {
  return stepFollowUps.get(reason) ?? '';
}

export function gradientResetEvidenceRows(evidence) {
  if (!evidence) return [];
  const {measured_windows_per_run: windows, reference_windows_with_gradients: reference,
    target_windows_with_gradients: target, first_target_epoch: epoch} = evidence;
  const counts = `Uppdateringsfönster med kvarvarande gradienter · A ${reference} av ${windows} · B ${target} av ${windows}`;
  return epoch == null ? [counts] : [counts, `Första uppmätta epoken med kvarvarande gradienter i B var ${epoch}.`];
}
