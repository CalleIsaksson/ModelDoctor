import assert from 'node:assert/strict';
import {test} from 'node:test';
import {analyzeCsv, REQUIRED_COLUMNS} from '../dist/csv.mjs';
import {comparison, configurationChangeEvidence, firstRateDifference, gradientResetEvidenceRows, hybridServerReady, optimizerCheckText, pairedEligibility, pairedMissingSignalRows, pairedUncertaintyText, stepFollowUpText} from '../dist/workspace.mjs';

test('hybrid availability requires a ready hybrid health response', async () => {
  const endpoint = 'https://example.test/api/compare-uploads';
  let checked;
  const ready = async (url, options) => {
    checked = {url, options};
    return {ok:true, json:async () => ({api_version:1, ready:true, mode:'hybrid'})};
  };
  assert.equal(await hybridServerReady(endpoint, ready), true);
  assert.equal(checked.url, 'https://example.test/healthz');
  assert.equal(checked.options.credentials, 'omit');
  assert.equal(await hybridServerReady(endpoint, async () => ({ok:false})), false);
  assert.equal(await hybridServerReady(endpoint, async () => ({ok:true, json:async () => ({ready:false})})), false);
  assert.equal(await hybridServerReady(endpoint, async () => { throw new Error('offline'); }), false);
});

test('optimizer checks distinguish missing gradients from weights that did not move', () => {
  assert.match(stepFollowUpText('missing_gradients'), /loss\.backward/);
  assert.match(stepFollowUpText('gradients_without_updates'), /optimizer\.step/);
  assert.match(stepFollowUpText('constant_initialization'), /startvikter hade samma värde/);
  assert.match(stepFollowUpText('gradients_carried_between_updates'), /optimizer\.zero_grad/);
  assert.equal(stepFollowUpText(undefined), '');
  assert.equal(stepFollowUpText('future_code'), '');
});

test('optimizer abstentions explain epochs, a completed check and missing measurements', () => {
  assert.match(pairedUncertaintyText('optimizer_epoch_mismatch'), /samma loggade epoker/);
  assert.match(pairedUncertaintyText('optimizer_no_deviation_detected'), /ingen avvikelse/);
  assert.match(optimizerCheckText({optimizer_check:{status:'missing_measurements', insufficient_runs:['target']}}),
    /saknas i B/);
  assert.equal(optimizerCheckText({optimizer_check:{status:'epoch_mismatch'}, uncertainty_reason:'optimizer_epoch_mismatch'}), '');
});

test('gradient reset evidence shows actual counts and keeps epoch zero', () => {
  const evidence = {measured_windows_per_run: 12, reference_windows_with_gradients: 0,
    target_windows_with_gradients: 9, first_target_epoch: 0};
  const rows = gradientResetEvidenceRows(evidence);
  assert.match(rows[0], /A 0 av 12 · B 9 av 12/);
  assert.match(rows[1], /i B var 0\./);
  assert.deepEqual(gradientResetEvidenceRows({...evidence, first_target_epoch:null}), [rows[0]]);
  assert.deepEqual(gradientResetEvidenceRows(undefined), []);
});

test('model context displays measured differences with readable labels', () => {
  const run = {report:{inspection:{best_validation:null}}, config:{
    modeldoctor_model_context:{parameters:80, dropout_max:.1}
  }};
  const changed = {...run, config:{modeldoctor_model_context:{parameters:32, dropout_max:.1}}};
  assert.deepEqual(comparison(run, changed).settings, [{key:'Antal parametrar', a:80, b:32}]);
});

test('paired CPU uncertainty explains incompatible inputs and preserves the generic fallback', () => {
  assert.match(pairedUncertaintyText('different_configuration'), /olika registrerade inställningar/);
  assert.match(pairedUncertaintyText('different_epoch_counts'), /olika många loggade epoker/);
  assert.match(pairedUncertaintyText('insufficient_curve_points'), /train_acc och val_acc/);
  assert.match(pairedUncertaintyText('missing_training_signals'), /vilka mätningar som saknas/);
  assert.match(pairedUncertaintyText('identical_observations'), /samma diagnostiska mätningar/);
  assert.match(pairedUncertaintyText('uncertain_model'), /inget kategoriförslag/);
  assert.equal(pairedUncertaintyText(undefined), pairedUncertaintyText('uncertain_model'));
});

test('missing telemetry lists each affected run and supports the older combined list', () => {
  const reason = {uncertainty_reason:'missing_training_signals'};
  assert.deepEqual(pairedMissingSignalRows({...reason,
    missing_signals_by_run:{reference:['std_grad'],target:['mean_gradient']},
  }), [['A · Referens', ['std_grad']], ['B · Undersökt körning', ['mean_gradient']]]);
  assert.deepEqual(pairedMissingSignalRows({...reason,
    missing_signals_by_run:{reference:[],target:['mean_gradient']},
  }), [['B · Undersökt körning', ['mean_gradient']]]);
  assert.deepEqual(pairedMissingSignalRows({...reason, missing_signals:['mean_gradient']}),
    [['Minst en körning', ['mean_gradient']]]);
  assert.deepEqual(pairedMissingSignalRows(null), []);
  assert.deepEqual(pairedMissingSignalRows({uncertainty_reason:'identical_observations'}), []);
});

function log(train, validation) {
  return `${REQUIRED_COLUMNS.join(',')}\n${train.map((value,i)=>[i,value,validation[i],...Array(25).fill('')].join(',')).join('\n')}`;
}

test('logged learning rates align by epoch and ignore missing values and rounding noise', () => {
  const ref = {epochs:[1, 3, 5, 7], signals:{adjusted_lr:[0.1, 0.01, null, 0.001]}};
  const target = {epochs:[2, 3, 5, 7], signals:{adjusted_lr:[0.7, 0.010000001, 0.5, 0]}};
  assert.deepEqual(firstRateDifference(ref, target), {epoch:7, reference:0.001, target:0});
  assert.equal(firstRateDifference(ref, {epochs:[7]}), null);
  assert.equal(firstRateDifference(ref, ref), null);
});

test('observed validation regression offers an investigation with evidence, no classifier label',()=>{
  const report = analyzeCsv(log([1,.8,.6,.5,.4,.3],[1,.5,.4,.5,.6,.7]));
  assert.deepEqual(report.inspection.best_validation,{epoch:2,value:.4});
  const finding = report.inspection.findings.find(item=>item.id === 'validation_regression');
  assert.equal(finding.evidence.final_loss,.7);
  assert.equal(report.diagnosis,null);
});
test('missing validation produces an instrumentation check, and gaps never become zeros',()=>{
  const report = analyzeCsv(log([1,.8,.6],[null,null,null]));
  assert.equal(report.inspection.best_validation,null);
  assert.equal(report.inspection.findings[0].id,'missing_validation');
  assert.ok(!report.inspection.findings.some(item=>item.id === 'zero_logged_gradient'));
});
test('persistent activation and gradient flags are surfaced as unverified logged indicators',()=>{
  const rows=[1,2,3].map(epoch=>Object.fromEntries(REQUIRED_COLUMNS.map(name=>[name,
    name==='epoch'?String(epoch):name==='train_loss'||name==='val_loss'?'1':
    name==='dying_relu'||name==='gradient_vanish'?'1':''])));
  const text=REQUIRED_COLUMNS.join(',')+'\n'+rows.map(row=>REQUIRED_COLUMNS.map(k=>row[k]).join(',')).join('\n');
  const report=analyzeCsv(text), findings=report.inspection.findings;
  assert.deepEqual(report.signals.dying_relu,[1,1,1]);
  assert.equal(findings.find(f=>f.id==='logged_dying_relu').evidence.definition_verified,false);
  assert.equal(findings.find(f=>f.id==='logged_gradient_vanish').evidence.source,'logged_indicator');
  assert.equal(report.diagnosis,null);
  rows[2].dying_relu='';
  const missing=analyzeCsv(REQUIRED_COLUMNS.join(',')+'\n'+rows.map(row=>REQUIRED_COLUMNS.map(k=>row[k]).join(',')).join('\n'));
  assert.ok(!missing.inspection.findings.some(f=>f.id==='logged_dying_relu'));
});
test('zero logged learning rate is a check, while missing is not zero',()=>{
  const rows=[1,2,3].map(epoch=>Object.fromEntries(REQUIRED_COLUMNS.map(name=>[name,
    name==='epoch'?String(epoch):name==='train_loss'||name==='val_loss'?'1':name==='adjusted_lr'?'0':''])));
  const csv=()=>REQUIRED_COLUMNS.join(',')+'\n'+rows.map(row=>REQUIRED_COLUMNS.map(k=>row[k]).join(',')).join('\n');
  const finding=analyzeCsv(csv()).inspection.findings.find(f=>f.id==='logged_zero_lr');
  assert.equal(finding.evidence.definition_verified,false);assert.match(finding.next_step,/avsiktligt/);
  rows[1].adjusted_lr='';assert.ok(!analyzeCsv(csv()).inspection.findings.some(f=>f.id==='logged_zero_lr'));
});
test('comparison warns about incompatible data and lists changed settings without a causal claim',()=>{
  const a={project:'p',dataset:'v1',architecture:'CNN',metric_name:'accuracy',config:{lr:.01,batch:32},report:analyzeCsv(log([1,.8],[1,.9]))};
  const b={...a,dataset:'v2',config:{lr:.001,batch:32},report:analyzeCsv(log([1,.7],[1,.8]))};
  const result=comparison(a,b);
  assert.equal(result.warnings.length,1);
  assert.deepEqual(result.settings,[{key:'lr',a:.01,b:.001}]);
  assert.equal(result.best_delta, null);
});
test('comparison does not subtract validation loss across different recorded loss functions',()=>{
  const report=analyzeCsv(log([1,.8],[1,.9]));
  const a={project:'p',dataset:'d',architecture:'FNN',metric_name:'accuracy',
    config:{loss:'cross_entropy',validation_split:'fold-2'},report};
  const b={...a,config:{...a.config,loss:'l1'}};
  assert.equal(comparison(a,b).loss_comparison,'different');
  assert.equal(comparison(a,b).best_delta,null);
  const unknownLoss={...b,config:{validation_split:'fold-2'}};
  assert.equal(comparison(a,unknownLoss).loss_comparison,'unknown');
  assert.equal(comparison(a,unknownLoss).best_delta,null);
  assert.equal(comparison(a,{...b,config:{...a.config,loss_options:{reduction:'sum'}}}).best_delta,null);
});
test('a numerical loss difference requires a known matching validation split',()=>{
  const run={project:'p',dataset:'d',architecture:'FNN',metric_name:'accuracy',
    config:{loss:'cross_entropy'},report:analyzeCsv(log([1,.8],[1,.9]))};
  const target={...run,report:analyzeCsv(log([1,.8],[1,.65]))};
  const split=(item, value)=>({...item,config:{...item.config,validation_split:value}});
  assert.equal(comparison(run,target).best_delta,null);
  assert.equal(comparison(run,split(target,'fold-2')).best_delta,null);
  for (const value of ['   ','unknown','Unspecified']) {
    assert.equal(comparison(split(run,value),split(target,value)).best_delta,null);
  }
  assert.equal(comparison(split(run,'fold-1'),split(target,'fold-2')).best_delta,null);
  assert.equal(comparison(split(run,'fold-2'),split(target,'fold-2')).best_delta,-.25);
});
test('reference analysis requires two completed, compatible, explicitly described runs',()=>{
  const a={run_id:'a',status:'completed',project:'p',dataset:'d1',architecture:'CNN',metric_name:'accuracy'};
  const b={...a,run_id:'b'};
  assert.equal(pairedEligibility(a,b).ready,true);
  assert.equal(pairedEligibility(a,{...b,dataset:'unspecified'}).ready,false);
  assert.equal(pairedEligibility(a,{...b,project:'other'}).ready,false);
  assert.equal(pairedEligibility(a,{...b,status:'running'}).ready,false);
  assert.equal(pairedEligibility({...a,architecture:'unknown'},{...b,architecture:'unknown'}).ready,false);
  assert.equal(pairedEligibility(a,a).ready,false);
});
test('configuration comparison reports explicit changes without treating them as faults',()=>{
  const a={output_activation:'linear',learning_rate:.01,diagnosis:'weight_fault'};
  const b={output_activation:'sigmoid',learning_rate:.02,diagnosis:'loss_fault',dropout:.5};
  assert.deepEqual(configurationChangeEvidence(a,b).map(item=>item.key),['output_activation','learning_rate']);
  assert.deepEqual(configurationChangeEvidence({},b),[]);
  assert.deepEqual(configurationChangeEvidence({layers:{a:1,b:2}},{layers:{b:2,a:1}}),[]);
  assert.deepEqual(configurationChangeEvidence({output_activation:null},{output_activation:'relu'}),[]);
});
