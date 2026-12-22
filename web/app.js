'use strict';
const $ = id => document.getElementById(id);
const fields = [
  ['b_mm', 'Section width b', 'mm', 150, 'base'],
  ['d_mm', 'Effective depth d', 'mm', 250, 'base'],
  ['a_over_d', 'Shear span ratio a/d', '—', 3, 'base'],
  ['fc_MPa', 'Compressive strength fc', 'MPa', 40, 'base'],
  ['rho_pct', 'Reinforcement ratio ρ', '%', 2, 'base'],
  ['Vf_pct', 'Fiber volume fraction Vf', '%', 1, 'fiber'],
  ['AR', 'Fiber aspect ratio AR', 'Lf/Df', 60, 'fiber'],
  ['fsp_MPa', 'Splitting tensile strength fsp', 'MPa · optional', '', 'tensile'],
  ['fr_MPa', 'Peak flexural strength fr', 'MPa · optional', '', 'tensile']
];
let assetsReady = false, inventory = null, disconnected = false;
let mode = 'sfrc', inputMode = 'single', revision = 0, lastResult = null, busy = false;
let session = fetch('/api/session').then(r => { if (!r.ok) throw Error('Could not connect to the local server.'); return r.json(); });
session.then(data => {
  inventory = data;
  $('model-count').textContent = String(data.deployments.length);
  $('rc-count').textContent = `RC targets available · ${data.source_targets.length}`;
  $('run-name').textContent = `Model folder · ${data.run_name}`;
  // Prefer the default model when present, otherwise open an available prediction.
  if (revision === 0) {
    const first = data.deployments[0];
    if (first) {
      for (const id of ['target', 'family', 'variant', 'group']) $(id).value = first[id];
    } else if (data.source_targets.length) {
      mode = 'source';
      $('target').value = data.source_targets[0];
    }
  }
  refresh();
}).catch(() => {
  disconnected = true;
  $('run-name').textContent = 'Check the connection to your local server.';
  $('rc-count').textContent = 'RC status unknown';
  refresh();
});
function showAvailability() {
  const targets = inventory?.source_targets || [];
  const deployments = inventory?.deployments || [];
  const hasModels = targets.length + deployments.length > 0;
  const match = config => ['target', 'family', 'variant', 'group'].every(id => config[id] === $(id).value);
  assetsReady = mode === 'source' ? targets.includes($('target').value) : deployments.some(match);
  const loading = !inventory && !disconnected;
  const rcNeedsData = mode === 'source' && !assetsReady && inventory?.source_families?.[$('target').value];
  const state = disconnected ? 'Server unavailable' : loading ? 'Checking models…'
    : rcNeedsData ? 'RC reference data required' : hasModels ? 'Model unavailable' : 'No trained models found';
  $('predict-button').disabled = busy || !assetsReady;
  $('predict-button').textContent = busy ? 'Calculating…' : assetsReady ? 'Run prediction →' : state;
  if (!lastResult) $('result-badge').textContent = assetsReady ? 'READY' : loading ? 'WAIT' : 'UNAVAILABLE';
  setVisible('asset-note', !assetsReady);
  setVisible('training-help', !!inventory && !hasModels && !rcNeedsData);
  const options = rcNeedsData
    ? 'RC-only predictions require the original data/RC.csv to check input ranges.'
    : deployments.length ? 'Available model · ' + ['group', 'target', 'variant', 'family'].map(id => deployments[0][id]).join(' / ')
    : targets.length ? `Choose ${targets.join(' or ')} on the RC source prediction tab.`
    : 'Start the app with --run followed by the folder containing your trained models.';
  $('asset-note').textContent = inventory ? options : state;
  $('empty-heading').textContent = assetsReady ? 'Ready to predict' : state;
  $('empty-description').textContent = assetsReady
    ? 'Enter the properties of one specimen or use a CSV file for a batch.'
    : rcNeedsData ? 'Restore data/RC.csv in the selected model folder and refresh this page.'
    : hasModels ? 'Select an available model in Model settings.'
    : disconnected ? 'Restart the local server and refresh this page.'
    : loading ? 'Checking for trained models…' : 'You can explore example inputs before training.';
}
for (const [name, title, unit, example, kind] of fields) {
  const label = document.createElement('label'); label.dataset.kind = kind;
  label.append(document.createTextNode(title));
  const badge = document.createElement('span'); badge.textContent = unit; label.append(badge);
  const input = document.createElement('input'); input.id = name; input.type = 'number'; input.step = 'any';
  input.placeholder = example === '' ? 'Auto-estimate' : `e.g. ${example}`;
  label.append(input); $('fields').append(label);
}
function unit() { return $('target').value === 'Vu_kN' ? 'kN' : 'MPa'; }
function manual() { return mode === 'sfrc' && $('variant').value === 'HTL' && $('source-mode').value === 'manual'; }
function setVisible(id, show) { $(id).classList.toggle('hidden', !show); }
function active(button, value) { $(button).classList.toggle('active', value); $(button).setAttribute('aria-pressed', String(value)); }
function invalidate() {
  revision++; lastResult = null;
  setVisible('result-content', false); setVisible('empty-result', true); setVisible('batch-result', false);
  setVisible('error', false); showAvailability();
}
function refresh() {
  showAvailability();
  const sfrc = mode === 'sfrc';
  active('sfrc-tab', sfrc); active('source-tab', !sfrc);
  active('single-tab', inputMode === 'single'); active('batch-tab', inputMode === 'batch');
  document.querySelectorAll('.sfrc-setting').forEach(el => el.classList.toggle('hidden', !sfrc));
  for (const [name, , , , kind] of fields) {
    const shown = kind === 'base' || (sfrc && (kind === 'fiber' || $('group').value === 'Group2'));
    $(name).parentElement.classList.toggle('hidden', !shown);
    $(name).disabled = !shown || inputMode === 'batch';
    $(name).required = shown && kind !== 'tensile' && inputMode === 'single';
  }
  setVisible('source-control', sfrc && $('variant').value === 'HTL');
  setVisible('manual-note', manual());
  setVisible('batch-note', manual());
  $('csv-text').placeholder = batchFields().map(f => f[0]).concat(manual() ? ['source_pred', 'source_unit'] : []).join(',');
  document.querySelector('.manual-field').classList.toggle('hidden', !manual());
  $('source-value').required = manual() && inputMode === 'single';
  $('source-value').disabled = !manual() || inputMode === 'batch';
  $('source-unit').textContent = unit();
  $('scope-pill').textContent = !assetsReady ? 'Unavailable' : (sfrc ? 'Trained SFRC model' : 'Fixed RC source model');
  const family = inventory?.source_families?.[$('target').value];
  $('source-description').textContent = sfrc && $('variant').value === 'TO'
    ? 'Target-only models use SFRC inputs without an RC prediction.'
    : family ? `RC source model · ${family}. ${!sfrc ? 'The RC model uses the five base inputs.' :
      manual() ? 'Your value replaces the automatic prediction for this experiment.' :
      'Its prediction is an extra input to the SFRC model.'}`
    : 'RC training selects the model with the lowest mean CEI for each target.';
  setVisible('tensile-note', sfrc && $('group').value === 'Group2');
  setVisible('single-input', inputMode === 'single'); setVisible('batch-input', inputMode === 'batch');
}
for (const [id, fn] of [
  ['sfrc-tab', () => {mode = 'sfrc';}], ['source-tab', () => {mode = 'source';}],
  ['single-tab', () => {inputMode = 'single';}], ['batch-tab', () => {inputMode = 'batch';}]
]) $(id).addEventListener('click', () => { fn(); invalidate(); refresh(); });
$('prediction-form').addEventListener('input', invalidate);
for (const id of ['target', 'family', 'variant', 'group', 'source-mode']) {
  $(id).addEventListener('change', () => {
    if (id === 'target') $('source-value').value = '';
    if (id === 'variant' && $('variant').value === 'TO') $('source-mode').value = 'auto';
    invalidate(); refresh();
  });
}
$('example').addEventListener('click', () => {
  for (const [name, , , value] of fields) $(name).value = String(value);
  $('source-value').value = unit() === 'kN' ? '70' : '1.8'; invalidate();
});
$('csv-file').addEventListener('change', async event => {
  invalidate();
  const file = event.target.files[0]; if (!file) return;
  const requestRevision = revision;
  try {
    if (file.size > 2 * 1024 * 1024) throw Error('CSV files must be 2 MiB or smaller.');
    const text = new TextDecoder('utf-8', {fatal: true}).decode(await file.arrayBuffer());
    if (requestRevision !== revision) return;
    $('csv-text').value = text; $('file-status').textContent = `${file.name} · ${(file.size / 1024).toFixed(1)} KiB`;
  } catch (e) { $('csv-text').value = ''; showError(e.message); }
});
function download(text, name) {
  const url = URL.createObjectURL(new Blob(['\ufeff', text], {type: 'text/csv;charset=utf-8'}));
  const link = document.createElement('a'); link.href = url; link.download = name; link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function batchFields() {
  return fields.filter(([name]) => !$(name).parentElement.classList.contains('hidden'));
}
$('template').addEventListener('click', () => {
  const selected = batchFields();
  const names = selected.map(f => f[0]), values = selected.map(f => f[3]);
  if (manual()) {names.push('source_pred', 'source_unit'); values.push(unit() === 'kN' ? 70 : 1.8, unit());}
  download(names.join(',') + '\n' + values.join(',') + '\n', `${mode}_${manual() ? 'manual' : 'auto'}_${$('target').value}_example.csv`);
});
$('download').addEventListener('click', () => { if (lastResult) download(lastResult.csv, `predictions_${mode}_${$('target').value}.csv`); });
function showError(message) { $('error').textContent = message; setVisible('error', true); }
function fmt(value) { return typeof value === 'number' ? value.toLocaleString('en-US', {maximumFractionDigits: 4}) : String(value ?? '—'); }
function previewScale(rows) {
  const values = rows.map(row => row.predicted);
  if (!values.every(Number.isFinite) || !rows.every(row => row.output_unit === rows[0].output_unit)) return null;
  // Normalize first so even opposite-sign extremes have a finite span.
  const low = Math.min(0, ...values), high = Math.max(0, ...values);
  const peak = Math.max(-low, high);
  if (!peak) return () => 50;
  const start = low / peak, span = high / peak - start;
  return value => 100 * ((value / peak - start) / span);
}
function predictionBar(value, position) {
  const zero = position(0), end = position(value);
  const track = document.createElement('span');
  track.className = 'prediction-track';
  track.setAttribute('aria-hidden', 'true'); // The adjacent cell text gives the signed value.
  const bar = document.createElement('span');
  bar.className = value < 0 ? 'prediction-bar negative' : 'prediction-bar';
  bar.style.left = Math.min(zero, end) + '%';
  bar.style.width = Math.abs(end - zero) + '%';
  const axis = document.createElement('span');
  axis.className = 'prediction-zero';
  axis.style.left = zero + '%';
  track.append(bar, axis);
  return track;
}
function render(result) {
  lastResult = result;
  setVisible('empty-result', false); setVisible('result-content', true);
  const row = result.rows[0]; $('result-badge').textContent = 'COMPLETE';
  $('result-label').textContent = `${row.model} / ${row.group || 'RC BASE 5'} / ${row.target}`;
  $('prediction-number').textContent = fmt(row.predicted); $('prediction-unit').textContent = row.output_unit;
  $('preview-label').textContent = result.count > 1 ? `Showing the first of ${result.count} predictions.` : 'Prediction for one specimen';
  $('details').replaceChildren();
  const details = [['Source mode', row.source_mode === 'manual' ? 'Manual override' : row.source_mode === 'not_used' ? 'Unused (TO)' : 'Automatic (fixed RC model)']];
  if (row.source_pred != null) details.push(['Source value used', `${fmt(row.source_pred)} ${row.output_unit}`]);
  if (row.source_pred_auto != null) details.push(['Automatic RC prediction', `${fmt(row.source_pred_auto)} ${row.output_unit}`]);
  if (row.RI != null) details.push(['Calculated RI', fmt(row.RI)]);
  for (const prop of ['fsp_MPa', 'fr_MPa']) if (row[prop + '_origin'] && row[prop + '_origin'] !== 'not_used') details.push([prop, `${fmt(row[prop])} MPa · ${row[prop + '_origin']}`]);
  details.push(['Input ranges', row.outside_marginal_training_range || 'All within range individually']);
  for (const [title, value] of details) { const div = document.createElement('div'), dt = document.createElement('dt'), dd = document.createElement('dd'); dt.textContent = title; dd.textContent = value; div.append(dt, dd); $('details').append(div); }
  $('warnings').replaceChildren();
  for (const message of result.warnings) { const p = document.createElement('p'); p.className = 'notice'; p.textContent = message; $('warnings').append(p); }
  const showBatch = inputMode === 'batch' || result.count > 1;
  setVisible('batch-result', showBatch);
  if (showBatch) {
    const position = previewScale(result.rows);
    const columns = ['Record_ID','b_mm','d_mm','predicted','output_unit','source_pred','source_mode','outside_marginal_training_range'].filter(c => c in row);
    $('table-head').replaceChildren(); $('table-body').replaceChildren();
    const tr = document.createElement('tr');
    for (const c of columns) {
      const th = document.createElement('th');
      th.scope = 'col'; th.textContent = c; tr.append(th);
    }
    $('table-head').append(tr);
    for (const record of result.rows) {
      const line = document.createElement('tr');
      for (const c of columns) {
        const td = document.createElement('td');
        if (c === 'predicted' && position) {
          td.append(predictionBar(record.predicted, position));
          td.title = `${record.predicted} ${record.output_unit}`;
        }
        td.append(document.createTextNode(fmt(record[c])));
        line.append(td);
      }
      $('table-body').append(line);
    }
    const note = position ? ` Bars share one scale in ${row.output_unit} across the preview. The vertical line marks zero.` : '';
    const count = result.count === 1 ? 'Showing the only row in the CSV.'
      : `Showing ${result.preview_count} of ${result.count} rows. The CSV includes all rows.`;
    $('table-count').textContent = count + note;
    const scroll = document.querySelector('.table-scroll');
    scroll.tabIndex = 0;
    scroll.setAttribute('role', 'region');
    scroll.setAttribute('aria-label', 'Batch predictions');
    scroll.setAttribute('aria-describedby', 'table-count');
  }
}
$('prediction-form').addEventListener('submit', async event => {
  event.preventDefault(); if (busy) return;
  if (!assetsReady) { showError('Check that the selected model is in the model folder.'); return; }
  invalidate(); const requestRevision = revision; busy = true;
  $('predict-button').disabled = true; $('predict-button').textContent = 'Calculating…';
  const options = {mode, target: $('target').value};
  if (mode === 'sfrc') Object.assign(options, {family: $('family').value, variant: $('variant').value, group: $('group').value, source_mode: manual() ? 'manual' : 'auto'});
  let payload = {options};
  if (inputMode === 'batch') payload.csv = $('csv-text').value;
  else {
    const row = {};
    for (const [name] of fields) if (!$(name).disabled && $(name).value !== '') row[name] = $(name).value;
    if (manual()) {row.source_pred = $('source-value').value; row.source_unit = unit();}
    payload.rows = [row];
  }
  try {
    const {token} = await session;
    const response = await fetch('/api/predict', {method: 'POST', headers: {'Content-Type': 'application/json', 'X-Session-Token': token}, body: JSON.stringify(payload)});
    const result = await response.json();
    if (requestRevision !== revision) return;
    if (!response.ok) throw Error(result.error || 'Prediction failed.');
    render(result);
  } catch (e) { if (requestRevision === revision) showError(e.message); }
  finally { busy = false; showAvailability(); }
});
refresh();
