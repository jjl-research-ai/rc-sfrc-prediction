'use strict';
const $ = id => document.getElementById(id);
const fields = [
  ['b_mm', '단면 폭 b', 'mm', 150, 'base'],
  ['d_mm', '유효 깊이 d', 'mm', 250, 'base'],
  ['a_over_d', '전단경간비 a/d', '—', 3, 'base'],
  ['fc_MPa', '압축강도 fc', 'MPa', 40, 'base'],
  ['rho_pct', '철근비 ρ', '%', 2, 'base'],
  ['Vf_pct', '섬유 체적비 Vf', '%', 1, 'fiber'],
  ['AR', '섬유 형상비 AR', 'Lf/Df', 60, 'fiber'],
  ['fsp_MPa', '쪼갬인장강도 fsp', 'MPa · 선택', '', 'tensile'],
  ['fr_MPa', '휨인장강도 fr', 'MPa · 선택', '', 'tensile']
];
let assetsReady = false;
let mode = 'sfrc', inputMode = 'single', revision = 0, lastResult = null, busy = false;
let session = fetch('/api/session').then(r => { if (!r.ok) throw Error('서버에 연결할 수 없습니다.'); return r.json(); });
// Keep a failed initial connection handled until the user submits.
session.then(data => {
  assetsReady = data.assets_ready === true;
  setVisible('asset-note', !assetsReady);
  $('predict-button').disabled = !assetsReady;
  $('predict-button').textContent = assetsReady ? '예측 실행 →' : '예측 불가 · 모델 미포함';
  $('result-badge').textContent = assetsReady ? 'READY' : 'CODE ONLY';
  $('empty-heading').textContent = assetsReady ? '계산 결과를 기다리고 있어요' : '예측 모델이 필요합니다';
  $('empty-description').textContent = assetsReady ? '입력값을 채우고 예측을 실행하세요. source 값과 인장강도 보완 내역도 함께 확인할 수 있습니다.' : '현재는 입력 화면만 확인할 수 있습니다. 데이터와 학습 모델은 포함되어 있지 않습니다.';
  refresh();
}).catch(() => {
  $('predict-button').disabled = true;
  $('predict-button').textContent = '서버 연결 불가';
});
for (const [name, title, unit, example, kind] of fields) {
  const label = document.createElement('label'); label.dataset.kind = kind;
  label.append(document.createTextNode(title));
  const badge = document.createElement('span'); badge.textContent = unit; label.append(badge);
  const input = document.createElement('input'); input.id = name; input.type = 'number'; input.step = 'any';
  input.placeholder = example === '' ? '미입력 시 고정식' : `예: ${example}`;
  label.append(input); $('fields').append(label);
}
function unit() { return $('target').value === 'Vu_kN' ? 'kN' : 'MPa'; }
function manual() { return mode === 'sfrc' && $('variant').value === 'HTL' && $('source-mode').value === 'manual'; }
function setVisible(id, show) { $(id).classList.toggle('hidden', !show); }
function active(button, value) { $(button).classList.toggle('active', value); $(button).setAttribute('aria-pressed', String(value)); }
function invalidate() {
  revision++; lastResult = null;
  setVisible('result-content', false); setVisible('empty-result', true); setVisible('batch-result', false);
  setVisible('error', false); $('result-badge').textContent = assetsReady ? 'READY' : 'CODE ONLY';
}
function refresh() {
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
  document.querySelector('.manual-field').classList.toggle('hidden', !manual());
  $('source-value').required = manual() && inputMode === 'single';
  $('source-value').disabled = !manual() || inputMode === 'batch';
  $('source-unit').textContent = unit();
  $('scope-pill').textContent = !assetsReady ? 'SOURCE CODE ONLY' : (sfrc ? '저장된 SFRC 모델' : '고정 RC source 모델');
  const family = $('target').value === 'Vu_kN' ? 'ET' : 'GBT';
  $('source-description').textContent = sfrc && $('variant').value === 'TO'
    ? 'TO는 RC source prediction을 사용하지 않습니다.'
    : `선택 응답의 고정 RC source는 ${family}입니다. ${sfrc ? 'Target learner와 별개로 유지됩니다.' : 'RC 공통 입력 5개로 직접 예측합니다.'}`;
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
    if (file.size > 2 * 1024 * 1024) throw Error('CSV 파일은 2 MiB 이하여야 합니다.');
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
$('template').addEventListener('click', () => {
  const selected = fields.filter(([, , , , kind]) => kind === 'base' || (mode === 'sfrc' && (kind === 'fiber' || $('group').value === 'Group2')));
  const names = selected.map(f => f[0]), values = selected.map(f => f[3]);
  if (manual()) {names.push('source_pred', 'source_unit'); values.push(unit() === 'kN' ? 70 : 1.8, unit());}
  download(names.join(',') + '\n' + values.join(',') + '\n', `${mode}_${manual() ? 'manual' : 'auto'}_${$('target').value}_example.csv`);
});
$('download').addEventListener('click', () => { if (lastResult) download(lastResult.csv, `predictions_${mode}_${$('target').value}.csv`); });
function showError(message) { $('error').textContent = message; setVisible('error', true); }
function fmt(value) { return typeof value === 'number' ? value.toLocaleString('en-US', {maximumFractionDigits: 4}) : String(value ?? '—'); }
function render(result) {
  lastResult = result;
  setVisible('empty-result', false); setVisible('result-content', true);
  const row = result.rows[0]; $('result-badge').textContent = 'COMPLETE';
  $('result-label').textContent = `${row.model} / ${row.group || 'RC BASE 5'} / ${row.target}`;
  $('prediction-number').textContent = fmt(row.predicted); $('prediction-unit').textContent = row.output_unit;
  $('preview-label').textContent = result.count > 1 ? `${result.count}행 계산 완료 · 위 값은 첫 번째 행` : '입력한 1개 시험체의 예측값';
  $('details').replaceChildren();
  const details = [['Source 방식', row.source_mode === 'manual' ? '수동 입력 (실험)' : row.source_mode === 'not_used' ? '미사용 (TO)' : '고정 모델 자동 계산']];
  if (row.source_pred != null) details.push(['사용한 source', `${fmt(row.source_pred)} ${row.output_unit}`]);
  if (row.source_pred_auto != null) details.push(['자동 source 기준값', `${fmt(row.source_pred_auto)} ${row.output_unit}`]);
  if (row.RI != null) details.push(['계산된 RI', fmt(row.RI)]);
  for (const prop of ['fsp_MPa', 'fr_MPa']) if (row[prop + '_origin'] && row[prop + '_origin'] !== 'not_used') details.push([prop, `${fmt(row[prop])} MPa · ${row[prop + '_origin']}`]);
  details.push(['개별 입력 범위', row.outside_marginal_training_range || '범위 안 (조합 적합성 별도)']);
  for (const [title, value] of details) { const div = document.createElement('div'), dt = document.createElement('dt'), dd = document.createElement('dd'); dt.textContent = title; dd.textContent = value; div.append(dt, dd); $('details').append(div); }
  $('warnings').replaceChildren();
  for (const message of result.warnings) { const p = document.createElement('p'); p.className = 'notice'; p.textContent = message; $('warnings').append(p); }
  setVisible('batch-result', result.count > 1);
  if (result.count > 1) {
    const columns = ['Record_ID','b_mm','d_mm','predicted','output_unit','source_pred','source_mode','outside_marginal_training_range'].filter(c => c in row);
    $('table-head').replaceChildren(); $('table-body').replaceChildren();
    const tr = document.createElement('tr');
    for (const c of columns) {const th = document.createElement('th'); th.textContent = c; tr.append(th);} $('table-head').append(tr);
    for (const record of result.rows) {const tr = document.createElement('tr'); for (const c of columns) {const td = document.createElement('td'); td.textContent = fmt(record[c]); tr.append(td);} $('table-body').append(tr);}
    $('table-count').textContent = `${result.count}행 중 ${result.preview_count}행 미리보기 · CSV에는 전체 행 저장`;
  }
}
$('prediction-form').addEventListener('submit', async event => {
  event.preventDefault(); if (busy) return;
  if (!assetsReady) { showError('현재 공개본에는 데이터와 학습 모델이 없어 예측을 실행할 수 없습니다.'); return; }
  invalidate(); const requestRevision = revision; busy = true;
  $('predict-button').disabled = true; $('predict-button').textContent = '계산 중…';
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
    if (!response.ok) throw Error(result.error || '예측에 실패했습니다.');
    render(result);
  } catch (e) { if (requestRevision === revision) showError(e.message); }
  finally { busy = false; $('predict-button').disabled = !assetsReady; $('predict-button').textContent = assetsReady ? '예측 실행 →' : '예측 불가 · 모델 미포함'; }
});
refresh();
