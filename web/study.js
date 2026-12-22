'use strict';
(() => {
  const $ = id => document.getElementById(id);
  const form = $('form');
  const fields = ['b_mm','d_mm','a_over_d','fc_MPa','rho_pct','Vf_pct','AR','fsp_MPa','fr_MPa'];
  const targets = {
    Vu_kN: {name: 'Shear capacity', symbol: 'Vᵤ', unit: 'kN', digits: 2, study: 'ET'},
    tau_u_MPa: {name: 'Nominal shear strength', symbol: 'τᵤ', unit: 'MPa', digits: 3, study: 'GBT'}
  };
  const group = () => form.elements.namedItem('group').value;
  const label = value => value === 'Group1' ? 'Group 1' : 'Group 2';
  const response = () => targets[$('target').value];
  const config = () => ({
    mode: 'sfrc', group: group(), target: $('target').value,
    family: $('family').value, variant: $('variant').value,
    source_mode: $('variant').value === 'HTL' ? $('source-mode').value : 'auto'
  });
  let session = null, loading = false, busy = false, revision = 0, result = null;
  const set = (id, value) => { $(id).textContent = value; };
  function available() {
    const selection = config();
    return session?.deployments.some(row =>
      ['target','family','variant','group'].every(key => row[key] === selection[key])) || false;
  }
  function updateButtons() {
    $('load').disabled = loading || busy;
    $('browse').disabled = loading || busy;
    $('predict').disabled = loading || busy || !available();
    $('download').hidden = !result;
  }
  function updateIndex() {
    const vf = $('Vf_pct').valueAsNumber;
    const ar = $('AR').valueAsNumber;
    const ri = vf / 100 * ar;
    set('ri', Number.isFinite(ri) && vf >= 0 && vf <= 100 && ar > 0 ? ri.toFixed(2) : '—');
  }
  // The stored example is display-only. It is never a prediction response or CSV.
  function showExample(options, target, family) {
    const example = session?.example;
    const saved = example?.outputs;
    $('restore-example').hidden = true;
    if (loading || session?.deployments.length || !saved || !example.inputs || !example.options ||
        !example.training_rows ||
        !Number.isFinite(saved.source_pred) || !Number.isFinite(saved.predicted)) return;
    const matches = Object.keys(options).every(k => options[k] === example.options[k]) &&
      fields.every(id => $(id).valueAsNumber === example.inputs[id]) &&
      saved.source_family === family && saved.output_unit === target.unit &&
      saved.model === options.variant + '-' + options.family;
    $('restore-example').hidden = matches;
    if (!matches) return;
    set('rc-value', saved.source_pred.toFixed(target.digits));
    set('prediction', saved.predicted.toFixed(target.digits));
    const counts = example.training_rows;
    set('load-status', 'Example fit · ' + counts.rc + ' RC beams · ' + counts.sfrc + ' SFRC beams');
    set('status', 'Precomputed example · Load trained models to predict another beam.');
  }
  function refresh() {
    revision++;
    result = null;
    const o = config(), t = response(), g = label(o.group);
    const htl = o.variant === 'HTL', manual = htl && o.source_mode === 'manual';
    const hasStrengths = o.group === 'Group2';
    if (!htl) $('source-mode').value = 'auto';
    $('source-mode').disabled = !htl;
    $('source-control').hidden = !htl;
    $('source-panel').hidden = !htl;
    $('manual-control').hidden = !manual;
    $('source-value').disabled = !manual;
    $('source-value').required = manual;
    set('manual-unit', t.unit);
    document.querySelectorAll('.tensile').forEach(el => { el.hidden = !hasStrengths; });
    for (const field of ['fsp_MPa','fr_MPa']) $(field).disabled = !hasStrengths;
    set('group-note', g + (hasStrengths ? ': RC + fiber + tensile inputs' : ': RC + fiber inputs'));
    set('group-title', g + ' input features');
    set('target-heading', 'SFRC target model · ' + g + ' · ' + o.variant + '-' + o.family);
    set('target-name', o.variant + '-' + o.family);
    const source = session?.source_families?.[o.target];
    const family = source || t.study;
    set('source-family', family);
    set('auto-label', 'Automatic · Fixed RC model (' + family + ')');
    set('source-heading', manual ? 'RC source prediction — Manual override' : 'RC source prediction — Automatic');
    set('source-label', (manual ? 'Manual RC input' : 'RC ' + t.name.toLowerCase()) + ', ' + t.symbol + ' (' + t.unit + ')');
    set('response-label', 'SFRC ' + t.name.toLowerCase() + ', ' + t.symbol + ' (' + t.unit + ')');
    set('predict-text', 'Predict ' + t.symbol);
    set('footer-summary', g + ' · ' + t.name);
    set('rc-value', '—');
    set('prediction', '—');
    updateIndex();
    const ready = available();
    const some = !!session?.deployments.length;
    $('run-name').value = some ? session.run_name : '';
    set('load-status', loading ? 'Checking models…' : ready ? 'Model available' :
      some ? 'Selected model unavailable' : 'No models loaded');
    set('status', loading ? 'Checking the active run…' :
      ready ? (manual ? 'Manual override changes the study conditions.' : 'Ready to predict.') :
      some ? 'Choose an available configuration using Browse.' : 'Load models to run the prediction.');
    showExample(o, t, family);
    updateButtons();
  }
  async function load(manualReload = false) {
    if (busy || loading) return;
    loading = true;
    session = null;
    refresh();
    let problem = '';
    try {
      const r = await fetch('/api/session', {cache:'no-store'});
      if (!r.ok) throw Error('Model inventory unavailable.');
      const data = await r.json();
      if (!Array.isArray(data.deployments) || !data.token) throw Error('Model inventory incomplete.');
      session = data;
    } catch (error) {
      problem = 'Could not read the model folder. Check the local server and try again.';
    } finally {
      loading = false;
      refresh();
      if (problem) {
        set('status', problem);
      } else if (manualReload && !session.deployments.length) {
        set('status', 'No SFRC models found. Choose Browse for instructions on opening a trained run.');
      }
    }
  }
  function dialog(title, lines) {
    set('dialog-title', title);
    const body = $('dialog-body');
    body.replaceChildren();
    for (const line of lines) {
      const p = document.createElement('p');
      p.textContent = line;
      body.append(p);
    }
    $('dialog').showModal();
    return body;
  }
  $('guide').addEventListener('click', () => dialog('Input guide', [
    'The starting values describe an example beam. With no model folder selected, the two example capacities were calculated in advance. Changing the inputs or model clears them. Choose Restore example to return to the original beam.',
    'For a new prediction, open a trained run, enter the specimen measurements and select Predict. Only results from a trained run can be downloaded.',
    'Enter width and effective depth in mm, compressive strength in MPa, and a shear span ratio of at least 2.0.',
    'Enter reinforcement and fiber contents as percentages. For example, 1.0 means 1%. The reinforcing index uses the fractional volume.',
    'Group 1 excludes tensile strengths. Group 2 accepts both strengths in MPa and estimates missing entries. Clear a field to request estimation.',
    'HTL uses the locked RC model for the selected response. Before any models are loaded, ET and GBT indicate the study choices. The source selected in a trained run can differ.',
    'TO omits the RC prediction. A manual override is for sensitivity checks only. The full workspace under Run supports batch and RC-only predictions.',
    'The outputs are research estimates. They do not establish compliance with a design standard.'
  ]));
  $('browse').addEventListener('click', () => {
    const models = session?.deployments || [];
    const body = dialog('Available models', models.length ?
      ['Select a configuration from ' + session.run_name + '.'] :
      ['No SFRC models are available. Start the local server with a trusted run folder, for example python app.py --study --run runs/demo after fitting the demo models.']);
    for (const model of models) {
      const b = document.createElement('button');
      b.type = 'button';
      b.textContent = [label(model.group), model.variant + '-' + model.family, targets[model.target].name].join(' · ');
      b.addEventListener('click', () => {
        form.elements.namedItem('group').value = model.group;
        for (const k of ['variant','family','target']) $(k).value = model[k];
        $('source-mode').value = 'auto';
        $('source-value').value = '';
        $('dialog').close();
        refresh();
      });
      body.append(b);
    }
  });
  $('load').addEventListener('click', () => load(true));
  $('restore-example').addEventListener('click', () => {
    form.reset();
    refresh();
  });
  form.addEventListener('input', refresh);
  form.addEventListener('change', event => {
    if (event.target === $('target')) $('source-value').value = '';
    refresh();
  });
  form.addEventListener('submit', async event => {
    event.preventDefault();
    if (!available() || busy || loading || !form.reportValidity()) return;
    const version = revision, options = config(), t = response(), row = {};
    for (const id of fields) {
      const el = $(id);
      if (!el.disabled && el.value !== '') row[id] = el.value;
    }
    if (options.source_mode === 'manual') {
      row.source_pred = $('source-value').value;
      row.source_unit = t.unit;
    }
    result = null;
    busy = true;
    updateButtons();
    set('prediction','—');
    set('rc-value','—');
    set('status', 'Calculating…');
    try {
      const r = await fetch('/api/predict', {
        method:'POST',
        headers:{'Content-Type':'application/json','X-Session-Token':session.token},
        body:JSON.stringify({options,rows:[row]})
      });
      const data = await r.json();
      if (revision !== version) return;
      if (!r.ok) throw Error(data.error || 'Prediction failed.');
      const record = data.rows?.[0];
      if (!record || record.output_unit !== t.unit || !Number.isFinite(record.predicted) ||
          (options.variant === 'HTL' && !Number.isFinite(record.source_pred))) {
        throw Error('The model did not return a valid result for this response.');
      }
      set('prediction',record.predicted.toFixed(t.digits));
      if (options.variant === 'HTL') {
        set('source-family',record.source_family);
        set('rc-value',record.source_pred.toFixed(t.digits));
      }
      result = data;
      set('status', ['Prediction complete.', ...(data.warnings || [])].join(' '));
    } catch (error) {
      if (revision === version) set('status',error.message);
    } finally {
      busy = false;
      updateButtons();
    }
  });
  $('download').addEventListener('click', () => {
    if (!result) return;
    const anchor = document.createElement('a');
    const href = URL.createObjectURL(new Blob([result.csv],{type:'text/csv;charset=utf-8'}));
    anchor.href = href;
    anchor.download = 'SFRC_prediction.csv';
    document.body.append(anchor);
    anchor.click();
    anchor.remove();
    setTimeout(() => URL.revokeObjectURL(href), 1000);
  });
  load();
})();
