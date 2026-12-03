// PhosKinTime app: plain JavaScript, no build step (as TFOpt's and KinOpt's apps). Every request carries the
// session token.
'use strict';

const TOKEN = new URLSearchParams(location.search).get('token') || '';
const STEPS = ['project', 'setup', 'validation', 'run', 'results', 'explorer'];
const LABELS = {
  default_model: 'Model family', fit_engine: 'Fit engine', n_starts: 'Multistart starts', cores: 'Cores',
  seed: 'Seed', profile_likelihood: 'Profile likelihood', tf_data_drive_measurement: 'Data driving TFs without sites',
  observation_model: 'Observation model',
};
const TABLES = [['parameters', 'Parameters and labels'], ['multistart', 'Multistart'], ['missing', 'Not in this run']];

const state = { step: 'project', meta: null, project: null, info: null, settings: {}, run: null, runState: null,
  results: null, table: 'parameters', timer: null, analysis: null, analysisTimer: null };

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

function el(tag, attrs = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') e.className = v;
    else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else if (v !== null && v !== undefined && v !== false) e.setAttribute(k, v === true ? '' : v);
  }
  for (const c of children.flat()) e.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return e;
}

async function api(path, { method = 'GET', body = null, raw = null } = {}) {
  const headers = { 'X-PhosKinTime-Token': TOKEN };
  let payload = null;
  if (raw !== null) payload = raw;
  else if (body !== null) { headers['Content-Type'] = 'application/json'; payload = JSON.stringify(body); }
  const r = await fetch(path, { method, headers, body: payload });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error || `${r.status} ${r.statusText}`);
  return data;
}

const qs = (o) => Object.entries(o).map(([k, v]) => `${k}=${encodeURIComponent(v ?? '')}`).join('&');

function msg(target, kind, text) {
  $(target).replaceChildren(text ? el('div', { class: `msg ${kind}`, role: kind === 'error' ? 'alert' : 'status' }, text) : '');
}

function fmt(v) {
  if (v === null || v === undefined) return '–';
  if (typeof v === 'number') {
    if (Number.isInteger(v)) return String(v);
    const a = Math.abs(v);
    return a !== 0 && (a < 1e-3 || a >= 1e6) ? v.toExponential(4) : v.toPrecision(6).replace(/\.?0+$/, '');
  }
  if (typeof v === 'boolean') return v ? 'yes' : 'no';
  return String(v);
}

function table(columns, rows, total) {
  const head = el('tr', {}, columns.map((c) => el('th', { scope: 'col' }, c)));
  const body = rows.map((r) => el('tr', {}, r.map((v) => el('td', {
    class: v === null ? 'null' : typeof v === 'number' ? 'num' : '' }, fmt(v)))));
  const more = total !== undefined && total > rows.length ? el('p', { class: 'hint' }, `first ${rows.length} of ${total} rows`) : '';
  return el('div', {}, el('div', { class: 'tbl-wrap' }, el('table', { class: 'data' }, el('thead', {}, head),
    el('tbody', {}, body))), more);
}

function stats(target, pairs) {
  $(target).replaceChildren(...pairs.map(([k, v]) => el('div', { class: 'stat' }, el('div', { class: 'k' }, k),
    el('div', { class: 'v' }, typeof v === 'string' ? v : fmt(v)))));
}

function badge(s) { return el('span', { class: `badge ${String(s || 'unknown').replace(/ /g, '-')}` }, s || 'unknown'); }

// ------------------------------------------------------------------------------------------------ steps

function reachable(step) {
  switch (step) {
    case 'project': return true;
    case 'setup': case 'validation': case 'run': case 'results': return state.project !== null;
    case 'explorer': return state.project !== null && state.run !== null;
    default: return false;
  }
}

function go(step) {
  if (!reachable(step)) return;
  state.step = step;
  for (const s of $$('[data-panel]')) s.hidden = s.dataset.panel !== step;
  renderSteps();
  if (step === 'project') loadProjects();
  if (step === 'setup') loadProject();
  if (step === 'run') pollRun();
  if (step === 'results') loadRuns();
  if (step === 'explorer') window.explorer?.show(state);
}

function renderSteps() {
  for (const b of $$('#steps button')) {
    const s = b.dataset.step;
    b.disabled = !reachable(s);
    b.classList.toggle('current', s === state.step);
    if (s === state.step) b.setAttribute('aria-current', 'step'); else b.removeAttribute('aria-current');
  }
  $('#project-chip').replaceChildren(state.project ? el('span', { class: 'badge running' }, state.project) : '');
}

// ---------------------------------------------------------------------------------------------- project

async function loadProjects() {
  try {
    const s = await api('/api/state');
    state.meta = s;
    $('#workspace').textContent = s.workspace;
    $('#no-projects').hidden = s.projects.length > 0;
    $('#projects').replaceChildren(...s.projects.map((p) => el('button', {
      type: 'button', class: p.project === state.project ? 'current' : '', onclick: () => choose(p.project) },
    el('span', {}, p.project), el('span', { class: 'hint' }, `${p.runs} run${p.runs === 1 ? '' : 's'}`))));
  } catch (e) { msg('#project-msg', 'error', e.message); }
}

function choose(project) {
  state.project = project;
  state.info = null; state.run = null; state.runState = null; state.results = null;
  msg('#project-msg', '', '');
  go('setup');
}

async function create(example) {
  const name = $('#new-name').value.trim();
  try {
    await api('/api/project', { method: 'POST', body: { project: name, example } });
    choose(name);
  } catch (e) { msg('#project-msg', 'error', e.message); }
}

// ---------------------------------------------------------------------------------------- inputs/settings

async function loadProject() {
  try {
    const info = await api(`/api/project?${qs({ project: state.project })}`);
    applyProject(info);
    const c = await api(`/api/config?${qs({ project: state.project })}`);
    $('#config-text').textContent = c.text;
  } catch (e) { msg('#setup-msg', 'error', e.message); }
}

function applyProject(info) {
  state.info = info;
  state.settings = structuredClone(info.settings);
  renderInputs();
  renderSettings();
}

function renderInputs() {
  const rows = Object.entries(state.info.inputs).map(([role, i]) => {
    const meta = state.meta.inputs[role];
    const file = el('input', { type: 'file', accept: meta.suffix, 'aria-label': `upload ${role}` });
    file.addEventListener('change', () => upload(role, file));
    const path = el('input', { type: 'text', placeholder: `path in the workspace (${meta.suffix})`, 'aria-label': `${role} path` });
    const set = el('button', { type: 'button', onclick: () => setInput(role, path.value.trim()) }, 'Set');
    const status = i.path ? (i.exists ? badge('ok') : el('span', { class: 'badge error' }, 'missing'))
      : el('span', { class: `badge ${i.required ? 'error' : 'warning'}` }, i.required ? 'required' : 'not set');
    const clear = !i.required && i.path ? el('button', { type: 'button', class: 'ghost', onclick: () => setInput(role, '') }, 'Clear') : '';
    return el('div', { class: 'input-row' },
      el('div', {}, el('strong', {}, role), el('div', { class: 'hint' }, i.label)),
      el('div', {}, status, ' ', el('code', { class: 'path' }, i.path || '—')),
      el('div', { class: 'ctl' }, file, path, set, clear));
  });
  $('#inputs').replaceChildren(...rows);
}

async function upload(role, input) {
  const file = input.files[0];
  if (!file) return;
  msg('#setup-msg', '', `uploading ${file.name} …`);
  try {
    const info = await api(`/api/upload?${qs({ project: state.project, role, filename: file.name })}`, { method: 'POST', raw: file });
    applyProject(info);
    msg('#setup-msg', 'ok', `${role}: ${file.name} stored in the project's data/ folder.`);
    loadConfigText();
  } catch (e) { msg('#setup-msg', 'error', `${role}: ${e.message}`); }
}

async function setInput(role, path) {
  try {
    const info = await api('/api/project/input', { method: 'POST', body: { project: state.project, role, path } });
    applyProject(info);
    msg('#setup-msg', 'ok', path ? `${role} set to ${path}.` : `${role} cleared.`);
    loadConfigText();
  } catch (e) { msg('#setup-msg', 'error', `${role}: ${e.message}`); }
}

async function loadConfigText() {
  try { $('#config-text').textContent = (await api(`/api/config?${qs({ project: state.project })}`)).text; } catch (e) { /* shown elsewhere */ }
}

function field(spec) {
  const name = spec.key;
  const value = state.settings[name];
  let input;
  if (spec.kind === 'choice') {
    input = el('select', { name }, spec.choices.map((c) => el('option', { value: c, selected: c === value }, c)));
  } else if (spec.kind === 'bool') {
    input = el('select', { name }, el('option', { value: 'true', selected: value === true }, 'yes'),
      el('option', { value: 'false', selected: value !== true }, 'no'));
  } else {
    input = el('input', { name, type: 'number', value, step: spec.kind === 'int' ? '1' : 'any',
      min: spec.low ?? null, max: spec.high ?? null });
  }
  input.addEventListener('change', () => {
    const raw = input.value;
    if (spec.kind === 'bool') state.settings[name] = raw === 'true';
    else if (spec.kind === 'int' || spec.kind === 'float') state.settings[name] = Number(raw);
    else state.settings[name] = raw;
  });
  return el('label', {}, el('span', {}, LABELS[name] || name), input, el('span', { class: 'hint' }, spec.help || ''));
}

function renderSettings() {
  const schema = state.meta.schema;
  $('#basic').replaceChildren(...schema.filter((s) => s.main).map(field));
  $('#advanced').replaceChildren(...schema.filter((s) => !s.main).map(field));
}

function changedSettings() {
  const out = {};
  for (const [k, v] of Object.entries(state.settings)) {
    if (JSON.stringify(v) !== JSON.stringify(state.info.settings[k])) out[k] = v;
  }
  return out;
}

async function save() {
  const settings = changedSettings();
  if (!Object.keys(settings).length) { msg('#setup-msg', 'ok', 'Nothing changed.'); return; }
  try {
    const info = await api('/api/settings', { method: 'POST', body: { project: state.project, settings } });
    applyProject(info);
    msg('#setup-msg', 'ok', `Saved to config.toml: ${Object.keys(settings).join(', ')}.`);
    loadConfigText();
  } catch (e) { msg('#setup-msg', 'error', e.message); }
}

// ------------------------------------------------------------------------------------------- validation

async function validate() {
  msg('#validation-msg', '', '');
  for (const id of ['#errors-card', '#warnings-card', '#counts-card']) $(id).hidden = true;
  $('#validate').disabled = true;
  $('#validate-busy').textContent = 'checking …';
  try {
    const r = await api('/api/validate', { method: 'POST', body: { project: state.project } });
    $('#errors').replaceChildren(...r.errors.map((x) => el('li', {}, x)));
    $('#errors-card').hidden = !r.errors.length;
    $('#warnings').replaceChildren(...r.warnings.map((x) => el('li', {}, x)));
    $('#warnings-card').hidden = !r.warnings.length;
    const counts = Object.entries(r.counts || {});
    $('#counts').replaceChildren(table(['Item', 'Value'], counts.map(([k, v]) => [k, typeof v === 'object' && v !== null ? JSON.stringify(v) : v])));
    $('#counts-card').hidden = !counts.length;
    if (r.ok) msg('#validation-msg', 'ok', 'A run can build its network from these inputs (warnings are listed below).');
    else msg('#validation-msg', 'error', 'Fix the errors below (inputs or settings) and check again.');
  } catch (e) { msg('#validation-msg', 'error', e.message); }
  $('#validate').disabled = false;
  $('#validate-busy').textContent = '';
}

// -------------------------------------------------------------------------------------------------- run

async function start() {
  msg('#run-msg', '', '');
  try {
    const s = await api('/api/run', { method: 'POST', body: { project: state.project, name: $('#run-name').value.trim() } });
    state.run = s.run;
    state.results = null;
    showRun(s);
    pollRun();
  } catch (e) { msg('#run-msg', 'error', e.message); }
}

function showRun(s) {
  state.runState = s.state;
  $('#run-state').replaceWith(Object.assign(badge(s.state), { id: 'run-state' }));
  $('#run-chip').replaceChildren(badge(`${s.run}: ${s.state}`));
  $('#run-chip').firstChild.className = `badge ${s.state}`;
  $('#run-text').textContent = `runs/${s.run}/` + (s.started ? ` · started ${s.started}` : '') +
    (s.finished ? ` · ended ${s.finished}` : '') + (s.exit_code !== null && s.exit_code !== undefined ? ` · exit code ${s.exit_code}` : '');
  const log = $('#log');
  const atEnd = log.scrollTop + log.clientHeight >= log.scrollHeight - 4;
  log.textContent = (s.log || []).join('\n');
  if (atEnd) log.scrollTop = log.scrollHeight;
  $('#stop').disabled = s.state !== 'running';
  $('#start').disabled = s.state === 'running';
  $('#to-results').disabled = s.state !== 'finished';
  if (s.state === 'failed') msg('#run-msg', 'error', `The run failed (exit code ${s.exit_code}); see the log.`);
  else if (s.state === 'stopped') msg('#run-msg', 'warning', 'The run was stopped.');
  else if (s.state === 'finished') msg('#run-msg', 'ok', 'The run finished.');
}

async function pollRun() {
  clearTimeout(state.timer);
  if (!state.run && state.project) {  // a run started earlier (page reloaded): show it while it runs
    try {
      const r = await api(`/api/runs?${qs({ project: state.project })}`);
      const running = r.runs.find((x) => x.state === 'running');
      if (running) state.run = running.run;
    } catch (e) { /* shown below */ }
  }
  if (!state.run || state.step !== 'run') return;
  try {
    const s = await api(`/api/job?${qs({ project: state.project, run: state.run, lines: 400 })}`);
    showRun(s);
    if (s.state === 'running') state.timer = setTimeout(pollRun, 1500);
  } catch (e) {
    msg('#run-msg', 'error', e.message);
    state.timer = setTimeout(pollRun, 4000);
  }
}

async function stopRun() {
  $('#stop').disabled = true;
  try { showRun(await api('/api/stop', { method: 'POST', body: { project: state.project, run: state.run } })); } catch (e) { msg('#run-msg', 'error', e.message); }
}

// ---------------------------------------------------------------------------------------------- results

async function loadRuns() {
  try {
    const r = await api(`/api/runs?${qs({ project: state.project })}`);
    $('#no-runs').hidden = r.runs.length > 0;
    $('#runs').replaceChildren(...r.runs.map((x) => el('button', {
      type: 'button', class: x.run === state.run ? 'current' : '', onclick: () => { state.run = x.run; state.results = null; loadRuns(); } },
    el('span', {}, x.run), el('span', {}, badge(x.state), ' ', el('span', { class: 'hint' },
      x.objective === null ? '' : `objective ${fmt(x.objective)}`, x.bundle ? ' · bundle' : '')))));
    if (state.run && r.runs.some((x) => x.run === state.run)) loadResults();
    else $('#results-body').hidden = true;
    renderSteps();
  } catch (e) { msg('#results-msg', 'error', e.message); }
}

async function loadResults() {
  msg('#results-msg', '', '');
  if (!state.results || state.results.run !== state.run) {
    try {
      state.results = await api(`/api/results?${qs({ project: state.project, run: state.run })}`);
    } catch (e) {
      $('#results-body').hidden = true;
      msg('#results-msg', 'warning', e.message);
      return;
    }
  }
  const r = state.results;
  $('#results-body').hidden = false;
  const s = r.summary;
  const labels = Object.entries(s.labels || {}).map(([k, v]) => `${k}: ${v}`).join(' · ');
  stats('#summary', [
    ['Objective (scalar_objective.csv)', s.objective], ['Starts', s.starts], ['Converged', s.converged],
    ['Near converged', s.near_converged], ['Accepted', s.accepted], ['Model', s.model], ['Fit engine', s.fit_engine],
    ['Observation model', s.observation_model], ['Parameter labels', labels || '–'],
  ]);
  renderBundle(r.bundle);
  $('#tabs').replaceChildren(...TABLES.filter(([n]) => r.tables[n]).map(([n, label]) => el('button', {
    type: 'button', role: 'tab', 'aria-selected': n === state.table ? 'true' : 'false',
    onclick: () => { state.table = n; loadResults(); } }, label)));
  const t = r.tables[state.table];
  $('#table').replaceChildren(t ? table(t.columns, t.rows, t.total) : '');
  renderAnalyses(r.analyses);
  loadExperiments();
}

async function loadExperiments() {
  try {
    state.experiments = await api(`/api/experiments?${qs({ project: state.project, run: state.run })}`);
  } catch (e) { msg('#experiment-msg', 'error', e.message); return; }
  const x = state.experiments;
  $('#experiment-form').hidden = !x.available;
  if (!x.available) { msg('#experiment-msg', 'warning', x.reason); return; }
  const preset = $('#experiment-preset');
  const chosen = preset.value;
  preset.replaceChildren(...x.presets.map((p) => el('option', { value: p, selected: p === chosen }, p)));
  renderExperimentForm();
  $('#experiment-bundles').replaceChildren(...x.bundles.map((n) => el('li', {}, el('a', {
    href: `/api/experiment-bundle?${qs({ project: state.project, run: state.run, name: n, token: TOKEN })}`,
    download: true }, n))));
}

function renderExperimentForm() {
  const x = state.experiments;
  const p = $('#experiment-preset').value;
  const needs = { inhibit: 'kinases', knockout: 'kinases', dose_response: 'kinases', pulse: 'kinases', knockdown: 'genes' }[p];
  $('#experiment-target-box').hidden = !needs;
  if (needs) {
    const target = $('#experiment-target').value;
    $('#experiment-target').replaceChildren(...x[needs].map((n) => el('option', { value: n, selected: n === target }, n)));
  }
  $('#experiment-fraction-box').hidden = !['inhibit', 'knockdown'].includes(p);
  $('#experiment-toff-box').hidden = p !== 'pulse';
  $('#experiment-bands-box').hidden = !x.draws;
}

async function runExperiment() {
  $('#experiment-run').disabled = true;
  msg('#experiment-msg', '', 'running …');
  try {
    const p = $('#experiment-preset').value;
    const needsTarget = !$('#experiment-target-box').hidden;
    await api('/api/experiment', { method: 'POST', body: { project: state.project, run: state.run, preset: p,
      target: needsTarget ? $('#experiment-target').value : null, fraction: Number($('#experiment-fraction').value),
      t_off: Number($('#experiment-toff').value), bands: !$('#experiment-bands-box').hidden && $('#experiment-bands').checked } });
    await pollExperiment();
  } catch (e) { msg('#experiment-msg', 'error', e.message); $('#experiment-run').disabled = false; }
}

async function pollExperiment() {
  const s = await api(`/api/job?${qs({ project: state.project, run: state.run, name: 'experiment', lines: 20 })}`);
  if (s.state === 'running') { setTimeout(pollExperiment, 1000); return; }
  $('#experiment-run').disabled = false;
  msg('#experiment-msg', s.state === 'finished' ? 'ok' : 'error', (s.log || []).slice(-1)[0] || s.state);
  loadExperiments();
}

function renderBundle(name) {
  const dl = $('#download');
  if (name) {
    dl.href = `/api/bundle?${qs({ project: state.project, run: state.run, token: TOKEN })}`;
    dl.textContent = `Download ${name}`;
    dl.hidden = false;
  } else dl.hidden = true;
}

async function makeBundle() {
  $('#make-bundle').disabled = true;
  msg('#bundle-msg', '', 'writing and checking the bundle …');
  try {
    const b = await api('/api/bundle', { method: 'POST', body: { project: state.project, run: state.run } });
    renderBundle(b.bundle);
    const extra = [...b.errors, ...b.warnings].join('; ');
    msg('#bundle-msg', b.ok ? 'ok' : 'error', `${b.bundle} (${b.bytes.toLocaleString()} bytes): check ${b.ok ? 'passed' : 'FAILED'}${extra ? ` — ${extra}` : ''}.`);
    if (state.results) state.results.bundle = b.bundle;
  } catch (e) { msg('#bundle-msg', 'error', e.message); }
  $('#make-bundle').disabled = false;
}

function renderAnalyses(list) {
  const cli = state.meta.cli_only_analyses || [];
  $('#cli-only').textContent = cli.length ? `On the command line only (they take workbooks or networks, not a run): ${cli.join(', ')}.` : '';
  $('#analyses').replaceChildren(...list.map((a) => el('div', { class: 'analysis-row' },
    el('div', {}, el('strong', {}, a.name), el('div', { class: 'hint' }, a.kind)),
    el('div', {}, a.description, el('div', { class: 'hint' }, `writes: ${a.writes}`,
      a.available ? '' : ` · needs ${a.needs.join(', ')}`)),
    badge(a.state),
    el('div', { class: 'row' },
      el('button', { type: 'button', disabled: !a.available || a.state === 'running', onclick: () => startAnalysis(a.name) }, 'Run'),
      el('button', { type: 'button', class: 'ghost', disabled: a.state === 'not started', onclick: () => showAnalysis(a.name) }, 'Log')))));
}

async function startAnalysis(name) {
  try {
    await api('/api/analysis', { method: 'POST', body: { project: state.project, run: state.run, name } });
    showAnalysis(name);
  } catch (e) { msg('#results-msg', 'error', `${name}: ${e.message}`); }
}

async function showAnalysis(name) {
  clearTimeout(state.analysisTimer);
  state.analysis = name;
  try {
    const s = await api(`/api/job?${qs({ project: state.project, run: state.run, name, lines: 300 })}`);
    $('#analysis-log-title').hidden = false;
    $('#analysis-log-title').replaceChildren(`${name} `, badge(s.state),
      s.exit_code !== null && s.exit_code !== undefined ? el('span', { class: 'hint' }, ` exit code ${s.exit_code}`) : '');
    $('#analysis-log').hidden = false;
    $('#analysis-log').textContent = (s.log || []).join('\n');
    $('#analysis-log').scrollTop = $('#analysis-log').scrollHeight;
    $('#analysis-ctl').hidden = s.state !== 'running';
    if (s.state === 'running') state.analysisTimer = setTimeout(() => showAnalysis(name), 2000);
    else if (state.results) {
      const a = state.results.analyses.find((x) => x.name === name);
      if (a && a.state !== s.state) { a.state = s.state; renderAnalyses(state.results.analyses); }
    }
  } catch (e) { msg('#results-msg', 'error', e.message); }
}

async function stopAnalysis() {
  try {
    await api('/api/stop', { method: 'POST', body: { project: state.project, run: state.run, name: state.analysis } });
  } catch (e) { msg('#results-msg', 'error', e.message); }
  showAnalysis(state.analysis);
}

// ------------------------------------------------------------------------------------------------- init

async function init() {
  const saved = localStorage.getItem('phoskintime-theme');
  if (saved) document.documentElement.dataset.theme = saved;
  $('#theme').addEventListener('click', () => {
    const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = next;
    localStorage.setItem('phoskintime-theme', next);
  });
  for (const b of $$('#steps button')) b.addEventListener('click', () => go(b.dataset.step));
  for (const b of $$('[data-goto]')) b.addEventListener('click', () => go(b.dataset.goto));
  $('#new-example').addEventListener('click', () => create(true));
  $('#new-own').addEventListener('click', () => create(false));
  $('#save').addEventListener('click', save);
  $('#revert').addEventListener('click', () => { if (state.info) applyProject(state.info); });
  $('#validate').addEventListener('click', validate);
  $('#start').addEventListener('click', start);
  $('#stop').addEventListener('click', stopRun);
  $('#to-results').addEventListener('click', () => go('results'));
  $('#make-bundle').addEventListener('click', makeBundle);
  $('#analysis-stop').addEventListener('click', stopAnalysis);
  $('#experiment-preset').addEventListener('change', renderExperimentForm);
  $('#experiment-run').addEventListener('click', runExperiment);
  await loadProjects();
  if (state.meta) $('#vis-link').href = state.meta.vis_url;
  go('project');
}

document.addEventListener('DOMContentLoaded', init);
