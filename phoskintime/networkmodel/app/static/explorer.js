// PhosKinTime app, step 6: the Experiment Explorer. Plain JavaScript, no build step; plots with uPlot (MIT,
// Leon Sorokin). The server simulates (phoskintime.networkmodel.app.explorer); this page asks for the series it draws.
// Variable details (definition with linked symbols, references, scoped search) follow SBML4Humans
// (https://github.com/matthiaskoenig/sbml4humans, MIT, © 2021-2026 Matthias König).
'use strict';

(() => {
  const TOKEN = new URLSearchParams(location.search).get('token') || '';
  const COLORS = ['#a34c23', '#795897', '#287962', '#9a7104', '#14667d', '#b76a3b', '#3c3558', '#a62e63', '#007777',
    '#d0a600'];
  const BASE = '#8a8f98';
  const OBS = '#222222';
  const MAX_PLOTS = 24;
  const QLABEL = { value: 'Amount (a.u.)', fold_change: 'Fold change (vs the run\'s baseline time)', delta: 'Δ vs baseline',
    log2_ratio: 'log₂(perturbed / baseline)' };
  const AXIS = { value: 'Amount (a.u.)', fold_change: 'Fold change', delta: 'Δ vs baseline', log2_ratio: 'log₂ ratio' };
  const GROUP_LABEL = { mrna: 'mRNA', protein: 'Protein (unmodified)', site: 'Phosphosites', state: 'States',
    total: 'Total protein', site_drive: 'Phosphorylation drive', kinase_drive: 'Kinase drive',
    kinase_activity: 'Kinase activity', tf_input: 'TF input', synthesis: 'mRNA synthesis', other: 'Other' };
  const PRESET_TARGET = { inhibit: 'kinases', knockout: 'kinases', dose_response: 'kinases', pulse: 'kinases',
    knockdown: 'genes' };

  const X = { app: null, info: null, key: null, result: null, selected: [], plots: [], timer: null,
    view: { quantity: 'value', xscale: 'linear', yscale: 'linear', scenarios: [], observed: false, modality: 'mrna',
      impactScenario: null } };

  // ------------------------------------------------------------------------------------------------ helpers

  const $ = (sel, root = document) => root.querySelector(sel);

  function el(tag, attrs = {}, ...children) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === 'class') e.className = v;
      else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
      else if (v !== null && v !== undefined && v !== false) e.setAttribute(k, v === true ? '' : v);
    }
    for (const c of children.flat()) if (c !== null && c !== undefined) e.append(c instanceof Node ? c : String(c));
    return e;
  }

  const qs = (o) => Object.entries(o).map(([k, v]) => `${k}=${encodeURIComponent(v ?? '')}`).join('&');

  async function api(path, { method = 'GET', body = null } = {}) {
    const headers = { 'X-PhosKinTime-Token': TOKEN };
    if (body !== null) headers['Content-Type'] = 'application/json';
    const r = await fetch(path, { method, headers, body: body === null ? null : JSON.stringify(body) });
    if (!r.ok) {
      const data = await r.json().catch(() => ({}));
      throw new Error(data.error || `${r.status} ${r.statusText}`);
    }
    return r;
  }
  const getJSON = async (path) => (await api(path)).json();

  async function download(path, opts = {}) {
    try {
      const r = await api(path, opts);
      const cd = r.headers.get('Content-Disposition') || '';
      const name = (cd.match(/filename="([^"]+)"/) || [])[1] || 'download';
      const url = URL.createObjectURL(await r.blob());
      const a = el('a', { href: url, download: name });
      document.body.append(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 5000);
      status(`saved ${name}`, 'ok');
    } catch (e) { status(e.message, 'error'); }
  }

  function status(text, kind = '') {
    $('#xp-status').replaceChildren(text ? el('div', { class: `msg ${kind}` }, text) : '');
    const chip = $('#xp-chip');
    if (chip && text) { chip.textContent = text; chip.className = `xp-chip ${kind}`; }
  }

  const css = (name, fallback) => getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
  const label = (id) => (X.info.variables.find((v) => v.id === id) || { label: id }).label;
  const variable = (id) => X.info.variables.find((v) => v.id === id);

  function select(id, options, value, attrs = {}) {
    return el('select', { id, ...attrs }, options.map(([v, t]) => el('option', { value: v, selected: v === value }, t)));
  }

  // ------------------------------------------------------------------------------------------------- page

  async function show(appState) {
    X.app = appState;
    const root = $('#explorer-root');
    if (X.info && X.info.run === appState.run && root.dataset.run === `${appState.project}/${appState.run}`) return;
    root.dataset.run = `${appState.project}/${appState.run}`;
    root.replaceChildren(el('p', { class: 'hint' }, 'loading the model …'));
    try {
      X.info = await getJSON(`/api/explorer/model?${qs({ project: appState.project, run: appState.run })}`);
    } catch (e) { root.replaceChildren(el('div', { class: 'msg error' }, e.message)); return; }
    X.key = null; X.result = null; X.selected = [];
    root.replaceChildren(layout());
    renderForm();
    renderPicker();
    drawer('exp');
  }

  function layout() {
    const credit = el('p', { class: 'hint xp-credit' }, 'Plots: uPlot (MIT, © Leon Sorokin). Definitions, linked symbols, references and scoped search follow ',
      el('a', { href: 'https://github.com/matthiaskoenig/sbml4humans', target: '_blank', rel: 'noopener noreferrer' },
        'SBML4Humans'), ' (MIT, © 2021-2026 Matthias König).');
    const close = (id) => el('button', { type: 'button', class: 'xp-close', title: 'close (Esc)', onclick: () => drawer(null) }, '×');
    return el('div', { class: 'xp' },
      el('div', { class: 'xp-bar' },
        el('button', { type: 'button', class: 'primary', onclick: () => drawer('exp') }, 'Experiment'),
        el('button', { type: 'button', id: 'xp-vars-btn', onclick: () => drawer('vars') }, 'Variables'),
        el('span', { id: 'xp-chip', class: 'xp-chip' }, 'no simulation yet'),
        el('span', { id: 'xp-toolbar', class: 'xp-tools' })),
      el('div', { id: 'xp-plots', class: 'xp-grid' }),
      el('div', { class: 'card', id: 'xp-impact', hidden: true }),
      credit,
      el('div', { class: 'xp-scrim', id: 'xp-scrim', hidden: true, onclick: () => drawer(null) }),
      el('aside', { class: 'xp-drawer card', id: 'xp-drawer-exp', hidden: true },
        el('div', { class: 'xp-drawer-head' }, el('h2', {}, 'Experiment'), close()),
        el('label', {}, 'Experiment ', select('xp-preset', [['custom', 'Custom (several perturbations)'],
          ...X.info.presets.map((p) => [p, p])], 'custom', { onchange: renderForm })),
        el('div', { id: 'xp-form' }),
        el('h2', {}, 'Time grid'),
        el('div', { class: 'xp-row' },
          el('label', {}, 'End (min) ', el('input', { id: 'xp-tend', type: 'number', min: '1', step: 'any', value: '960' })),
          el('label', {}, 'Points ', el('input', { id: 'xp-n', type: 'number', min: '2', max: '1000000', step: '1', value: '1000',
            title: 'up to 1,000,000: above 2,000 the plotted variables get every point, all others 2,000 (impact panels, tables)' })),
          el('label', {}, 'Spacing ', select('xp-spacing', [['log', 'log'], ['linear', 'linear']], 'log'))),
        X.info.draws ? el('label', {}, el('input', { id: 'xp-bands', type: 'checkbox' }),
          ' Bands over the posterior (presets)') : null,
        el('div', { class: 'actions' },
          el('button', { type: 'button', class: 'primary', id: 'xp-run', onclick: () => { drawer(null); run(false); } }, 'Simulate'),
          el('button', { type: 'button', id: 'xp-stop', onclick: stop, disabled: true }, 'Stop')),
        el('div', { id: 'xp-status' })),
      el('aside', { class: 'xp-drawer card', id: 'xp-drawer-vars', hidden: true },
        el('div', { class: 'xp-drawer-head' }, el('h2', {}, 'Variables'), close()),
        el('div', { id: 'xp-picker' })));
  }

  function drawer(which) { // one overlay panel at a time over a blurred page; Esc or a click outside closes it
    for (const d of ['exp', 'vars']) $(`#xp-drawer-${d}`).hidden = d !== which;
    $('#xp-scrim').hidden = !which;
  }

  // ------------------------------------------------------------------------------------------------- form

  function targetOptions(kind) {
    if (kind === 'kinase') return X.info.kinases;
    if (kind === 'gene') return X.info.genes;
    if (kind === 'site') return X.info.sites;
    return [];
  }

  function renderForm() {
    const p = $('#xp-preset').value;
    const form = $('#xp-form');
    if (p !== 'custom') {
      const needs = PRESET_TARGET[p];
      form.replaceChildren(...[
        needs ? el('label', {}, 'Target ', select('xp-target', X.info[needs].map((n) => [n, n]), X.info[needs][0])) : null,
        ['inhibit', 'knockdown'].includes(p) ? el('label', {}, 'Fraction ',
          el('input', { id: 'xp-fraction', type: 'number', min: '0', max: '1', step: '0.05', value: '0.5' })) : null,
        p === 'pulse' ? el('label', {}, 'Withdraw at (min) ',
          el('input', { id: 'xp-toff', type: 'number', min: '1', step: 'any', value: '30' })) : null,
        p === 'd5' ? el('p', { class: 'hint' }, 'Every kinase inhibited to 50 % and every gene\'s transcription halved, one scenario each.') : null,
      ].filter(Boolean));
      return;
    }
    const rows = X.info.controls.map((c) => {
      const opts = targetOptions(c.target);
      const filter = el('input', { type: 'search', placeholder: 'filter', class: 'xp-filter' });
      const list = el('select', { multiple: true, size: '4', 'data-control': c.key, class: 'xp-targets' },
        opts.map((n) => el('option', { value: n }, n)));
      filter.addEventListener('input', () => {
        const f = filter.value.toLowerCase();
        for (const o of list.options) o.hidden = !o.value.toLowerCase().includes(f);
      });
      const num = el('input', { type: 'number', min: '0', max: '10', step: '0.01', value: '1', class: 'xp-scale-num' });
      const range = el('input', { type: 'range', min: '0', max: '2', step: '0.01', value: '1', class: 'xp-scale' });
      const reset = el('button', { type: 'button', class: 'xp-reset', title: 'back to the fitted value (1)', hidden: true }, '↺');
      const det = el('details', { class: 'xp-control', 'data-control': c.key, open: c.key === 'kinase_activity' });
      const mark = () => { // direction against the fitted value, as SBML4Humans marks changed inputs
        const v = Number(num.value);
        const dir = v === 1 ? '' : v === 0 ? 'blocked' : v < 1 ? 'below' : 'above';
        det.classList.toggle('changed', dir !== '');
        det.dataset.dir = dir;
        reset.hidden = dir === '';
        num.title = dir ? `${dir === 'blocked' ? 'blocked (0)' : `${dir} the fitted value`}: ×${v} · fitted ×1` : 'fitted value';
      };
      range.addEventListener('input', () => { num.value = range.value; mark(); });
      num.addEventListener('input', () => { range.value = num.value; mark(); });
      reset.addEventListener('click', (e) => { e.preventDefault(); e.stopPropagation(); num.value = '1'; range.value = '1'; mark(); });
      det.append(el('summary', {}, c.label, ' ', reset),
        c.target === 'none' ? el('p', { class: 'hint' }, 'Scales tf_scale (all TF → gene inputs).') : el('div', {}, filter, list),
        el('div', { class: 'xp-row' }, el('label', {}, 'Scale (1 = fitted) ', range, num)),
        el('div', { class: 'xp-row' },
          el('label', {}, 'From (min) ', el('input', { type: 'number', min: '0', step: 'any', class: 'xp-ton', placeholder: '0' })),
          el('label', {}, 'to (min) ', el('input', { type: 'number', min: '0', step: 'any', class: 'xp-toff', placeholder: 'end' }))));
      return det;
    });
    const ks = X.info.edges.kinase_site, tg = X.info.edges.tf_gene;
    const edges = el('ul', { class: 'plain', id: 'xp-edges' });
    const addEdge = (kind, value) => {
      if (!value) return;
      const [a, b] = JSON.parse(value);
      const obj = kind === 'k' ? { kinase: a, site: b } : { tf: a, gene: b };
      edges.append(el('li', { 'data-edge': JSON.stringify(obj) }, `${a} → ${b} `,
        el('button', { type: 'button', onclick: (ev) => ev.target.parentElement.remove() }, 'remove')));
    };
    const kSel = select('xp-ks', [['', `kinase → site (${ks.length})`], ...ks.map((e) => [JSON.stringify(e), `${e[0]} → ${e[1]}`])], '');
    const tSel = select('xp-tg', [['', `TF → gene (${tg.length})`], ...tg.map((e) => [JSON.stringify(e), `${e[0]} → ${e[1]}`])], '');
    kSel.addEventListener('change', () => { addEdge('k', kSel.value); kSel.value = ''; });
    tSel.addEventListener('change', () => { addEdge('t', tSel.value); tSel.value = ''; });
    const resetAll = el('button', { type: 'button', onclick: () => {
      for (const b of form.querySelectorAll('.xp-reset')) b.click();
      for (const s of form.querySelectorAll('select.xp-targets')) for (const o of s.options) o.selected = false;
      edges.replaceChildren();
    } }, 'Reset all inputs');
    form.replaceChildren(resetAll, el('p', { class: 'hint' }, 'Scale fitted parameters of chosen targets (0 blocks, 1 = fitted), optionally only from–to (a drug added and washed out); remove interactions.'),
      ...rows, el('details', { class: 'xp-control', open: true }, el('summary', {}, 'Remove interactions'), kSel, tSel, edges));
  }

  function spec() {
    const p = $('#xp-preset').value;
    const s = { project: X.app.project, run: X.app.run, preset: p,
      grid: { t_end: Number($('#xp-tend').value), n: Number($('#xp-n').value), spacing: $('#xp-spacing').value },
      bands: !!($('#xp-bands') && $('#xp-bands').checked) };
    if (p !== 'custom') {
      if ($('#xp-target')) s.target = $('#xp-target').value;
      if ($('#xp-fraction')) s.fraction = Number($('#xp-fraction').value);
      if ($('#xp-toff')) s.t_off = Number($('#xp-toff').value);
      return s;
    }
    s.controls = [];
    for (const d of document.querySelectorAll('#xp-form details.xp-control[data-control]')) {
      const key = d.dataset.control;
      const scale = Number($('.xp-scale-num', d).value);
      const list = $('.xp-targets', d);
      const targets = list ? [...list.selectedOptions].map((o) => o.value) : [];
      if (scale === 1) continue;
      if (list && !targets.length) throw new Error(`${$('summary', d).firstChild.textContent}: choose at least one target, or set the scale back to 1`);
      const ton = $('.xp-ton', d).value, toff = $('.xp-toff', d).value;
      s.controls.push({ control: key, targets, scale, t_on: ton === '' ? null : Number(ton), t_off: toff === '' ? null : Number(toff) });
    }
    s.edges = [...document.querySelectorAll('#xp-edges li')].map((li) => JSON.parse(li.dataset.edge));
    return s;
  }

  // ---------------------------------------------------------------------------------------------- the job

  async function run(refine = false) {
    let s;
    try { s = refine && X.spec ? { ...X.spec } : spec(); } catch (e) { status(e.message, 'error'); return; }
    if (!refine) { X.spec = s; if (!X.selected.length) defaultSelection(); X.shown = 0; }
    s.focus = X.selected.slice();
    $('#xp-run').disabled = true;
    status('simulating …');
    try {
      const r = await (await api('/api/explorer/simulate', { method: 'POST', body: s })).json();
      X.key = r.key;
      X.wasRefine = refine;
      X.spec = s;
      X.refining = refine;
      $('#xp-stop').disabled = r.state !== 'running';
      poll();
    } catch (e) {
      status(e.message.includes('already running') ? 'a simulation is already running' : e.message, 'error');
      $('#xp-run').disabled = false;
    }
  }

  async function poll() {
    clearTimeout(X.timer);
    let st;
    try { st = await getJSON('/api/explorer/status'); } catch (e) { status(e.message, 'error'); return; }
    if (st.state === 'running') {
      status(X.refining ? `adding the newly plotted variables at full resolution … ${st.done} / ${st.total}`
        : `simulating … ${st.done} / ${st.total}`);
      if (!X.refining) { // draw the scenarios finished so far (results arrive block by block)
        try {
          const ri = await getJSON(`/api/explorer/result?${qs({ key: st.key })}`);
          if (ri.ready.length > (X.shown || 0) && ri.ready.length >= Math.min(2, ri.scenarios.length)) {
            X.shown = ri.ready.length;
            if (!X.result || X.result.key !== ri.key) { X.result = ri; adopt(); } else X.result = ri;
            drawAll(false);
          }
        } catch (e) { /* not in memory yet */ }
      }
      X.timer = setTimeout(poll, 400);
      return;
    }
    $('#xp-run').disabled = false;
    $('#xp-stop').disabled = true;
    if (st.state !== 'finished') { status(st.message || st.state, st.state === 'failed' ? 'error' : 'warning'); return; }
    status(st.message, 'ok');
    X.key = st.key;
    const fresh = !X.result || X.result.key !== X.key;
    try { X.result = await getJSON(`/api/explorer/result?${qs({ key: X.key })}`); } catch (e) { status(e.message, 'error'); return; }
    if (fresh) adopt();
    X.refining = false;
    await drawAll(!X.wasRefine);
  }

  function adopt() { // a new result: its scenarios, the toolbar and the picker
    const scen = X.result.scenarios.filter((x) => x !== 'baseline');
    X.view.scenarios = X.spec && X.spec.preset === 'dose_response' ? scen : scen.slice(0, 1);
    X.view.impactScenario = scen[0] || 'baseline';
    if (!X.selected.length) defaultSelection();
    renderToolbar();
    renderPicker();
  }

  function ensureFine() { // a plotted variable not yet on the fine grid: simulate it at full resolution
    const f = X.result && X.result.fine;
    if (!f || X.refining || !X.selected.some((v) => !f.variables.includes(v))) return;
    X.wasRefine = true;
    run(true);
  }

  async function stop() {
    try { await api('/api/explorer/stop', { method: 'POST', body: {} }); } catch (e) { status(e.message, 'error'); }
  }

  function defaultSelection() {
    const s = X.spec || {};
    let gene = s.target;
    if (!gene && s.controls && s.controls.length) gene = (s.controls[0].targets || [])[0];
    if (!gene && s.edges && s.edges.length) gene = s.edges[0].kinase || s.edges[0].gene;
    if (gene && !X.info.genes.includes(gene) && !X.info.kinases.includes(gene)) {
      const v = X.info.variables.find((x) => x.id.includes(gene));
      gene = v && v.gene;
    }
    const vars = X.info.variables.filter((v) => v.gene === gene).map((v) => v.id);
    X.selected = (vars.length ? vars : X.info.variables.slice(0, 4).map((v) => v.id)).slice(0, MAX_PLOTS);
  }

  // ----------------------------------------------------------------------------------- variable picker

  function renderPicker() {
    const box = $('#xp-picker');
    const genes = [...new Set(X.info.variables.map((v) => v.gene).filter(Boolean))].sort();
    const protein = select('xp-protein', [['', 'add all variables of a protein…'], ...genes.map((g) => [g, g])], '');
    protein.addEventListener('change', () => {
      const add = X.info.variables.filter((v) => v.gene === protein.value).map((v) => v.id);
      X.selected = [...new Set([...X.selected, ...add])].slice(0, MAX_PLOTS);
      protein.value = '';
      renderPicker(); drawAll(false); ensureFine();
    });
    const search = el('input', { type: 'search', placeholder: 'search, e.g. EGFR  type:site  gene:MAPK1', id: 'xp-search',
      title: 'words match labels, ids and definitions; type:<group> (mrna, protein, site, total, site_drive, kinase_drive, kinase_activity, tf_input, synthesis) and gene:<name> narrow the list' });
    const list = el('div', { class: 'xp-varlist' });
    const fill = () => {
      const f = search.value.toLowerCase().trim();
      const words = f.split(/\s+/).filter(Boolean);
      const groups = {};
      for (const v of X.info.variables) {
        const ok = words.every((w) => {
          if (w.startsWith('type:')) return v.group.startsWith(w.slice(5));
          if (w.startsWith('gene:')) return (v.gene || '').toLowerCase() === w.slice(5);
          return `${v.label} ${v.id} ${v.definition || ''}`.toLowerCase().includes(w);
        });
        if (!ok) continue;
        (groups[v.group] = groups[v.group] || []).push(v);
      }
      const plain = words.filter((w) => !w.includes(':'));
      const rank = (v) => { // exact, then prefix, then substring (SBML4Humans' ranking)
        if (!plain.length) return 0;
        const l = v.label.toLowerCase(), i = v.id.toLowerCase(), w = plain.join(' ');
        return l === w || i === w ? 0 : l.startsWith(w) || i.startsWith(w) ? 1 : 2;
      };
      for (const g of Object.values(groups)) g.sort((a, b) => rank(a) - rank(b));
      const shown = Object.values(groups).flat();
      count.textContent = `${X.selected.length} of ${X.info.variables.length} plotted · ${shown.length} listed`;
      selectShown.onclick = () => {
        X.selected = [...new Set([...X.selected, ...shown.map((v) => v.id)])].slice(0, MAX_PLOTS);
        renderPicker(); drawAll(false); ensureFine();
      };
      list.replaceChildren(...Object.entries(groups).map(([g, vs]) => el('details', { open: !!f },
        el('summary', {}, `${GROUP_LABEL[g] || g} (${vs.length})`),
        vs.slice(0, 400).map((v) => el('label', { class: 'xp-var', title: v.definition || v.id },
          el('input', { type: 'checkbox', checked: X.selected.includes(v.id), onchange: (ev) => toggle(v.id, ev.target.checked) }),
          ` ${v.label}`)))));
    };
    search.addEventListener('input', () => { clearTimeout(X.st); X.st = setTimeout(fill, 150); });
    search.addEventListener('keydown', (e) => { if (e.key === 'Escape') { search.value = ''; fill(); } });
    const count = el('span', { class: 'hint' });
    const selectShown = el('button', { type: 'button', title: `add the listed variables (at most ${MAX_PLOTS} plots)` }, 'Select listed');
    const chips = el('div', { class: 'xp-chips' }, X.selected.map((id) => el('button', { type: 'button', class: 'badge',
      title: 'remove', onclick: () => toggle(id, false) }, `${label(id)} ×`)));
    const vb = $('#xp-vars-btn'); if (vb) vb.textContent = `Variables (${X.selected.length})`;
    box.replaceChildren(protein, search, chips, el('div', { class: 'xp-row' }, count, selectShown,
      X.selected.length ? el('button', { type: 'button', onclick: () => { X.selected = []; renderPicker(); drawAll(false); ensureFine(); } }, 'Deselect all') : null),
      list);
    fill();
  }

  // sbml4humans-style details (MIT, © 2021-2026 Matthias König): the definition with linked symbols, what uses the
  // variable, and the fitted parameters of its protein
  function linked(text) {
    const known = new Set(X.info.variables.map((x) => x.id));
    return text.split(/([A-Za-z_][A-Za-z0-9_]*)/).map((tok) => (known.has(tok)
      ? el('a', { href: '#', class: 'xp-sym', title: `plot ${label(tok)}`, onclick: (e) => { e.preventDefault(); toggle(tok, true); } }, tok)
      : tok));
  }

  function definitionPanel(id) {
    const v = variable(id);
    if (!v) return null;
    const params = (X.info.parameters || {})[v.gene] || {};
    const used = v.used_by || [];
    return el('details', { class: 'xp-def' }, el('summary', {}, `${id}: definition and references`),
      v.definition ? el('code', {}, ...linked(v.definition)) : el('p', { class: 'hint' }, 'no rule or reaction'),
      (v.uses || []).length ? el('p', {}, 'Reads: ', ...v.uses.flatMap((u, i) => [i ? ', ' : '', ...linked(u)])) : null,
      used.length ? el('p', {}, 'Used by: ', ...used.flatMap((u, i) => [i ? ', ' : '', ...linked(u)])) : null,
      Object.keys(params).length ? el('p', { class: 'hint' }, `Fitted parameters of ${v.gene}: `,
        Object.entries(params).map(([k, x]) => `${k} = ${Number(x).toPrecision(4)}`).join(' · ')) : null);
  }

  function toggle(id, on) {
    if (on && !X.selected.includes(id)) {
      if (X.selected.length >= MAX_PLOTS) { status(`at most ${MAX_PLOTS} plots at a time`, 'warning'); renderPicker(); return; }
      X.selected.push(id);
    }
    if (!on) X.selected = X.selected.filter((x) => x !== id);
    renderPicker();
    drawAll(false);
    ensureFine();
  }

  // -------------------------------------------------------------------------------------------- toolbar

  function renderToolbar() {
    const bar = $('#xp-toolbar');
    bar.hidden = false;
    const scen = X.result.scenarios.filter((x) => x !== 'baseline');
    const scenSel = el('select', { multiple: scen.length > 1, size: scen.length > 1 ? '1' : null, class: 'xp-scen' },
      scen.map((n) => el('option', { value: n, selected: X.view.scenarios.includes(n) }, n)));
    scenSel.addEventListener('change', () => {
      X.view.scenarios = [...scenSel.selectedOptions].map((o) => o.value);
      X.view.impactScenario = X.view.scenarios[0] || X.view.impactScenario;
      drawAll();
    });
    const set = (k) => (ev) => {
      X.view[k] = ev.target.type === 'checkbox' ? ev.target.checked : ev.target.value;
      if (k === 'observed' && X.view.observed && X.view.quantity !== 'fold_change') { // data are fold changes
        X.view.quantity = 'fold_change'; $('#xp-q').value = 'fold_change';
        status('observed data are fold changes: quantity switched to fold change', 'ok');
      }
      if (k === 'quantity' && X.view.quantity !== 'fold_change' && X.view.observed) status('observed data are shown with fold change only', 'warning');
      drawAll();
    };
    const sbmlSel = select('xp-sbml-scenario', X.result.scenarios.map((n) => [n, n]), scen[0] || 'baseline');
    const sel = (id, opts, v, k) => select(id, opts, v, { onchange: set(k) });
    const scales = [['linear', 'linear'], ['log', 'log'], ['symlog', 'symlog']];
    const menu = el('details', { class: 'xp-menu' }, el('summary', {}, 'Save'),
      el('div', { class: 'xp-menu-body card' },
        el('div', {}, el('b', {}, 'Data '), ...['csv', 'parquet', 'npz'].map((f) => el('button', { type: 'button', onclick: () => saveData(f, false) }, f === 'npz' ? 'NumPy (+ full resolution)' : f.toUpperCase())),
          el('button', { type: 'button', title: 'only the plotted variables', onclick: () => saveData('csv', true) }, 'CSV (plotted)')),
        el('div', {}, el('b', {}, 'SBML of '), sbmlSel,
          el('button', { type: 'button', onclick: () => download(`/api/explorer/sbml?${qs({ key: X.key, scenario: sbmlSel.value })}`) }, 'Save')),
        el('div', {}, el('b', {}, 'All plots (CBC 2026 style) '),
          el('button', { type: 'button', onclick: () => saveFigure('trajectories', X.selected, 'png') }, 'PNG'),
          el('button', { type: 'button', onclick: () => saveFigure('trajectories', X.selected, 'pdf') }, 'PDF'))));
    bar.replaceChildren(
      scen.length > 1 ? el('label', { title: 'scenarios drawn' }, scenSel) : null,
      el('label', {}, sel('xp-q', Object.entries(QLABEL), X.view.quantity, 'quantity')),
      el('label', { title: 'x axis' }, 'x ', sel('xp-xs', scales, X.view.xscale, 'xscale')),
      el('label', { title: 'y axis' }, 'y ', sel('xp-ys', scales, X.view.yscale, 'yscale')),
      el('label', {}, el('input', { type: 'checkbox', checked: X.view.observed, onchange: set('observed') }), ' observed'),
      el('button', { type: 'button', onclick: drawAll, title: 'drag: pan · wheel: zoom x (Shift+wheel: y) · Shift+drag: box zoom' }, 'Reset zoom'),
      menu);
    status(`${X.result.meta.abbr || ''} · ${X.result.scenarios.length} scenario(s) to ${X.result.t_end} min · ${X.result.fine
      ? `plotted ${X.result.fine.n_times.toLocaleString()} points, others ${X.result.n_times.toLocaleString()}`
      : `${X.result.n_times.toLocaleString()} points`}`, 'ok');
  }

  function saveData(fmt, plotted) {
    download(`/api/explorer/data?${qs({ key: X.key, fmt, vars: plotted ? X.selected.join(',') : '' })}`);
  }

  function saveFigure(panel, vars, fmt, plot) {
    const sc = plot ? plot.scales : null;
    const lim = (s) => (s && Number.isFinite(s.min) && Number.isFinite(s.max) ? [s.min, s.max] : null);
    if (vars.length > 12) status('the figure shows the first 12 plotted variables (one PNG/PDF per plot is on each plot)', 'warning');
    download('/api/explorer/figure', { method: 'POST', body: { key: X.key, panel, vars: vars.slice(0, 12),
      scenarios: X.view.scenarios, scenario: X.view.impactScenario, quantity: X.view.quantity, modality: X.view.modality,
      xscale: panel === 'impact' ? 'linear' : X.view.xscale, yscale: panel === 'impact' ? 'linear' : X.view.yscale,
      observed: X.view.observed, xlim: sc ? lim(sc.x) : null, ylim: sc ? lim(sc.y) : null, fmt } });
  }

  // ---------------------------------------------------------------------------------------------- plots

  function scale(kind, values) {
    if (kind === 'log') return { distr: 3 };
    if (kind === 'symlog') {
      const pos = values.filter((v) => v !== null && Math.abs(v) > 0).map(Math.abs);
      return { distr: 4, asinh: pos.length ? Math.max(Math.min(...pos), 1e-12) : 1 };
    }
    return { distr: 1 };
  }

  // an axis in its own scale: linear, log (distr 3) or asinh/symlog (distr 4), so panning is exact on every axis
  function axisMap(sc) {
    if (sc.distr === 3) return [(v) => Math.log10(v), (u) => 10 ** u];
    if (sc.distr === 4) { const k = sc.asinh || 1; return [(v) => Math.asinh(v / k), (u) => Math.sinh(u) * k]; }
    return [(v) => v, (u) => u];
  }

  function interactions(plot) {
    // wheel: zoom x around the cursor (Shift: y); left-drag: pan (x and y); Shift+drag: box zoom; middle button: pan
    const over = plot.over;
    over.addEventListener('wheel', (e) => {
      e.preventDefault();
      const f = e.deltaY < 0 ? 0.8 : 1.25;
      const rect = over.getBoundingClientRect();
      const axis = e.shiftKey ? 'y' : 'x';
      const size = axis === 'x' ? rect.width : rect.height;
      const pos = axis === 'x' ? e.clientX - rect.left : e.clientY - rect.top;
      const a = plot.posToVal(pos - pos * f, axis), b = plot.posToVal(pos + (size - pos) * f, axis);
      plot.setScale(axis, { min: Math.min(a, b), max: Math.max(a, b) });
    }, { passive: false });
    over.addEventListener('mousedown', (e) => {
      if (!((e.button === 0 && !e.shiftKey) || e.button === 1)) return; // Shift+left: uPlot's box zoom
      e.preventDefault(); e.stopPropagation();
      const rect = over.getBoundingClientRect();
      const x0 = e.clientX, y0 = e.clientY;
      const start = {};
      for (const k of ['x', 'y']) {
        const sc = plot.scales[k], [to, from] = axisMap(sc);
        start[k] = { to, from, a: to(sc.min), b: to(sc.max) };
      }
      over.style.cursor = 'grabbing';
      const move = (m) => {
        const dx = (m.clientX - x0) / rect.width, dy = (m.clientY - y0) / rect.height;
        const X0 = start.x, Y0 = start.y;
        const sx = -dx * (X0.b - X0.a), sy = dy * (Y0.b - Y0.a);
        plot.batch(() => {
          plot.setScale('x', { min: X0.from(X0.a + sx), max: X0.from(X0.b + sx) });
          plot.setScale('y', { min: Y0.from(Y0.a + sy), max: Y0.from(Y0.b + sy) });
        });
      };
      const up = () => { over.style.cursor = ''; window.removeEventListener('mousemove', move); window.removeEventListener('mouseup', up); };
      window.addEventListener('mousemove', move);
      window.addEventListener('mouseup', up);
    }, true);
  }


  function axes(xlabel, ylabel) {
    const ink = css('--pkv-ink', '#1b1f27'), grid = css('--pkv-border', '#dde1e7');
    const ax = (lab) => ({ stroke: ink, grid: { stroke: grid, width: 1 }, ticks: { stroke: grid }, label: lab,
      labelSize: 22, font: '11px DejaVu Sans, sans-serif', labelFont: '12px DejaVu Sans, sans-serif', size: 52 });
    return [ax(xlabel), ax(ylabel)];
  }

  // kinases on a site (its phosphorylation drive, the site itself) and TFs of a gene (TF input, mRNA, synthesis)
  function regulators(v) {
    const head = v.split('_', 1)[0], rest = v.slice(head.length + 1);
    const list = (xs, what) => (xs.length ? `${what}: ${xs.slice(0, 10).join(', ')}${xs.length > 10 ? ` +${xs.length - 10}` : ''}` : '');
    if (head === 'S' || head === 'X') return list(X.info.edges.kinase_site.filter((e) => e[1] === rest).map((e) => e[0]), 'kinases');
    if (['TFinput', 'R', 'synth'].includes(head)) return list(X.info.edges.tf_gene.filter((e) => e[1] === rest).map((e) => e[0]), 'TFs');
    return '';
  }

  // PNG drawn in the page (no server, no Matplotlib): the plot redrawn at 3× size off screen in the CBC 2026 colours
  // and fonts, with its title, regulators, legend and caption
  function savePNG(card) {
    const u = card.plot, k = 3, meta = X.result.meta || {};
    const W = u.width, H = u.height;
    const big = (o) => ({ ...o, width: W * k, height: H * k, legend: { show: false }, cursor: { show: false }, hooks: {},
      axes: o.axes.map((a) => ({ ...a, stroke: '#1b1f27', grid: { stroke: '#e3e6ea', width: k }, ticks: { stroke: '#c3c9d2', width: k },
        font: `${11 * k}px DejaVu Sans, sans-serif`, labelFont: `${12 * k}px DejaVu Sans, sans-serif`, size: a.size * k, labelSize: a.labelSize * k })),
      series: o.series.map((x, i) => (i ? { ...x, width: (x.width ?? 1) * k, dash: x.dash && x.dash.map((d) => d * k),
        points: x.points && x.points.show ? { ...x.points, size: (x.points.size || 5) * k } : { show: false } } : x)) });
    const off = el('div', { class: 'xp-offscreen' });
    document.body.append(off);
    const u2 = new uPlot(big(u._opts), u.data, off);
    u2.batch(() => { u2.setScale('x', { min: u.scales.x.min, max: u.scales.x.max }); u2.setScale('y', { min: u.scales.y.min, max: u.scales.y.max }); });
    const shown = u._opts.series.slice(1).filter((x) => x.label && !/ (97\.5|2\.5) %$/.test(x.label));
    const c = document.createElement('canvas');
    const g = c.getContext('2d');
    const font = (px, bold) => `${bold ? 'bold ' : ''}${px * k}px DejaVu Sans, sans-serif`;
    const Wc = W * k + 20 * k;
    // legend items flowed left to right by their measured width
    g.font = font(10);
    const items = []; let lx = 0, ly = 0;
    for (const x of shown) {
      const w = 30 * k + g.measureText(x.label).width + 16 * k;
      if (lx && lx + w > Wc - 20 * k) { lx = 0; ly += 1; }
      items.push({ x, lx, ly }); lx += w;
    }
    // caption lines wrapped to the width
    g.font = font(8.5);
    const wrap = (text) => { const out = []; let line = ''; for (const wd of String(text).split(' ')) { const t2 = line ? `${line} ${wd}` : wd; if (g.measureText(t2).width > Wc - 20 * k && line) { out.push(line); line = wd; } else line = t2; } if (line) out.push(line); return out; };
    const caption = [...wrap(meta.abbr_long || ''), ...wrap(`Run ${meta.run} · ${meta.family} · model sha256 ${(meta.model_sha256 || '').slice(0, 12)} · ${meta.created || ''} · ${card.note.textContent}`)];
    const regs = regulators(card.p.var);
    const head = (regs ? 36 : 26) * k, legend = (ly + 1) * 18 * k + 10 * k, foot = caption.length * 12 * k + 10 * k;
    c.width = Wc; c.height = head + H * k + legend + foot;
    g.fillStyle = '#ffffff'; g.fillRect(0, 0, c.width, c.height);
    g.fillStyle = '#1b1f27'; g.font = font(14, true);
    g.fillText(`${card.p.label} · ${meta.abbr || ''}`, 10 * k, 18 * k);
    if (regs) { g.font = font(10); g.fillStyle = '#555'; g.fillText(regs, 10 * k, 31 * k); }
    g.drawImage(u2.ctx.canvas, 10 * k, head);
    g.font = font(10);
    for (const { x, lx: ix, ly: iy } of items) {
      const cx = 14 * k + ix, cy = head + H * k + 12 * k + iy * 18 * k;
      if (x.paths && !x.width) { g.fillStyle = x.stroke || '#222'; g.beginPath(); g.arc(cx + 11 * k, cy, 3.5 * k, 0, 7); g.fill(); }
      else { g.strokeStyle = x.stroke || '#222'; g.lineWidth = 2 * k; g.setLineDash((x.dash || []).map((d) => d * k)); g.beginPath(); g.moveTo(cx, cy); g.lineTo(cx + 22 * k, cy); g.stroke(); g.setLineDash([]); }
      g.fillStyle = '#1b1f27'; g.fillText(x.label, cx + 28 * k, cy + 4 * k);
    }
    g.fillStyle = '#555'; g.font = font(8.5);
    caption.forEach((line, n) => g.fillText(line, 10 * k, head + H * k + legend + 10 * k + n * 12 * k));
    u2.destroy(); off.remove();
    c.toBlob((blob) => {
      const name = `${(meta.run || 'run').slice(0, 22)}_${(meta.abbr || 'plot').replace(/[^A-Za-z0-9.+-]+/g, '-').slice(0, 30)}_${card.p.var}.png`;
      const url = URL.createObjectURL(blob);
      const a = el('a', { href: url, download: name }); document.body.append(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 5000);
      status(`saved ${name}`, 'ok');
    }, 'image/png');
  }

  // dose-response scenarios (name[fraction]): the fitted value (fraction 0) solid grey, lower activity in blues with
  // dash patterns per run, the fraction in the legend (SBML4Humans colours scan runs by their relation to the default)
  function scanStyle(name, k) {
    const m = name.match(/\[([0-9.eE+-]+)\]$/);
    if (!m) return { label: name, stroke: COLORS[(k - 1) % COLORS.length], width: 1.8 };
    const f = Number(m[1]);
    if (f === 0) return { label: '0 % (fitted)', stroke: '#555b66', width: 1.8 };
    const dashes = [[], [8, 3], [3, 3], [10, 3, 2, 3], [1, 3], [14, 4]];
    const light = Math.round(70 - 45 * f); // stronger inhibition, darker blue
    return { label: `${Math.round(f * 100)} % inhibited`, stroke: `hsl(196 72% ${light}%)`,
      width: 1.8, dash: dashes[(k - 1) % dashes.length] };
  }

  function makePlot(target, opts, data) {
    const width = Math.max(320, target.clientWidth - 8);
    const plot = new uPlot({ width, height: 260, cursor: { drag: { x: true, y: true, uni: 20 } }, legend: { live: true },
      ...opts }, data, target);
    interactions(plot);
    plot._opts = opts;
    X.plots.push(plot);
    return plot;
  }

  // the binary plot message of the server (Explorer.plot_binary): uint32 header length, JSON header, then per plot
  // float64 times and float32 curves and band edges, each padded to 8 bytes
  async function fetchPlots(vars, t0, t1, px) {
    const r = await api(`/api/explorer/plot?${qs({ key: X.key, vars: vars.join(','), quantity: X.view.quantity,
      scenarios: X.view.scenarios.join(','), observed: X.view.observed ? 1 : 0, t0: t0 ?? '', t1: t1 ?? '', px: Math.round(px) })}`);
    const buf = await r.arrayBuffer();
    const hl = new DataView(buf).getUint32(0, true);
    const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, hl)));
    let off = 8 + hl;
    const f32 = (n) => { const a = new Float32Array(buf, off, n); off += 4 * n + ((8 - (4 * n) % 8) % 8); return a; };
    return head.plots.map((p) => {
      const time = new Float64Array(buf, off, p.n); off += 8 * p.n;
      const series = {}; for (const n of p.series) series[n] = f32(p.n);
      const bands = {}; for (const n of p.bands) bands[n] = [f32(p.n), f32(p.n)];
      return { ...p, time, series, bands };
    });
  }

  const gaps = (a) => { for (let i = 0; i < a.length; i++) if (Number.isNaN(a[i])) return Array.from(a, (x) => (Number.isNaN(x) ? null : x)); return a; };

  function columns(p, logx) { // uPlot data of a plot: drop t <= 0 on a log axis, NaN as gaps, observed points joined
    let start = 0;
    if (logx) while (start < p.time.length && p.time[start] <= 0) start++;
    const cut = (a) => gaps(a.subarray(start));
    let cols = [p.time.subarray(start), ...p.series && Object.values(p.series).map(cut)];
    for (const n of Object.keys(p.bands)) cols.push(cut(p.bands[n][0]), cut(p.bands[n][1]));
    if (p.observed) {
      const ot = [], oy = [];
      p.observed.time.forEach((x, i) => { if (!(logx && x <= 0) && p.observed.fc[i] !== null) { ot.push(x); oy.push(p.observed.fc[i]); } });
      if (ot.length) cols = uPlot.join([cols.map((c) => Array.from(c)), [ot, oy]]);
    }
    return { cols, hidden: start };
  }

  async function drawAll(impactToo = true) {
    const id = (X.drawId = (X.drawId || 0) + 1); // a newer call supersedes this one
    for (const p of X.plots) p.destroy();
    X.plots = [];
    const box = $('#xp-plots');
    if (!X.key || !X.result) { box.replaceChildren(); return; }
    if (!X.selected.length) { box.replaceChildren(el('p', { class: 'hint' }, 'Choose variables on the left.')); }
    else {
      const box0 = $('#xp-plots');
      const px = Math.max(320, (box0.clientWidth || 900) / (box0.clientWidth > 900 ? 2 : 1) - 40);
      let plots;
      try { plots = await fetchPlots(X.selected, null, null, px); } catch (e) { status(e.message, 'error'); return; }
      if (id !== X.drawId) return;
      const logx = X.view.xscale === 'log';
      const cards = plots.map((p) => {
        const holder = el('div', { class: 'xp-plot' });
        const note = el('p', { class: 'hint xp-res' });
        const meta = X.result.meta || {};
        const regs = regulators(p.var);
        const card = el('div', { class: 'card xp-card' },
          el('div', { class: 'xp-card-head' },
            el('div', {}, el('h3', {}, p.label, el('span', { class: 'xp-abbr', title: meta.abbr_long || '' }, meta.abbr ? ` ${meta.abbr}` : '')),
              regs ? el('div', { class: 'xp-regs' }, regs) : null),
            el('span', {}, el('button', { type: 'button', title: 'PNG, drawn here (3×)', onclick: () => savePNG(card) }, 'PNG'),
              el('button', { type: 'button', title: 'PDF, vector (CBC 2026 style)', onclick: () => saveFigure('trajectories', [p.var], 'pdf', card.plot) }, 'PDF'))),
          holder, note, el('p', { class: 'hint xp-caption' }, meta.abbr_long || ''), definitionPanel(p.var));
        card.holder = holder; card.note = note; card.p = p;
        return card;
      });
      box.replaceChildren(...cards);
      for (const card of cards) {
        const p = card.p, v = p.var;
        const names = p.series;
        const { cols, hidden } = columns(p, logx);
        const series = [{}, ...Object.keys(names).map((n, k) => (n === 'baseline'
          ? { label: 'baseline (fitted)', stroke: BASE, dash: [6, 4], width: 1.4 }
          : scanStyle(n, k)))];
        const bands = [];
        for (const n of Object.keys(p.bands)) {
          const c = COLORS[Math.max(0, Object.keys(names).indexOf(n) - 1) % COLORS.length];
          series.push({ label: `${n} 97.5 %`, stroke: c, width: 0, points: { show: false } },
            { label: `${n} 2.5 %`, stroke: c, width: 0, points: { show: false } });
          bands.push({ series: [series.length - 2, series.length - 1], fill: `${c}33` });
        }
        if (p.observed && cols.length > series.length) {
          series.push({ label: 'observed', stroke: OBS, paths: () => null, points: { show: true, size: 7, fill: OBS } });
        }
        const resNote = (q) => `${q.source === 'fine' ? 'full resolution' : 'coarse grid'} · ${q.n.toLocaleString()} of ${q.n_total.toLocaleString()} points drawn`
          + (hidden ? ' · t = 0 not shown on the log axis' : '');
        card.note.textContent = resNote(p);
        if (X.view.observed && v.startsWith('P_')) {
          card.append(el('p', { class: 'hint' }, `the measured protein is total protein: tick "${label(`Ptotal_${v.slice(2)}`)}" to see its data`));
        }
        const ally = [];
        for (const c of cols.slice(1)) for (let i = 0; i < c.length; i += Math.max(1, Math.floor(c.length / 2000))) if (c[i] !== null) ally.push(c[i]);
        const t = cols[0], full = [t[0], t[t.length - 1]];
        const refetch = async (u) => { // zoom or pan: the visible range at full detail
          const { min, max } = u.scales.x;
          const span = full[1] - full[0];
          if (Math.abs(min - full[0]) <= 1e-9 * span && Math.abs(max - full[1]) <= 1e-9 * span && !u._zoomed) return;
          u._zoomed = true;
          let q;
          try { [q] = await fetchPlots([v], min, max, u.width); } catch (e) { return; }
          if (!q || id !== X.drawId) return;
          u._busy = true; u.setData(columns(q, logx).cols, false); u._busy = false;
          card.note.textContent = resNote(q);
        };
        card.plot = makePlot(card.holder, {
          scales: { x: { time: false, ...scale(X.view.xscale, Array.from(cols[0])) }, y: scale(X.view.yscale, ally) },
          axes: axes(logx ? 'Time (min, t = 0 not shown)' : 'Time (min)', AXIS[X.view.quantity]),
          series, bands,
          hooks: { setScale: [(u, key) => { if (key === 'x' && u._ready && !u._busy) { clearTimeout(u._zt); u._zt = setTimeout(() => refetch(u), 150); } }] },
        }, cols);
        card.plot._ready = true;
      }
    }
    if (impactToo && id === X.drawId) await drawImpact(id);
  }

  // --------------------------------------------------------------------------------------------- impact

  async function drawImpact(id) {
    const box = $('#xp-impact');
    const scen = X.result.scenarios.filter((x) => x !== 'baseline');
    if (!scen.length) { box.hidden = true; return; }
    box.hidden = false;
    let r;
    try {
      r = await getJSON(`/api/explorer/impact?${qs({ key: X.key, scenario: X.view.impactScenario, modality: X.view.modality })}`);
    } catch (e) { status(e.message, 'error'); return; }
    if (id !== X.drawId) return;
    const modSel = select('xp-mod', [['mrna', 'mRNA'], ['protein', 'protein']], X.view.modality,
      { onchange: (ev) => { X.view.modality = ev.target.value; drawAll(); } });
    const scenSel = select('xp-impact-scen', scen.map((n) => [n, n]), r.scenario,
      { onchange: (ev) => { X.view.impactScenario = ev.target.value; drawAll(); } });
    const deltaHolder = el('div', { class: 'xp-plot' }), scatterHolder = el('div', { class: 'xp-plot' });
    const deltaCard = el('div', { class: 'xp-card' }, el('div', { class: 'xp-card-head' }, el('h3', {}, 'Change over time (perturbed − baseline)'),
      el('span', {}, el('button', { type: 'button', onclick: () => saveFigure('delta', [], 'png', deltaCard.plot) }, 'PNG'),
        el('button', { type: 'button', onclick: () => saveFigure('delta', [], 'pdf', deltaCard.plot) }, 'PDF'))), deltaHolder);
    const scatterCard = el('div', { class: 'xp-card' }, el('div', { class: 'xp-card-head' }, el('h3', {}, 'Impact: end-point log₂ ratio against area of |Δ|'),
      el('span', {}, el('button', { type: 'button', onclick: () => saveFigure('impact', [], 'png') }, 'PNG'),
        el('button', { type: 'button', onclick: () => saveFigure('impact', [], 'pdf') }, 'PDF'))), scatterHolder);
    const table = el('table', {}, el('thead', {}, el('tr', {}, ['Gene', 'log₂ ratio (end)', 'Area |Δ|'].map((h) => el('th', { scope: 'col' }, h)))),
      el('tbody', {}, r.top.map((x) => el('tr', {}, el('td', {}, x.gene),
        el('td', {}, x.log2_end === null ? '–' : x.log2_end.toFixed(3)), el('td', {}, x.area === null ? '–' : x.area.toPrecision(4))))));
    box.replaceChildren(el('h2', {}, 'Impact across proteins'),
      el('div', { class: 'xp-row' }, el('label', {}, 'Scenario ', scenSel), el('label', {}, 'Layer ', modSel)),
      el('div', { class: 'xp-grid2' }, deltaCard, scatterCard), el('h3', {}, 'Top 15 by |log₂ ratio| at the end time'), table);

    // Δ over time: the 15 largest |Δ| in colour, the rest grey
    const logx = X.view.xscale === 'log';
    const keep = r.time.map((t) => !(logx && t <= 0));
    const t = r.time.filter((_, i) => keep[i]);
    const genes = Object.keys(r.delta); // the 15 strongest; the others as one grey band (min–max)
    const series = [{}, ...genes.map((g, k) => ({ label: g, stroke: COLORS[k % COLORS.length], width: 1.6 }))];
    const cols = [t, ...genes.map((g) => r.delta[g].filter((_, i) => keep[i]))];
    const bands = [];
    if (r.envelope) {
      cols.push(r.envelope.hi.filter((_, i) => keep[i]), r.envelope.lo.filter((_, i) => keep[i]));
      series.push({ label: `other ${r.envelope.n} (max)`, stroke: `${BASE}88`, width: 0.6 },
        { label: `other ${r.envelope.n} (min)`, stroke: `${BASE}88`, width: 0.6 });
      bands.push({ series: [series.length - 2, series.length - 1], fill: `${BASE}33` });
    }
    deltaCard.plot = makePlot(deltaHolder, { scales: { x: { time: false, ...scale(X.view.xscale, t) }, y: scale(X.view.yscale, cols.slice(1).flat()) },
      axes: axes(logx ? 'Time (min, t = 0 not shown)' : 'Time (min)', `Δ ${X.view.modality === 'mrna' ? 'mRNA' : 'protein'}`),
      series, bands, legend: { show: false } }, cols);

    // impact scatter (x sorted for uPlot), the top 15 labelled
    const pts = r.rows.filter((x) => x.log2_end !== null && x.area !== null).sort((a, b) => a.log2_end - b.log2_end);
    const labelled = new Set(r.top.map((x) => x.gene));
    const ink = css('--pkv-ink', '#1b1f27');
    makePlot(scatterHolder, {
      scales: { x: { time: false }, y: {} }, legend: { show: false },
      axes: axes('log₂(perturbed / baseline) at the end time', 'Area of |Δ| over time'),
      series: [{}, { label: 'genes', stroke: '#14667d', paths: () => null, points: { show: true, size: 6, fill: '#14667d' } }],
      hooks: { draw: [(u) => {
        const ctx = u.ctx;
        ctx.save(); ctx.fillStyle = ink; ctx.font = `${10 * devicePixelRatio}px DejaVu Sans, sans-serif`;
        pts.forEach((p) => {
          if (!labelled.has(p.gene)) return;
          ctx.fillText(p.gene, u.valToPos(p.log2_end, 'x', true) + 5, u.valToPos(p.area, 'y', true) - 4);
        });
        ctx.restore();
      }] } }, [pts.map((p) => p.log2_end), pts.map((p) => p.area)]);
  }

  document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && document.getElementById('xp-scrim') && !$('#xp-scrim').hidden) drawer(null); });
  document.addEventListener('keydown', (e) => { // Ctrl/Cmd+K: search variables (as in SBML4Humans)
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k' && document.getElementById('xp-search')
        && !document.querySelector('section[data-panel="explorer"]').hidden) {
      e.preventDefault(); drawer('vars'); document.getElementById('xp-search').focus();
    }
  });
  window.addEventListener('resize', () => { if (X.result) clearTimeout(X.rs), X.rs = setTimeout(drawAll, 250); });
  window.explorer = { show };
})();
