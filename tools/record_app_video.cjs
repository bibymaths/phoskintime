// Record the PhosKinTime video tutorial (docs/assets/video/phoskintime-app.{webm,mp4}). Maintainer tool, modelled on
// KinOpt's tools/record_app_video.cjs. This file records the app segment; the whole video is made in four steps, all
// on the synthetic example (`phoskintime example`: invented curves, so neither fit nor predictions mean anything).
//
// Needs Node with Playwright and its Chromium, ffmpeg and the pixi default environment. From the repository root,
// with W a new, empty work folder:
//   pixi run phoskintime app --workspace $W/phoskintime-app --no-browser --port 0       # keep it running
//   PLAYWRIGHT=/path/to/node_modules/playwright node tools/record_app_video.cjs "<URL printed by the app>" $W
//   (stop the app)
//   python3 tools/video_capture.py $W --profiles $W/phoskintime-app/example/runs/first-run/analysis/profiles/milestone_profiles.md
//   PLAYWRIGHT=/path/to/node_modules/playwright node tools/video_terminal.cjs $W/pages.json $W
//   python3 tools/video_assemble.py $W
// tools/video_capture.py runs the script (docs/assets/video/example_library.py) and the command-line segment for real,
// tools/video_terminal.cjs draws their saved output in a terminal-like page, tools/video_assemble.py cuts the waits
// out of this recording ($W/marks.json) and joins the segments.
//
// The captions are drawn by this script, not by the app; the workspace is shown as ~/phoskintime-app. The profile
// likelihoods take many minutes; their waiting, like the other waits, is cut out (the captions say so).
const fs = require('fs');
const path = require('path');
const { chromium } = require(process.env.PLAYWRIGHT || 'playwright');
const [url, workDir] = process.argv.slice(2);
const W = 1280, H = 720;
const workspace = path.resolve(workDir, 'phoskintime-app');
const hidden = [[workspace, '~/phoskintime-app'], [path.resolve(__dirname, '..'), '~/phoskintime'],
  [require('os').homedir(), '~']];
(async () => {
  const browser = await chromium.launch({ slowMo: 90, args: ['--lang=en-US'],
    env: { ...process.env, LANG: 'en_US.UTF-8', LANGUAGE: 'en_US', LC_ALL: 'en_US.UTF-8' } });
  const raw = path.join(workDir, 'raw-app');
  fs.rmSync(raw, { recursive: true, force: true });
  const context = await browser.newContext({ viewport: { width: W, height: H }, locale: 'en-US', colorScheme: 'light',
    recordVideo: { dir: raw, size: { width: W, height: H } } });
  const page = await context.newPage();
  const t0 = Date.now();
  // Show no local path: replace the workspace, the repository and the home folder in every text of the page, also
  // where a log wraps a long path over several lines.
  await page.addInitScript((pairs) => {
    const rules = pairs.map(([real, name]) => [new RegExp([...real]
      .map((c) => c.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('\\n?'), 'g'), name]);
    const clean = (s) => rules.reduce((t, [re, name]) => t.replace(re, name), s);
    const fix = () => {
      const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
      for (let n = walk.nextNode(); n; n = walk.nextNode()) {
        const t = clean(n.textContent); if (t !== n.textContent) n.textContent = t;
      }
      for (const i of document.querySelectorAll('input')) {
        if (i.type !== 'file' && clean(i.value) !== i.value) i.value = clean(i.value);
      }
    };
    document.addEventListener('DOMContentLoaded', () => {
      fix(); new MutationObserver(fix).observe(document.body, { childList: true, subtree: true, characterData: true });
    });
  }, hidden);
  const now = () => (Date.now() - t0) / 1000;
  const marks = { start: 0, cuts: [] };
  const wait = (ms) => page.waitForTimeout(ms);
  // Wait for something long and mark the middle of the wait to be cut out.
  const cut = async (until, keepStart = 1.5, keepEnd = 1) => {
    const a = now() + keepStart;
    await until();
    const b = now() - keepEnd;
    if (b - a > 1) marks.cuts.push([a, b]);
    await wait(300);
  };
  // Caption bar drawn by this recording script (not part of the app).
  const caption = async (text, ms = 3500) => {
    await page.evaluate((t) => {
      let el = document.getElementById('__caption');
      if (!el) {
        el = document.createElement('div'); el.id = '__caption';
        Object.assign(el.style, { position: 'fixed', left: '50%', bottom: '18px', transform: 'translateX(-50%)',
          width: 'max-content', maxWidth: '1100px', background: 'rgba(27,31,39,0.93)', color: '#fff',
          padding: '10px 18px', borderRadius: '8px', font: '500 17px system-ui, sans-serif', zIndex: 9999,
          textAlign: 'center', boxShadow: '0 6px 24px rgba(0,0,0,0.3)' });
        document.body.appendChild(el);
      }
      el.textContent = t;
    }, text);
    await wait(ms);
  };
  const scrollTo = (sel, block = 'center') => page.evaluate(([s, b]) => document.querySelector(s)
    .scrollIntoView({ block: b, behavior: 'smooth' }), [sel, block]).then(() => wait(600));
  const card = (id) => page.evaluate((i) => document.querySelector(i).closest('.card')
    .scrollIntoView({ block: 'start', behavior: 'smooth' }), id).then(() => wait(600));

  await page.goto(url);
  await page.waitForSelector('#new-example');
  await wait(500);
  marks.start = now();
  await caption('Use 1 · The app: pixi run app, a guided page in the browser (local only; the link carries a session token)', 4000);
  await caption('Step 1 · Project: create one from the synthetic example (invented curves, for trying the app)', 2500);
  await page.fill('#new-name', 'example');
  await page.click('#new-example');
  await page.waitForSelector('#inputs .input-row');
  await caption('Step 2 · Inputs: networks, MS and RNA data, KinOpt and TFOpt workbooks', 3500);
  await scrollTo('#basic');
  await caption('Main settings: model family, fit engine (sbmlsim), starts, cores, seed, observation model', 3500);
  await page.fill('#basic input[name=n_starts]', '2');
  await page.dispatchEvent('#basic input[name=n_starts]', 'change');
  await caption('Here: 2 multistart starts for a quick example run', 2000);
  await page.click('#save');
  await page.waitForFunction(() => document.querySelector('#setup-msg').textContent.includes('Saved'));
  await caption('Saved into the project\'s config.toml', 2000);
  await page.click('[data-panel=setup] [data-goto=validation]');
  await caption('Step 3 · Validation: the checks of `phoskintime validate`, without fitting', 2000);
  await page.click('#validate');
  await cut(() => page.waitForFunction(() => document.querySelector('#validation-msg').textContent.length > 0, null,
    { timeout: 300000 }));
  await caption('Errors, warnings and what a run would read', 2500);
  await scrollTo('#counts-card');
  await wait(1500);
  await page.click('[data-panel=validation] [data-goto=run]');
  await caption('Step 4 · Run: one network-model run, fitted in sbmlsim, into runs/first-run/', 2500);
  await page.fill('#run-name', 'first-run');
  await page.click('#start');
  await caption('The live console log; a run can be stopped. The waiting is cut', 2000);
  await cut(() => page.waitForFunction(() => !document.querySelector('#to-results').disabled
    || /failed|stopped/.test(document.querySelector('#run-state').textContent), null, { timeout: 3600000 }), 8, 0.5);
  if (!/finished/.test(await page.textContent('#run-state'))) throw new Error('the run did not finish');
  await page.evaluate(() => { const l = document.querySelector('#log'); l.scrollTop = l.scrollHeight; });
  await scrollTo('#log');
  await caption('The run finished; it also wrote its SBML model and its run bundle', 3500);
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.click('#to-results');
  await page.waitForSelector('#summary .stat');
  await caption('Step 5 · Results: objective, multistart (converged, accepted) and parameter labels', 4000);
  await card('#tabs');
  await caption('Parameters with values and bounds; identifiability is "not assessed" until profiles are computed', 4000);
  await page.click('#tabs button:nth-child(2)');
  await caption('Every multistart start: objective, convergence status, acceptance', 3000);

  // ---- in-silico experiments (phoskintime.networkmodel.sim, sbmlsim)
  const experiment = async (preset, target, text, extra) => {
    await page.selectOption('#experiment-preset', preset);
    if (target) await page.selectOption('#experiment-target', target);
    if (extra) await extra();
    await caption(text, 2800);
    const before = await page.locator('#experiment-bundles li').count();
    await page.click('#experiment-run');
    await cut(() => page.waitForFunction((n) => document.querySelectorAll('#experiment-bundles li').length > n
      || document.querySelector('#experiment-msg .error'), before, { timeout: 600000 }), 1, 0.3);
    if (await page.locator('#experiment-msg .error').count()) throw new Error(await page.textContent('#experiment-msg'));
    await wait(1800);
  };
  await card('#experiment-form');
  await caption('Experiments: in-silico interventions on the fitted SBML model, simulated with sbmlsim (phoskintime simulate run)', 4500);
  await experiment('knockout', 'K2', 'Kinase knockout: K2 loses its catalytic activity');
  await experiment('inhibit', 'K1', 'Kinase inhibition: K1 inhibited by 80 %', () => page.fill('#experiment-fraction', '0.8'));
  await experiment('dose_response', 'K1', 'Dose response: K1 inhibited from 0 to 100 % (7 scenarios)');
  await experiment('knockdown', 'T1', 'Knockdown: transcription of the gene T1 halved', () => page.fill('#experiment-fraction', '0.5'));
  await experiment('pulse', 'K1', 'Pulse: the stimulus of K1 withdrawn after 30 min');
  await experiment('d5', null, 'Design D5: every kinase inhibited to 50 % and every gene\'s transcription halved');
  await scrollTo('#experiment-bundles');
  await caption('Each experiment writes an experiment bundle (.pke.zip): spec, model, trajectories, lineage', 4000);
  const link = page.locator('#experiment-bundles a', { hasText: 'dose_response' }).first();
  await link.hover();
  const downloading = page.waitForEvent('download');
  await link.click();
  await (await downloading).path();
  await caption('Download it; read it with `phoskintime simulate show` or in Python. Bands need posterior draws (none here)', 4500);

  // ---- profiles and identifiability, bundle
  await card('#analyses');
  await caption('Analyses and exports run in the background, with their options filled from the run', 3000);
  const row = page.locator('.analysis-row', { has: page.locator('strong', { hasText: /^profiles$/ }) });
  await row.locator('button', { hasText: 'Run' }).click();
  await page.waitForSelector('#analysis-log:not([hidden])');
  await scrollTo('#analysis-log', 'end');
  await caption('profiles: data-only profile likelihoods (identifiability) in sbmlsim; this takes many minutes: cut', 5000);
  await cut(() => page.waitForFunction(() => {
    const t = document.querySelector('#analysis-log-title').textContent;
    return t.startsWith('profiles') && !/running/.test(t);
  }, null, { timeout: 5400000, polling: 2000 }), 4, 0.5);
  const title = await page.textContent('#analysis-log-title');
  if (!/finished/.test(title)) throw new Error(`profiles: ${title}`);
  await scrollTo('#analysis-log', 'end');
  await caption('Finished: the identifiability labels are in analysis/profiles/ (shown in the command-line part)', 4500);
  await card('#make-bundle');
  await page.click('#make-bundle');
  await cut(() => page.waitForFunction(() => /check (passed|FAILED)/.test(document.querySelector('#bundle-msg')
    .textContent), null, { timeout: 300000 }));
  await page.hover('#download');
  await caption('The run bundle (.pkt.zip) is written, checked and ready to download', 3500);
  await page.evaluate(() => window.scrollTo({ top: 0, behavior: 'smooth' }));
  await caption('Plots: open the bundle in phoskintime-vis. Synthetic data: this fit itself means nothing', 3500);
  const video = page.video();
  await context.close();
  fs.renameSync(await video.path(), path.join(workDir, 'seg-app.webm'));
  fs.rmSync(raw, { recursive: true, force: true });
  await browser.close();
  fs.writeFileSync(path.join(workDir, 'marks.json'), JSON.stringify(marks, null, 2));
  console.log(JSON.stringify(marks));
})().catch((e) => { console.error(e); process.exit(1); });
