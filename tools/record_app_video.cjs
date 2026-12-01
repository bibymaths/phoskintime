// Record the PhosKinTime app video tutorial (docs/assets/video/phoskintime-app.{webm,mp4}). Maintainer tool, modelled
// on KinOpt's tools/record_app_video.cjs.
//
// Needs Node with Playwright and its Chromium, and ffmpeg. Usage, from the repository root:
//   rm -rf /tmp/phoskintime-video-app /tmp/phoskintime-video && mkdir -p /tmp/phoskintime-video-app
//   pixi run phoskintime app --workspace /tmp/phoskintime-video-app --no-browser --port 0
//   PLAYWRIGHT=/path/to/node_modules/playwright LANG=en_US.UTF-8 \
//     node tools/record_app_video.cjs "<URL printed by the app>" /tmp/phoskintime-video
// The script writes the raw recording (/tmp/phoskintime-video/*.webm) and /tmp/phoskintime-video/marks.json: the
// seconds (from the start of the recording) where the wait for the run starts and ends. The waiting is cut out
// (the caption says so), keeping WAIT_KEEP seconds after the start and 3 s before the end of the wait:
//   A=<wait_start + 8>  B=<wait_end - 3>   (from marks.json)
//   ffmpeg -i /tmp/phoskintime-video/*.webm -filter_complex \
//     "[0:v]trim=0:$A,setpts=PTS-STARTPTS[a];[0:v]trim=start=$B,setpts=PTS-STARTPTS[b];[a][b]concat=n=2:v=1[v]" \
//     -map "[v]" -c:v libvpx-vp9 -crf 40 -b:v 0 -an docs/assets/video/phoskintime-app.webm
//   ffmpeg -i docs/assets/video/phoskintime-app.webm -c:v libx264 -crf 28 -preset slow -pix_fmt yuv420p \
//     -movflags +faststart -an docs/assets/video/phoskintime-app.mp4
// The captions are drawn by this script, not by the app; the workspace is shown as ~/phoskintime-app. The example's
// values are invented curves: the fit itself means nothing.
const fs = require('fs');
const path = require('path');
const { chromium } = require(process.env.PLAYWRIGHT || 'playwright');
const [url, videoDir] = process.argv.slice(2);
const W = 1280, H = 720;
(async () => {
  const browser = await chromium.launch({ slowMo: 120, args: ['--lang=en-US'], env: { ...process.env, LANG: 'en_US.UTF-8', LANGUAGE: 'en_US', LC_ALL: 'en_US.UTF-8' } });
  const context = await browser.newContext({ viewport: { width: W, height: H }, locale: 'en-US',
    recordVideo: { dir: videoDir, size: { width: W, height: H } } });
  const page = await context.newPage();
  // Show the workspace as ~/phoskintime-app from the first frame on (the app writes the real path after loading).
  await page.addInitScript(() => {
    const fix = () => { const w = document.querySelector('#workspace');
      if (w && w.textContent !== '~/phoskintime-app') w.textContent = '~/phoskintime-app'; };
    document.addEventListener('DOMContentLoaded', () => {
      fix(); new MutationObserver(fix).observe(document.body, { childList: true, subtree: true, characterData: true });
    });
  });
  const t0 = Date.now();
  const marks = {};
  const mark = (name) => { marks[name] = (Date.now() - t0) / 1000; };
  const wait = (ms) => page.waitForTimeout(ms);
  const mask = () => page.evaluate(() => { const w = document.querySelector('#workspace'); if (w) w.textContent = '~/phoskintime-app'; });
  // Caption bar drawn by this recording script (not part of the app).
  const caption = async (text, ms = 3500) => {
    await page.evaluate((t) => {
      let el = document.getElementById('__caption');
      if (!el) {
        el = document.createElement('div'); el.id = '__caption';
        Object.assign(el.style, { position: 'fixed', left: '50%', bottom: '18px', transform: 'translateX(-50%)',
          maxWidth: '1000px', background: 'rgba(27,31,39,0.92)', color: '#fff', padding: '10px 18px',
          borderRadius: '8px', font: '500 17px system-ui, sans-serif', zIndex: 9999, textAlign: 'center',
          boxShadow: '0 6px 24px rgba(0,0,0,0.3)' });
        document.body.appendChild(el);
      }
      el.textContent = t;
      const w = document.querySelector('#workspace'); if (w) w.textContent = '~/phoskintime-app';
    }, text);
    await wait(ms);
  };
  const scrollTo = (sel) => page.evaluate((s) => document.querySelector(s).scrollIntoView({ block: 'center' }), sel);

  await page.goto(url);
  await page.waitForSelector('#new-example');
  await mask();
  await caption('The PhosKinTime app: a guided network-model run in the browser (local only; the link carries a session token)', 4500);
  await caption('Step 1 · Project: create one from the synthetic example (invented curves, for trying the app)', 3500);
  await page.fill('#new-name', 'example');
  await page.click('#new-example');
  await page.waitForSelector('#inputs .input-row');
  await mask();
  await caption('Step 2 · Inputs: networks, MS and RNA data, KinOpt and TFOpt workbooks; upload them or give a path in the workspace', 5000);
  await scrollTo('#basic');
  await caption('Main settings: model family, optimizer, starts, cores, seed, profiles, orphan TFs, observation model', 4500);
  await page.fill('#basic input[name=n_starts]', '2');
  await page.dispatchEvent('#basic input[name=n_starts]', 'change');
  await caption('Here: 2 multistart starts for a quick example run', 3000);
  await page.click('details.advanced summary');
  await caption('Advanced options (networkmodel.options) are folded away', 3000);
  await page.click('details.advanced summary');
  await page.click('#save');
  await page.waitForFunction(() => document.querySelector('#setup-msg').textContent.includes('Saved'));
  await caption('Saved into the project\'s config.toml; every other value keeps the template\'s', 3500);
  await page.click('[data-panel=setup] [data-goto=validation]');
  await mask();
  await caption('Step 3 · Validation: the checks of `phoskintime validate`, without fitting', 3000);
  await page.click('#validate');
  await page.waitForFunction(() => document.querySelector('#validation-msg').textContent.length > 0, null, { timeout: 300000 });
  await caption('Errors, warnings and what a run would read (counts of proteins, sites, edges, …)', 4500);
  await scrollTo('#counts-card');
  await wait(2000);
  await page.click('[data-panel=validation] [data-goto=run]');
  await mask();
  await caption('Step 4 · Run: python -m networkmodel.runner with the project\'s config.toml, into runs/<name>/', 3500);
  await page.fill('#run-name', 'first-run');
  await page.click('#start');
  mark('wait_start');
  await caption('The live console log; the run can be stopped. A run takes a few minutes: the waiting is cut here', 3000);
  await page.waitForFunction(() => !document.querySelector('#to-results').disabled
    || /failed|stopped/.test(document.querySelector('#run-state').textContent), null, { timeout: 3600000 });
  mark('wait_end');
  await page.evaluate(() => { const l = document.querySelector('#log'); l.scrollTop = l.scrollHeight; });
  await caption('The run finished; its results are in runs/first-run/', 3500);
  await page.click('#to-results');
  await page.waitForSelector('#summary .stat');
  await mask();
  await caption('Step 5 · Results: the objective, the multistart (converged, accepted) and the parameter labels', 5000);
  await scrollTo('#tabs');
  await caption('Parameters with their values, bounds and identifiability labels', 3500);
  await page.click('#tabs button:nth-child(2)');
  await caption('Every multistart start: objective, convergence status, acceptance', 3500);
  await page.click('#tabs button:nth-child(3)');
  await caption('Artefacts this run does not have (no posterior sampling, no sensitivity analysis, …)', 3500);
  await scrollTo('#analyses');
  await caption('Analyses and exports run in the background with their options filled from the run', 4000);
  await page.click('#analyses .analysis-row:nth-child(1) button');
  await page.waitForSelector('#analysis-log:not([hidden])');
  await page.waitForFunction(() => !/running/.test(document.querySelector('#analysis-log-title').textContent), null, { timeout: 600000 });
  await scrollTo('#analysis-log');
  await caption('Here: the summary table (phoskintime analyze summary), written to analysis/summary/', 4000);
  await scrollTo('#make-bundle');
  await page.click('#make-bundle');
  await page.waitForFunction(() => /check (passed|FAILED)/.test(document.querySelector('#bundle-msg').textContent), null, { timeout: 300000 });
  await page.hover('#download');
  await caption('The run bundle (.pkt.zip) is written, checked and ready to download', 4500);
  await page.evaluate(() => window.scrollTo(0, 0));
  await caption('Plots: open the bundle in phoskintime-vis (github.com/bibymaths/phoskintime-vis)', 4500);
  await caption('The example data are invented curves: the fit itself means nothing here', 3500);
  await context.close();
  await browser.close();
  fs.writeFileSync(path.join(videoDir, 'marks.json'), JSON.stringify(marks, null, 2));
  console.log(JSON.stringify(marks));
})().catch((e) => { console.error(e); process.exit(1); });
