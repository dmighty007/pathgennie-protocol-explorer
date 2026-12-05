// Real Chromium, Web Worker and IndexedDB smoke tests, with no npm dependencies.
// Run with: node tests/browser.mjs (requires Chromium and Node.js with WebSocket).
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {createServer} from 'node:http';
import {readFile, mkdtemp, rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join, extname} from 'node:path';
import {fileURLToPath} from 'node:url';
import {setTimeout as delay} from 'node:timers/promises';

const staticRoot = fileURLToPath(new URL('../static/', import.meta.url));
const profile = await mkdtemp(join(tmpdir(), 'protocol-browser-'));
const server = createServer(async (request, response) => {
  try {
    const path = new URL(request.url, 'http://localhost').pathname;
    const file = join(staticRoot, path === '/' ? 'index.html' : path);
    if (!file.startsWith(staticRoot)) throw Error('Invalid path');
    const content = await readFile(file);
    response.setHeader('Content-Type', {'.js': 'text/javascript', '.json': 'application/json',
      '.css': 'text/css', '.html': 'text/html'}[extname(file)] || 'application/octet-stream');
    response.end(content);
  } catch { response.writeHead(404).end(); }
});
await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
const origin = `http://127.0.0.1:${server.address().port}`;
const browser = spawn(process.env.CHROMIUM || 'chromium', ['--headless', '--no-sandbox', '--disable-gpu',
  '--disable-dev-shm-usage', '--remote-debugging-port=0', `--user-data-dir=${profile}`, 'about:blank'],
{stdio: ['ignore', 'ignore', 'pipe']});
let socket;
try {
  const endpoint = await new Promise((resolve, reject) => {
    let stderr = '';
    const timeout = setTimeout(() => reject(Error(`Chromium did not start: ${stderr}`)), 15000);
    const finish = value => { clearTimeout(timeout); resolve(value); };
    browser.on('error', error => { clearTimeout(timeout); reject(error); });
    browser.on('exit', code => { clearTimeout(timeout); reject(Error(`Chromium exited (${code}): ${stderr}`)); });
    browser.stderr.on('data', data => {
      stderr += data;
      const match = stderr.match(/DevTools listening on (ws:\/\/\S+)/);
      if (match) finish(match[1]);
    });
  });
  socket = new WebSocket(endpoint);
  await new Promise((resolve, reject) => { socket.onopen = resolve; socket.onerror = reject; });
  let serial = 0, session;
  const pending = new Map(), errors = [];
  socket.onmessage = ({data}) => {
    const message = JSON.parse(data);
    if (message.method === 'Runtime.exceptionThrown') errors.push(message.params.exceptionDetails);
    if (!message.id) return;
    const callback = pending.get(message.id);
    if (!callback) return;
    pending.delete(message.id);
    if (message.error) callback.reject(Error(message.error.message)); else callback.resolve(message.result);
  };
  const send = (method, params = {}, sessionId = session) => new Promise((resolve, reject) => {
    const id = ++serial;
    const timeout = setTimeout(() => { pending.delete(id); reject(Error(`CDP timed out: ${method}`)); }, 15000);
    pending.set(id, {resolve: result => { clearTimeout(timeout); resolve(result); },
      reject: error => { clearTimeout(timeout); reject(error); }});
    socket.send(JSON.stringify({id, method, params, sessionId}));
  });
  const {targetId} = await send('Target.createTarget', {url: 'about:blank'});
  ({sessionId: session} = await send('Target.attachToTarget', {targetId, flatten: true}));
  await send('Runtime.enable');
  await send('Page.enable');
  await send('Emulation.setDeviceMetricsOverride', {width: 1440, height: 1100, deviceScaleFactor: 1, mobile: false});
  const evaluate = async expression => {
    const result = await send('Runtime.evaluate', {expression, awaitPromise: true, returnByValue: true});
    if (result.exceptionDetails) throw Error(JSON.stringify(result.exceptionDetails));
    return result.result.value;
  };
  const waitFor = async expression => {
    const end = Date.now() + 60000;
    do { if (await evaluate(expression)) return; await delay(100); } while (Date.now() < end);
    throw Error(`Browser condition timed out: ${expression}\n${await evaluate("document.getElementById('error')?.textContent")}`);
  };
  await send('Page.navigate', {url: origin});
  await waitFor("document.getElementById('history-plot')?.on && document.getElementById('saved')?.value === 'preview'");
  assert.equal(await evaluate("document.getElementById('error').hidden"), true);
  assert.equal(await evaluate("document.getElementById('stages').children.length"), 0);
  assert.equal(await evaluate("document.getElementById('surface-plot').data.some(t => t.name?.startsWith('Walker'))"), false);
  assert.equal(await evaluate("document.getElementById('source-tag').textContent"), 'Not sampled yet');
  await evaluate(`document.getElementById('saved').value = 'demo';
    document.getElementById('saved').dispatchEvent(new Event('change'))`);
  await waitFor("document.getElementById('stages').children.length > 3");
  await evaluate("document.getElementById('play').click()");
  await waitFor("Number(document.getElementById('time').value) > 0 && Number(document.getElementById('time').value) < 1000");
  await evaluate(`document.getElementById('play').click();
    document.getElementById('time').value = 1000;
    document.getElementById('time').dispatchEvent(new Event('input'))`);
  await evaluate("document.getElementById('view-3d').click()");
  await waitFor("!!document.getElementById('surface-plot')._fullLayout.scene");
  await evaluate("document.getElementById('view-2d').click()");
  await waitFor("!!document.getElementById('surface-plot')._fullLayout.xaxis");
  await evaluate(`document.getElementById('potential').value = 'wolfe_quapp';
    document.getElementById('potential').dispatchEvent(new Event('change'))`);
  await waitFor("document.getElementById('run-title').textContent.includes('Wolfe')");
  assert.match(await evaluate("document.getElementById('preset-note').textContent"), /128 nodes, 5 iterations, 48 hidden/);
  assert.match(await evaluate("document.getElementById('estimate').textContent"), /6 consensus fits/);
  await evaluate(`document.getElementById('protocol').value = 'whole_path';
    document.getElementById('protocol').dispatchEvent(new Event('change'))`);
  await waitFor("document.getElementById('cv-mode').value === 'target' && document.querySelector('[name=discovery_walkers]').value === '5'");
  await evaluate("document.getElementById('quick').click()");
  await waitFor("document.querySelector('[name=discovery_walkers]').value === '3'");
  assert.equal(await evaluate("document.getElementById('protocol').value"), 'whole_path');
  assert.equal(await evaluate("document.getElementById('cv-mode').value"), 'target');
  assert.equal(await evaluate("document.querySelector('[name=tau2]').value"), '2');
  assert.equal(await evaluate("document.querySelector('[name=max_trial]').value"), '20');
  assert.equal(await evaluate("document.querySelector('[name=sigma]').value"), '0.01');
  await evaluate(`const alignment = document.getElementById('trajectory-alignment');
    alignment.value = 'dtw'; alignment.dispatchEvent(new Event('input', {bubbles: true}));
    document.getElementById('quick').click()`);
  assert.equal(await evaluate("document.getElementById('trajectory-alignment').value"), 'dtw');
  assert.equal(await evaluate("document.querySelector('[name=dtw_window]').disabled"), false);
  await evaluate(`document.getElementById('new-seed').checked = false;
    document.getElementById('consensus-fit').value = 'spline';
    document.querySelector('[name=iterations]').value = 1;
    document.getElementById('config-form').requestSubmit()`);
  await waitFor("document.body.classList.contains('busy')");
  await waitFor("!document.body.classList.contains('busy')");
  assert.equal(await evaluate("document.getElementById('error').hidden"), true);
  assert.equal(await evaluate(`(async () => {
    const backend = await import('./backend.js'), id = document.getElementById('saved').value;
    const data = await backend.jobData(id);
    return (await backend.job(id)).status === 'complete' && data.config.protocol === 'whole_path'
      && data.config.cv_mode === 'target' && data.config.alignment === 'dtw'
      && data.stages[0].walkers.length === 3 && data.stages[0].fit.alignment === 'dtw'
      && !!data.stages[0].fit.temporal && data.stages[0].fit.aligned_target.length === 100;
  })()`), true);
  // Single-discovery mode must fit the discovery arrival too, with DTW and the direct fitter selected above.
  await evaluate(`document.getElementById('protocol').value = 'surface';
    document.getElementById('protocol').dispatchEvent(new Event('change'));
    document.getElementById('config-form').requestSubmit()`);
  await waitFor("document.body.classList.contains('busy')");
  await waitFor("!document.body.classList.contains('busy')");
  assert.equal(await evaluate(`(async () => {
    const backend = await import('./backend.js'), id = document.getElementById('saved').value;
    const data = await backend.jobData(id);
    return (await backend.job(id)).status === 'complete' && data.config.protocol === 'surface'
      && data.stages[0].walkers.length === 1 && data.stages[0].walkers[0].smooth.length > 0
      && data.stages[0].fit.method === 'spline' && data.stages[0].fit.alignment === 'dtw';
  })()`), true);
  await evaluate(`document.getElementById('potential').value = 'three_hole';
    document.getElementById('potential').dispatchEvent(new Event('change'))`);
  await waitFor("document.getElementById('run-title').textContent.includes('Three-hole')");
  // Use a deterministic small run, including an actual worker and persistent IndexedDB writes.
  await evaluate(`document.getElementById('quick').click()`);
  // Drawing must use current form endpoints, and a cancelled stroke must not become a path.
  await evaluate(`document.getElementById('start-x').value = -.9;
    document.getElementById('probe').click()`);
  await waitFor("document.getElementById('surface-plot').classList.contains('drawing') && document.getElementById('surface-plot')._fullLayout.dragmode === false");
  assert.equal(await evaluate("document.getElementById('surface-plot').data.at(-1).x[0]"), -.9);
  await evaluate("document.getElementById('surface-plot').scrollIntoView({block: 'center'})");
  const stroke = await evaluate(`(() => {
    const el = document.getElementById('surface-plot'), rect = el.getBoundingClientRect();
    const {xaxis: x, yaxis: y} = el._fullLayout;
    return [[-.8, -.2], [-.4, -.3], [0, -.35], [.4, -.3], [.8, -.2]]
      .map(p => ({x: rect.left + x._offset + x.l2p(p[0]), y: rect.top + y._offset + y.l2p(p[1])}));
  })()`);
  const draw = async cancel => {
    await send('Input.dispatchMouseEvent', {type: 'mousePressed', ...stroke[0], button: 'left', buttons: 1, clickCount: 1});
    for (const point of stroke.slice(1)) await send('Input.dispatchMouseEvent', {type: 'mouseMoved', ...point, button: 'left', buttons: 1});
    if (cancel) await evaluate(`document.getElementById('surface-plot').dispatchEvent(new PointerEvent('pointercancel', {bubbles: true, pointerId: 1}))`);
    await send('Input.dispatchMouseEvent', {type: 'mouseReleased', ...stroke.at(-1), button: 'left', buttons: 0, clickCount: 1});
  };
  await draw(true);
  await waitFor("!document.getElementById('surface-plot').classList.contains('drawing')");
  assert.match(await evaluate("document.getElementById('guess').textContent"), /Initial path · discovery/);
  await evaluate("document.getElementById('probe').click()");
  await waitFor("document.getElementById('surface-plot')._fullLayout.dragmode === false");
  await draw(false);
  assert.match(await evaluate("document.getElementById('guess').textContent"), /Initial path · drawn/);
  assert.match(await evaluate("document.getElementById('estimate').textContent"), /3 consensus fits/);
  await evaluate(`document.getElementById('guess-clear').click();
    document.getElementById('start-x').value = -1.0481`);
  await evaluate(`for (const [name, value] of Object.entries({iterations: 1, walkers: 3, discovery_walkers: 2,
      min_arrivals: 2, nodes: 64, principal_images: 64, max_cycle: 1000, zts_iterations: 20, seed: 42}))
      document.querySelector('[name=' + name + ']').value = value;
    document.getElementById('new-seed').checked = false;
    document.getElementById('consensus-fit').value = 'spline';
    document.getElementById('config-form').requestSubmit()`);
  await waitFor("document.body.classList.contains('busy')");
  await waitFor("document.getElementById('surface-caption').textContent.includes('walkers propagating together') && document.getElementById('surface-plot').data.some(t => t.name?.includes('(propagating)'))");
  const headPosition = `JSON.stringify(document.getElementById('surface-plot').data.find(t => t.mode === 'markers' && t.marker?.symbol === 'square')?.x)`;
  assert.equal(await evaluate("document.getElementById('surface-plot').data.find(t => t.mode === 'markers' && t.marker?.symbol === 'square').x.length"), 2);
  assert.equal(await evaluate(`document.getElementById('surface-plot').data.filter(t => t.name?.includes('(propagating)'))
    .every(t => t.opacity <= .4 && t.line.width <= 1)`), true, 'all walker trails must be thin and translucent');
  assert.ok(await evaluate("document.getElementById('surface-plot').data.find(t => t.mode === 'markers' && t.marker?.symbol === 'square').marker.size <= 5"));
  const movingHead = await evaluate(headPosition);
  await evaluate(`window.__arrivalFrames = [];
    new MutationObserver(() => {
      const caption = document.getElementById('surface-caption').textContent;
      if (caption.includes('ensemble complete')) window.__arrivalFrames.push(caption);
    }).observe(document.getElementById('surface-caption'), {childList: true, characterData: true, subtree: true})`);
  await delay(350);
  assert.notEqual(await evaluate(headPosition), movingHead, 'the ensemble must propagate smoothly before fitting');
  assert.equal(await evaluate(`(async () => {
    const backend = await import('./backend.js'), id = (await backend.runs()).find(r => r.status === 'running').id;
    const live = await backend.jobLive(id), status = await backend.job(id);
    return live.mode === 'propagation' && live.walkers.length === 2 && live.done.length === 0 && status.phase === 'discovery';
  })()`), true, 'fitting must wait for the visible arrival');
  await waitFor("!document.body.classList.contains('busy')");
  assert.ok(await evaluate('window.__arrivalFrames.length >= 3'), 'each ensemble must visibly complete before fitting or finishing');
  assert.equal(await evaluate("document.getElementById('error').hidden"), true);
  assert.notEqual(await evaluate("document.getElementById('m-zts').textContent"), '—');
  assert.match(await evaluate("document.getElementById('fit-note').textContent"), /Fit RMS error .* nm/);
  assert.equal(await evaluate("document.getElementById('stages').children.length"), 3);
  assert.equal(await evaluate(`(async () => {
    const backend = await import('./backend.js'), id = document.getElementById('saved').value;
    const status = await backend.job(id), data = await backend.jobData(id);
    const exported = JSON.parse(await (await backend.exportRun(id)).text());
    return status.status === 'complete' && !!data.zts && !!exported.arrays.zts && !!exported.arrays.fits
      && data.zts.convergence_criterion === 'max_image_displacement'
      && Number.isFinite(data.zts.max_perpendicular_gradient)
      && exported.data.scientific_notes.sampling.includes('Biased')
      && document.getElementById('energy-note').textContent.includes('normal gradient');
  })()`), true);
  const completed = await evaluate("document.getElementById('saved').value");
  await send('Page.reload', {ignoreCache: true});
  await waitFor("document.getElementById('saved')?.value === 'preview' && !!document.getElementById('history-plot')?.on");
  await evaluate(`document.getElementById('saved').value = ${JSON.stringify(completed)};
    document.getElementById('saved').dispatchEvent(new Event('change'))`);
  await waitFor("document.getElementById('stages').children.length === 3 && document.getElementById('run-title').textContent.includes('Three-hole')");
  assert.notEqual(await evaluate("document.getElementById('m-zts').textContent"), '—');
  assert.equal(await evaluate(`(async () => {
    const backend = await import('./backend.js');
    const exported = JSON.parse(await (await backend.exportRun(${JSON.stringify(completed)})).text());
    return exported.status.status === 'complete' && !!exported.data.zts && !!exported.arrays.zts;
  })()`), true);
  // A restored page must release its stopped worker and let the user start another run.
  await evaluate(`document.querySelector('[name=iterations]').value = 30;
    document.getElementById('consensus-fit').value = 'neural';
    document.querySelector('[name=epochs]').value = 10000;
    document.querySelector('[name=hidden_dim]').value = 128;
    document.querySelector('[name=lr]').value = .000001;
    document.querySelector('[name=patience]').value = 200;
    document.getElementById('config-form').requestSubmit()`);
  await waitFor("document.body.classList.contains('busy') && !document.getElementById('stop').disabled");
  await evaluate(`window.dispatchEvent(new PageTransitionEvent('pagehide', {persisted: true}));
    window.dispatchEvent(new PageTransitionEvent('pageshow', {persisted: true}))`);
  await waitFor("!document.body.classList.contains('busy')");
  assert.equal(await evaluate(`(async () => (await (await import('./backend.js')).job(
    document.getElementById('saved').value)).status)()`), 'interrupted');
  await evaluate("document.getElementById('config-form').requestSubmit()");
  await waitFor("document.body.classList.contains('busy') && !document.getElementById('stop').disabled");
  await waitFor("document.getElementById('surface-caption').textContent.includes('arrivals complete; neural fitting') && document.getElementById('surface-plot').data.some(t => t.name === 'Neural fit in progress')");
  const headBefore = await evaluate(headPosition);
  assert.ok(headBefore);
  await delay(350);
  assert.equal(await evaluate(headPosition), headBefore, 'arrived walkers must stay at their endpoints while fitting');
  assert.match(await evaluate("document.getElementById('surface-caption').textContent"), /epoch \d+ \/ 10000.*loss/);
  await evaluate("document.getElementById('stop').click()");
  await waitFor("!document.body.classList.contains('busy')");
  assert.equal(await evaluate(`(async () => (await (await import('./backend.js')).job(
    document.getElementById('saved').value)).status)()`), 'cancelled');
  assert.deepEqual(errors, []);
  console.log('Browser checks passed: smooth propagation, visible arrival before fitting, stationary arrivals during fitting, empty startup, optional demo, 2D/3D, presets, playback, drawing/cancellation, complete run, saved data after reload, page restoration, restart and cancellation.');
} finally {
  socket?.close();
  const exited = new Promise(resolve => browser.once('exit', resolve));
  if (browser.exitCode === null) { browser.kill(); await exited; }
  await new Promise(resolve => server.close(resolve));
  await rm(profile, {recursive: true, force: true, maxRetries: 5, retryDelay: 100});
}
