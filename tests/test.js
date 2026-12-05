// Scientific and configuration contracts of the explorer.   node tests/test.js   or   gjs -m tests/test.js
// An optional argument runs only the tests whose name contains it.
import {Engine, EnsemblePathRefiner, KB, PathCV, SplineConsensus, consensusLoss, consensusTargets, PrincipalCurve, Rng, Z_CAP_SLOPE, channels, linspace, makePotential,
  selectionProbs, zCapped, zeroTemperatureString} from '../static/lib/numerics.js';
import {defaults, potentialFor, runProtocol, sampleEnsemble, surface, validate} from '../static/lib/model.js';

const node = typeof process !== 'undefined' && !!process.versions?.node;
let readText, argv, say, here;
if (node) {
  const fs = await import('node:fs');
  readText = f => fs.readFileSync(new URL(f, import.meta.url), 'utf8');
  argv = process.argv.slice(2); say = t => console.log(t);
} else {
  const {default: GLib} = await import('gi://GLib');
  const {default: system} = await import('system');
  here = GLib.path_get_dirname(GLib.filename_from_uri(import.meta.url)[0]);
  readText = f => new TextDecoder().decode(GLib.file_get_contents(GLib.build_filenamev([here, f]))[1]);
  argv = system.programArgs; say = t => print(t);
}

const tests = [];
const test = (name, fn) => tests.push([name, fn]);
function assert(cond, msg = 'assertion failed') { if (!cond) throw Error(msg); }
function close(a, b, tol, msg = '') { assert(Math.abs(a - b) <= tol, `${msg} ${a} != ${b} (tol ${tol})`); }
function throws(fn, msg) { let ok = false; try { fn(); } catch { ok = true; } assert(ok, `expected an error: ${msg}`); }
const small = extra => Object.assign(defaults('three_hole'), {iterations: 1, walkers: 3, discovery_walkers: 2, min_arrivals: 2,
  nodes: 64, epochs: 200, principal_images: 64, max_cycle: 1000, zts_iterations: 20}, extra);
const fdGrad = (p, q, h = 1e-6) => [(p.energy(q[0] + h, q[1]) - p.energy(q[0] - h, q[1])) / (2 * h), (p.energy(q[0], q[1] + h) - p.energy(q[0], q[1] - h)) / (2 * h)];

for (const kind of ['muller_brown', 'wolfe_quapp', 'three_hole']) test(`analytic forces match the energy: ${kind}`, () => {
  const c = defaults(kind), p = potentialFor(c);
  for (const q of [[.2, .3], [-.7, 1.1], [.5, -.1]]) {
    const g = p.grad(...q), f = fdGrad(p, q);
    for (const d of [0, 1]) close(g[d], f[d], 1e-6 * Math.max(1, Math.abs(f[d])), `${kind} d${d}`);
  }
  const sf = surface(c, 20);
  assert(sf.z.length === 20 && sf.z.every(r => r.length === 20 && r.every(Number.isFinite)));
});

for (const change of [{temperature_K: NaN}, {iterations: 2.5}, {walkers: 1}, {epochs: true}, {start: [99, 99]}, {end: [.623, .028]},
  {nodes: 100000}, {sigma: 0}, {potential: 'arbitrary-code'}, {anything: 1}, {cv_mode: 'escape'}, {z_cap_nm2: -.1},
  {channel: 'smallest'}, {temperature_K: '300'}])
  test(`invalid parameters are rejected: ${JSON.stringify(change)}`, () => throws(() => validate({...defaults(), ...change}), JSON.stringify(change)));
test('z cap between 0 and the |z| tolerance is rejected', () => throws(() => validate({...defaults('wolfe_quapp'), z_cap_nm2: .01})));
for (const bad of [[[0, 0]], 'path', [[0, 0], [0]], [[0, 0], [true, 1]], [[0, 0], [99, 0]], [[0, 0], [NaN, 0]], Array(401).fill([0, 0])])
  test(`invalid initial paths are rejected: ${JSON.stringify(bad).slice(0, 30)}`, () => throws(() => validate({...defaults('three_hole'), initial_path: bad})));

test('new runs default to capped target sampling', () => {
  for (const k of ['muller_brown', 'three_hole']) assert(defaults(k).cv_mode === 'target' && defaults(k).z_cap_nm2 === .05);
});
test('recorded reference run is labelled hybrid, uncapped', () => {
  const d = JSON.parse(readText('../static/demo.json')).config;
  assert(d.cv_mode === 'hybrid' && d.z_cap_nm2 === 0);
});
test('z cap penalises only excess z', () => {
  const m = zCapped(cv => -Math.abs(1 - cv[0]), .05);
  assert(m([.5, .04]) === -.5 && m([.5, -.05]) === -.5);
  close(m([.5, .15]), -.5 - Z_CAP_SLOPE * .1, 1e-12);
  assert(zCapped(cv => -Math.abs(1 - cv[0]), 0)([.5, 9]) === -.5);
});
test('selection probabilities: softmax of min-max scaled metrics', () => {
  const p = selectionProbs([0, .5, 1], .1);
  close(p.reduce((a, b) => a + b), 1, 1e-12); assert(p[2] > p[1] && p[1] > p[0]);
  close(p[2] / p[1], Math.exp(5), 1e-9);
  assert(selectionProbs([3, 3, 3], .1).every(v => Math.abs(v - 1 / 3) < 1e-15));
});
test('channels keep the majority route and never average two', () => {
  const t = linspace(0, 1, 50), curve = (sign, k) => t.map(v => [v + .01 * k, sign * .6 * Math.sin(Math.PI * v) + .01 * k]);
  const curves = [...[0, 1, 2].map(k => curve(1, k)), ...[0, 1, 2, 3, 4].map(k => curve(-1, k))];
  assert(JSON.stringify(channels(curves, .3)) === '[1,1,1,0,0,0,0,0]');
  assert(JSON.stringify(channels(curves.slice(0, 3), .3)) === '[0,0,0]');
});
test('path CV: s runs 0 -> 1 along the path, z ~ 0 on it', () => {
  const path = linspace(0, 1, 50).map(v => [v, 2 * v]), cv = new PathCV(path);
  const [s0, z0] = cv.compute(path[0]), [s1] = cv.compute(path[49]), [sm, zm] = cv.compute([.5, 1]);
  close(s0, 0, .02); close(s1, 1, .02); close(sm, .5, .01); close(z0, 0, .01); close(zm, 0, .001);
  assert(cv.compute([.5, 1.3])[1] > .01);
});
test('principal curve: endpoints pinned, smooths noise', () => {
  const rng = new Rng(1), traj = linspace(0, 1, 400).map(v => [v, Math.sin(3 * v) + .02 * rng.normal()]);
  const pc = new PrincipalCurve({n_images: 64}).fit(traj);
  assert(pc.length === 64); assert(pc[0][0] === traj[0][0] && pc[63][1] === traj[399][1]);
  assert(Math.max(...pc.slice(2, -2).map(p => Math.abs(p[1] - Math.sin(3 * p[0])))) < .03);
});
test('neural consensus: back-propagation matches finite differences', () => {
  const m = new EnsemblePathRefiner({hidden_dim: 8, seed: 3}); m.start = [0, 0]; m.end = [1, .5]; m.init();
  const ts = linspace(0, 1, 7), c = ts.map(t => [Math.sin(3 * t), t * t]);
  const loss = () => { const p = m.forward(ts).pred; let s = 0; for (let k = 0; k < 7; k++) for (let d = 0; d < 2; d++) s += .5 * (p[2 * k + d] - c[k][d]) ** 2; return s; };
  const out = m.forward(ts), dp = new Float64Array(14);
  for (let k = 0; k < 7; k++) for (let d = 0; d < 2; d++) dp[2 * k + d] = out.pred[2 * k + d] - c[k][d];
  const g = m.params.map(q => new Float64Array(q.length)); m.backward(out, dp, g);
  m.params.forEach((q, j) => { for (let i = 0; i < q.length; i++) {
    const v = q[i]; q[i] = v + 1e-6; const a = loss(); q[i] = v - 1e-6; const b = loss(); q[i] = v;
    close(g[j][i], (a - b) / 2e-6, 1e-7, `param ${j}[${i}]`);
  } });
});
test('neural consensus fits an ensemble with pinned endpoints', () => {
  const rng = new Rng(4), curves = [0, 1, 2, 3].map(() => linspace(0, 1, 80).map(v => [v, Math.sin(Math.PI * v) + .02 * rng.normal()]));
  const m = new EnsemblePathRefiner({hidden_dim: 32, seed: 1}).fit(curves, {epochs: 1500, lr: 5e-3, start: [0, 0], end: [1, 0], patience: 200, smoothness_weight: 1e-5, consensus_mode: 'mean'});
  const p = m.transform(50);
  close(p[0][0], 0, 1e-6); close(p[49][0], 1, 1e-6);
  assert(Math.max(...p.map(q => Math.abs(q[1] - Math.sin(Math.PI * q[0])))) < .05, 'fit misses the sine');
});
test('direct consensus fit is the minimum of the network objective', () => {
  const rng = new Rng(5), curves = [0, 1, 2, 3, 4].map(() => linspace(0, 1, 120).map(v => [v, Math.sin(Math.PI * v) * (1 + .1 * rng.normal()) + .02 * rng.normal()]));
  const opts = {start: [0, 0], end: [1, 0], smoothness_weight: 1e-3, consensus_mode: 'mean'};
  const targets = consensusTargets(curves, 100, 'mean');
  const sp = new SplineConsensus({grid: 1024}).fit(curves, opts), loss = consensusLoss(ts => sp.at(ts), targets, 1e-3).loss;
  const nn = new EnsemblePathRefiner({hidden_dim: 32, seed: 1}).fit(curves, {...opts, epochs: 3000, lr: 3e-3, patience: 300});
  const nnLoss = consensusLoss(ts => nn.at(ts), targets, 1e-3).loss;
  assert(loss <= nnLoss * 1.02, `direct ${loss} vs network ${nnLoss}`);
  const p = sp.transform(64); close(p[0][0], 0, 1e-12); close(p[63][0], 1, 1e-12);
  // a true minimum: smooth perturbations of the interior raise the loss
  for (const [amp, f] of [[1e-3, 1], [-1e-3, 2], [5e-4, 5]]) {
    const q = ts => sp.at(ts).map((x, i) => [x[0], x[1] + amp * Math.sin(f * Math.PI * ts[i])]);
    assert(consensusLoss(q, targets, 1e-3).loss > loss, `perturbation ${amp}, ${f}`);
  }
});
test('a warm-started network needs fewer epochs', () => {
  const rng = new Rng(6), make = s => [0, 1, 2].map(() => linspace(0, 1, 100).map(v => [v, s * Math.sin(Math.PI * v) + .01 * rng.normal()]));
  const opts = {start: [0, 0], end: [1, 0], smoothness_weight: 1e-5, consensus_mode: 'mean', epochs: 3000, lr: 5e-4, patience: 50};
  const first = new EnsemblePathRefiner({hidden_dim: 32, seed: 1}).fit(make(1), opts);
  const cold = new EnsemblePathRefiner({hidden_dim: 32, seed: 2}).fit(make(1.03), opts);
  const warm = new EnsemblePathRefiner({hidden_dim: 32, seed: 2, init: first.weights()}).fit(make(1.03), opts);
  assert(warm.epochs < .8 * cold.epochs, `warm ${warm.epochs} vs cold ${cold.epochs}`);
});
for (const change of [{consensus_fit: 'gpu'}, {network_init: 'zeros'}])
  test(`invalid consensus options are rejected: ${JSON.stringify(change)}`, () => throws(() => validate({...defaults(), ...change})));
test('a run with the direct consensus fit completes', () => {
  const {data: d} = runProtocol(small({consensus_fit: 'spline'}));
  assert(d.stages[1].fit.method === 'spline' && d.stages[0].fit.method === 'spline' && Number.isFinite(d.zts.barrier));
});
test('Langevin dynamics keeps the target temperature', () => {
  const p = makePotential('wolfe_quapp', 8.314, .3, .1), e = new Engine(p, {temperature_K: 300, friction_per_ps: 10, timestep_ps: .002, mass_Da: 10});
  let st = e.createState([-1.1741, 1.4771], new Rng(1)), sum = 0, n = 0;
  for (let i = 0; i < 4000; i++) { st = e.runSegment(st, 10, {randomizeVelocities: false, seed: i}); sum += st.vx ** 2 + st.vy ** 2; n += 2; }
  close(10 * sum / n / KB, 300, 15, 'kinetic temperature');
});
test('Brownian engine reproduces the toy-engine drift', () => {
  const c = defaults('wolfe_quapp'), p = potentialFor(c);
  const e = new Engine(p, {...c, temperature_K: 1e-9, integrator: 'brownian'});   // noise ~1e-7 nm: the drift alone
  let x = [.3, -.4];
  const got = e.runSegment({x: x[0], y: x[1], vx: 0, vy: 0}, 10, {randomizeVelocities: false, seed: 3});
  for (let i = 0; i < 10; i++) { const g = p.grad(...x); x = [x[0] - .002 * g[0] / c.energy_scale, x[1] - .002 * g[1] / c.energy_scale]; }
  close(got.x, x[0], 1e-5); close(got.y, x[1], 1e-5);   // timestep_ps is rounded to 6 digits
});
test('Wolfe–Quapp endpoints are minima; surface protocol in physical units', () => {
  const c = defaults('wolfe_quapp'), p = potentialFor(c);
  for (const q of [c.start, c.end]) assert(Math.max(...fdGrad(p, q, 1e-5).map(Math.abs)) < .05 * c.energy_scale);
  assert(c.protocol === 'surface' && c.cv_mode === 's' && c.integrator === 'brownian');
  const f = defaults('wolfe_quapp', 'reference');
  close(f.energy_scale, KB * f.temperature_K / .3, 1e-3 * f.energy_scale);        // refinement kT 0.3
  close(f.discovery_temperature_K * KB / f.energy_scale, 1, 1e-3);                 // discovery kT 1.0
  close(f.timestep_ps / (f.mass_Da * f.friction_per_ps), .002 / f.energy_scale, 1e-4 * .002 / f.energy_scale);
});
test('three-hole stationary points, channel barriers and reference MEPs', () => {
  const c = defaults('three_hole'), p = potentialFor(c), s = c.energy_scale;
  const deep = [-1.0481, -.0421], shallow = [0, 1.5371], upper = [.6173, 1.1027], lower = [0, -.3158];
  for (const q of [c.start, c.end, shallow, upper, lower]) assert(Math.max(...p.grad(...q).map(Math.abs)) < 1e-3 * s, String(q));
  close(p.energy(...upper) - p.energy(...deep), 2.348 * s, .01 * s);
  close(p.energy(...lower) - p.energy(...deep), 2.610 * s, .01 * s);
  const refs = surface(c, 20).references;
  close(refs[0].barrier, 23.47, .02); close(refs[1].barrier, 26.10, .02); assert(refs.every(r => r.converged));
});
test('ZTS rejects bad settings and relaxes onto the saddle', () => {
  const p = makePotential('muller_brown', 1);
  throws(() => zeroTemperatureString([[0, 0], [1, 1]], p, {n_images: 1}));
  throws(() => zeroTemperatureString([[0, 0], [1, 1]], p, {dt: 0}));
  const {path, info} = zeroTemperatureString([[.623, .028], [.2, .3], [-.05, .467], [-.82, .62], [-.558, 1.442]], p, {n_images: 100, n_iter: 20000});
  assert(info.converged);
  close(Math.max(...p.energies(path)), -40.66, .1);   // Müller–Brown saddle between A and the intermediate minimum
});
test('live feed sees every committed frame', () => {
  const c = defaults('three_hole'), p = potentialFor(c), e = new Engine(p, c), seen = {};
  const ens = sampleEnsemble(e, c.start, c.end, {walkers: 2, min_arrivals: 0, tau1: 5, tau2: 2, max_trial: 10, max_cycle: 400, sigma: .1, arrival_radius_nm: .15},
    'e', 7, {onCycle: (w, frames) => { seen[w] = frames.map(f => [...f]); }});
  for (const w of [0, 1]) assert(JSON.stringify(seen[w]) === JSON.stringify(ens.all[w]));
});
test('fresh run retains raw, smoothed and fitted paths', () => {
  const c = small(), statuses = [];
  const {data: d, arrays} = runProtocol(c, {status: s => statuses.push(s)});
  assert(JSON.stringify(d.stages.map(s => s.label)) === '["Discovery","Iteration 1","Final check"]');
  assert(d.stages[1].arrivals >= 2);
  assert(d.stages[2].check && d.stages[2].displacement === null && d.stages[2].walkers.length === 3);
  assert(d.stages[1].walkers.every(w => !w.arrived || w.smooth !== null));
  const w = d.stages[1].walkers[0], p = potentialFor(c);
  assert(w.raw_energy.length === w.raw.length);
  w.raw.forEach((q, i) => close(w.raw_energy[i], p.energy(...q) - p.energy(...c.start), 1e-3));
  assert(d.zts.settings.n_iter === 20 && statuses.at(-1).status === 'complete');
  const it = arrays.iterations[0];
  assert(it.path.length === 64 && JSON.stringify([it.path[0], it.path[63]]) === JSON.stringify([c.start, c.end]));
  assert(it.smooth[0].length === 64 && arrays.ensembles.first_ensemble.trajectories.length === 3);
  assert(d.stages.filter(s => s.fit).every(s => s.fit.method === 'neural (random start)'));
  const warm = runProtocol(small({network_init: 'warm', iterations: 1})).data;
  assert(warm.stages[1].fit.method === 'neural (warm start)');
});
test('capped target run records path deviation', () => {
  const {data: d} = runProtocol(small({cv_mode: 'target', z_cap_nm2: .05}));
  assert(d.stages.slice(1).flatMap(s => s.walkers).every(w => Number.isFinite(w.max_z_nm2)));
  assert(d.stages[0].walkers[0].max_z_nm2 === null);
});
test('surface protocol run starts from one discovery trajectory', () => {
  const c = Object.assign(defaults('wolfe_quapp'), {iterations: 1, walkers: 3, min_arrivals: 2, epochs: 100, zts_iterations: 20});
  const {data: d, arrays} = runProtocol(c);
  assert(d.stages[0].walkers.length === 1 && d.stages[0].arrivals === 1);
  assert(arrays.initial.length === c.nodes && JSON.stringify([arrays.initial[0], arrays.initial.at(-1)]) === JSON.stringify([c.start, c.end]));
  assert(JSON.stringify(d.stages.map(s => s.label)) === '["Discovery","Iteration 1","Final check"]');
});
test('run streams a live feed and closes it when sampling ends', () => {
  const writes = [];
  runProtocol(small(), {live: L => writes.push(L), liveIntervalMs: 0});
  assert(JSON.stringify(writes.filter(w => w?.seq === 1).map(w => w.label)) === '["Discovery","Iteration 1","Final check"]');
  assert(writes.some(w => w?.current && w.current.raw.length > 1));
  const done = writes.filter(w => w?.label === 'Iteration 1').at(-1).done;
  assert(done.length === 3 && done.every(x => (x.smooth !== null) === x.arrived));
  assert(writes.at(-1) === null);
});
test('drawn initial path replaces discovery', () => {
  const guess = [[-.9, .5], [-.6, 1.2], [0, 1.6], [.6, 1.2], [.9, .5]];
  const {data: d, arrays} = runProtocol(small({initial_path: guess}));
  assert(JSON.stringify(d.stages.map(s => s.label)) === '["Initial guess","Iteration 1","Final check"]');
  const g = d.stages[0]; assert(g.guess && g.walkers.length === 0 && g.displacement === null);
  assert(!arrays.ensembles.discovery && arrays.initial.length === 64);
  assert(Math.max(...arrays.initial.map(q => q[1])) > 1.4, 'the drawn route through the upper channel is kept');
  assert(JSON.stringify(d.config.initial_path) === JSON.stringify(guess));
});
test('too few arrivals stops the run with the ensemble kept', () => {
  let saved = null, error = null;
  try { runProtocol(small({max_cycle: 50, min_arrivals: 3}), {save: (d, a) => { saved = a; }}); } catch (e) { error = e; }
  assert(error && /arrivals; need/.test(error.message), String(error));
  assert(saved && Object.values(saved.ensembles).some(e => e.reports.length));
});

const only = argv[0] || '';
let failed = 0;
for (const [name, fn] of tests.filter(([n]) => n.includes(only))) {
  const t = Date.now();
  try { fn(); say(`ok    ${name}  (${Date.now() - t} ms)`); } catch (e) { failed++; say(`FAIL  ${name}\n      ${e.message}`); }
}
say(failed ? `${failed} failed` : 'all passed');
if (node && failed) process.exitCode = 1;
if (!node && failed) (await import('system')).default.exit(1);
