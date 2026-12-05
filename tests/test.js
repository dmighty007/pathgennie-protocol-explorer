// Scientific and configuration contracts of the explorer.   node tests/test.js   or   gjs -m tests/test.js
// An optional argument runs only the tests whose name contains it.
import {Engine, EnsemblePathRefiner, KB, PathCV, SplineConsensus, TemporalPrincipalCurve, dtwAlignment, temporalConsensus, reactiveSegment, consensusLoss, consensusTargets, PrincipalCurve, Rng, Z_CAP_SLOPE, channels, linspace, makePotential,
  runDriver, selectionProbs, zCapped, zeroTemperatureString} from '../static/lib/numerics.js';
import {defaults, potentialFor, representative, roundArrays, runProtocol, sampleEnsemble, structuredCopy, surface, switchProtocol, validate} from '../static/lib/model.js';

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
  const [xmin, xmax, ymin, ymax] = c.potential === 'wolfe_quapp' ? [-2, 2, -2, 2] : [-1.5, 1.2, -.3, 1.8];
  for (const scale of [.1, 1, 10]) for (const x of linspace(xmin, xmax, 5)) for (const y of linspace(ymin, ymax, 5)) {
    const q = [x, y], varied = makePotential(kind, scale, .23, -.17);
    const g = varied.grad(...q), f = fdGrad(varied, q);
    for (const d of [0, 1]) close(g[d], f[d], 1e-6 * Math.max(1, Math.abs(f[d])), `${kind} d${d}`);
  }
  const sf = surface(c, 20);
  assert(sf.z.length === 20 && sf.z.every(r => r.length === 20 && r.every(Number.isFinite)));
});

for (const change of [{temperature_K: NaN}, {iterations: 2.5}, {walkers: 1}, {epochs: true}, {start: [99, 99]}, {end: [.623, .028]},
  {nodes: 100000}, {sigma: 0}, {potential: 'arbitrary-code'}, {anything: 1}, {cv_mode: 'escape'}, {z_cap_nm2: -.1},
  {channel: 'smallest'}, {temperature_K: '300'}, {potential: ['three_hole']}, {preset: ['quick']}, {cv_mode: ['target']}])
  test(`invalid parameters are rejected: ${JSON.stringify(change)}`, () => throws(() => validate({...defaults(), ...change}), JSON.stringify(change)));
test('z cap between 0 and the |z| tolerance is rejected', () => throws(() => validate({...defaults('wolfe_quapp'), z_cap_nm2: .01})));
for (const bad of [[[0, 0]], 'path', [[0, 0], [0]], [[0, 0], [true, 1]], [[0, 0], [99, 0]], [[0, 0], [NaN, 0]], Array(401).fill([0, 0])])
  test(`invalid initial paths are rejected: ${JSON.stringify(bad).slice(0, 30)}`, () => throws(() => validate({...defaults('three_hole'), initial_path: bad})));

test('new runs default to capped target sampling', () => {
  for (const k of ['muller_brown', 'three_hole']) assert(defaults(k).cv_mode === 'target' && defaults(k).z_cap_nm2 === .05);
});
test('an omitted or null preset resolves to the quick preset', () => {
  for (const value of [{}, {preset: null}, {preset: undefined}]) {
    assert(validate({potential: 'three_hole', ...value}).preset === 'quick');
  }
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
test('path CV z obeys soft-min bounds and can be negative on the path', () => {
  const path = linspace(0, 1, 30).map(x => [x, 0]), cv = new PathCV(path, .3);
  assert(cv.compute([.5, 0])[1] < 0);
  for (const q of [[.5, 0], [-2, 1], [.3, .4]]) {
    const minimum = Math.min(...path.map(p => (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2));
    const z = cv.compute(q)[1];
    assert(z <= minimum + 1e-12 && z >= minimum - Math.log(path.length) / cv.lam - 1e-12);
  }
});
test('principal curve: endpoints pinned, smooths noise', () => {
  const rng = new Rng(1), traj = linspace(0, 1, 400).map(v => [v, Math.sin(3 * v) + .02 * rng.normal()]);
  const pc = new PrincipalCurve({n_images: 64}).fit(traj);
  assert(pc.length === 64); assert(pc[0][0] === traj[0][0] && pc[63][1] === traj[399][1]);
  assert(Math.max(...pc.slice(2, -2).map(p => Math.abs(p[1] - Math.sin(3 * p[0])))) < .03);
});
test('DTW alignment is monotone, endpoint constrained and band limited', () => {
  const a = linspace(0, 1, 25).map(t => [t, Math.sin(3 * t)]);
  assert(JSON.stringify(dtwAlignment(a, a, 0).path) === JSON.stringify(a.map((_, i) => [i, i])));
  const b = linspace(0, 1, 31).map(t => [t * t, Math.sin(3 * t * t)]), result = dtwAlignment(a, b, .25);
  assert(JSON.stringify([result.path[0], result.path.at(-1)]) === '[[0,0],[24,30]]');
  result.path.forEach(([i, j], k) => {
    assert(Math.abs(i - j) <= Math.max(6, Math.ceil(.25 * 31)));
    if (k) { const [x, y] = result.path[k - 1]; assert(i >= x && j >= y && i - x <= 1 && j - y <= 1 && i + j > x + y); }
  });
  close(result.squared_cost, dtwAlignment(b, a, .25).squared_cost, 1e-12);
  for (const bad of [-.1, 1.1, NaN]) throws(() => dtwAlignment(a, b, bad));
});
test('temporal consensus handles differing speeds without shrinking the shared curve', () => {
  const curves = [.3, 3, 1.5].map(power => linspace(0, 1, 80).map(t => [t ** power, .6 * Math.sin(Math.PI * t ** power)]));
  const result = temporalConsensus(curves, 80, 'mean', {start: [0, 0], end: [1, 0], window: 1, iterations: 15});
  const naive = curves[0].map((_, i) => [0, 1].map(d => curves.reduce((sum, curve) => sum + curve[i][d], 0) / curves.length));
  const error = path => Math.sqrt(path.reduce((sum, p) => sum + (p[1] - .6 * Math.sin(Math.PI * p[0])) ** 2, 0) / path.length);
  assert(error(result.consensus) < .02 && error(result.consensus) < .2 * error(naive));
  assert(result.aligned.length === 3 && result.iterations <= 15 && Number.isFinite(result.dtw_rms_nm));
});
test('temporal principal curve removes start residence while retaining original data', () => {
  const residence = [0, 1, 2].flatMap(() => linspace(0, 1, 40).map(t => [.1 * Math.sin(2 * Math.PI * t), .1 * (1 - Math.cos(2 * Math.PI * t))]));
  const raw = [[0, 0], ...residence, ...linspace(0, 1, 100).map(t => [t, .4 * Math.sin(Math.PI * t)])];
  const saved = JSON.stringify(raw), pc = new TemporalPrincipalCurve({n_images: 64, n_iter: 10, trim_radius: .15});
  const curve = pc.fit(raw);
  assert(pc.removed >= 120 && curve.length === 64 && curve.every(p => p.every(Number.isFinite)));
  assert(JSON.stringify([curve[0], curve.at(-1)]) === JSON.stringify([raw[0], raw.at(-1)]));
  assert(curve.every(p => Math.abs(p[1] - .4 * Math.sin(Math.PI * p[0])) < .03));
  assert(JSON.stringify(raw) === saved && reactiveSegment(raw, 0).removed === 0);
});
test('DTW fitting keeps separate channels and exports its aligned targets', () => {
  const curves = [1, 1, 1, -1, -1].map((sign, k) => linspace(0, 1, 80).map(t => [t, sign * (.7 + .005 * k) * Math.sin(Math.PI * t)]));
  const config = {...defaults('three_hole'), alignment: 'dtw', principal_images: 64, nodes: 64,
    dtw_trim_radius_nm: .05, consensus_fit: 'spline', spline_smoothing: 1000};
  const result = representative(curves, [0, 0], [1, 0], config, 1);
  assert(result.labels.filter(label => label === 0).length === 3);
  assert(Math.max(...result.path.map(p => p[1])) > .5 && result.path.every(p => p[1] > -.01));
  assert(result.fit.alignment === 'dtw' && result.fit.temporal && result.fit.aligned_target.length === 100);
  assert(JSON.stringify([result.path[0], result.path.at(-1)]) === '[[0,0],[1,0]]');
});
test('regularised DTW fit removes the recorded refinement self-crossings', () => {
  const fixture = JSON.parse(readText('fixtures/wolfe-looped-ensemble.json'));
  const before = JSON.stringify(fixture.trajectories), config = {...defaults('wolfe_quapp'), alignment: 'dtw', channel: 'all'};
  const result = representative(fixture.trajectories, fixture.start, fixture.end, config, 42, potentialFor(config));
  const cross = (a, b, c) => (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
  const path = result.path; let crossings = 0;
  for (let i = 1; i < path.length; i++) for (let j = i + 2; j < path.length; j++) {
    const [a, b, c, d] = [path[i - 1], path[i], path[j - 1], path[j]];
    if (cross(a, b, c) * cross(a, b, d) < -1e-12 && cross(c, d, a) * cross(c, d, b) < -1e-12) crossings++;
  }
  assert(crossings === 0, `DTW fit still has ${crossings} self-crossings`);
  assert(JSON.stringify([path[0], path.at(-1)]) === JSON.stringify([fixture.start, fixture.end]));
  assert(result.fit.smoothness_weight === 3000 && result.fit.temporal.residence_frames_removed > 0);
  assert(JSON.stringify(fixture.trajectories) === before, 'raw walker trajectories must remain unchanged');
});
for (const change of [{alignment: 'escape'}, {dtw_window: 0}, {dtw_iterations: 1.5}, {dtw_trim_radius_nm: -1}, {dtw_smoothness: -1}])
  test(`invalid temporal settings are rejected: ${JSON.stringify(change)}`, () => throws(() => validate({...defaults(), ...change})));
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
  const targets = consensusTargets(curves, 100, 'mean', {start: opts.start, end: opts.end});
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
test('a warm start improves the same ensemble at a fixed training budget', () => {
  const rng = new Rng(6), make = s => [0, 1, 2].map(() => linspace(0, 1, 100).map(v => [v, s * Math.sin(Math.PI * v) + .01 * rng.normal()]));
  const opts = {start: [0, 0], end: [1, 0], smoothness_weight: 1e-5, consensus_mode: 'mean', epochs: 3000, lr: 5e-4, patience: 50};
  const first = new EnsemblePathRefiner({hidden_dim: 32, seed: 1}).fit(make(1), opts);
  const ensemble = make(1.03);
  const cold = new EnsemblePathRefiner({hidden_dim: 32, seed: 2}).fit(ensemble, opts);
  const warm = new EnsemblePathRefiner({hidden_dim: 32, seed: 2, init: first.weights()}).fit(ensemble, opts);
  assert(warm.initial_loss < .1 * cold.initial_loss);
  assert(warm.best_loss <= cold.best_loss, `warm ${warm.best_loss} vs cold ${cold.best_loss}`);
});
test('pinned consensus targets include the actual endpoints without weighting fixed coordinates', () => {
  const curves = [[[0, 0], [.4, .6], [.9, .1]], [[0, 0], [.5, .7], [.85, .05]]];
  const targets = consensusTargets(curves, 100, 'mean', {start: [0, 0], end: [1, 0]});
  assert(JSON.stringify([targets.consensus[0], targets.consensus.at(-1)]) === '[[0,0],[1,0]]');
  assert(targets.weights[0] === 0 && targets.weights.at(-1) === 0);
  close(targets.weights.reduce((a, b) => a + b, 0), 100, 1e-10);
  assert(curves[0].at(-1)[0] === .9, 'fitting must not alter sampled trajectories');
});
test('neural fitting restores its best evaluated weights', () => {
  const curves = [linspace(0, 1, 80).map(t => [t, Math.sin(Math.PI * t)])], losses = [];
  const settings = {epochs: 150, lr: .01, start: [0, 0], end: [1, 0], patience: 10, smoothness_weight: 1e-5, consensus_mode: 'mean'};
  const model = new EnsemblePathRefiner({hidden_dim: 16, seed: 4}).fit(curves, {...settings, onEpoch: (epoch, loss) => losses.push(loss)});
  const targets = consensusTargets(curves, 100, 'mean', {start: settings.start, end: settings.end});
  const final = consensusLoss(ts => model.at(ts), targets, settings.smoothness_weight).loss;
  close(final, model.best_loss, 1e-12);
  assert(final <= Math.min(...losses) + 1e-12);
  assert(model.best_epoch <= model.epochs && model.initial_loss > final);
});
test('quick neural fit follows the curved recorded Müller–Brown ensemble', () => {
  const recorded = JSON.parse(readText('../static/demo.json')), c = defaults('muller_brown');
  const all = recorded.stages[2].walkers.filter(w => w.arrived && w.smooth).map(w => w.smooth);
  const labels = channels(all, c.channel_gap_nm, potentialFor(c)), curves = all.filter((_, i) => labels[i] === 0);
  const model = new EnsemblePathRefiner({hidden_dim: c.hidden_dim, seed: 42}).fit(curves, {
    epochs: c.epochs, lr: c.lr, patience: c.patience, start: c.start, end: c.end,
    smoothness_weight: c.smoothness_weight, consensus_mode: c.consensus_mode,
  });
  const targets = consensusTargets(curves, 100, c.consensus_mode, {start: c.start, end: c.end});
  const points = model.at(linspace(0, 1, 100));
  const rms = Math.sqrt(points.reduce((sum, p, i) => sum + (p[0] - targets.consensus[i][0]) ** 2
    + (p[1] - targets.consensus[i][1]) ** 2, 0) / points.length);
  assert(rms < .03, `RMS ${rms} nm exceeds the 0.03 nm fit tolerance`);
  assert(JSON.stringify([points[0], points.at(-1)]) === JSON.stringify([c.start, c.end]));
});
for (const change of [{consensus_fit: 'gpu'}, {network_init: 'zeros'}])
  test(`invalid consensus options are rejected: ${JSON.stringify(change)}`, () => throws(() => validate({...defaults(), ...change})));
test('a run with the direct consensus fit completes', () => {
  const {data: d} = runProtocol(small({consensus_fit: 'spline'}));
  assert(d.stages[1].fit.method === 'spline' && d.stages[0].fit.method === 'spline' && Number.isFinite(d.zts.barrier));
});
test('Langevin fresh and reset velocities give the correct constant-force displacement', () => {
  const e = new Engine({grad: () => [4, -6]}, {temperature_K: 0, friction_per_ps: 0, timestep_ps: .1, mass_Da: 2});
  for (const reset of [false, true]) {
    const st = reset ? {x: 1, y: 2, vx: 999, vy: -999} : e.createState([1, 2], new Rng(9));
    const got = e.runSegment(st, 3, {randomizeVelocities: reset, seed: 1});
    close(got.x, 1 - .5 * 2 * .3 ** 2, 1e-12);
    close(got.y, 2 + .5 * 3 * .3 ** 2, 1e-12);
  }
});
test('Brownian free diffusion satisfies the Einstein relation', () => {
  const e = new Engine({grad: () => [0, 0]}, {temperature_K: 300, friction_per_ps: 10, timestep_ps: .02, mass_Da: 2, integrator: 'brownian'});
  let sum = 0, square = 0;
  const n = 12000;
  for (let i = 0; i < n; i++) {
    const st = e.runSegment({x: 0, y: 0, vx: 0, vy: 0}, 5, {randomizeVelocities: false, seed: i});
    sum += st.x; square += st.x ** 2 + st.y ** 2;
  }
  const variance = 2 * KB * 300 * .1 / 20;
  close(sum / n, 0, .004); close(square / (2 * n), variance, .03 * variance);
});
test('Langevin harmonic positions sample the Boltzmann distribution', () => {
  const stiffness = 20, e = new Engine({grad: (x, y) => [stiffness * x, stiffness * y]},
    {temperature_K: 300, friction_per_ps: 3, timestep_ps: .01, mass_Da: 2});
  let st = e.createState([0, 0], new Rng(6)), square = 0;
  for (let i = 0; i < 22000; i++) {
    st = e.runSegment(st, 10, {randomizeVelocities: false, seed: i});
    if (i >= 2000) square += st.x ** 2 + st.y ** 2;
  }
  close(square / 40000, KB * 300 / stiffness, .04 * KB * 300 / stiffness);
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
test('Wolfe–Quapp has a coherent discovery-consensus whole-path profile', () => {
  const surface = defaults('wolfe_quapp'), whole = defaults('wolfe_quapp', 'quick', 'whole_path');
  assert(whole.protocol === 'whole_path' && whole.discovery_walkers === 3);
  assert(whole.cv_mode === 'target' && whole.z_cap_nm2 === .05 && whole.channel === 'largest');
  assert(whole.integrator === 'brownian' && whole.discovery_temperature_K === 1000);
  assert(whole.timestep_ps === surface.timestep_ps && whole.s_tolerance === surface.s_tolerance);
  assert(whole.tau2 === 2 && whole.max_trial === 20 && whole.sigma === .01);
  assert(validate({potential: 'wolfe_quapp', protocol: 'whole_path'}).discovery_walkers === 3);
  assert(JSON.stringify(switchProtocol(surface, 'whole_path')) === JSON.stringify(whole));
  assert(JSON.stringify(switchProtocol(whole, 'surface')) === JSON.stringify(surface));
  const custom = switchProtocol({...surface, seed: 123, walkers: 6, min_arrivals: 3,
    nodes: 96, temperature_K: 350, consensus_fit: 'spline'}, 'whole_path');
  assert(custom.seed === 123 && custom.walkers === 6 && custom.min_arrivals === 3);
  assert(custom.nodes === 96 && custom.temperature_K === 350 && custom.consensus_fit === 'spline');
  assert(custom.discovery_walkers === 3 && custom.tau2 === 2);
});
test('Wolfe–Quapp whole-path sampling completes with target [s,z] across seeds', () => {
  for (const seed of [42, 7, 123]) {
    const config = {...defaults('wolfe_quapp', 'quick', 'whole_path'), seed, iterations: 1, consensus_fit: 'spline'};
    const {data, arrays} = runProtocol(config);
    assert(data.stages[0].fit && data.stages[0].walkers.length === 3, 'discovery must fit multiple arrivals');
    assert(data.stages[1].arrivals >= config.min_arrivals, `seed ${seed}: too few arrivals`);
    assert(arrays.ensembles.first_ensemble.reports.every(r => r.arrived && Math.abs(r.final_cv[1]) < config.z_tolerance_nm2));
    assert(data.config.cv_mode === 'target' && data.zts && Number.isFinite(data.zts.barrier));
  }
});
test('Wolfe–Quapp whole-path mode also completes with the default neural fitter', () => {
  const config = {...defaults('wolfe_quapp', 'quick', 'whole_path'), iterations: 1};
  const {data} = runProtocol(config);
  assert(data.stages[0].walkers.length === 3 && data.stages[0].fit.method.startsWith('neural'));
  assert(data.stages[1].arrivals >= config.min_arrivals && Number.isFinite(data.zts.barrier));
});
test('three-hole stationary points, channel barriers and reference MEPs', () => {
  const c = defaults('three_hole'), p = potentialFor(c), s = c.energy_scale;
  const deep = [-1.0481, -.0421], shallow = [0, 1.5371], upper = [.6173, 1.1027], lower = [0, -.3158];
  for (const q of [c.start, c.end, shallow, upper, lower]) assert(Math.max(...p.grad(...q).map(Math.abs)) < 1e-3 * s, String(q));
  close(p.energy(...upper) - p.energy(...deep), 2.348 * s, .01 * s);
  close(p.energy(...lower) - p.energy(...deep), 2.610 * s, .01 * s);
  const refs = surface(c, 20).references;
  close(refs[0].barrier, 2.347 * s, .002 * s); close(refs[1].barrier, 2.610 * s, .002 * s); assert(refs.every(r => r.converged));
});
test('ZTS distinguishes small updates from a small normal force', () => {
  const p = {energy: (x, y) => x * x + y * y};
  const {info} = zeroTemperatureString([[-1, 1], [0, 1], [1, 1]], p, {n_images: 3, dt: 1e-12});
  assert(info.converged && info.convergence_criterion === 'max_image_displacement');
  close(info.max_perpendicular_gradient, 2, 1e-6);
  assert(info.endpoint_gradient_norms.length === 2);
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
test('driver quarantines non-finite trial metrics', () => {
  let trial = 0;
  const engine = {runSegment: (state, n, opts) => opts.randomizeVelocities
    ? {x: ++trial === 1 ? Infinity : 1, y: 0} : state};
  const result = runDriver(engine, p => p, p => p[0], () => false, {x: 0, y: 0},
    {sigma: .1, seed: 1, tau1: 1, tau2: 1, maxTrial: 2, maxCycle: 1});
  assert(result.frames.length === 1 && result.frames[0][0] === 1);
});
test('fatal sampling errors retain previous walkers and committed frames', () => {
  let calls = 0;
  const engine = {createState: () => ({x: 0, y: 0}), runSegment: () => {
    if (++calls > 4) throw Error('unstable dynamics');
    return {x: calls <= 2 ? 1 : .5, y: 0};
  }};
  let error;
  try {
    sampleEnsemble(engine, [0, 0], [1, 0], {walkers: 2, min_arrivals: 1, tau1: 1, tau2: 1,
      max_trial: 1, max_cycle: 3, sigma: .1, arrival_radius_nm: .1}, 'test', 1);
  } catch (e) { error = e; }
  assert(error?.ensemble.reports.length === 2);
  assert(error.ensemble.reports[0].arrived && !error.ensemble.reports[1].arrived);
  assert(error.ensemble.reports[1].cycles === 1 && error.ensemble.reports[1].error);
  assert(JSON.stringify(error.ensemble.trajectories[1]) === '[[0,0],[0.5,0]]');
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
  // Exported coordinates are rounded to 5 decimals; their energy error grows with the force/scale.
  w.raw.forEach((q, i) => close(w.raw_energy[i], p.energy(...q) - p.energy(...c.start),
    1e-4 + 1e-5 * p.grad(...q).reduce((sum, g) => sum + Math.abs(g), 0)));
  assert(d.zts.settings.n_iter === 20 && statuses.at(-1).status === 'complete');
  assert(d.zts.convergence_criterion === 'max_image_displacement' && Number.isFinite(d.zts.max_perpendicular_gradient));
  assert(d.scientific_notes.sampling.includes('Biased'));
  assert(arrays.ensembles.first_ensemble.reports.every(r => r.arrival_criterion === 's_and_abs_z'));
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
test('surface protocol smooths and fits its discovery arrival before refinement', () => {
  const c = Object.assign(defaults('wolfe_quapp'), {iterations: 1, walkers: 3, min_arrivals: 2, epochs: 100, zts_iterations: 20});
  const {data: d, arrays} = runProtocol(c);
  assert(d.stages[0].walkers.length === 1 && d.stages[0].arrivals === 1);
  assert(d.stages[0].fit.method === 'neural (random start)' && d.stages[0].walkers[0].smooth !== null);
  assert(arrays.fits[0].label === 'Discovery' && arrays.fits[0].epochs > 0);
  assert(JSON.stringify(arrays.ensembles.discovery.trajectories[0]) !== JSON.stringify(arrays.initial));
  assert(arrays.initial.length === c.nodes && JSON.stringify([arrays.initial[0], arrays.initial.at(-1)]) === JSON.stringify([c.start, c.end]));
  assert(JSON.stringify(d.stages.map(s => s.label)) === '["Discovery","Iteration 1","Final check"]');
});
test('DTW runs preserve discovery trajectories and use the temporal consensus for fitting', () => {
  const config = {...defaults('wolfe_quapp', 'quick', 'whole_path'), iterations: 1, consensus_fit: 'spline'};
  const legacy = runProtocol(config), temporal = runProtocol({...config, alignment: 'dtw'});
  assert(JSON.stringify(legacy.arrays.ensembles.discovery.trajectories) === JSON.stringify(temporal.arrays.ensembles.discovery.trajectories));
  assert(temporal.data.stages[0].fit.alignment === 'dtw' && temporal.data.stages[1].fit.temporal);
  assert(temporal.data.stages[1].arrivals >= config.min_arrivals && Number.isFinite(temporal.data.zts.barrier));
  const initial = runProtocol({...defaults('wolfe_quapp'), alignment: 'dtw', iterations: 1, consensus_fit: 'spline'});
  assert(initial.data.stages[0].fit.alignment === 'dtw' && initial.data.stages[0].fit.method === 'spline');
  assert(initial.data.stages[0].walkers[0].smooth !== null && initial.arrays.fits[0].label === 'Discovery');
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
test('completed ensembles are checkpointed before consensus begins', () => {
  let saved, feed = 'not closed';
  throws(() => runProtocol(small({consensus_fit: 'spline'}), {
    save: (d, a) => { saved = structuredCopy(a); },
    live: value => { feed = value; },
    status: value => {
      if (value.phase === 'consensus' && value.iteration === 1) {
        assert(feed === null, 'live feed must close before fitting');
        throw Error('fit interrupted');
      }
    },
  }));
  assert(saved.ensembles.first_ensemble.reports.length === 3);
  assert(roundArrays(saved).fits[0].label === 'Discovery');
});
test('neural fitting streams real epochs and fitted paths with the sampled trajectories', () => {
  const writes = [], statuses = [];
  const config = small({epochs: 50});
  const shown = runProtocol(config, {live: value => writes.push(value), status: value => statuses.push(value)});
  const fitting = writes.filter(value => value?.mode === 'fit');
  for (const label of ['Discovery', 'Iteration 1']) {
    const feed = fitting.filter(value => value.label === label);
    assert(feed.length >= 3 && feed[0].epoch === 0);
    const progress = feed.filter(value => value.epoch > 0);
    assert(progress.length >= 2 && progress.at(-1).epoch <= 50);
    assert(progress.every(value => Number.isFinite(value.loss) && value.fit_path.length === 64));
    assert(feed.every(value => value.done.length >= 2 && value.done.every(w => w.raw.length > 1)));
  }
  assert(statuses.some(value => value.phase === 'consensus' && value.epoch > 0 && Number.isFinite(value.loss)));
  assert(writes.at(-1) === null);
  const headless = runProtocol(config);
  assert(JSON.stringify(shown.arrays.iterations.map(i => i.path)) === JSON.stringify(headless.arrays.iterations.map(i => i.path)),
    'display updates must not change the computed paths');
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
