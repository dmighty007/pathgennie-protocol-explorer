// Potentials, configuration, the protocol driver and the payloads the page shows.
// Runs anywhere JavaScript does (a Web Worker in the app, gjs or Node for batch runs and tests).
import {Engine, EnsemblePathRefiner, SplineConsensus, PathCV, PrincipalCurve, TemporalPrincipalCurve, Rng, channels, escapeMetric, makePotential, resample,
  runDriver, sTarget, targetMetric, zCapped, zeroTemperatureString, linspace, arcLength, consensusLoss, consensusTargets} from './numerics.js';

export const LIVE_INTERVAL_MS = 250;   // least time between live-feed updates during sampling

export const POTENTIALS = {
  muller_brown: {name: 'Müller–Brown', formula: 'Σ Aᵢ exp[aᵢ(x−xᵢ)² + bᵢ(x−xᵢ)(y−yᵢ) + cᵢ(y−yᵢ)²]',
    bounds: [-1.5, 1.05, -.2, 2.], start: [.623, .028], end: [-.558, 1.442], energy_scale: 1., tilt_x: 0., tilt_y: 0.},
  wolfe_quapp: {name: 'Wolfe–Quapp', formula: 's·(x⁴ + y⁴ − 2x² − 4y² + xy + tₓx + tᵧy)',
    bounds: [-2., 2., -2.2, 2.2], start: [-1.1741, 1.4771], end: [1.1241, -1.4853],   // minima at tilt (.3, .1)
    energy_scale: 8.314, tilt_x: .3, tilt_y: .1, protocol: 'surface'},
  // Metzner, Schütte & Vanden-Eijnden, J. Chem. Phys. 125, 084110 (2006). Two deep minima (±1.048, −0.042)
  // joined by two channels: an upper one over saddles (±0.617, 1.103) via a shallow minimum (0, 1.537),
  // barrier 2.348 s, and a direct lower one over the saddle (0, −0.316), barrier 2.610 s. At s = 10 kJ/mol
  // and 300 K the two differ by 1.05 kT, so both are visited and the channel split is visible.
  three_hole: {name: 'Three-hole', formula: 's·(3 exp(−x²−(y−⅓)²) − 3 exp(−x²−(y−5/3)²) − 5 exp(−(x−1)²−y²) '
      + '− 5 exp(−(x+1)²−y²) + 0.2x⁴ + 0.2(y−⅓)⁴ + tₓx + tᵧy)',
    bounds: [-2., 2., -1.5, 2.3], start: [-1.0481, -0.0421], end: [1.0481, -0.0421], energy_scale: 50., tilt_x: 0., tilt_y: 0.,
    // Reference MEPs of both channels: ZTS from strings through these points.
    channels: {'Upper channel MEP': [[-.62, 1.1], [0., 1.54], [.62, 1.1]], 'Lower channel MEP': [[0., -.32]]}},
};

export const PRESETS = {quick: 'Quick', reference: 'Full'};
export const CHANNELS = {all: 'All arrivals', largest: 'Largest channel'};
export const CV_MODES = {hybrid: 'Hybrid: escape, then target', target: 'Target (s, z) from the start', s: 'Drive s only'};
export const INTEGRATORS = {langevin: 'Langevin (LangevinMiddle)', brownian: 'Brownian (overdamped)'};
export const CONSENSUS_MODES = {mean: 'Mean', median: 'Median'};
export const ALIGNMENTS = {arc: 'Arc length', dtw: 'DTW temporal consensus'};
export const CONSENSUS_FITS = {neural: 'Neural network (PathGennie)', spline: 'Direct solve (spline)'};
export const NETWORK_INITS = {warm: 'Previous fit (warm start)', random: 'Random (PathGennie)'};
export const PROTOCOLS = {whole_path: 'Whole-path [s, z] (Müller–Brown figure)',
  surface: 'Single-trajectory start, s-driven (Wolfe–Quapp surface example)'};
// The Wolfe–Quapp protocol of PathGennie's surface_generation.yaml and surface.yaml, in physical units. Its toy
// energies are in units of the energy scale; refinement kT = 0.3 and discovery kT = 1.0 become, at 300 K,
// energy_scale = k_B*300 K/0.3 = 8.314 kJ/mol and a discovery temperature of 300 K/0.3 = 1000 K.
// The toy engine is overdamped (gamma 1, dt 0.002 toy units); the Brownian integrator is the same update
// when dt/(m*friction) = 0.002/energy_scale, i.e. 24.06 fs at 10 Da and 10 ps^-1.
const SURFACE_PROTOCOL = {protocol: 'surface', integrator: 'brownian', timestep_ps: round(.002 * 10 * 10 / 8.314, 6),
  discovery_temperature_K: 1000., discovery_walkers: 1, cv_mode: 's', z_cap_nm2: 0., channel: 'all', consensus_mode: 'median',
  lambda_scale: .3, s_tolerance: .05, iterations: 5, walkers: 15, min_arrivals: 5, nodes: 128, principal_images: 128,
  hidden_dim: 48, epochs: 5000, lr: 3e-3, smoothness_weight: 1e-2, patience: 100, tau1: 5, tau2: 5, max_trial: 8,
  max_cycle: 2000, sigma: .1, spline_smoothing: 3e3};

export function defaults(potential = 'muller_brown', preset = 'quick', protocol = null) {
  const p = POTENTIALS[potential], q = preset === 'quick';
  const selectedProtocol = protocol ?? p.protocol ?? 'whole_path';
  if (!Object.hasOwn(PROTOCOLS, selectedProtocol)) throw Error('Choose a supported protocol');
  const base = {potential, preset, energy_scale: p.energy_scale, tilt_x: p.tilt_x, tilt_y: p.tilt_y, start: [...p.start],
    end: [...p.end], temperature_K: 300., friction_per_ps: 10., timestep_ps: .002, mass_Da: 10., seed: 42,
    iterations: q ? 3 : 10, walkers: q ? 6 : 15, discovery_walkers: q ? 3 : 5, min_arrivals: q ? 3 : 5,
    nodes: potential === 'three_hole' ? 150 : q ? 128 : 750, epochs: q ? 700 : 5000, hidden_dim: 64,   // the Python app's Full preset used 512: too slow without PyTorch
    principal_images: q ? 128 : 500,
    principal_lam: .1, principal_iterations: 50, principal_tol: 1e-5, lr: 3e-3, patience: 100, smoothness_weight: 1e-5,
    tau1: 5, tau2: 20, max_trial: 10, max_cycle: q ? 5000 : 10000, sigma: .01, lambda_scale: 1., hybrid_switch_s: .5,
    s_tolerance: .001, z_tolerance_nm2: .05, cv_mode: 'target', z_cap_nm2: .05, channel: 'largest', channel_gap_nm: .3,
    protocol: 'whole_path', integrator: 'langevin', discovery_temperature_K: 300., consensus_mode: 'mean',
    consensus_fit: 'neural', network_init: 'random', alignment: 'arc', dtw_window: .35, dtw_iterations: 10,
    dtw_trim_radius_nm: .15, dtw_smoothness: 3000,
    // Direct-solve penalty weight, calibrated end to end against the network (README); 0: the network's own weight.
    spline_smoothing: 3e5,
    zts_images: 250, zts_dt: .0001, zts_iterations: 3000, zts_tolerance: 1e-7,
    initial_path: null};   // [[x, y], ...] drawn on the surface: replaces discovery when given
  if (p.protocol === 'surface') {
    Object.assign(base, SURFACE_PROTOCOL);
    if (q) Object.assign(base, {walkers: 8, min_arrivals: 4, epochs: 2000});
    if (selectedProtocol === 'whole_path') Object.assign(base, {discovery_walkers: q ? 3 : 5,
      cv_mode: 'target', z_cap_nm2: .05, channel: 'largest', tau1: 5, tau2: 2, max_trial: 20,
      sigma: .01, max_cycle: q ? 5000 : 10000});
  }
  base.protocol = selectedProtocol;
  return base;
}

/** Apply a protocol's defaults while retaining fields that were explicitly customised. */
export function switchProtocol(values, protocol) {
  const previous = defaults(values.potential, values.preset, values.protocol);
  const next = defaults(values.potential, values.preset, protocol), result = {...values};
  for (const key of Object.keys(next)) {
    if (key === 'protocol' || JSON.stringify(values[key]) === JSON.stringify(previous[key])) result[key] = next[key];
  }
  return validate(result);
}

export const RANGES = {energy_scale: [.001, 100.], tilt_x: [-2., 2.], tilt_y: [-2., 2.], temperature_K: [1., 1500.],
  friction_per_ps: [.1, 100.], timestep_ps: [.000001, .1], mass_Da: [1., 100.], principal_lam: [0., .4],
  principal_tol: [1e-9, .1], lr: [1e-6, .01], smoothness_weight: [0., 1.], sigma: [1e-8, 1.], lambda_scale: [.001, 10.],
  hybrid_switch_s: [.05, .95], s_tolerance: [.0001, .1], z_tolerance_nm2: [.0001, 1.], z_cap_nm2: [0., 1.],
  channel_gap_nm: [.02, 2.], spline_smoothing: [0, 1e8], discovery_temperature_K: [1., 3000.], zts_dt: [1e-7, .001], zts_tolerance: [1e-10, .01],
  dtw_window: [.05, 1.], dtw_trim_radius_nm: [0, 1.], dtw_smoothness: [0, 1e8]};
export const INTEGERS = {iterations: [1, 30], walkers: [2, 24], discovery_walkers: [1, 10], min_arrivals: [1, 24],
  nodes: [16, 1000], epochs: [50, 10000], hidden_dim: [16, 512], principal_images: [16, 750], principal_iterations: [1, 100],
  patience: [1, 200], tau1: [1, 100], tau2: [1, 200], max_trial: [1, 40], max_cycle: [50, 20000], seed: [0, 2 ** 30],
  zts_images: [16, 750], zts_iterations: [1, 20000], dtw_iterations: [1, 30]};

const isObject = v => v !== null && typeof v === 'object' && !Array.isArray(v);
const isNumber = v => typeof v === 'number';

/** A complete, checked configuration; throws an Error naming the first problem. */
export function validate(values) {
  if (!isObject(values)) throw Error('Configuration must be an object');
  if (typeof values.potential !== 'string' || !Object.hasOwn(POTENTIALS, values.potential)) throw Error('Choose a supported potential');
  if (typeof (values.preset ?? 'quick') !== 'string' || !Object.hasOwn(PRESETS, values.preset ?? 'quick')) throw Error('Unknown preset');
  const config = defaults(values.potential, values.preset ?? 'quick', values.protocol ?? null);
  const unknown = Object.keys(values).filter(k => !Object.hasOwn(config, k)).sort();
  if (unknown.length) throw Error('Unknown parameters: ' + unknown.join(', '));
  Object.assign(config, structuredCopy(values));
  config.preset = values.preset ?? 'quick';
  for (const [key, allowed] of [['protocol', PROTOCOLS], ['consensus_mode', CONSENSUS_MODES], ['integrator', INTEGRATORS],
    ['channel', CHANNELS], ['cv_mode', CV_MODES], ['consensus_fit', CONSENSUS_FITS], ['network_init', NETWORK_INITS], ['alignment', ALIGNMENTS]])
    if (typeof config[key] !== 'string' || !Object.hasOwn(allowed, config[key])) throw Error(`${key} must be one of: ` + Object.keys(allowed).join(', '));
  for (const [key, [lo, hi]] of Object.entries({...RANGES, ...INTEGERS})) {
    const x = config[key];
    if (!isNumber(x) || !Number.isFinite(x) || x < lo || x > hi) throw Error(`${key} must be between ${lo} and ${hi}`);
    if (key in INTEGERS && !Number.isInteger(x)) throw Error(`${key} must be an integer`);
  }
  if (config.z_cap_nm2 > 0 && config.z_cap_nm2 < config.z_tolerance_nm2) throw Error('z cap must be 0 (off) or at least the arrival |z| tolerance');
  if (config.min_arrivals > config.walkers) throw Error('Minimum arrivals exceeds walker count');
  const b = POTENTIALS[config.potential].bounds, inside = q => b[0] <= q[0] && q[0] <= b[1] && b[2] <= q[1] && q[1] <= b[3];
  for (const key of ['start', 'end']) {
    const x = config[key];
    if (!Array.isArray(x) || x.length !== 2 || !x.every(v => isNumber(v) && Number.isFinite(v))) throw Error(`${key} must contain two finite coordinates`);
    if (!inside(x)) throw Error(`${key} must be inside the displayed domain`);
  }
  if (Math.hypot(config.start[0] - config.end[0], config.start[1] - config.end[1]) < .2) throw Error('Start and end must be separated by at least 0.2 nm');
  if (config.alignment === 'dtw' && config.dtw_trim_radius_nm >= .5 * Math.hypot(config.start[0] - config.end[0], config.start[1] - config.end[1]))
    throw Error('DTW basin radius must be less than half the endpoint separation (0 disables trimming)');
  if (config.initial_path !== null) {
    const g = config.initial_path;
    if (!Array.isArray(g) || g.length < 2 || g.length > 400 || g.some(q => !Array.isArray(q) || q.length !== 2 || q.some(v => !isNumber(v))))
      throw Error('initial_path must be a list of 2 to 400 [x, y] points');
    if (!g.every(q => q.every(Number.isFinite) && inside(q))) throw Error('initial_path must lie inside the displayed domain');
    config.initial_path = g.map(q => q.map(v => round(v, 5)));
  }
  return config;
}

export function potentialFor(config) {
  return config.potential === 'muller_brown' ? makePotential('muller_brown', config.energy_scale)
    : makePotential(config.potential, config.energy_scale, config.tilt_x, config.tilt_y);
}

/* ---------------------------------------------------------------- payloads */

export function round(x, d) { const f = 10 ** d; return Math.round(x * f) / f; }
const roundPts = (pts, d) => pts.map(p => [round(p[0], d), round(p[1], d)]);
function percentile(values, q) {
  const s = Float64Array.from(values).sort(), pos = q / 100 * (s.length - 1), lo = Math.floor(pos);
  return lo + 1 < s.length ? s[lo] + (pos - lo) * (s[lo + 1] - s[lo]) : s[lo];
}

/**
 * Energy grid relative to V(start). `ceiling` caps the colour range at the start-to-end barrier region
 * so that the valleys keep their contrast.
 */
export function surface(config, resolution = 110) {
  const p = potentialFor(config), b = POTENTIALS[config.potential].bounds;
  const x = linspace(b[0], b[1], resolution), y = linspace(b[2], b[3], resolution);
  const baseline = p.energy(...config.start);
  const z = y.map(yv => x.map(xv => p.energy(xv, yv) - baseline)), flat = z.flat();
  return {x: x.map(v => round(v, 5)), y: y.map(v => round(v, 5)), z: z.map(r => r.map(v => round(v, 3))), bounds: b,
    floor: Math.min(...flat), ceiling: percentile(flat, 65), baseline, references: referenceMeps(config, p)};
}

/** MEP of each known channel: ZTS from a string through the channel's way points, endpoints pinned. */
export function referenceMeps(config, potential) {
  return Object.entries(POTENTIALS[config.potential].channels || {}).map(([label, via]) => {
    const guess = resample([config.start, ...via, config.end], 100);
    const {path, info} = zeroTemperatureString(guess, potential, {n_images: 100, dt: 1e-4, n_iter: 20000, tol: 1e-7});
    return {label, converged: info.converged, ...curve(path, potential, config.start)};
  });
}

/** Indices of at most `limit` points spread over n (numpy.unique(linspace(0, n-1, ...).astype(int))). */
function indexOf(n, limit) {
  const k = Math.min(n, limit), out = [];
  for (let i = 0; i < k; i++) { const v = Math.floor(k === 1 ? 0 : (n - 1) * i / (k - 1)); if (out.at(-1) !== v) out.push(v); }
  return out;
}
export const decimate = (points, limit = 600) => indexOf(points.length, limit).map(i => [round(points[i][0], 5), round(points[i][1], 5)]);

/** Downsampled curve with its normalised arc length and V - V(start); the barrier is taken at full resolution. */
export function curve(points, potential, start, limit = 600) {
  const a = arcLength(points), e0 = potential.energy(...start), e = points.map(q => potential.energy(q[0], q[1]) - e0);
  const ix = indexOf(points.length, limit), L = Math.max(a.at(-1), 1e-20);
  return {points: ix.map(i => [round(points[i][0], 5), round(points[i][1], 5)]), arc: ix.map(i => round(a[i] / L, 5)),
    energy: ix.map(i => round(e[i], 4)), barrier: Math.max(...e)};
}

/** `labels`: channel of each arrival (0 = fitted by the consensus), aligned with `smooth`. */
export function stagePayload(label, ensemble, path, previous, potential, config, smooth = null, labels = null) {
  const pc = smooth === null ? principalCurve(config) : null;
  let k = 0;
  const walkers = ensemble.reports.map((r, i) => {
    const raw = ensemble.trajectories[i];
    let sm = null, channel = null;
    if (r.arrived) { sm = smooth === null ? pc.fit(raw) : smooth[k]; channel = labels === null ? 0 : labels[k]; k++; }
    const c = curve(raw, potential, config.start, 400);
    return {...r, raw: c.points, raw_energy: c.energy, channel, smooth: sm === null ? null : decimate(sm, 300)};
  });
  return {label, path: curve(path, potential, config.start), driving: curve(previous, potential, config.start), walkers,
    used: walkers.filter(w => w.channel === 0).length, channels: labels === null || !labels.length ? 0 : Math.max(...labels) + 1,
    arrivals: ensemble.reports.filter(r => r.arrived).length,
    displacement: Math.max(...path.map((p, i) => Math.hypot(p[0] - previous[i][0], p[1] - previous[i][1])))};
}

/** Stage 0 of a run started from a drawn initial path: no walkers, nothing smoothed. */
export function guessPayload(path, potential, config) {
  const c = curve(path, potential, config.start);
  return {label: 'Initial guess', guess: true, path: c, driving: c, walkers: [], used: 0, channels: 0, arrivals: 0, displacement: null};
}

/** Walkers driven by the final consensus path; no smoothing or new consensus. */
export function checkPayload(ensemble, path, potential, config) {
  const walkers = ensemble.reports.map((r, i) => {
    const c = curve(ensemble.trajectories[i], potential, config.start, 400);
    return {...r, raw: c.points, raw_energy: c.energy, smooth: null};
  });
  const final = curve(path, potential, config.start);
  return {label: 'Final check', check: true, path: final, driving: final, walkers,
    arrivals: ensemble.reports.filter(r => r.arrived).length, displacement: null};
}

/* ---------------------------------------------------------------- protocol */

export const principalCurve = s => s.alignment === 'dtw'
  ? new TemporalPrincipalCurve({n_images: s.principal_images, lam: s.principal_lam,
    n_iter: Math.min(s.principal_iterations ?? 50, s.dtw_iterations ?? 10), tol: s.principal_tol, window: s.dtw_window, trim_radius: s.dtw_trim_radius_nm})
  : new PrincipalCurve({n_images: s.principal_images, lam: s.principal_lam, n_iter: s.principal_iterations, tol: s.principal_tol});

/** Initial path from one trajectory: equal arc-length resampling, endpoints pinned. */
export function trajectoryPath(trajectory, start, end, nodes) {
  const path = resample([start, ...trajectory, end], nodes);
  path[0] = [...start]; path[nodes - 1] = [...end];
  return path;
}

export function makeCv(path, settings) { return new PathCV(path, settings.lambda_scale); }

/**
 * Sample settings.walkers walkers from start.
 *
 * Without cv: target the end point in (x, y); arrival within arrival_radius_nm. With cv,
 * cvSettings.cv_mode chooses 'hybrid' (escape in [s, z] until s >= hybrid_switch_s, then target [1, 0]),
 * 'target' ([1, 0] from the start) or 's' (drive s only). z_cap_nm2 > 0 adds the z cap to every phase.
 * Full states (positions and velocities) pass between phases; no stochastic resetting.
 * onCycle(walker, frames) after every committed cycle; onProgress(report, trajectory) after every walker.
 * Returns {trajectories (arrived only), reports, all (every walker's trajectory)}.
 */
export function sampleEnsemble(engine, start, end, settings, name, seed, {cv = null, cvSettings = null, onProgress, onCycle, log} = {}) {
  const steps = sampleEnsembleSteps(engine, start, end, settings, name, seed, {cv, cvSettings, onProgress, onCycle, log});
  let step = steps.next();
  while (!step.done) step = steps.next();
  return step.value;
}

function* sampleEnsembleSteps(engine, start, end, settings, name, seed, {cv = null, cvSettings = null, onProgress, onCycle, onReady, log} = {}) {
  const trajectories = [], reports = [], all = [];
  for (let walker = 0; walker < settings.walkers; walker++) {
    const walkerSeed = seed + walker;
    let state = engine.createState(start, new Rng(walkerSeed, 11));
    const live = [[state.x, state.y]];
    let used = 0, switchCycle = null, phases, project, arrived;
    if (cv === null) {
      project = p => [p[0], p[1]];
      arrived = p => Math.hypot(p[0] - end[0], p[1] - end[1]) < settings.arrival_radius_nm;
      phases = [[targetMetric(end), arrived]];
    } else {
      project = p => cv.compute(p);
      const sOnly = cvSettings.cv_mode === 's', cap = cvSettings.z_cap_nm2 || 0;
      arrived = p => { const [s, z] = project(p); return Math.abs(s - 1) <= cvSettings.s_tolerance && (sOnly || Math.abs(z) < cvSettings.z_tolerance_nm2); };
      const switched = p => project(p)[0] >= cvSettings.hybrid_switch_s;
      const target = [zCapped(targetMetric([1, 0]), cap), arrived];
      if (sOnly) phases = [[zCapped(sTarget(), cap), arrived]];
      else if (cvSettings.cv_mode === 'target') phases = [target];
      else phases = [[zCapped(escapeMetric(project(live[0])), cap), switched], target];
    }
    let point = live[0], failure = null;
    try {
      for (let phase = 0; phase < phases.length; phase++) {
        if (used >= settings.max_cycle) break;
        const [metric, reached] = phases[phase];
        const watched = p => { live.push(p); onCycle?.(walker, live); return reached(p); };
        const run = runDriver(engine, project, metric, watched, state, {sigma: settings.sigma, seed: walkerSeed + 100000 * phase,
          tau1: settings.tau1, tau2: settings.tau2, maxTrial: settings.max_trial, maxCycle: settings.max_cycle - used});
        used += run.cycles;
        if (run.frames.length) point = run.frames.at(-1);
        if (!run.frames.length || !reached(point)) break;
        if (phase < phases.length - 1) { state = run.state; switchCycle = used; }
      }
    } catch (e) { failure = e; point = live.at(-1); used = live.length - 1; }
    const success = !failure && !!(used && arrived(point));
    const trajectory = live;
    const report = {walker, seed: walkerSeed, arrived: success, cycles: used, switch_cycle: switchCycle,
      arrival_criterion: cv === null ? 'cartesian_radius' : cvSettings.cv_mode === 's' ? 's_only' : 's_and_abs_z',
      product_distance_nm: Math.hypot(point[0] - end[0], point[1] - end[1]), final_cv: project(point),
      lambda_value: cv === null ? null : cv.lam,
      max_z_nm2: cv === null ? null : Math.max(...trajectory.map(p => Math.abs(cv.compute(p)[1])))};
    if (failure) report.error = String(failure.message || failure);
    reports.push(report); all.push(trajectory);
    onReady?.(report, trajectory);
    yield {type: 'walker', report, trajectory};
    onProgress?.(report, trajectory);
    if (success) trajectories.push(trajectory);
    log?.(`${name}: walker ${walker + 1}/${settings.walkers}, arrived=${success}, cycles=${used}`);
    if (failure) {
      failure.ensemble = {reports, trajectories: all};
      throw failure;
    }
  }
  if (trajectories.length < settings.min_arrivals) {
    const e = Error(`${name}: ${trajectories.length} arrivals; need ${settings.min_arrivals}. Diagnostics saved.`);
    e.ensemble = {reports, trajectories: all};
    throw e;
  }
  return {trajectories, reports, all};
}

/**
 * Principal-curve smoothing of each arrival, then the consensus fit. With settings.channel ===
 * 'largest' the consensus is fitted only to the most populated channel. settings.consensus_fit is
 * 'neural' (PathGennie's network; `init` = parameters of the previous fit when settings.network_init is
 * 'warm') or 'spline' (the same objective minimised directly). Returns {path, smooth, labels, fit,
 * weights}; endpoints are pinned. fit = {method, epochs, ms, loss}.
 */
export function representative(trajectories, start, end, settings, seed, potential = null, init = null, onFit = null) {
  const pc = principalCurve(settings), removedFrames = [];
  const smooth = trajectories.map(t => { const curve = pc.fit(t); removedFrames.push(pc.removed || 0); return curve; });
  const labels = settings.channel === 'largest' ? channels(smooth, settings.channel_gap_nm, potential) : smooth.map(() => 0);
  const fitted = smooth.filter((_, i) => labels[i] === 0), begun = Date.now();
  const removed = removedFrames.reduce((sum, count, i) => sum + (labels[i] === 0 ? count : 0), 0);
  const targets = consensusTargets(fitted, 100, settings.consensus_mode, {start, end,
    alignment: settings.alignment || 'arc', dtw_window: settings.dtw_window, dtw_iterations: settings.dtw_iterations});
  const smoothness = settings.alignment === 'dtw'
    ? Math.max(settings.smoothness_weight, settings.dtw_smoothness ?? 3000) : settings.smoothness_weight;
  const spline = (settings.consensus_fit || 'neural') === 'spline';
  const model = spline ? new SplineConsensus({grid: Math.max(1024, 2 * settings.nodes), smoothing: settings.spline_smoothing || null})
    : new EnsemblePathRefiner({hidden_dim: settings.hidden_dim, seed, init: (settings.network_init || 'random') === 'warm' ? init : null});
  let lastUpdate = -Infinity;
  const report = (epoch, loss, force = false) => {
    if (!onFit || (!force && Date.now() - lastUpdate < LIVE_INTERVAL_MS)) return;
    lastUpdate = Date.now();
    onFit({epoch, epochs: spline ? 0 : settings.epochs, loss,
      fit_path: decimate(model.transform(Math.min(settings.nodes, 150)), 150)});
  };
  model.fit(fitted, {epochs: settings.epochs, start, end, lr: settings.lr, patience: settings.patience,
    smoothness_weight: smoothness, consensus_mode: settings.consensus_mode, targets,
    onEpoch: (epoch, loss) => report(epoch + 1, loss)});
  const ms = Date.now() - begun;
  const lossWeight = spline ? model.lambda : smoothness;
  const loss = consensusLoss(ts => model.at(ts), targets, lossWeight).loss;
  const predicted = model.at(linspace(0, 1, targets.n));
  const errors = predicted.map((p, i) => Math.hypot(p[0] - targets.consensus[i][0], p[1] - targets.consensus[i][1]));
  const rms_nm = Math.sqrt(errors.reduce((s, error) => s + error * error, 0) / errors.length);
  const path = model.transform(settings.nodes);
  path[0] = [...start]; path[path.length - 1] = [...end];
  report(model.epochs, loss, true);
  return {path, smooth, labels, epochs: model.epochs, weights: spline ? init : model.weights(),
    fit: {method: spline ? 'spline' : `neural (${model.warm && !spline ? 'warm' : 'random'} start)`, epochs: model.epochs, ms, loss,
      rms_nm, max_error_nm: Math.max(...errors), initial_loss: model.initial_loss ?? null,
      alignment: settings.alignment || 'arc', smoothness_weight: lossWeight, aligned_target: decimate(targets.consensus, 100),
      temporal: targets.temporal ? {iterations: targets.temporal.iterations, medoid: targets.temporal.medoid,
        dtw_rms_nm: targets.temporal.dtw_rms_nm, residence_frames_removed: removed} : null,
      best_epoch: model.best_epoch ?? null, stopping_reason: model.stopping_reason ?? 'direct solve',
      lr_reductions: model.lr_reductions ?? 0}};
}

/**
 * The live feed: the ensemble being sampled, for display while it runs. Finished walkers carry their
 * raw trajectory and, if they arrived, their principal curve; the walker in flight is sent at most
 * every LIVE_INTERVAL_MS. Nothing here feeds the protocol.
 */
class LiveFeed {
  constructor(send, config, interval = LIVE_INTERVAL_MS) {
    Object.assign(this, {send, interval, pc: principalCurve(config), last: 0, state: null});
  }
  begin(label, driving = null) {
    this.state = {label, mode: 'sampling', driving: driving === null ? null : decimate(driving, 300), done: [], current: null, seq: 0};
    this.write();
  }
  write() { this.state.seq++; this.last = Date.now(); this.send(structuredCopy(this.state)); }
  cycle(walker, frames) {
    if (Date.now() - this.last >= this.interval) { this.state.current = {walker, raw: decimate(frames, 400), cycles: frames.length - 1}; this.write(); }
  }
  finished(report, raw) {
    this.state.done.push({walker: report.walker, arrived: report.arrived, cycles: report.cycles, raw: decimate(raw, 400),
      smooth: report.arrived ? decimate(this.pc.fit(raw), 200) : null});
    this.state.current = null;
    this.write();
  }
  beginFit(label, driving, method, alignment) {
    Object.assign(this.state, {label, mode: 'fit', method, alignment, current: null,
      driving: driving ? decimate(driving, 300) : null, epoch: 0, epochs: 0, loss: null, fit_path: null});
    this.write();
  }
  fit(progress) { Object.assign(this.state, progress); this.write(); }
  close() { this.send(null); }
}

/**
 * Run the protocol. hooks: status(status), save(data, arrays), live(state | null), log(text), all optional,
 * and liveIntervalMs (least time between live updates of the walker in flight).
 * `arrays` holds the full-resolution results (initial path, every ensemble's walkers, every iteration's
 * consensus and smoothed curves, the ZTS string). Returns {data, arrays}.
 */
export function runProtocol(rawConfig, hooks = {}) {
  const steps = protocolSteps(rawConfig, hooks);
  let step = steps.next();
  while (!step.done) step = steps.next();
  return step.value;
}

/** Same computation, with optional walker/ensemble display acknowledgements before fitting. */
export async function runProtocolAsync(rawConfig, hooks = {}) {
  const steps = protocolSteps(rawConfig, hooks);
  try {
    let step = steps.next();
    while (!step.done) {
      if (step.value.type === 'ensemble') await hooks.ensemble?.(step.value);
      else await hooks.walker?.(step.value);
      step = steps.next();
    }
    return step.value;
  } finally { steps.return(); }
}

function* protocolSteps(rawConfig, hooks = {}) {
  const config = validate(rawConfig), begun = Date.now(), noop = () => {};
  const send = {status: hooks.status || noop, save: hooks.save || noop, live: hooks.live || noop, log: hooks.log || noop};
  const name = `${POTENTIALS[config.potential].name} · ${PRESETS[config.preset].toLowerCase()} run`;
  const data = {config, surface: surface(config), stages: [], zts: null, name,
    scientific_notes: {sampling: 'Biased trial selection with repeated velocity draws; no unbiased kinetics or equilibrium populations.',
      playback: 'Interpolation of committed cycle endpoints; no physical-time interpretation.',
      energy: 'Potential energy relative to the configured start, not free energy.',
      path_cv: 's is dimensionless; z is an unnormalised soft minimum of squared distances in nm^2 and can be negative.',
      cv_metric: 'Euclidean norm of numerical [s,z] coordinates in the stated units, a heuristic selection score, not an energy.',
      fitting: 'Geometric consensus and DTW do not minimise potential energy or guarantee channel topology.',
      relaxation: 'ZTS convergence means small image updates; inspect normal-gradient residual and image/timestep resolution.'}};
  const arrays = {initial: null, ensembles: {}, iterations: [], zts: null, fits: null};
  const status = {status: 'running', phase: 'setup', iteration: 0, walker: 0, walkers: config.discovery_walkers};
  const update = values => { Object.assign(status, values); status.elapsed = round((Date.now() - begun) / 1000, 1); send.status({...status}); };
  const save = () => send.save(data, arrays);
  update({});
  const live = new LiveFeed(send.live, config, hooks.liveIntervalMs ?? LIVE_INTERVAL_MS);
  const progress = (r, raw) => { live.finished(r, raw); update({walker: r.walker + 1, last_arrived: r.arrived, cycles: r.cycles}); };
  const sample = function* (settings, key, seed, cv = null) {
    try {
      const e = yield* sampleEnsembleSteps(engine, start, end, settings, key, seed, {cv, cvSettings: cvs, onProgress: progress,
        onCycle: (w, f) => live.cycle(w, f), log: send.log, onReady: (report, trajectory) => {
          const checkpoint = arrays.ensembles[key] ??= {reports: [], trajectories: []};
          checkpoint.reports.push(report); checkpoint.trajectories.push(trajectory);
          save();
        }});
      arrays.ensembles[key] = {reports: e.reports, trajectories: e.all};
      // Preserve the sampled ensemble even if the subsequent consensus fit is interrupted.
      save();
      yield {type: 'ensemble', label: live.state.label, reports: e.reports, trajectories: e.all};
      return e;
    } catch (err) {
      if (err.ensemble) {
        arrays.ensembles[key] = err.ensemble; save();
        yield {type: 'ensemble', label: live.state.label, reports: err.ensemble.reports, trajectories: err.ensemble.trajectories};
      }
      throw err;
    } finally { live.close(); }
  };

  const potential = potentialFor(config);
  const engine = new Engine(potential, config);
  const start = [...config.start], end = [...config.end];
  const consensus = {};
  for (const k of ['principal_images', 'principal_lam', 'principal_iterations', 'principal_tol', 'hidden_dim', 'epochs', 'lr',
    'patience', 'smoothness_weight', 'nodes', 'channel', 'channel_gap_nm', 'consensus_mode', 'consensus_fit', 'network_init', 'spline_smoothing',
    'alignment', 'dtw_window', 'dtw_iterations', 'dtw_trim_radius_nm', 'dtw_smoothness']) consensus[k] = config[k];
  let weights = null;   // the last network's parameters, for a warm start
  const fitEnsemble = (label, trajectories, seed, driving, init, iteration) => {
    update({phase: 'consensus', iteration, fit_label: label, epoch: 0, epochs: config.epochs, loss: null});
    live.beginFit(label, driving, config.consensus_fit, config.alignment);
    try {
      return representative(trajectories, start, end, consensus, seed, potential, init, hooks.live || hooks.status ? p => {
        live.fit(p);
        update({epoch: p.epoch, epochs: p.epochs, loss: p.loss});
      } : null);
    } finally { live.close(); }
  };
  const surfaceProtocol = config.protocol === 'surface';
  const cvs = {};
  for (const k of ['lambda_scale', 'hybrid_switch_s', 's_tolerance', 'z_tolerance_nm2', 'cv_mode', 'z_cap_nm2']) cvs[k] = config[k];
  const common = {};
  for (const k of ['walkers', 'min_arrivals', 'tau1', 'tau2', 'max_trial', 'max_cycle', 'sigma']) common[k] = config[k];
  // Fixed discovery and first-ensemble settings of each protocol (documented in the README).
  let discovery, first;
  if (surfaceProtocol || config.potential === 'wolfe_quapp') {
    // WQ keeps its exploratory Brownian discovery sampler in both protocols; whole-path
    // mode fits multiple arrivals instead of resampling a single trajectory.
    discovery = {...common, walkers: config.discovery_walkers, min_arrivals: surfaceProtocol ? 1 : Math.min(2, config.discovery_walkers),
      tau1: 2, tau2: 4, max_trial: 10, max_cycle: 15000, sigma: .1, arrival_radius_nm: .12};
    first = common;
  } else {
    discovery = {...common, walkers: config.discovery_walkers, min_arrivals: Math.min(2, config.discovery_walkers), tau1: 5, tau2: 2,
      max_trial: 20, max_cycle: 5000, sigma: .1, arrival_radius_nm: .15};
    // Müller–Brown and three-hole retain their original first-ensemble settings.
    first = {...common, tau1: 5, tau2: 10, max_trial: 5, sigma: 1e-6};
  }

  let path;
  if (config.initial_path !== null) {   // drawn on the surface: resampled to the nodes, endpoints pinned
    path = trajectoryPath(config.initial_path, start, end, config.nodes);
    data.stages.push(guessPayload(path, potential, config));
  } else {
    update({phase: 'discovery'});
    engine.setTemperature(config.discovery_temperature_K);
    live.begin('Discovery');
    const ens = yield* sample(discovery, 'discovery', config.seed);
    engine.setTemperature(config.temperature_K);
    update({phase: 'smoothing'});
    // Discovery uses the same smoothing and fit pipeline even with one arrival.
    const rep = fitEnsemble('Discovery', ens.trajectories, config.seed, null, null, 0);
    const {smooth, labels} = rep;
    ({path, weights} = rep);
    arrays.fits = [{label: 'Discovery', ...rep.fit}];
    data.stages.push(stagePayload('Discovery', arrays.ensembles.discovery, path, path, potential, config, smooth, labels));
    data.stages.at(-1).fit = arrays.fits[0];
  }
  arrays.initial = path;
  save();
  update({phase: 'sampling', walker: 0, walkers: config.walkers});
  live.begin('Iteration 1', path);
  let ensemble = yield* sample(first, 'first_ensemble', config.seed + 1000, makeCv(path, cvs));
  for (let iteration = 0; iteration < config.iterations; iteration++) {
    const previous = path;
    const rep = fitEnsemble(`Iteration ${iteration + 1}`, ensemble.trajectories, config.seed + iteration + 1,
      previous, weights, iteration + 1);
    path = rep.path; weights = rep.weights;
    const source = iteration === 0 ? 'first_ensemble' : `ensemble_${String(iteration).padStart(2, '0')}`;
    data.stages.push(stagePayload(`Iteration ${iteration + 1}`, arrays.ensembles[source], path, previous, potential, config, rep.smooth, rep.labels));
    data.stages.at(-1).fit = rep.fit;
    arrays.iterations.push({label: `Iteration ${iteration + 1}`, path, previous, channel: rep.labels, smooth: rep.smooth, epochs: rep.epochs, fit: rep.fit});
    save();
    update({phase: 'sampling', walker: 0});
    const last = iteration === config.iterations - 1;
    // The last ensemble feeds no consensus: it checks that walkers still arrive on the final path,
    // so it never aborts the run and is shown as its own stage.
    live.begin(last ? 'Final check' : `Iteration ${iteration + 2}`, path);
    ensemble = yield* sample(last ? {...common, min_arrivals: 0} : common, `ensemble_${String(iteration + 1).padStart(2, '0')}`,
      config.seed + 2000 + 100 * iteration, makeCv(path, cvs));
  }
  data.stages.push(checkPayload(arrays.ensembles[`ensemble_${String(config.iterations).padStart(2, '0')}`], path, potential, config));
  save();
  update({phase: 'relaxation'});
  const {path: zts, info} = zeroTemperatureString(path, potential, {n_images: config.zts_images, dt: config.zts_dt,
    n_iter: config.zts_iterations, tol: config.zts_tolerance});
  arrays.zts = zts;
  data.zts = {...curve(zts, potential, start), ...info};
  save();
  update({status: 'complete', phase: 'complete'});
  return {data, arrays};
}

/** Deep copy of plain JSON-like values (structuredClone is missing in some runtimes). */
export function structuredCopy(v) {
  return typeof structuredClone === 'function' ? structuredClone(v) : JSON.parse(JSON.stringify(v));
}

/** Full-resolution arrays, rounded for export. */
export function roundArrays(arrays) {
  const r = p => p && roundPts(p, 6);
  return {initial: r(arrays.initial), zts: r(arrays.zts),
    fits: arrays.fits,
    ensembles: Object.fromEntries(Object.entries(arrays.ensembles).map(([k, e]) => [k, {reports: e.reports, trajectories: e.trajectories.map(r)}])),
    iterations: arrays.iterations.map(it => ({...it, path: r(it.path), previous: r(it.previous), smooth: it.smooth.map(r)}))};
}

export function catalog() {
  const d = {}, profiles = {};
  for (const p of Object.keys(POTENTIALS)) {
    d[p] = {}; profiles[p] = {};
    for (const k of Object.keys(PRESETS)) d[p][k] = defaults(p, k);
    for (const protocol of Object.keys(PROTOCOLS)) {
      profiles[p][protocol] = {};
      for (const k of Object.keys(PRESETS)) profiles[p][protocol][k] = defaults(p, k, protocol);
    }
  }
  return {potentials: POTENTIALS, presets: PRESETS, defaults: d, protocol_defaults: profiles};
}
