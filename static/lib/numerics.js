// Numerical core of the protocol explorer, in plain JavaScript (no DOM, no dependencies).
//
// A port of the parts of PathGennie (https://github.com/TeamSuman/PathGennie) that the protocol uses,
// together with what OpenMM, PyTorch, NumPy and SciPy did for it:
//   pathgennie.core.driver.PathGennieDriver (parallel scheme)  -> runDriver
//   pathgennie.core.selection.selection_probs                  -> selectionProbs
//   pathgennie.core.progress.TargetMetric / EscapeMetric       -> targetMetric / escapeMetric
//   pathgennie.backends.openmm.engine.OpenMMEngine + OpenMM    -> Engine (LangevinMiddle or Brownian, one particle)
//   pathrefinement.pathcv.PathCV                               -> PathCV
//   pathrefinement.principal_curve.PrincipalCurve              -> PrincipalCurve
//   pathrefinement.ensemblerefiner.EnsemblePathRefinerFast      -> EnsemblePathRefiner (MLP + Adam, hand-written backprop)
//   pathrefinement.potentials.MullerBrownPotential             -> makePotential('muller_brown', ...)
//   scipy average-linkage clustering                           -> channels
//
// Units: coordinates nm, energy kJ/mol, temperature K, time ps, friction ps^-1, mass Da
// (1 kJ/mol/nm / Da = 1 nm/ps^2). Points are [x, y] arrays.
//
// The OpenMM system had a stiff kz*z^2 confinement; the potential is separable, so z never
// affects (x, y) and the dynamics here are two-dimensional.

export const KB = 0.00831446261815324;   // Boltzmann constant, kJ/mol/K (OpenMM BOLTZ)

/* ---------------------------------------------------------------- random numbers */

function splitmix32(a) {
  return () => {
    a = (a + 0x9e3779b9) | 0;
    let t = a ^ (a >>> 16); t = Math.imul(t, 0x21f0aaad);
    t ^= t >>> 15; t = Math.imul(t, 0x735a2d97);
    return (t ^ (t >>> 15)) >>> 0;
  };
}
const rotl = (x, k) => (x << k) | (x >>> (32 - k));

/** Seeded xoshiro128** generator: uniform, normal, integers and weighted choice. */
export class Rng {
  constructor(seed = 0, stream = 0) {
    const sm = splitmix32((Math.floor(seed) >>> 0) ^ Math.imul(Math.floor(seed / 4294967296) + 1, 0x85ebca6b) ^ Math.imul(stream + 1, 0xc2b2ae35));
    this.s = new Uint32Array([sm(), sm(), sm(), sm()]);
    if (!(this.s[0] | this.s[1] | this.s[2] | this.s[3])) this.s[0] = 1;
    this.spare = null;
  }
  next() {
    const s = this.s, r = Math.imul(rotl(Math.imul(s[1], 5), 7), 9) >>> 0, t = s[1] << 9;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 11);
    return r;
  }
  /** Uniform on [0, 1) with 53 random bits. */
  random() { return ((this.next() >>> 5) * 67108864 + (this.next() >>> 6)) / 9007199254740992; }
  /** Standard normal (Box-Muller, the second value cached). */
  normal() {
    if (this.spare !== null) { const v = this.spare; this.spare = null; return v; }
    const u = 1 - this.random(), v = this.random(), r = Math.sqrt(-2 * Math.log(u));
    this.spare = r * Math.sin(2 * Math.PI * v);
    return r * Math.cos(2 * Math.PI * v);
  }
  /** Integer in [lo, hi). */
  integer(lo, hi) { return lo + Math.floor(this.random() * (hi - lo)); }
  /** Index drawn with probabilities p (summing to 1). */
  choice(p) {
    const u = this.random(); let c = 0;
    for (let i = 0; i < p.length; i++) { c += p[i]; if (u < c) return i; }
    return p.length - 1;
  }
  uniform(lo, hi) { return lo + (hi - lo) * this.random(); }
}

/* ---------------------------------------------------------------- potentials */

const MB = {A: [-200, -100, -170, 15], a: [-1, -1, -6.5, .7], b: [0, 0, 11, .6], c: [-10, -10, -6.5, .7],
  x0: [1, 0, -.5, -1], y0: [0, .5, 1.5, 1]};

/**
 * Müller–Brown (scale only), Wolfe–Quapp or three-hole (scale and linear tilt).
 * energy(x, y) in kJ/mol; grad(x, y) -> [dV/dx, dV/dy] in kJ/mol/nm, analytic.
 */
export function makePotential(kind, scale, tx = 0, ty = 0) {
  let energy, grad;
  if (kind === 'muller_brown') {
    energy = (x, y) => {
      let v = 0;
      for (let i = 0; i < 4; i++) {
        const dx = x - MB.x0[i], dy = y - MB.y0[i];
        v += MB.A[i] * Math.exp(MB.a[i] * dx * dx + MB.b[i] * dx * dy + MB.c[i] * dy * dy);
      }
      return scale * v;
    };
    grad = (x, y) => {
      let gx = 0, gy = 0;
      for (let i = 0; i < 4; i++) {
        const dx = x - MB.x0[i], dy = y - MB.y0[i];
        const e = MB.A[i] * Math.exp(MB.a[i] * dx * dx + MB.b[i] * dx * dy + MB.c[i] * dy * dy);
        gx += e * (2 * MB.a[i] * dx + MB.b[i] * dy); gy += e * (MB.b[i] * dx + 2 * MB.c[i] * dy);
      }
      return [scale * gx, scale * gy];
    };
  } else if (kind === 'wolfe_quapp') {
    energy = (x, y) => scale * (x ** 4 + y ** 4 - 2 * x * x - 4 * y * y + x * y + tx * x + ty * y);
    grad = (x, y) => [scale * (4 * x ** 3 - 4 * x + y + tx), scale * (4 * y ** 3 - 8 * y + x + ty)];
  } else if (kind === 'three_hole') {
    const t = 1 / 3, f = 5 / 3;
    energy = (x, y) => scale * (3 * Math.exp(-x * x - (y - t) ** 2) - 3 * Math.exp(-x * x - (y - f) ** 2)
      - 5 * Math.exp(-((x - 1) ** 2) - y * y) - 5 * Math.exp(-((x + 1) ** 2) - y * y)
      + .2 * x ** 4 + .2 * (y - t) ** 4 + tx * x + ty * y);
    grad = (x, y) => {
      const e1 = 3 * Math.exp(-x * x - (y - t) ** 2), e2 = -3 * Math.exp(-x * x - (y - f) ** 2);
      const e3 = -5 * Math.exp(-((x - 1) ** 2) - y * y), e4 = -5 * Math.exp(-((x + 1) ** 2) - y * y);
      return [scale * (-2 * x * (e1 + e2) - 2 * (x - 1) * e3 - 2 * (x + 1) * e4 + .8 * x ** 3 + tx),
        scale * (-2 * (y - t) * e1 - 2 * (y - f) * e2 - 2 * y * (e3 + e4) + .8 * (y - t) ** 3 + ty)];
    };
  } else throw Error(`Unknown potential ${kind}`);
  return {kind, scale, energy, grad, energies: pts => pts.map(p => energy(p[0], p[1]))};
}

/* ---------------------------------------------------------------- dynamics engine */

/**
 * One particle in 2D. 'langevin' is OpenMM's LangevinMiddleIntegrator; 'brownian' is OpenMM's
 * BrownianIntegrator, x += dt F/(m g) + sqrt(2 kT dt/(m g)) R (the update of pathgennie.core.toy's
 * ToyLangevinEngine). A state is {x, y, vx, vy}; states are immutable values.
 */
export class Engine {
  constructor(potential, {temperature_K, friction_per_ps, timestep_ps, mass_Da, integrator = 'langevin'}) {
    if (!['langevin', 'brownian'].includes(integrator)) throw Error(`Unknown integrator ${integrator}`);
    Object.assign(this, {potential, friction: friction_per_ps, dt: timestep_ps, mass: mass_Da, integrator});
    this.setTemperature(temperature_K);
  }
  /** Thermostat and velocity-randomisation temperature. */
  setTemperature(T) { this.temperature = T; this.kT = KB * T; }
  /** Maxwell draws shifted to LFMiddle's stored half-step convention, as in OpenMM. */
  createState(point, rng) {
    const s = Math.sqrt(this.kT / this.mass);
    const g = this.integrator === 'langevin' ? this.potential.grad(...point) : [0, 0];
    return {x: point[0], y: point[1], vx: s * rng.normal() + .5 * this.dt * g[0] / this.mass,
      vy: s * rng.normal() + .5 * this.dt * g[1] / this.mass};
  }
  /** Integrate n steps from a state; the seed sets the velocity draw and the noise of this segment. */
  runSegment(state, n, {randomizeVelocities, seed}) {
    const rng = new Rng(seed, 7), {potential, dt, mass, friction, kT} = this;
    let {x, y, vx, vy} = state;
    if (randomizeVelocities) ({vx, vy} = this.createState([x, y], rng));
    if (this.integrator === 'langevin') {
      const a = Math.exp(-friction * dt), b = Math.sqrt(kT / mass * (1 - a * a)), h = .5 * dt;
      for (let i = 0; i < n; i++) {
        const g = potential.grad(x, y);
        vx -= dt * g[0] / mass; vy -= dt * g[1] / mass;
        x += h * vx; y += h * vy;
        vx = a * vx + b * rng.normal(); vy = a * vy + b * rng.normal();
        x += h * vx; y += h * vy;
      }
    } else {
      const fs = dt / (friction * mass), noise = Math.sqrt(2 * kT * dt / (friction * mass));
      for (let i = 0; i < n; i++) {
        const g = potential.grad(x, y);
        const nx = x - fs * g[0] + noise * rng.normal(), ny = y - fs * g[1] + noise * rng.normal();
        vx = (nx - x) / dt; vy = (ny - y) / dt; x = nx; y = ny;
      }
    }
    if (![x, y, vx, vy].every(Number.isFinite)) throw Error('Segment produced a non-finite state (unstable dynamics?)');
    return {x, y, vx, vy};
  }
}

/* ---------------------------------------------------------------- PathGennie driver */

/**
 * Selection probabilities of a swarm (pathgennie.core.selection.selection_probs): metrics are
 * min-max scaled to [0, 1] and weighted exp((scaled - 1)/sigma); identical metrics give a uniform draw.
 */
export function selectionProbs(metrics, sigma) {
  if (!metrics.length) throw Error('metrics must be non-empty');
  if (!metrics.every(Number.isFinite)) throw Error('metrics contains non-finite values');
  if (!(sigma > 0)) throw Error('sigma must be > 0');
  const lo = Math.min(...metrics), hi = Math.max(...metrics);
  if (hi - lo < 1e-9) return metrics.map(() => 1 / metrics.length);
  const w = metrics.map(m => Math.exp(((m - lo) / (hi - lo) - 1) / sigma)), sum = w.reduce((a, b) => a + b, 0);
  return w.map(v => v / sum);
}

const norm = v => Math.hypot(...v);
/** Minimise the distance to a target CV (negated: higher is better). */
export const targetMetric = target => cv => -norm(cv.map((c, i) => c - target[i]));
/** Maximise the distance from the starting CV. */
export const escapeMetric = start => cv => norm(cv.map((c, i) => c - start[i]));
/** Drive s -> 1 only (the sampler of pathrefinement.samplers.EngineSampler). */
export const sTarget = () => cv => -Math.abs(cv[0] - 1);

export const Z_CAP_SLOPE = 100;   // metric penalty per nm^2 of |z| above the cap; s spans [0, 1], so this dominates selection
/** Soft trial-score penalty on |z|. Neither a confining force nor a hard geometric bound. */
export function zCapped(metric, zCap) {
  return cv => metric(cv) - (zCap > 0 ? Z_CAP_SLOPE * Math.max(0, Math.abs(cv[1]) - zCap) : 0);
}

/**
 * PathGennieDriver.run, parallel scheme, save_freq 1, no rejection of worse candidates:
 * each cycle runs maxTrial tau1 segments from the anchor with fresh velocities, draws one by softmax
 * over their metrics, extends it by tau2 without new velocities, and commits that as the anchor.
 * converged(point) is checked on every committed frame. Returns {frames, cycles, state}.
 */
export function runDriver(engine, project, metric, converged, initial, {sigma, seed, tau1, tau2, maxTrial, maxCycle}) {
  const rng = new Rng(seed), drawSeed = () => rng.integer(1, 2147483647);
  const evaluate = st => {
    const cv = project([st.x, st.y]), value = metric(cv);
    if (!cv.every(Number.isFinite) || !Number.isFinite(value)) throw Error('Non-finite trial metric');
    return {cv, metric: value};
  };
  let anchor = initial;
  const frames = [];
  let cycles = 0;
  for (let cycle = 0; cycle < maxCycle; cycle++) {
    const seeds = Array.from({length: maxTrial}, drawSeed);
    const trials = [];
    for (const s of seeds) {
      try {   // a failed trial is quarantined; the cycle proceeds on the survivors
        const st = engine.runSegment(anchor, tau1, {randomizeVelocities: true, seed: s});
        trials.push({state: st, ...evaluate(st)});
      } catch { /* quarantined */ }
    }
    if (!trials.length) throw Error(`all ${maxTrial} trials failed at cycle ${cycle}; the run cannot continue`);
    const chosen = trials[rng.choice(selectionProbs(trials.map(t => t.metric), sigma))];
    const tau2Seed = drawSeed();
    try { anchor = engine.runSegment(chosen.state, tau2, {randomizeVelocities: false, seed: tau2Seed}); }
    catch { anchor = chosen.state; }   // the runner failed: keep the chosen sampler
    cycles++;
    const point = [anchor.x, anchor.y];
    frames.push(point);
    if (converged(point)) break;
  }
  return {frames, cycles, state: anchor};
}

/* ---------------------------------------------------------------- path CV */

/** Path collective variables (s, z) of Branduardi et al., JCP 126, 054103 (2007), normalised s in [0, 1]. */
export class PathCV {
  constructor(path, lambdaScale = 1) {
    if (path.length < 2) throw Error('Path must contain at least two frames.');
    this.nodes = path.map(p => [p[0], p[1]]);
    let mean = 0;
    for (let i = 1; i < path.length; i++) mean += (path[i][0] - path[i - 1][0]) ** 2 + (path[i][1] - path[i - 1][1]) ** 2;
    mean /= path.length - 1;
    if (mean === 0) throw Error('Degenerate path: identical frames.');
    this.lam = 2.3 / mean * lambdaScale;   // PLUMED-style automatic lambda, then the protocol's scale
  }
  compute(p) {
    const {nodes, lam} = this, P = nodes.length, ex = new Float64Array(P);
    let max = -Infinity;
    for (let i = 0; i < P; i++) {
      ex[i] = -lam * ((p[0] - nodes[i][0]) ** 2 + (p[1] - nodes[i][1]) ** 2);
      if (ex[i] > max) max = ex[i];
    }
    let Z = 0, S = 0;
    for (let i = 0; i < P; i++) { const w = Math.exp(ex[i] - max); Z += w; S += (i + 1) * w; }
    return [(S / Z - 1) / (P - 1), -(Math.log(Z) + max) / lam];
  }
}

/* ---------------------------------------------------------------- curves */

/** numpy.interp for increasing xp: clamped at both ends. */
export function interp(x, xp, fp) {
  const n = xp.length;
  if (x <= xp[0]) return fp[0];
  if (x >= xp[n - 1]) return fp[n - 1];
  let lo = 0, hi = n - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (xp[m] <= x) lo = m; else hi = m; }
  return fp[lo] + (x - xp[lo]) * (fp[hi] - fp[lo]) / (xp[hi] - xp[lo]);
}
export const linspace = (a, b, n) => Array.from({length: n}, (_, i) => n === 1 ? a : a + (b - a) * i / (n - 1));
export function arcLength(points) {
  const a = [0];
  for (let i = 1; i < points.length; i++) a.push(a[i - 1] + Math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]));
  return a;
}
/** Interpolate each coordinate of points (parametrised by s) at the targets. */
function interpPath(targets, s, points) {
  const px = points.map(p => p[0]), py = points.map(p => p[1]);
  return targets.map(t => [interp(t, s, px), interp(t, s, py)]);
}
/** Equal arc-length resampling to n points (the protocol's _resample). */
export function resample(points, n) {
  const a = arcLength(points), L = a.at(-1);
  if (L < 1e-12) return Array.from({length: n}, () => [points[0][0], points[0][1]]);
  return interpPath(linspace(0, 1, n), a.map(v => v / L), points);
}

/** Fast endpoint-pinned principal curve (pathrefinement.principal_curve.PrincipalCurve). */
export class PrincipalCurve {
  constructor({n_images = 50, lam = .1, n_iter = 50, tol = 1e-5} = {}) { Object.assign(this, {n_images, lam, n_iter, tol}); }
  static arc(points) { const a = arcLength(points), L = a.at(-1); return L > 0 ? a.map(v => v / L) : a; }
  fit(traj) {
    const M = this.n_images, T = traj.length;
    let path = interpPath(linspace(0, 1, M), PrincipalCurve.arc(traj), traj);
    path[0] = [traj[0][0], traj[0][1]]; path[M - 1] = [traj[T - 1][0], traj[T - 1][1]];
    const proj = new Int32Array(T), sx = new Float64Array(M), sy = new Float64Array(M), cnt = new Float64Array(M);
    for (let it = 0; it < this.n_iter; it++) {
      const old = path;
      // nearest-node projection
      for (let k = 0; k < T; k++) {
        const px = traj[k][0], py = traj[k][1]; let best = Infinity, bi = 0;
        for (let i = 0; i < M; i++) { const d = (px - path[i][0]) ** 2 + (py - path[i][1]) ** 2; if (d < best) { best = d; bi = i; } }
        proj[k] = bi;
      }
      sx.fill(0); sy.fill(0); cnt.fill(0);
      for (let k = 0; k < T; k++) { sx[proj[k]] += traj[k][0]; sy[proj[k]] += traj[k][1]; cnt[proj[k]]++; }
      const next = path.map((p, i) => cnt[i] > 0 ? [sx[i] / cnt[i], sy[i] / cnt[i]] : [p[0], p[1]]);
      for (let i = 1; i < M - 1; i++) for (let d = 0; d < 2; d++) next[i][d] += this.lam * (path[i - 1][d] + path[i + 1][d] - 2 * path[i][d]);
      next[0] = path[0]; next[M - 1] = path[M - 1];
      path = interpPath(linspace(0, 1, M), PrincipalCurve.arc(next), next);   // reparametrise
      let diff = 0;
      for (let i = 0; i < M; i++) diff = Math.max(diff, Math.hypot(path[i][0] - old[i][0], path[i][1] - old[i][1]));
      if (diff < this.tol) break;
    }
    return path;
  }
}

/** Monotone, band-constrained DTW. Costs use squared coordinate distances in nm². */
export function dtwAlignment(reference, sequence, window = .35) {
  const valid = p => Array.isArray(p) && p.length >= 2 && p.every(q => Array.isArray(q) && q.length === 2 && q.every(Number.isFinite));
  if (!valid(reference) || !valid(sequence)) throw Error('DTW requires finite paths with at least two points');
  if (!Number.isFinite(window) || window < 0 || window > 1) throw Error('DTW window must be between 0 and 1');
  const n = reference.length, m = sequence.length;
  const band = Math.max(Math.abs(n - m), Math.ceil(window * Math.max(n, m)));
  const costs = new Float64Array(n * m); costs.fill(Infinity);
  const previous = new Uint8Array(n * m);
  for (let i = 0; i < n; i++) for (let j = Math.max(0, i - band); j <= Math.min(m - 1, i + band); j++) {
    const index = i * m + j, a = reference[i], b = sequence[j];
    const local = (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2;
    if (i === 0 && j === 0) { costs[index] = local; continue; }
    let best = i && j ? costs[index - m - 1] : Infinity, direction = 0;
    if (i && costs[index - m] < best) { best = costs[index - m]; direction = 1; }
    if (j && costs[index - 1] < best) { best = costs[index - 1]; direction = 2; }
    costs[index] = local + best; previous[index] = direction;
  }
  const squared_cost = costs[n * m - 1];
  if (!Number.isFinite(squared_cost)) throw Error('No DTW alignment inside the selected window');
  const path = []; let i = n - 1, j = m - 1;
  for (;;) {
    path.push([i, j]);
    if (i === 0 && j === 0) break;
    const direction = previous[i * m + j];
    if (direction === 0) { i--; j--; } else if (direction === 1) i--; else j--;
  }
  path.reverse();
  return {path, squared_cost, rms: Math.sqrt(squared_cost / path.length)};
}

/** Keep the last departure from the start basin; retain the complete input separately. */
export function reactiveSegment(trajectory, radius = 0) {
  if (!Number.isFinite(radius) || radius < 0) throw Error('Basin radius must be finite and non-negative');
  let last = 0;
  if (radius > 0) for (let i = 1; i < trajectory.length - 1; i++) {
    if (Math.hypot(trajectory[i][0] - trajectory[0][0], trajectory[i][1] - trajectory[0][1]) <= radius) last = i;
  }
  return {points: trajectory.slice(last).map(p => [...p]), removed: last};
}

/** Order-preserving principal curve: DTW assignments replace unordered nearest-node projection. */
export class TemporalPrincipalCurve extends PrincipalCurve {
  constructor({window = .35, trim_radius = .15, ...settings} = {}) {
    super(settings); Object.assign(this, {window, trim_radius});
  }
  fit(trajectory) {
    const {points, removed} = reactiveSegment(trajectory, this.trim_radius);
    this.removed = removed;
    const start = trajectory[0].slice(), end = trajectory.at(-1).slice();
    // Time-index interpolation bounds work without discarding the trajectory's ordering.
    const input = [start, ...points, end], T = Math.min(320, Math.max(this.n_images, input.length));
    const traj = interpPath(linspace(0, 1, T), linspace(0, 1, input.length), input);
    let curve = resample(input, this.n_images);
    for (let iteration = 0; iteration < this.n_iter; iteration++) {
      const groups = Array.from({length: this.n_images}, () => []);
      for (const [i, j] of dtwAlignment(curve, traj, this.window).path) groups[i].push(traj[j]);
      const averaged = groups.map((g, i) => g.length ? meanOf(g) : curve[i].slice());
      const next = averaged.map(p => p.slice());
      for (let i = 1; i < next.length - 1; i++) for (let d = 0; d < 2; d++)
        next[i][d] += this.lam * (averaged[i - 1][d] + averaged[i + 1][d] - 2 * averaged[i][d]);
      next[0] = start.slice(); next[next.length - 1] = end.slice();
      const change = Math.max(...next.map((p, i) => Math.hypot(p[0] - curve[i][0], p[1] - curve[i][1])));
      curve = next;
      if (change < this.tol) break;
    }
    return curve;
  }
}

function groupedDtw(reference, sequence, window) {
  const groups = Array.from({length: reference.length}, () => []);
  const alignment = dtwAlignment(reference, sequence, window);
  for (const [i, j] of alignment.path) groups[i].push(sequence[j]);
  return {points: groups.map((g, i) => g.length ? meanOf(g) : reference[i].slice()), cost: alignment.squared_cost, length: alignment.path.length};
}

/** Medoid-initialised, DBA-style temporal alignment with one vote per walker per node. */
export function temporalConsensus(trajectories, n = 100, mode = 'median', {start = null, end = null,
  window = .35, iterations = 10} = {}) {
  if (!trajectories.length || !Number.isInteger(n) || n < 2) throw Error('Temporal consensus requires trajectories and at least two nodes');
  if (!['mean', 'median'].includes(mode)) throw Error('Unsupported temporal consensus mode');
  if (!Number.isInteger(iterations) || iterations < 1) throw Error('DTW iterations must be a positive integer');
  const sequences = trajectories.map(t => {
    const points = [...(start ? [start] : []), ...t, ...(end ? [end] : [])];
    return interpPath(linspace(0, 1, n), linspace(0, 1, points.length), points);
  });
  const distances = sequences.map(() => 0);
  for (let i = 0; i < sequences.length; i++) for (let j = i + 1; j < sequences.length; j++) {
    const cost = dtwAlignment(sequences[i], sequences[j], window).squared_cost;
    distances[i] += cost; distances[j] += cost;
  }
  const medoid = distances.indexOf(Math.min(...distances));
  let center = sequences[medoid].map(p => p.slice()), aligned, used = 0;
  for (; used < iterations; used++) {
    aligned = sequences.map(sequence => groupedDtw(center, sequence, window).points);
    const next = center.map((_, i) => [0, 1].map(d => mode === 'median'
      ? median(aligned.map(t => t[i][d])) : aligned.reduce((sum, t) => sum + t[i][d], 0) / aligned.length));
    if (start) next[0] = start.slice();
    if (end) next[n - 1] = end.slice();
    const change = Math.max(...next.map((p, i) => Math.hypot(p[0] - center[i][0], p[1] - center[i][1])));
    center = next;
    if (change < 1e-5) { used++; break; }
  }
  const final = sequences.map(sequence => groupedDtw(center, sequence, window));
  aligned = final.map(value => value.points);
  return {consensus: center, aligned, medoid, iterations: used,
    dtw_rms_nm: Math.sqrt(final.reduce((sum, value) => sum + value.cost, 0) / final.reduce((sum, value) => sum + value.length, 0))};
}

/* ---------------------------------------------------------------- neural consensus */

const sigmoid = z => 1 / (1 + Math.exp(-z));

/**
 * EnsemblePathRefinerFast: a mean or median consensus of the arc-length-aligned curves, weighted by the
 * inverse spread, is fitted by a network t -> (1-t) start + t end + t(1-t) MLP(t) (Linear 1-H, SiLU,
 * Linear H-H, SiLU, Linear H-2; PyTorch's default initialisation) with Adam and a second-difference
 * smoothness penalty on 256 points. Targets share the pinned endpoints. Relative convergence checks
 * reduce the learning rate on plateaus, and the best evaluated weights are restored before returning.
 * One full batch per epoch, as with the original's batch size of 1024 over 100 samples.
 */
export class EnsemblePathRefiner {
  /** `init`: parameters of an earlier fit of the same size (a warm start); random otherwise. */
  constructor({hidden_dim = 64, seed = 0, init = null} = {}) { this.H = hidden_dim; this.rng = new Rng(seed, 3); this.warm = init; }

  fit(trajectories, {epochs = 2000, lr = 1e-3, samples_per_traj = 100, start, end, patience = 100,
    smoothness_weight = 1e-2, smoothness_points = 256, consensus_mode = 'median', targets: suppliedTargets = null, onEpoch} = {}) {
    this.start = start ?? meanOf(trajectories.map(t => t[0]));
    this.end = end ?? meanOf(trajectories.map(t => t.at(-1)));
    const targets = suppliedTargets ?? consensusTargets(trajectories, samples_per_traj, consensus_mode, {start: this.start, end: this.end});
    const {n, consensus, weights} = targets;
    this.init();
    if (this.warm && this.warm.length === this.params.length && this.warm.every((w, j) => w.length === this.params[j].length))
      this.warm.forEach((w, j) => this.params[j].set(w));

    // One batch: the n data points, then the smoothness grid.
    const S = smoothness_points, ts = [...linspace(0, 1, n), ...linspace(0, 1, S)], N = ts.length;
    const params = this.params, m = params.map(p => new Float64Array(p.length)), v = params.map(p => new Float64Array(p.length));
    const grads = params.map(p => new Float64Array(p.length)), dOut = new Float64Array(N * 2);
    const b1 = .9, b2 = .999, eps = 1e-8;
    let best = Infinity, significant = Infinity, bestParams = null, stall = 0, epoch = 0, rate = lr;
    this.lr_reductions = 0; this.stopping_reason = 'epoch limit';
    for (; epoch < epochs; epoch++) {
      const out = this.forward(ts);   // N x 2 predictions
      // data loss: mean over n x 2 of w (pred - y)^2
      let data = 0;
      for (let k = 0; k < n; k++) for (let d = 0; d < 2; d++) {
        const r = out.pred[2 * k + d] - consensus[k][d];
        data += weights[k] * r * r; dOut[2 * k + d] = weights[k] * r / n;   // d/dpred of the mean over 2n
      }
      data /= 2 * n;
      // smoothness: mean over (S-2) x 2 of the squared second difference
      let smooth = 0;
      for (let k = n; k < N; k++) { dOut[2 * k] = 0; dOut[2 * k + 1] = 0; }
      const cs = 1 / (2 * (S - 2));
      for (let i = 0; i < S - 2; i++) for (let d = 0; d < 2; d++) {
        const a = 2 * (n + i) + d, sd = out.pred[a] - 2 * out.pred[a + 2] + out.pred[a + 4];
        smooth += sd * sd;
        const g = smoothness_weight * 2 * sd * cs;
        dOut[a] += g; dOut[a + 2] -= 2 * g; dOut[a + 4] += g;
      }
      smooth *= cs;
      const loss = data + smoothness_weight * smooth;
      if (!Number.isFinite(loss)) throw Error('Neural fit produced a non-finite loss; reduce the learning rate');
      if (epoch === 0) this.initial_loss = loss;
      if (loss < best) { best = loss; bestParams = this.weights(); this.best_epoch = epoch + 1; }
      // A fixed absolute tolerance stopped small but still improving fits prematurely.
      if (!Number.isFinite(significant) || loss < significant - Math.max(1e-12, Math.abs(significant) * 1e-4)) {
        significant = loss; stall = 0;
      } else stall++;
      onEpoch?.(epoch, loss);
      if (stall >= patience) {
        if (this.lr_reductions >= 2) { this.stopping_reason = 'converged'; break; }
        rate *= .5; this.lr_reductions++; stall = 0; significant = best;
      }
      this.backward(out, dOut, grads);
      const bc1 = 1 - b1 ** (epoch + 1), bc2 = 1 - b2 ** (epoch + 1), step = rate / bc1, sq = Math.sqrt(bc2);
      for (let j = 0; j < params.length; j++) {
        const p = params[j], g = grads[j], mj = m[j], vj = v[j];
        for (let i = 0; i < p.length; i++) {
          mj[i] = b1 * mj[i] + (1 - b1) * g[i]; vj[i] = b2 * vj[i] + (1 - b2) * g[i] * g[i];
          p[i] -= step * mj[i] / (Math.sqrt(vj[i]) / sq + eps);
        }
      }
    }
    this.epochs = Math.min(epoch + 1, epochs);
    // Include the last Adam step in the comparison, then restore the best evaluated fit.
    const finalLoss = consensusLoss(ts => this.at(ts), targets, smoothness_weight, S).loss;
    if (Number.isFinite(finalLoss) && finalLoss < best) { best = finalLoss; bestParams = this.weights(); this.best_epoch = this.epochs; }
    bestParams.forEach((p, j) => params[j].set(p));
    this.best_loss = best;
    return this;
  }

  /** A copy of the trained parameters, to warm-start a later fit. */
  weights() { return this.params.map(p => Float64Array.from(p)); }

  /** The curve at parameters ts (no arc-length reparametrisation). */
  at(ts) { const p = this.forward(ts).pred; return Array.from({length: ts.length}, (_, k) => [p[2 * k], p[2 * k + 1]]); }

  init() {
    const H = this.H, u = b => () => this.rng.uniform(-b, b);   // U(-1/sqrt(fan_in), 1/sqrt(fan_in))
    const fill = (len, b) => Float64Array.from({length: len}, u(b));
    this.W1 = fill(H, 1); this.b1 = fill(H, 1);
    this.W2 = fill(H * H, 1 / Math.sqrt(H)); this.b2 = fill(H, 1 / Math.sqrt(H));
    this.W3 = fill(2 * H, 1 / Math.sqrt(H)); this.b3 = fill(2, 1 / Math.sqrt(H));
    this.params = [this.W1, this.b1, this.W2, this.b2, this.W3, this.b3];
  }

  // The two H x H products dominate. Samples are processed four at a time, so every weight loaded is
  // used four times and every gradient row is updated once per four samples; the sample count is padded
  // to a multiple of four with t = 0 rows (zero output gradient).
  forward(tsIn) {
    const H = this.H, n = tsIn.length, N = (n + 3) & ~3, {W1, b1, W2, b2, W3, b3, start, end} = this;
    const ts = new Float64Array(N); ts.set(tsIn);
    const z1 = new Float64Array(N * H), a1 = new Float64Array(N * H), z2 = new Float64Array(N * H), a2 = new Float64Array(N * H);
    const pred = new Float64Array(N * 2);
    for (let k = 0; k < N; k++) {
      const t = ts[k], r = k * H;
      for (let i = 0; i < H; i++) { const z = W1[i] * t + b1[i]; z1[r + i] = z; a1[r + i] = z / (1 + Math.exp(-z)); }
    }
    for (let k = 0; k < N; k += 4) {
      const r0 = k * H, r1 = r0 + H, r2 = r1 + H, r3 = r2 + H;
      for (let i = 0; i < H; i++) {
        const w = i * H; let s0 = b2[i], s1 = s0, s2 = s0, s3 = s0;
        for (let j = 0; j < H; j++) { const x = W2[w + j]; s0 += x * a1[r0 + j]; s1 += x * a1[r1 + j]; s2 += x * a1[r2 + j]; s3 += x * a1[r3 + j]; }
        z2[r0 + i] = s0; z2[r1 + i] = s1; z2[r2 + i] = s2; z2[r3 + i] = s3;
        a2[r0 + i] = s0 / (1 + Math.exp(-s0)); a2[r1 + i] = s1 / (1 + Math.exp(-s1));
        a2[r2 + i] = s2 / (1 + Math.exp(-s2)); a2[r3 + i] = s3 / (1 + Math.exp(-s3));
      }
    }
    for (let k = 0; k < N; k++) {
      const t = ts[k], r = k * H, g = t * (1 - t);
      for (let d = 0; d < 2; d++) {
        let z = b3[d]; const w = d * H;
        for (let j = 0; j < H; j++) z += W3[w + j] * a2[r + j];
        pred[2 * k + d] = (1 - t) * start[d] + t * end[d] + g * z;
      }
    }
    return {ts, n, z1, a1, z2, a2, pred};
  }

  backward({ts, z1, a1, z2, a2}, dPredIn, [gW1, gb1, gW2, gb2, gW3, gb3]) {
    const H = this.H, N = ts.length, {W2, W3} = this;
    for (const g of [gW1, gb1, gW2, gb2, gW3, gb3]) g.fill(0);
    const dsilu = z => { const s = 1 / (1 + Math.exp(-z)); return s * (1 + z * (1 - s)); };
    const dz2 = new Float64Array(N * H), dz1 = new Float64Array(N * H);
    // output layer, and the gradient at the second hidden pre-activation
    for (let k = 0; k < N; k++) {
      const t = ts[k], g = t * (1 - t), r = k * H;
      const do0 = k < dPredIn.length / 2 ? g * dPredIn[2 * k] : 0, do1 = k < dPredIn.length / 2 ? g * dPredIn[2 * k + 1] : 0;
      gb3[0] += do0; gb3[1] += do1;
      for (let j = 0; j < H; j++) {
        gW3[j] += do0 * a2[r + j]; gW3[H + j] += do1 * a2[r + j];
        dz2[r + j] = (W3[j] * do0 + W3[H + j] * do1) * dsilu(z2[r + j]);
      }
    }
    // the H x H layer: weight gradient and back-propagation, four samples per pass
    for (let k = 0; k < N; k += 4) {
      const r0 = k * H, r1 = r0 + H, r2 = r1 + H, r3 = r2 + H;
      for (let i = 0; i < H; i++) {
        const d0 = dz2[r0 + i], d1 = dz2[r1 + i], d2 = dz2[r2 + i], d3 = dz2[r3 + i];
        if (d0 === 0 && d1 === 0 && d2 === 0 && d3 === 0) continue;
        gb2[i] += d0 + d1 + d2 + d3;
        const w = i * H;
        for (let j = 0; j < H; j++) {
          const x = W2[w + j];
          gW2[w + j] += d0 * a1[r0 + j] + d1 * a1[r1 + j] + d2 * a1[r2 + j] + d3 * a1[r3 + j];
          dz1[r0 + j] += x * d0; dz1[r1 + j] += x * d1; dz1[r2 + j] += x * d2; dz1[r3 + j] += x * d3;
        }
      }
    }
    for (let k = 0; k < N; k++) {
      const t = ts[k], r = k * H;
      for (let j = 0; j < H; j++) { const d = dz1[r + j] * dsilu(z1[r + j]); gW1[j] += d * t; gb1[j] += d; }
    }
  }

  /** The fitted curve at n points, equal arc length. */
  transform(nPoints = 100, oversample = 5) {
    const M = nPoints * oversample, raw = this.forward(linspace(0, 1, M)).pred;
    const pts = Array.from({length: M}, (_, k) => [raw[2 * k], raw[2 * k + 1]]);
    const a = arcLength(pts), L = a.at(-1);
    return interpPath(linspace(0, 1, nPoints), a.map(v => v / L), pts);
  }
}

/**
 * The fitting targets of EnsemblePathRefinerFast: every curve resampled to n points of equal arc length,
 * their mean or median point by point, and weights 1/(spread + 1e-3) normalised to mean 1.
 * Optional shared endpoints are joined before resampling and receive zero loss weight since they
 * are fixed by the model; the interior weights retain the full normalisation.
 */
export function consensusTargets(trajectories, n = 100, consensus_mode = 'median', {start = null, end = null,
  alignment = 'arc', dtw_window = .35, dtw_iterations = 10} = {}) {
  if (!trajectories.length) throw Error('No trajectories to fit.');
  if (!['arc', 'dtw'].includes(alignment)) throw Error('Unsupported trajectory alignment');
  const temporal = alignment === 'dtw' ? temporalConsensus(trajectories, n, consensus_mode,
    {start, end, window: dtw_window, iterations: dtw_iterations}) : null;
  const aligned = temporal?.aligned ?? trajectories.map(t => resampleUniqueArc([...(start ? [start] : []), ...t, ...(end ? [end] : [])], n));
  const consensus = temporal?.consensus ?? Array.from({length: n}, (_, k) => [0, 1].map(d => {
    const v = aligned.map(a => a[k][d]);
    if (consensus_mode === 'mean') return v.reduce((x, y) => x + y, 0) / v.length;
    if (consensus_mode === 'median') return median(v);
    throw Error("consensus_mode must be 'mean' or 'median'.");
  }));
  const spread = consensus.map((c, k) => aligned.reduce((s, a) => s + Math.hypot(a[k][0] - c[0], a[k][1] - c[1]), 0) / aligned.length);
  let weights = spread.map(s => 1 / (s + 1e-3));
  // Fixed endpoints contribute no trainable error and must not consume the interior's weight.
  if (start) weights[0] = 0;
  if (end) weights[n - 1] = 0;
  const wm = weights.reduce((a, b) => a + b, 0) / n; weights = weights.map(w => wm > 0 ? w / wm : 0);
  return {n, consensus, weights, alignment, temporal};
}

/**
 * The refiner's training loss for any curve: mean over n x 2 of w (p(t_k) - y_k)^2 plus smoothness_weight
 * times the mean over (S-2) x 2 of the squared second difference on S equally spaced t. curveAt(ts) -> points.
 */
export function consensusLoss(curveAt, {n, consensus, weights}, smoothness_weight, S = 256) {
  const p = curveAt(linspace(0, 1, n)), g = curveAt(linspace(0, 1, S));
  let data = 0, smooth = 0;
  for (let k = 0; k < n; k++) for (let d = 0; d < 2; d++) data += weights[k] * (p[k][d] - consensus[k][d]) ** 2;
  for (let i = 0; i < S - 2; i++) for (let d = 0; d < 2; d++) smooth += (g[i][d] - 2 * g[i + 1][d] + g[i + 2][d]) ** 2;
  return {data: data / (2 * n), smooth: smooth / (2 * (S - 2)), loss: data / (2 * n) + smoothness_weight * smooth / (2 * (S - 2))};
}

/**
 * The refiner's objective minimised directly instead of by training a network: the curve is free on a grid
 * of M equally spaced t (linear between grid points), endpoints pinned, and the loss (weighted data misfit
 * plus a second-difference penalty, rescaled from the network's 256-point grid to this one as for a
 * continuous curve) is quadratic, so its minimum solves one banded (pentadiagonal) linear system per
 * coordinate. Milliseconds per fit, no epochs, the same curve for the same input.
 *
 * `smoothing` sets the penalty weight: a number (in the units of the network's smoothness_weight, used
 * as max(smoothing, smoothness_weight)), or 'gcv' to choose it per fit by generalised cross-validation.
 * By default the network's own smoothness_weight is used: that is its exact minimum, which at small
 * weights follows the noise in the consensus points (see the README).
 */
export class SplineConsensus {
  constructor({grid = 1024, smoothing = null} = {}) { this.M = Math.max(16, grid); this.smoothing = smoothing; }

  fit(trajectories, {samples_per_traj = 100, start, end, smoothness_weight = 1e-2, smoothness_points = 256, consensus_mode = 'median', targets: suppliedTargets = null} = {}) {
    start = start ?? meanOf(trajectories.map(t => t[0])); end = end ?? meanOf(trajectories.map(t => t.at(-1)));
    const targets = suppliedTargets ?? consensusTargets(trajectories, samples_per_traj, consensus_mode, {start, end});
    this.S = smoothness_points;
    if (this.smoothing === 'gcv') {
      // generalised cross-validation over a log grid of weights, refined around the best
      let best = null;
      const score = lam => { const r = this.solve(targets, start, end, lam, true); return {lam, gcv: r.gcv}; };
      for (let e = -9; e <= 2; e += .5) { const r = score(10 ** e); if (!best || r.gcv < best.gcv) best = r; }
      for (let e = Math.log10(best.lam) - .5; e <= Math.log10(best.lam) + .5; e += .1) { const r = score(10 ** e); if (r.gcv < best.gcv) best = r; }
      this.lambda = best.lam;
    } else this.lambda = Math.max(this.smoothing ?? 0, smoothness_weight);
    this.nodes = this.solve(targets, start, end, this.lambda).nodes;
    this.epochs = 0;
    return this;
  }

  /** Minimum for penalty weight lam; with `gcv`, also the GCV score n RSS / (n - tr H)^2 of the fit. */
  solve({n, consensus, weights}, start, end, lam, gcv = false) {
    const M = this.M, S = this.S, hS = 1 / (S - 1), hM = 1 / (M - 1);
    // Normal equations A u = b on all M nodes; A is symmetric with half-bandwidth 2, stored as A[i][i-d], d = 0..2.
    const A = new Float64Array(M * 3), b = [new Float64Array(M), new Float64Array(M)], basis = [];
    const add = (i, j, v) => { if (i < j) [i, j] = [j, i]; A[i * 3 + (i - j)] += v; };
    for (let k = 0; k < n; k++) {
      const x = k / (n - 1) * (M - 1), a = Math.min(Math.floor(x), M - 2), f = x - a, c = weights[k] / (2 * n);
      basis.push([a, f, c]);
      add(a, a, c * (1 - f) ** 2); add(a + 1, a + 1, c * f * f); add(a + 1, a, c * f * (1 - f));
      for (let d = 0; d < 2; d++) { b[d][a] += c * (1 - f) * consensus[k][d]; b[d][a + 1] += c * f * consensus[k][d]; }
    }
    // lam/(2(S-2)) per squared second difference on the 256 grid ~ this weight on the M grid
    const r = Math.max(lam, 1e-12) / (2 * (S - 2)) * (hS / hM) ** 3, D = [1, -2, 1];
    for (let i = 0; i < M - 2; i++) for (let p = 0; p < 3; p++) for (let q = 0; q <= p; q++) add(i + p, i + q, r * D[p] * D[q]);
    // Pinned endpoints: solve for the interior nodes 1..M-2 (banded Cholesky, L[i][i-d] at L[i*3+d]).
    const m = M - 2, Ab = (i, j) => { if (i < j) [i, j] = [j, i]; return i - j > 2 ? 0 : A[i * 3 + (i - j)]; };
    const L = new Float64Array(m * 3);
    for (let i = 0; i < m; i++) for (let j = Math.max(0, i - 2); j <= i; j++) {
      let v = Ab(i + 1, j + 1);
      for (let k = Math.max(0, i - 2); k < j; k++) v -= L[i * 3 + (i - k)] * L[j * 3 + (j - k)];
      if (i === j) { if (!(v > 0)) throw Error('Spline consensus: matrix not positive definite'); L[i * 3] = Math.sqrt(v); }
      else L[i * 3 + (i - j)] = v / L[j * 3];
    }
    const solveL = y => {
      const z = Float64Array.from(y);
      for (let i = 0; i < m; i++) { for (let k = Math.max(0, i - 2); k < i; k++) z[i] -= L[i * 3 + (i - k)] * z[k]; z[i] /= L[i * 3]; }
      for (let i = m - 1; i >= 0; i--) { for (let k = i + 1; k <= Math.min(m - 1, i + 2); k++) z[i] -= L[k * 3 + (k - i)] * z[k]; z[i] /= L[i * 3]; }
      return z;
    };
    const u = [0, 1].map(d => solveL(Float64Array.from({length: m}, (_, i) => b[d][i + 1] - Ab(i + 1, 0) * start[d] - Ab(i + 1, M - 1) * end[d])));
    const nodes = Array.from({length: M}, (_, g) => g === 0 ? [...start] : g === M - 1 ? [...end] : [u[0][g - 1], u[1][g - 1]]);
    if (!gcv) return {nodes};
    // tr H = sum_k c_k b_k' A^-1 b_k over the interior part of each data point's two-node basis
    let trace = 0, rss = 0;
    for (const [a, f, c] of basis) {
      const e = new Float64Array(m), idx = [[a - 1, 1 - f], [a, f]].filter(([i]) => i >= 0 && i < m);
      for (const [i, w] of idx) e[i] = w;
      if (!idx.length) continue;
      const x = solveL(e);
      trace += c * idx.reduce((s2, [i, w]) => s2 + w * x[i], 0);
    }
    for (let k = 0; k < n; k++) {
      const [a, f] = basis[k];
      for (let d = 0; d < 2; d++) rss += weights[k] * ((1 - f) * nodes[a][d] + f * nodes[a + 1][d] - consensus[k][d]) ** 2;
    }
    // A already carries the weights c_k, so tr H counts the fit's effective parameters (0..n).
    return {nodes, gcv: rss / n / (1 - Math.min(.999, trace / n)) ** 2, edf: trace};
  }

  /** The curve at parameters ts (linear between grid nodes). */
  at(ts) {
    const M = this.M, P = this.nodes;
    return ts.map(t => { const x = Math.min(Math.max(t, 0), 1) * (M - 1), a = Math.min(Math.floor(x), M - 2), f = x - a;
      return [P[a][0] + f * (P[a + 1][0] - P[a][0]), P[a][1] + f * (P[a + 1][1] - P[a][1])]; });
  }

  /** The fitted curve at n points, equal arc length. */
  transform(nPoints = 100) { return resample(this.nodes, nPoints); }
}

function meanOf(points) { return [0, 1].map(d => points.reduce((s, p) => s + p[d], 0) / points.length); }
export function median(v) {
  const s = Float64Array.from(v).sort(), m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}
/** EnsemblePathRefinerFast._resample_uniform_s: duplicate arc-length entries dropped. */
function resampleUniqueArc(points, n) {
  const a = arcLength(points), L = a.at(-1) + 1e-12, s = a.map(v => v / L);
  const order = s.map((_, i) => i).sort((i, j) => s[i] - s[j] || i - j), us = [], up = [];
  for (const i of order) if (!us.length || s[i] !== us.at(-1)) { us.push(s[i]); up.push(points[i]); }
  if (us.length === 1) return Array.from({length: n}, () => [up[0][0], up[0][1]]);
  return interpPath(linspace(0, 1, n), us, up);
}

/* ---------------------------------------------------------------- channels */

/**
 * Group smoothed curves into reaction channels: curves resampled to 64 arc-length points, distance
 * = mean pointwise separation (nm), average-linkage clustering cut at gap. Label 0 is the channel the
 * consensus uses: the most populated, ties broken by the lower mean barrier on the potential.
 */
export function channels(curves, gap, potential = null) {
  const n = curves.length;
  if (n < 2) return new Array(n).fill(0);
  const r = curves.map(c => resample(c, 64));
  const d = r.map(a => r.map(b => a.reduce((s, p, k) => s + Math.hypot(p[0] - b[k][0], p[1] - b[k][1]), 0) / 64));
  // Average linkage merges in increasing order of distance, so merging while the closest pair is
  // within the gap gives the flat clusters of scipy's fcluster(..., gap, 'distance').
  let clusters = curves.map((_, i) => [i]);
  for (;;) {
    let best = Infinity, bi = -1, bj = -1;
    for (let i = 0; i < clusters.length; i++) for (let j = i + 1; j < clusters.length; j++) {
      let s = 0;
      for (const a of clusters[i]) for (const b of clusters[j]) s += d[a][b];
      s /= clusters[i].length * clusters[j].length;
      if (s < best) { best = s; bi = i; bj = j; }
    }
    if (bi < 0 || best > gap) break;
    clusters[bi] = [...clusters[bi], ...clusters[bj]]; clusters.splice(bj, 1);
  }
  const barrier = c => potential ? c.reduce((s, i) => s + Math.max(...potential.energies(curves[i])), 0) / c.length : 0;
  const ranked = clusters.map(c => ({c, size: c.length, barrier: barrier(c), first: Math.min(...c)}))
    .sort((a, b) => b.size - a.size || a.barrier - b.barrier || a.first - b.first);
  const labels = new Array(n);
  ranked.forEach(({c}, k) => { for (const i of c) labels[i] = k; });
  return labels;
}

/* ---------------------------------------------------------------- zero-temperature string */

/**
 * Zero-temperature string: full-gradient descent, arc redistribution, pinned endpoints. Forces are
 * centred finite differences of the energy, as in the original.
 */
export function zeroTemperatureString(initialPath, potential, {n_images = 250, dt = 1e-4, n_iter = 3000, tol = 1e-7, gradient_step = 1e-3} = {}) {
  if (!Number.isInteger(n_images) || n_images < 2 || !Number.isInteger(n_iter) || n_iter < 1) throw Error('n_images >= 2 and n_iter >= 1 must be integers');
  for (const [name, value] of [['dt', dt], ['tol', tol], ['gradient_step', gradient_step]])
    if (!(Number.isFinite(value) && value > 0)) throw Error(`${name} must be finite and positive`);
  if (initialPath.length < 2 || !initialPath.every(p => p.length === 2 && p.every(Number.isFinite))) throw Error('ZTS requires a finite path of shape (N >= 2, 2)');
  let path = resample(initialPath, n_images);
  const start = initialPath[0].slice(), end = initialPath.at(-1).slice(), h = gradient_step, E = potential.energy;
  let converged = false, iteration = 0, displacement = Infinity;
  for (; iteration < n_iter; iteration++) {
    const old = path;
    const moved = path.map((p, i) => {
      if (i === 0 || i === path.length - 1) return p;
      const gx = (E(p[0] + h, p[1]) - E(p[0] - h, p[1])) / (2 * h), gy = (E(p[0], p[1] + h) - E(p[0], p[1] - h)) / (2 * h);
      return [p[0] - dt * gx, p[1] - dt * gy];
    });
    if (!moved.every(p => Number.isFinite(p[0]) && Number.isFinite(p[1]))) throw Error('ZTS became nonfinite; reduce dt for this energy scale');
    path = resample(moved, n_images);
    path[0] = start.slice(); path[n_images - 1] = end.slice();
    displacement = 0;
    for (let i = 0; i < n_images; i++) displacement = Math.max(displacement, Math.hypot(path[i][0] - old[i][0], path[i][1] - old[i][1]));
    if (displacement < tol) { converged = true; break; }
  }
  // Small updates alone do not certify a MEP (e.g. when dt is tiny). Report the
  // independent normal-gradient residual as well, in kJ/mol/nm. Tangents are discrete.
  const gradients = path.map(p => [(E(p[0] + h, p[1]) - E(p[0] - h, p[1])) / (2 * h),
    (E(p[0], p[1] + h) - E(p[0], p[1] - h)) / (2 * h)]);
  const residuals = path.slice(1, -1).map((p, j) => {
    const i = j + 1, dx = path[i + 1][0] - path[i - 1][0], dy = path[i + 1][1] - path[i - 1][1];
    const length = Math.hypot(dx, dy), g = gradients[i];
    return length > 0 ? Math.abs(g[0] * dy - g[1] * dx) / length : Math.hypot(...g);
  });
  return {path, info: {converged, convergence_criterion: 'max_image_displacement',
    max_perpendicular_gradient: residuals.length ? Math.max(...residuals) : null,
    rms_perpendicular_gradient: residuals.length ? Math.sqrt(residuals.reduce((s, r) => s + r * r, 0) / residuals.length) : null,
    endpoint_gradient_norms: [Math.hypot(...gradients[0]), Math.hypot(...gradients.at(-1))],
    iterations: Math.min(iteration + 1, n_iter), max_displacement: displacement,
    settings: {n_images, dt, n_iter, tol, gradient_step}}};
}
