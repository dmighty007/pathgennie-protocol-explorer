"""NumPy-only replacements for the heavy parts of the protocol: OpenMM, PyTorch, SciPy.

* :class:`NumpyEngine` – one particle on a 2D potential behind PathGennie's engine
  protocol (handles, ``clone_anchor``, ``run_segment`` …), integrated with the same
  update rules as OpenMM's ``LangevinMiddleIntegrator`` and ``BrownianIntegrator``.
* :class:`NumpyConsensus` – a port of ``pathrefinement.EnsemblePathRefinerFast``: the
  same network (1→H→H→2, SiLU, pinned endpoints), data, weighted loss, smoothness
  penalty, Adam settings and early stopping, with hand-written backpropagation.
* :func:`average_linkage` – flat average-linkage clusters cut at a distance, as
  ``scipy.cluster.hierarchy.fcluster(linkage(d, 'average'), t, 'distance')``.

Units: nm, ps, Da, kJ/mol, K (1 kJ/mol = 1 Da nm² ps⁻², so F/m is in nm ps⁻²).
Coordinates leave the engine as (1, 3) arrays in Å, as the OpenMM adapter returns them.
"""
import numpy as np

KB = 0.00831446261815324   # kJ/mol/K
NM_TO_ANG = 10.


class NumpyEngine:
    """PathGennie engine for one particle in 2D. A handle is an int into a cache of (x, v)."""

    def __init__(self, potential, *, temperature_K, friction_per_ps, timestep_ps, mass_Da, integrator='langevin',
                 seed=0):
        if integrator not in ('langevin', 'brownian'):
            raise ValueError('integrator must be langevin or brownian')
        self.potential, self.integrator = potential, integrator
        self.gamma, self.dt, self.m = float(friction_per_ps), float(timestep_ps), float(mass_Da)
        self._cache, self._next = {}, 0
        self._rng = np.random.default_rng(seed)
        self.set_temperature(temperature_K)

    def set_temperature(self, temperature_K):
        self.temperature_K = float(temperature_K)
        self.kT = KB * self.temperature_K

    def _velocities(self, rng):
        return rng.normal(0., np.sqrt(self.kT / self.m), 2)

    def _store(self, x, v):
        handle, self._next = self._next, self._next + 1
        self._cache[handle] = (np.array(x, float), np.array(v, float))
        return handle

    def create_state(self, positions_nm):
        """Positions in nm (any shape whose first two numbers are x, y); Maxwell–Boltzmann velocities."""
        return self._store(np.asarray(positions_nm, float).ravel()[:2], self._velocities(self._rng))

    def create_handle(self, coords):
        return self.create_state(np.asarray(coords, float).ravel()[:2] / NM_TO_ANG)

    def clone_anchor(self, handle):
        return self._store(*self._cache[handle])

    def release(self, handle):
        self._cache.pop(handle, None)

    def get_coords(self, handle):
        x = self._cache[handle][0]
        if not np.isfinite(x).all():
            raise ValueError('NumPy segment produced non-finite coordinates (unstable dynamics?)')
        out = np.zeros((1, 3))
        out[0, :2] = x * NM_TO_ANG
        return out

    def run_segment(self, handle, n_steps, *, randomize_velocities, seed, device=None, save_subframes=False,
                    subframe_stride=1):
        x, v = (a.copy() for a in self._cache[handle])
        rng = np.random.default_rng(int(seed))
        if randomize_velocities:
            v = self._velocities(rng)
        noise = rng.standard_normal((int(n_steps), 2))
        grad, dt, m, frames = self.potential.gradient, self.dt, self.m, []
        if self.integrator == 'langevin':
            # OpenMM LangevinMiddleIntegrator: kick, half drift, O (exact OU), half drift.
            a = np.exp(-self.gamma * dt)
            b = np.sqrt(self.kT / m * (1. - a * a))
            for i in range(int(n_steps)):
                v = v - dt * grad(x) / m
                x = x + .5 * dt * v
                v = a * v + b * noise[i]
                x = x + .5 * dt * v
                if save_subframes and ((i + 1) % subframe_stride == 0 or i == n_steps - 1):
                    frames.append(self._frame(x))
        else:
            # OpenMM BrownianIntegrator (overdamped Euler–Maruyama); velocities are not used.
            mobility = dt / (m * self.gamma)
            sd = np.sqrt(2. * self.kT * mobility)
            for i in range(int(n_steps)):
                x = x - mobility * grad(x) + sd * noise[i]
                if save_subframes and ((i + 1) % subframe_stride == 0 or i == n_steps - 1):
                    frames.append(self._frame(x))
        result = self._store(x, v)
        return (result, np.array(frames, np.float32)) if save_subframes else result

    @staticmethod
    def _frame(x):
        out = np.zeros((1, 3))
        out[0, :2] = x * NM_TO_ANG
        return out


def _silu(z):
    s = 1. / (1. + np.exp(-z))
    return z * s, s * (1. + z * (1. - s))   # value, derivative


class NumpyConsensus:
    """Representative path of an ensemble of smooth curves: NumPy port of
    ``pathrefinement.ensemblerefiner.EnsemblePathRefinerFast`` for 2D curves.

    The network maps t ∈ [0, 1] to (1−t)·start + t·end + t(1−t)·MLP(t). It is fitted to the
    pointwise mean or median of the curves (100 equal-arc-length samples each) with weights
    1/(spread + 10⁻³), plus ``smoothness_weight`` × the mean squared second difference on 256
    points. Full-batch Adam (the original's one 1024-sample batch holds all 100 samples), and
    the same early stopping. Weights are initialised as ``torch.nn.Linear`` does.
    """

    def __init__(self, hidden_dim=64, seed=0, dtype=np.float32):
        # float32 as torch's default: half the matrix-multiply time of float64 at 512 hidden units.
        self.hidden, self.rng, self.dtype = int(hidden_dim), np.random.default_rng(seed), dtype

    @staticmethod
    def _resample(curve, n):
        seg = np.linalg.norm(np.diff(curve, axis=0), axis=1)
        s = np.r_[0., np.cumsum(seg)]
        s = s / (s[-1] + 1e-12)
        s_u, idx = np.unique(s, return_index=True)
        target = np.linspace(0., 1., n)
        if len(s_u) == 1:
            return np.repeat(curve[idx], n, axis=0)
        return np.column_stack([np.interp(target, s_u, curve[idx, d]) for d in range(curve.shape[1])])

    def _init(self, dim):
        def linear(fan_in, fan_out):
            bound = 1. / np.sqrt(fan_in)
            return [self.rng.uniform(-bound, bound, (fan_in, fan_out)), self.rng.uniform(-bound, bound, fan_out)]
        H = self.hidden
        return [a.astype(self.dtype) for a in linear(1, H) + linear(H, H) + linear(H, dim)]

    def _forward(self, t, p):
        z1 = t @ p[0] + p[1]
        h1, d1 = _silu(z1)
        z2 = h1 @ p[2] + p[3]
        h2, d2 = _silu(z2)
        o = h2 @ p[4] + p[5]
        g = t * (1. - t)
        out = (1. - t) * self.start + t * self.end + g * o
        return out, (t, h1, d1, h2, d2, g)

    def _backward(self, G, p, cache):
        t, h1, d1, h2, d2, g = cache
        dO = G * g
        dz2 = (dO @ p[4].T) * d2
        dz1 = (dz2 @ p[2].T) * d1
        return [t.T @ dz1, dz1.sum(0), h1.T @ dz2, dz2.sum(0), h2.T @ dO, dO.sum(0)]

    def fit(self, curves, start, end, *, epochs=2000, lr=1e-3, samples_per_traj=100, patience=100,
            smoothness_weight=1e-2, smoothness_points=256, consensus_mode='median'):
        self.start, self.end = np.asarray(start, float).ravel(), np.asarray(end, float).ravel()
        aligned = np.stack([self._resample(np.asarray(c, float), samples_per_traj) for c in curves])
        if consensus_mode == 'mean':
            target = aligned.mean(0)
        elif consensus_mode == 'median':
            target = np.median(aligned, 0)
        else:
            raise ValueError("consensus_mode must be 'mean' or 'median'.")
        spread = np.linalg.norm(aligned - target[None], axis=2).mean(0)
        w = 1. / (spread + 1e-3)
        w = (w / w.mean())[:, None]
        n, dim = target.shape
        t = np.r_[np.linspace(0., 1., n), np.linspace(0., 1., smoothness_points)][:, None].astype(self.dtype)
        target, w = target.astype(self.dtype), w.astype(self.dtype)
        self.start, self.end = self.start.astype(self.dtype), self.end.astype(self.dtype)
        p = self._init(dim)
        m1 = [np.zeros_like(a) for a in p]
        m2 = [np.zeros_like(a) for a in p]
        beta1, beta2, eps = .9, .999, 1e-8
        best, stall = np.inf, 0
        for epoch in range(1, epochs + 1):
            out, cache = self._forward(t, p)
            pred, smooth = out[:n], out[n:]
            r = pred - target
            sd = smooth[:-2] - 2. * smooth[1:-1] + smooth[2:]
            loss = float(np.mean(w * r * r) + smoothness_weight * np.mean(sd * sd))
            G = np.zeros_like(out)
            G[:n] = 2. * w * r / r.size
            gs = 2. * smoothness_weight * sd / sd.size
            G[n:][:-2] += gs
            G[n:][1:-1] -= 2. * gs
            G[n:][2:] += gs
            grads = self._backward(G, p, cache)
            for k in range(6):   # torch.optim.Adam defaults
                m1[k] = beta1 * m1[k] + (1. - beta1) * grads[k]
                m2[k] = beta2 * m2[k] + (1. - beta2) * grads[k] ** 2
                p[k] = p[k] - lr * (m1[k] / (1. - beta1 ** epoch)) / (np.sqrt(m2[k] / (1. - beta2 ** epoch)) + eps)
            if loss < best - 1e-6:
                best, stall = loss, 0
            else:
                stall += 1
                if stall > patience:
                    break
        self.params, self.epochs_run = p, epoch
        return self

    def transform(self, n_points=100, oversample=5):
        t = np.linspace(0., 1., n_points * oversample)[:, None].astype(self.dtype)
        raw = self._forward(t, self.params)[0].astype(float)
        s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(raw, axis=0), axis=1))]
        s /= s[-1]
        u = np.linspace(0., 1., n_points)
        return np.column_stack([np.interp(u, s, raw[:, d]) for d in range(raw.shape[1])])


def average_linkage(d, cut):
    """Flat clusters of a square distance matrix ``d``: average linkage (UPGMA), merging while
    the closest pair of clusters is at most ``cut`` apart. Labels start at 1, as fcluster's."""
    clusters = [[i] for i in range(len(d))]
    while len(clusters) > 1:
        best, pair = np.inf, None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                dist = d[np.ix_(clusters[i], clusters[j])].mean()
                if dist < best:
                    best, pair = dist, (i, j)
        if best > cut:
            break
        i, j = pair
        clusters[i] += clusters.pop(j)
    labels = np.empty(len(d), int)
    for k, members in enumerate(clusters):
        labels[members] = k + 1
    return labels
