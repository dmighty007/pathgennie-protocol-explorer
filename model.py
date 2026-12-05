"""Potentials, configuration, the protocol driver and browser payloads.

Everything shown in the browser comes from real OpenMM sampling and PyTorch
fitting; there is no simulated progress.
"""
from pathlib import Path
import json, math, time
import numpy as np

from protocol import (BACKENDS, available_backends, make_engine, make_cv, principal_curve, representative,
                      sample_ensemble, set_temperature, trajectory_path, zero_temperature_string, _resample)

LIVE_INTERVAL_S = .25   # least time between live-feed writes during sampling

HERE = Path(__file__).resolve().parent

POTENTIALS = {
    'muller_brown': dict(name='Müller–Brown', formula='Σ Aᵢ exp[aᵢ(x−xᵢ)² + bᵢ(x−xᵢ)(y−yᵢ) + cᵢ(y−yᵢ)²]',
                         bounds=[-1.5, 1.05, -.2, 2.], start=[.623, .028], end=[-.558, 1.442],
                         energy_scale=1., tilt_x=0., tilt_y=0.),
    'wolfe_quapp': dict(name='Wolfe–Quapp', formula='s·(x⁴ + y⁴ − 2x² − 4y² + xy + tₓx + tᵧy)',
                        bounds=[-2., 2., -2.2, 2.2], start=[-1.1741, 1.4771], end=[1.1241, -1.4853],  # minima at tilt (.3, .1)
                        energy_scale=8.314, tilt_x=.3, tilt_y=.1, protocol='surface'),
    # Metzner, Schütte & Vanden-Eijnden, J. Chem. Phys. 125, 084110 (2006). Two deep minima (±1.048, −0.042)
    # joined by two channels: an upper one over saddles (±0.617, 1.103) via a shallow minimum (0, 1.537),
    # barrier 2.348 s, and a direct lower one over the saddle (0, −0.316), barrier 2.610 s. At s = 10 kJ/mol
    # and 300 K the two differ by 1.05 kT, so both are visited and the channel split is visible.
    'three_hole': dict(name='Three-hole', formula='s·(3 exp(−x²−(y−⅓)²) − 3 exp(−x²−(y−5/3)²) − 5 exp(−(x−1)²−y²) '
                       '− 5 exp(−(x+1)²−y²) + 0.2x⁴ + 0.2(y−⅓)⁴ + tₓx + tᵧy)',
                       bounds=[-2., 2., -1.5, 2.3], start=[-1.0481, -0.0421], end=[1.0481, -0.0421],
                       energy_scale=10., tilt_x=0., tilt_y=0.,
                       # Reference MEPs of both channels: ZTS from strings through these points.
                       channels={'Upper channel MEP': [[-.62, 1.1], [0., 1.54], [.62, 1.1]],
                                 'Lower channel MEP': [[0., -.32]]})}

PRESETS = {'quick': 'Quick', 'reference': 'Full'}
CHANNELS = {'all': 'All arrivals', 'largest': 'Largest channel'}
CV_MODES = {'hybrid': 'Hybrid: escape, then target', 'target': 'Target (s, z) from the start', 's': 'Drive s only'}
INTEGRATORS = {'langevin': 'Langevin (LangevinMiddle)', 'brownian': 'Brownian (overdamped)'}
CONSENSUS_MODES = {'mean': 'Mean', 'median': 'Median'}
PROTOCOLS = {'whole_path': 'Whole-path [s, z] (Müller–Brown figure)',
             'surface': 'Single-trajectory start, s-driven (Wolfe–Quapp surface example)'}
# The Wolfe–Quapp protocol of ../surface_generation.yaml and ../surface.yaml, in physical units. Its toy
# energies are in units of the energy scale; refinement kT = 0.3 and discovery kT = 1.0 become, at 300 K,
# energy_scale = k_B*300 K/0.3 = 8.314 kJ/mol and a discovery temperature of 300 K/0.3 = 1000 K.
# The toy engine is overdamped (gamma 1, dt 0.002 toy units); OpenMM's BrownianIntegrator is the same update
# when dt/(m*friction) = 0.002/energy_scale, i.e. 24.06 fs at 10 Da and 10 ps^-1.
SURFACE_PROTOCOL = dict(protocol='surface', integrator='brownian', timestep_ps=round(.002 * 10 * 10 / 8.314, 6),
                        discovery_temperature_K=1000., discovery_walkers=1, cv_mode='s',
                        z_cap_nm2=0., channel='all', consensus_mode='median', lambda_scale=.3, s_tolerance=.05,
                        iterations=5, walkers=15, min_arrivals=5, nodes=128, principal_images=128, hidden_dim=48,
                        epochs=5000, lr=1e-3, smoothness_weight=1e-2, patience=50,
                        tau1=5, tau2=5, max_trial=8, max_cycle=2000, sigma=.1)


def defaults(potential='muller_brown', preset='quick'):
    p = POTENTIALS[potential]
    q = preset == 'quick'
    base = dict(potential=potential, preset=preset, energy_scale=p['energy_scale'], tilt_x=p['tilt_x'],
                tilt_y=p['tilt_y'], start=p['start'][:], end=p['end'][:], temperature_K=300., friction_per_ps=10.,
                timestep_ps=.002, mass_Da=10., seed=42,
                iterations=3 if q else 10, walkers=6 if q else 15, discovery_walkers=3 if q else 5,
                min_arrivals=3 if q else 5, nodes=128 if q else 750, epochs=700 if q else 5000,
                hidden_dim=64 if q else 512, principal_images=128 if q else 500,
                principal_lam=.1, principal_iterations=50, principal_tol=1e-5, lr=5e-4, patience=50,
                smoothness_weight=1e-5, tau1=5, tau2=20, max_trial=10, max_cycle=5000 if q else 10000, sigma=.01,
                lambda_scale=1., hybrid_switch_s=.5, s_tolerance=.001, z_tolerance_nm2=.05,
                cv_mode='target', z_cap_nm2=.05, channel='largest', channel_gap_nm=.3,
                protocol='whole_path', integrator='langevin', discovery_temperature_K=300., consensus_mode='mean',
                zts_images=250, zts_dt=.0001, zts_iterations=3000, zts_tolerance=1e-7,
                initial_path=None,   # [[x, y], ...] drawn on the surface: replaces discovery when given
                backend='numpy')
    if p.get('protocol') == 'surface':
        base.update(SURFACE_PROTOCOL)
        if q:
            base.update(walkers=8, min_arrivals=4, epochs=2000)
    return base


RANGES = {'energy_scale': (.001, 100.), 'tilt_x': (-2., 2.), 'tilt_y': (-2., 2.), 'temperature_K': (1., 1500.),
          'friction_per_ps': (.1, 100.), 'timestep_ps': (.000001, .1), 'mass_Da': (1., 100.),
          'principal_lam': (0., .4), 'principal_tol': (1e-9, .1), 'lr': (1e-6, .01), 'smoothness_weight': (0., 1.),
          'sigma': (1e-8, 1.), 'lambda_scale': (.001, 10.), 'hybrid_switch_s': (.05, .95),
          's_tolerance': (.0001, .1), 'z_tolerance_nm2': (.0001, 1.), 'z_cap_nm2': (0., 1.), 'channel_gap_nm': (.02, 2.), 'discovery_temperature_K': (1., 3000.), 'zts_dt': (1e-7, .001),
          'zts_tolerance': (1e-10, .01)}
INTEGERS = {'iterations': (1, 30), 'walkers': (2, 24), 'discovery_walkers': (1, 10), 'min_arrivals': (1, 24),
            'nodes': (16, 1000), 'epochs': (50, 10000), 'hidden_dim': (16, 512), 'principal_images': (16, 750),
            'principal_iterations': (1, 100), 'patience': (1, 200), 'tau1': (1, 100), 'tau2': (1, 200),
            'max_trial': (1, 40), 'max_cycle': (50, 20000), 'seed': (0, 2**30), 'zts_images': (16, 750),
            'zts_iterations': (1, 20000)}


def validate(values):
    if not isinstance(values, dict):
        raise ValueError('Configuration must be an object')
    if values.get('potential') not in POTENTIALS:
        raise ValueError('Choose a supported potential')
    if values.get('preset', 'quick') not in PRESETS:
        raise ValueError('Unknown preset')
    config = defaults(values['potential'], values.get('preset', 'quick'))
    if set(values) - set(config):
        raise ValueError('Unknown parameters: ' + ', '.join(sorted(set(values) - set(config))))
    config.update(values)
    for key, allowed in [('protocol', PROTOCOLS), ('consensus_mode', CONSENSUS_MODES), ('integrator', INTEGRATORS)]:
        if config[key] not in allowed:
            raise ValueError(f'{key} must be one of: ' + ', '.join(allowed))
    if config['channel'] not in CHANNELS:
        raise ValueError('channel must be one of: ' + ', '.join(CHANNELS))
    if config['backend'] not in BACKENDS:
        raise ValueError('backend must be one of: ' + ', '.join(BACKENDS))
    if config['backend'] not in available_backends():
        raise ValueError(f"backend '{config['backend']}' needs OpenMM and PyTorch, which are not installed here")
    if config['cv_mode'] not in CV_MODES:
        raise ValueError('cv_mode must be one of: ' + ', '.join(CV_MODES))
    for key, (lo, hi) in {**RANGES, **INTEGERS}.items():
        x = config[key]
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or not lo <= x <= hi:
            raise ValueError(f'{key} must be between {lo} and {hi}')
        if key in INTEGERS:
            if int(x) != x:
                raise ValueError(f'{key} must be an integer')
            config[key] = int(x)
    if 0 < config['z_cap_nm2'] < config['z_tolerance_nm2']:
        raise ValueError('z cap must be 0 (off) or at least the arrival |z| tolerance')
    if config['min_arrivals'] > config['walkers']:
        raise ValueError('Minimum arrivals exceeds walker count')
    bounds = POTENTIALS[config['potential']]['bounds']
    for key in ('start', 'end'):
        x = np.asarray(config[key], float)
        if x.shape != (2,) or not np.isfinite(x).all():
            raise ValueError(f'{key} must contain two finite coordinates')
        if not (bounds[0] <= x[0] <= bounds[1] and bounds[2] <= x[1] <= bounds[3]):
            raise ValueError(f'{key} must be inside the displayed domain')
        config[key] = x.tolist()
    if np.linalg.norm(np.array(config['start']) - config['end']) < .2:
        raise ValueError('Start and end must be separated by at least 0.2 nm')
    if config['initial_path'] is not None:
        g = config['initial_path']
        if not isinstance(g, list) or not 2 <= len(g) <= 400 or any(
                not isinstance(q, list) or len(q) != 2 or any(isinstance(v, bool) or not isinstance(v, (int, float))
                                                            for v in q) for q in g):
            raise ValueError('initial_path must be a list of 2 to 400 [x, y] points')
        g = np.asarray(g, float)
        if not np.isfinite(g).all() or not ((bounds[0] <= g[:, 0]) & (g[:, 0] <= bounds[1])
                                            & (bounds[2] <= g[:, 1]) & (g[:, 1] <= bounds[3])).all():
            raise ValueError('initial_path must lie inside the displayed domain')
        config['initial_path'] = np.round(g, 5).tolist()
    return config


THREE_HOLE = ('3*exp(-x^2-(y-1/3)^2)-3*exp(-x^2-(y-5/3)^2)-5*exp(-(x-1)^2-y^2)-5*exp(-(x+1)^2-y^2)'
              '+0.2*x^4+0.2*(y-1/3)^4')
MB = dict(A=[-200, -100, -170, 15], a=[-1, -1, -6.5, .7], b=[0, 0, 11, .6], c=[-10, -10, -6.5, .7],
          x0=[1, 0, -.5, -1], y0=[0, .5, 1.5, 1])
MB_EXPRESSION = '+'.join(f'({A})*exp(({a})*(x-({x0}))^2+({b})*(x-({x0}))*(y-({y0}))+({c})*(y-({y0}))^2)'
                         for A, a, b, c, x0, y0 in zip(*MB.values()))


class AnalyticPotential:
    """Müller–Brown, Wolfe–Quapp or three-hole, times ``scale``, with a linear tilt (ignored by
    Müller–Brown). NumPy energy and analytic gradient (kJ/mol, nm); ``create_force`` gives the
    same expression as an OpenMM force for the OpenMM backend."""
    def __init__(self, kind, scale, tx=0., ty=0.):
        self.kind, self.scale = kind, scale
        self.tx, self.ty = (0., 0.) if kind == 'muller_brown' else (tx, ty)

    def _terms(self, x, y):
        """(value, d/dx, d/dy) of the unscaled, untilted potential."""
        if self.kind == 'muller_brown':
            v = gx = gy = 0.
            for A, a, b, c, x0, y0 in zip(*MB.values()):
                dx, dy = x - x0, y - y0
                e = A * np.exp(a * dx * dx + b * dx * dy + c * dy * dy)
                v, gx, gy = v + e, gx + e * (2 * a * dx + b * dy), gy + e * (b * dx + 2 * c * dy)
            return v, gx, gy
        if self.kind == 'wolfe_quapp':
            return (x**4 + y**4 - 2*x*x - 4*y*y + x*y, 4*x**3 - 4*x + y, 4*y**3 - 8*y + x)
        t1 = 3 * np.exp(-x**2 - (y - 1/3)**2)
        t2 = -3 * np.exp(-x**2 - (y - 5/3)**2)
        t3 = -5 * np.exp(-(x - 1)**2 - y**2)
        t4 = -5 * np.exp(-(x + 1)**2 - y**2)
        v = t1 + t2 + t3 + t4 + .2*x**4 + .2*(y - 1/3)**4
        gx = -2*x*(t1 + t2) - 2*(x - 1)*t3 - 2*(x + 1)*t4 + .8*x**3
        gy = -2*(y - 1/3)*t1 - 2*(y - 5/3)*t2 - 2*y*(t3 + t4) + .8*(y - 1/3)**3
        return v, gx, gy

    def energy(self, xy):
        p = np.asarray(xy, float)
        x, y = p[..., 0], p[..., 1]
        return self.scale * (self._terms(x, y)[0] + self.tx*x + self.ty*y)

    def gradient(self, xy):
        p = np.asarray(xy, float)
        _, gx, gy = self._terms(p[..., 0], p[..., 1])
        return self.scale * np.stack([gx + self.tx, gy + self.ty], axis=-1)

    def create_force(self):
        import openmm as mm
        base = {'muller_brown': MB_EXPRESSION, 'wolfe_quapp': 'x^4+y^4-2*x^2-4*y^2+x*y'}.get(self.kind, THREE_HOLE)
        f = mm.CustomExternalForce(f'scale*({base}+tx*x+ty*y)')
        for key, value in [('scale', self.scale), ('tx', self.tx), ('ty', self.ty)]:
            f.addGlobalParameter(key, value)
        f.addParticle(0, [])
        return f


def potential_for(config):
    return AnalyticPotential(config['potential'], config['energy_scale'], config['tilt_x'], config['tilt_y'])


def _e0(potential, point):
    return float(np.asarray(potential.energy(np.asarray(point, float))).ravel()[0])


def surface(config, resolution=110):
    """Energy grid relative to V(start). ``ceiling`` caps the colour range at the
    start-to-end barrier region so that the valleys keep their contrast."""
    p = potential_for(config)
    b = POTENTIALS[config['potential']]['bounds']
    x = np.linspace(*b[:2], resolution)
    y = np.linspace(*b[2:], resolution)
    X, Y = np.meshgrid(x, y)
    baseline = _e0(p, config['start'])
    z = np.asarray(p.energy(np.column_stack([X.ravel(), Y.ravel()]))).reshape(X.shape) - baseline
    return dict(x=np.round(x, 5).tolist(), y=np.round(y, 5).tolist(), z=np.round(z, 3).tolist(), bounds=b,
                floor=float(z.min()), ceiling=float(np.percentile(z, 65)), baseline=baseline,
                references=reference_meps(config, p))


def reference_meps(config, potential):
    """MEP of each known channel (POTENTIALS[...]['channels']): ZTS from a string through the
    channel's way points, endpoints pinned at the configured start and end. About 0.1 s each."""
    out = []
    for label, via in POTENTIALS[config['potential']].get('channels', {}).items():
        guess = _resample(np.vstack([config['start'], *via, config['end']]), 100)
        path, info = zero_temperature_string(guess, potential, n_images=100, dt=1e-4, n_iter=20000, tol=1e-7)
        out.append(dict(label=label, converged=info['converged'], **curve(path, potential, config['start'])))
    return out


def atomic_json(file, value):
    tmp = Path(file).with_suffix('.tmp')
    tmp.write_text(json.dumps(value, allow_nan=False, separators=(',', ':')))
    tmp.replace(file)


def _index(n, limit):
    return np.unique(np.linspace(0, n - 1, min(n, limit)).astype(int))


def decimate(points, limit=600):
    p = np.asarray(points, float)
    return np.round(p[_index(len(p), limit)], 5).tolist()


def curve(points, potential, start, limit=600):
    """Downsampled curve with its normalised arc length and V - V(start); the barrier
    is taken on the full-resolution curve."""
    p = np.asarray(points)
    a = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    e = np.asarray(potential.energy(p)).ravel() - _e0(potential, start)
    ix = _index(len(p), limit)
    return dict(points=np.round(p[ix], 5).tolist(), arc=np.round(a[ix] / max(a[-1], 1e-20), 5).tolist(),
                energy=np.round(e[ix], 4).tolist(), barrier=float(e.max()))


def stage_payload(label, folder, path, previous, potential, config, smooth=None, labels=None):
    """``labels``: channel of each arrival (0 = fitted by the consensus), aligned with ``smooth``."""
    reports = json.loads((folder / 'arrivals.json').read_text())
    pc = principal_curve(config) if smooth is None else None
    walkers, k = [], 0
    for i, r in enumerate(reports):
        raw = np.load(folder / f'walker_{i:02d}.npz')['path']
        sm, channel = None, None
        if r['arrived']:
            sm = pc.fit(raw) if smooth is None else smooth[k]
            channel = 0 if labels is None else int(labels[k])
            k += 1
        raw_curve = curve(raw, potential, config['start'], limit=400)
        walkers.append(dict(**r, raw=raw_curve['points'], raw_energy=raw_curve['energy'], channel=channel,
                            smooth=None if sm is None else decimate(sm, 300)))
    used = sum(w['channel'] == 0 for w in walkers)
    return dict(label=label, path=curve(path, potential, config['start']),
                driving=curve(previous, potential, config['start']), walkers=walkers, used=used,
                channels=0 if labels is None or not len(labels) else int(max(labels)) + 1,
                arrivals=sum(r['arrived'] for r in reports),
                displacement=float(np.linalg.norm(path - previous, axis=1).max()))


def guess_payload(path, potential, config):
    """Stage 0 of a run started from a drawn initial path: no walkers, nothing smoothed."""
    c = curve(path, potential, config['start'])
    return dict(label='Initial guess', guess=True, path=c, driving=c, walkers=[], used=0, channels=0, arrivals=0,
                displacement=None)


def check_payload(folder, path, potential, config):
    """Walkers driven by the final consensus path; no smoothing or new consensus."""
    reports = json.loads((folder / 'arrivals.json').read_text())
    walkers = []
    for i, r in enumerate(reports):
        raw = curve(np.load(folder / f'walker_{i:02d}.npz')['path'], potential, config['start'], limit=400)
        walkers.append(dict(**r, raw=raw['points'], raw_energy=raw['energy'], smooth=None))
    final = curve(path, potential, config['start'])
    return dict(label='Final check', check=True, path=final, driving=final, walkers=walkers,
                arrivals=sum(r['arrived'] for r in reports), displacement=None)


class LiveFeed:
    """``live.json``: the ensemble being sampled, for display while it runs.

    Finished walkers carry their raw trajectory and, if they arrived, their principal
    curve (the same smoothing the consensus uses); the walker in flight is rewritten at
    most every ``LIVE_INTERVAL_S``. Nothing here feeds the protocol."""

    def __init__(self, directory, config):
        self.file, self.pc, self.last, self.state = Path(directory) / 'live.json', principal_curve(config), 0., None

    def begin(self, label, folder, driving=None):
        self.folder = Path(folder)
        self.state = dict(label=label, driving=None if driving is None else decimate(driving, 300), done=[],
                          current=None, seq=0)
        self.write()

    def write(self):
        self.state['seq'] += 1
        self.last = time.monotonic()
        atomic_json(self.file, self.state)

    def cycle(self, walker, frames):
        if time.monotonic() - self.last >= LIVE_INTERVAL_S:
            self.state['current'] = dict(walker=walker, raw=decimate(frames, 400), cycles=len(frames) - 1)
            self.write()

    def finished(self, report):
        raw = np.load(self.folder / f"walker_{report['walker']:02d}.npz")['path']
        self.state['done'].append(dict(walker=report['walker'], arrived=report['arrived'], cycles=report['cycles'],
                                       raw=decimate(raw, 400),
                                       smooth=decimate(self.pc.fit(raw), 200) if report['arrived'] else None))
        self.state['current'] = None
        self.write()

    def close(self):
        self.file.unlink(missing_ok=True)


def run_protocol(config, directory):
    directory = Path(directory)
    config = validate(config)
    atomic_json(directory / 'config.json', config)
    begun = time.monotonic()
    name = f"{POTENTIALS[config['potential']]['name']} · {PRESETS[config['preset']].lower()} run"
    data = dict(config=config, surface=surface(config), stages=[], zts=None, name=name)
    status = dict(status='running', phase='setup', iteration=0, walker=0, walkers=config['discovery_walkers'])

    def update(**values):
        status.update(values)
        status['elapsed'] = round(time.monotonic() - begun, 1)
        atomic_json(directory / 'status.json', status)

    live = LiveFeed(directory, config)

    def progress(r):
        live.finished(r)
        update(walker=r['walker'] + 1, last_arrived=r['arrived'], cycles=r['cycles'])

    md = dict(energy_scale=config['energy_scale'], temperature_K=config['temperature_K'],
              friction_per_ps=config['friction_per_ps'], timestep_ps=config['timestep_ps'], mass_Da=config['mass_Da'],
              z_restraint_kJ_mol_nm2=50000., platform='Reference', seed=config['seed'],
              integrator=config['integrator'], backend=config['backend'])
    engine, potential = make_engine(md, potential_for(config))
    start, end = np.array(config['start']), np.array(config['end'])
    consensus = {k: config[k] for k in ['principal_images', 'principal_lam', 'principal_iterations', 'principal_tol',
                                        'hidden_dim', 'epochs', 'lr', 'patience', 'smoothness_weight', 'nodes',
                                        'channel', 'channel_gap_nm']}
    consensus.update(consensus_mode=config['consensus_mode'], device='cpu', backend=config['backend'])
    surface_protocol = config['protocol'] == 'surface'
    cvs = {k: config[k] for k in ['lambda_scale', 'hybrid_switch_s', 's_tolerance', 'z_tolerance_nm2', 'cv_mode',
                                  'z_cap_nm2']}
    common = {k: config[k] for k in ['walkers', 'min_arrivals', 'tau1', 'tau2', 'max_trial', 'max_cycle', 'sigma']}
    # Fixed discovery and first-ensemble settings of each protocol (documented in the README).
    if surface_protocol:   # ../surface_generation.yaml: one trajectory, tau1 2, tau2 4, 10 trials
        discovery = dict(common, walkers=config['discovery_walkers'], min_arrivals=1, tau1=2, tau2=4, max_trial=10,
                         max_cycle=15000, sigma=.1, arrival_radius_nm=.12)
        first = common
    else:
        discovery = dict(common, walkers=config['discovery_walkers'], min_arrivals=min(2, config['discovery_walkers']),
                         tau1=5, tau2=2, max_trial=20, max_cycle=5000, sigma=.1, arrival_radius_nm=.15)
        first = dict(common, tau1=5, tau2=10, max_trial=5, sigma=1e-6)

    if config['initial_path'] is not None:   # drawn on the surface: resampled to the nodes, endpoints pinned
        path = trajectory_path(np.asarray(config['initial_path']), start, end, config['nodes'])
        data['stages'].append(guess_payload(path, potential, config))
    else:
        update(phase='discovery')
        set_temperature(engine, config['discovery_temperature_K'])
        live.begin('Discovery', directory / 'discovery')
        ensemble, _ = sample_ensemble(engine, start, end, discovery, directory / 'discovery', config['seed'],
                                      on_progress=progress, on_cycle=live.cycle)
        set_temperature(engine, config['temperature_K'])
        update(phase='smoothing')
        if surface_protocol:   # the first arrived trajectory itself is the initial path
            path, smooth, labels = trajectory_path(ensemble[0], start, end, config['nodes']), None, None
        else:
            path, smooth, labels = representative(ensemble, start, end, consensus, config['seed'], potential)
        data['stages'].append(stage_payload('Discovery', directory / 'discovery', path, path, potential, config,
                                            smooth, labels))
    np.save(directory / 'initial.npy', path)
    atomic_json(directory / 'data.json', data)
    update(phase='sampling', walker=0, walkers=config['walkers'])
    live.begin('Iteration 1', directory / 'first_ensemble', path)
    ensemble, _ = sample_ensemble(engine, start, end, first, directory / 'first_ensemble', config['seed'] + 1000,
                                  cv=make_cv(path, cvs), cv_settings=cvs, on_progress=progress, on_cycle=live.cycle)
    for iteration in range(config['iterations']):
        update(phase='consensus', iteration=iteration + 1, walker=0)
        previous = path
        path, smooth, labels = representative(ensemble, start, end, consensus, config['seed'] + iteration + 1,
                                              potential)
        source = directory / ('first_ensemble' if iteration == 0 else f'ensemble_{iteration:02d}')
        data['stages'].append(stage_payload(f'Iteration {iteration + 1}', source, path, previous, potential, config,
                                            smooth, labels))
        np.savez_compressed(directory / f'iteration_{iteration + 1:02d}.npz', path=path, previous=previous,
                            channel=labels, **{f'smooth_{j:02d}': s for j, s in enumerate(smooth)})
        atomic_json(directory / 'data.json', data)
        update(phase='sampling', walker=0)
        last = iteration == config['iterations'] - 1
        # The last ensemble feeds no consensus: it checks that walkers still arrive on the final path,
        # so it never aborts the run and is shown as its own stage.
        live.begin('Final check' if last else f'Iteration {iteration + 2}',
                   directory / f'ensemble_{iteration + 1:02d}', path)
        ensemble, _ = sample_ensemble(engine, start, end, dict(common, min_arrivals=0) if last else common,
                                      directory / f'ensemble_{iteration + 1:02d}',
                                      config['seed'] + 2000 + 100 * iteration, cv=make_cv(path, cvs),
                                      cv_settings=cvs, on_progress=progress, on_cycle=live.cycle)
    data['stages'].append(check_payload(directory / f"ensemble_{config['iterations']:02d}", path, potential, config))
    atomic_json(directory / 'data.json', data)
    live.close()
    update(phase='relaxation')
    zts, info = zero_temperature_string(path, potential, n_images=config['zts_images'], dt=config['zts_dt'],
                                        n_iter=config['zts_iterations'], tol=config['zts_tolerance'])
    np.save(directory / 'zts.npy', zts)
    data['zts'] = dict(**curve(zts, potential, start), **info)
    atomic_json(directory / 'data.json', data)
    update(status='complete', phase='complete')
    return data


def import_recorded_run(source, destination, name='Reference run · Müller–Brown · 10 iterations'):
    """Convert a completed full-protocol run directory (settings.yaml, discovery/,
    first_ensemble/, ensemble_NN/, iteration_NN.npz, final_comparison.npz, zts.json)
    into the replay file served at start-up. Uses the saved paths only."""
    import yaml
    source = Path(source)
    settings = yaml.safe_load((source / 'settings.yaml').read_text())
    config = defaults('muller_brown', 'reference')
    config.update({k: v for k, v in settings['md'].items() if k in config})
    config.update(start=settings['start'], end=settings['end'], cv_mode='hybrid', z_cap_nm2=0., channel='all',
                  backend='openmm')
    config.update({k: v for k, v in settings['consensus'].items() if k in config})
    potential = potential_for(config)
    initial = np.load(source / 'initial.npy')
    data = dict(config=config, surface=surface(config), stages=[], zts=None, name=name)
    data['stages'].append(stage_payload('Discovery', source / 'discovery', initial, initial, potential, config))
    for i, file in enumerate(sorted(source.glob('iteration_*.npz'))):
        with np.load(file) as z:
            path, previous = z['path'], z['previous']
        folder = source / ('first_ensemble' if i == 0 else f'ensemble_{i:02d}')
        data['stages'].append(stage_payload(f'Iteration {i + 1}', folder, path, previous, potential, config))
    check = source / f'ensemble_{i + 1:02d}'
    if (check / 'arrivals.json').exists():
        data['stages'].append(check_payload(check, path, potential, config))
    final = np.load(source / 'final_comparison.npz')
    data['zts'] = dict(**curve(final['zts'], potential, config['start']), **json.loads((source / 'zts.json').read_text()))
    data['reference'] = curve(final['mep'], potential, config['start'])
    atomic_json(destination, data)
    return data
