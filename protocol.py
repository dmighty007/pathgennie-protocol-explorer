"""Self-contained numerical core of the protocol explorer.

Needs NumPy and the NumPy-only core of PathGennie (``pathgennie.core`` driver and
progress metrics, ``pathrefinement`` path CV and principal curve). Two backends:

* ``numpy`` (default): :mod:`lite` – a NumPy particle engine with OpenMM's Langevin-middle
  and Brownian updates, a NumPy port of the neural consensus and NumPy clustering.
* ``openmm``: OpenMM dynamics and the PyTorch consensus (``EnsemblePathRefinerFast``);
  imported only when chosen.

Nothing here is imported from the example notebooks or their helper scripts.

Units: coordinates nm, energy kJ/mol, temperature K, time ps, friction ps^-1,
mass Da. Engines report coordinates in Angstrom; ``xy`` converts.
"""
from pathlib import Path
import importlib.util
import json
import os
import sys

import numpy as np

# pathgennie and pathrefinement come from PATHGENNIE_SOURCE (a checkout of
# https://github.com/TeamSuman/PathGennie), else from the checkout this folder sits in
# (PathGennie/examples/refinement_protocol/protocol_web), else from the installed package.
SOURCE = Path(os.environ.get('PATHGENNIE_SOURCE') or Path(__file__).resolve().parents[3])
if (SOURCE / 'pathgennie').is_dir() and str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))

from pathrefinement.pathcv import PathCV
from pathrefinement.principal_curve import PrincipalCurve
from pathgennie.core.driver import PathGennieDriver
from pathgennie.core.progress import TargetMetric, EscapeMetric

from lite import NumpyConsensus, NumpyEngine, average_linkage

BACKENDS = {'numpy': 'NumPy (no OpenMM / PyTorch)', 'openmm': 'OpenMM + PyTorch'}


def available_backends():
    """Backends whose libraries are importable here."""
    heavy = all(importlib.util.find_spec(m) for m in ('openmm', 'torch'))
    return ['numpy'] + (['openmm'] if heavy else [])


def make_engine(settings, potential):
    """One particle on a 2D potential. ``settings['backend']``: 'numpy' (default) or 'openmm'."""
    if settings.get('backend', 'numpy') == 'numpy':
        return NumpyEngine(potential, temperature_K=settings['temperature_K'],
                           friction_per_ps=settings['friction_per_ps'], timestep_ps=settings['timestep_ps'],
                           mass_Da=settings['mass_Da'], integrator=settings.get('integrator', 'langevin'),
                           seed=settings['seed']), potential
    return _openmm_engine(settings, potential), potential


def _openmm_engine(settings, potential):
    """OpenMM: the potential plus a stiff z confinement (kz*z^2)."""
    import openmm as mm
    from openmm import app, unit
    from pathgennie.backends.openmm.engine import OpenMMEngine

    system = mm.System()
    system.addParticle(settings['mass_Da'] * unit.dalton)
    system.addForce(potential.create_force())
    restraint = mm.CustomExternalForce('kz*z^2')
    kz = settings.get('z_restraint_kJ_mol_nm2', 50000.)
    if settings.get('integrator') == 'brownian':
        # Explicit overdamped steps are stable only for 2 kz dt/(m g) < 2; this kz removes z exactly each step.
        kz = min(kz, .5 * settings['mass_Da'] * settings['friction_per_ps'] / settings['timestep_ps'])
    restraint.addGlobalParameter('kz', kz)
    restraint.addParticle(0, [])
    system.addForce(restraint)
    top = app.Topology()
    residue = top.addResidue('MB', top.addChain())
    top.addAtom('X', app.Element.getBySymbol('C'), residue)
    # 'brownian' is overdamped Euler-Maruyama, x += dt F/(m g) + sqrt(2 kT dt/(m g)) R: the update of
    # pathgennie.core.toy.ToyLangevinEngine, used by the Wolfe-Quapp surface protocol.
    kind = {'langevin': mm.LangevinMiddleIntegrator, 'brownian': mm.BrownianIntegrator}[settings.get('integrator', 'langevin')]
    integrator = kind(settings['temperature_K'] * unit.kelvin, settings['friction_per_ps'] / unit.picosecond,
                      settings['timestep_ps'] * unit.picosecond)
    integrator.setRandomNumberSeed(settings['seed'])
    platform = mm.Platform.getPlatformByName(settings.get('platform', 'Reference'))
    props = {'Threads': '1'} if platform.getName() == 'CPU' else {}
    simulation = app.Simulation(top, system, integrator, platform, props)

    class Engine(OpenMMEngine):
        """Takes plain nm arrays in create_state, like NumpyEngine."""
        def create_state(self, positions_nm, box_vectors=None):
            return super().create_state(np.asarray(positions_nm, float).reshape(-1, 3) * unit.nanometer, box_vectors)

        def set_temperature(self, temperature_K):
            self.sim.integrator.setTemperature(temperature_K * unit.kelvin)
            self.temperature = temperature_K * unit.kelvin
    return Engine(simulation, settings['temperature_K'], reproducible=False)


def xy(coords):
    return np.asarray(coords)[0, :2] / 10.  # Angstrom -> nm


def make_cv(path, settings):
    cv = PathCV(np.asarray(path)[:, None, :], enforce_equidistance=False, normalize_output=True)
    cv.lam *= settings['lambda_scale']
    return cv


Z_CAP_SLOPE = 100.  # metric penalty per nm^2 of |z| above the cap; s spans [0, 1], so this dominates selection


class ZCapped:
    """Progress metric on [s, z] with a z-cap: trials with |z| > z_cap lose
    Z_CAP_SLOPE * (|z| - z_cap) of progress, so softmax selection keeps walkers inside
    the tube around the path. Below the cap the base metric is unchanged."""

    def __init__(self, base, z_cap):
        self.base, self.z_cap = base, float(z_cap)

    def project(self, coords, cycle=None):
        return self.base.project(coords, cycle=cycle)

    def metric(self, cv):
        m = self.base.metric(cv)
        if self.z_cap > 0:
            m -= Z_CAP_SLOPE * max(0., abs(float(np.asarray(cv).ravel()[1])) - self.z_cap)
        return m


class STarget:
    """Drive s -> 1 only; z is projected for reporting and an optional cap but not targeted
    (the sampler of pathrefinement.samplers.EngineSampler)."""

    def __init__(self, project):
        self._project = project

    def project(self, coords, cycle=None):
        return self._project(coords)

    def metric(self, cv):
        return -abs(float(np.asarray(cv).ravel()[0]) - 1.)


def set_temperature(engine, temperature_K):
    """Thermostat and velocity-randomisation temperature of either engine."""
    engine.set_temperature(temperature_K)


def trajectory_path(trajectory, start, end, nodes):
    """Initial path from one discovery trajectory: equal arc-length resampling, endpoints pinned
    (as surface_generation.generate_initial_path, without its endpoint relaxation)."""
    path = _resample(np.vstack([start, np.asarray(trajectory), end]), nodes)
    path[0], path[-1] = start, end
    return path


def path_z(cv, trajectory):
    """z (nm^2) of every frame of a 2D trajectory under a path CV."""
    return np.array([cv.compute(p[None, :])[1] for p in np.asarray(trajectory)])


def sample_ensemble(engine, start, end, settings, folder, seed, *, cv=None, cv_settings=None, on_progress=None,
                    on_cycle=None):
    """Sample ``settings['walkers']`` walkers from ``start``.

    Without ``cv``: target the end point in (x, y); arrival within
    ``arrival_radius_nm``. With ``cv``, ``cv_settings['cv_mode']`` chooses
    ``'hybrid'``: escape in [s, z] until s >= hybrid_switch_s, then target [1, 0]; or
    ``'target'``: target [1, 0] in [s, z] from the start. ``z_cap_nm2`` > 0 adds the
    z-cap of :class:`ZCapped` to every phase. Full OpenMM states pass between phases;
    no stochastic resetting. Capped walkers are saved but excluded.

    ``on_cycle(walker, frames)`` is called after every committed cycle with the walker's
    trajectory so far (list of (x, y) in nm), for live display; ``on_progress(report)``
    after every finished walker.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    trajectories, reports = [], []
    for walker in range(settings['walkers']):
        walker_seed = seed + walker
        cached = set(engine._cache)
        initial = engine.create_state(np.array([[*start, 0.]]))
        coords = engine.get_coords(initial)
        frames = [coords.copy()]
        live = [xy(coords)]
        used = 0
        switch_cycle = None
        if cv is None:
            def project(c, **kw):
                return xy(c)

            def arrived(c):
                return np.linalg.norm(xy(c) - end) < settings['arrival_radius_nm']
            phases = [(TargetMetric(project, end), arrived)]
        else:
            def project(c, **kw):
                return np.array(cv.compute(xy(c)[None, :]))

            s_only = cv_settings.get('cv_mode') == 's'

            def arrived(c):
                s, z = project(c)
                return bool(abs(s - 1) <= cv_settings['s_tolerance']
                            and (s_only or abs(z) < cv_settings['z_tolerance_nm2']))

            def switched(c):
                return project(c)[0] >= cv_settings['hybrid_switch_s']
            cap = cv_settings.get('z_cap_nm2', 0.)
            target = (ZCapped(TargetMetric(project, np.array([1., 0.])), cap), arrived)
            if s_only:
                phases = [(ZCapped(STarget(project), cap), arrived)]
            elif cv_settings.get('cv_mode', 'hybrid') == 'target':
                phases = [target]
            else:
                phases = [(ZCapped(EscapeMetric(project, project(coords)), cap), switched), target]
        handle = initial
        try:
            for phase, (metric, reached) in enumerate(phases):
                if used >= settings['max_cycle']:
                    break
                def watched(c, reached=reached):
                    # The driver checks convergence once per cycle on the committed frame, so this sees
                    # every frame that ends up in the trajectory (save_freq=1).
                    live.append(xy(c))
                    if on_cycle is not None:
                        on_cycle(walker, live)
                    return reached(c)
                driver = PathGennieDriver(engine, metric, watched, sigma=settings['sigma'],
                                          seed=walker_seed + 100000 * phase, reject_worse_anchor=False, verbosity=0)
                f, m, handles = driver.run(handle, tau1=settings['tau1'], tau2=settings['tau2'],
                                           max_trial=settings['max_trial'], max_cycle=settings['max_cycle'] - used,
                                           save_freq=1, collect_seeds=True)
                used += len(m)
                if len(f):
                    frames.extend(f)
                    coords = np.asarray(f[-1])
                if not len(f) or not reached(coords):
                    break
                if phase < len(phases) - 1:
                    handle = engine.clone_anchor(handles[-1])
                    switch_cycle = used
                for h in handles:
                    engine.release(h)
            success = bool(used and arrived(coords))
            trajectory = np.array([xy(f) for f in frames])
            report = dict(walker=walker, seed=walker_seed, arrived=success, cycles=used,
                          switch_cycle=switch_cycle, product_distance_nm=float(np.linalg.norm(xy(coords) - end)),
                          final_cv=project(coords).tolist(), lambda_value=None if cv is None else float(cv.lam),
                          max_z_nm2=None if cv is None else float(np.abs(path_z(cv, trajectory)).max()))
            np.savez_compressed(folder / f'walker_{walker:02d}.npz', path=trajectory)
            reports.append(report)
            (folder / 'arrivals.json').write_text(json.dumps(reports, indent=2) + '\n')
            if on_progress is not None:
                on_progress(report)
            if success:
                trajectories.append(trajectory)
            print(f"{folder.name}: walker {walker + 1}/{settings['walkers']}, arrived={success}, cycles={used}", flush=True)
        finally:
            for h in set(engine._cache) - cached:
                engine.release(h)
    if len(trajectories) < settings['min_arrivals']:
        raise RuntimeError(f"{folder.name}: {len(trajectories)} arrivals; need {settings['min_arrivals']}. "
                           "Diagnostics saved.")
    return trajectories, reports


def principal_curve(settings):
    return PrincipalCurve(n_images=settings['principal_images'], lam=settings['principal_lam'],
                          n_iter=settings['principal_iterations'], tol=settings['principal_tol'], verbose=False)


def channels(curves, gap_nm, potential=None):
    """Group smoothed curves into reaction channels.

    Curves are resampled to 64 arc-length points; the distance between two curves is
    their mean pointwise separation (nm). Average-linkage clustering is cut at
    ``gap_nm``. Returns one label per curve, 0 for the channel the consensus uses: the
    most populated one, ties broken by the lower mean barrier on ``potential``.
    """
    if len(curves) < 2:
        return np.zeros(len(curves), int)
    r = np.array([_resample(np.asarray(c), 64) for c in curves])
    d = np.linalg.norm(r[:, None] - r[None, :], axis=-1).mean(-1)
    raw = average_linkage(d, gap_nm)

    def rank(k):
        members = [c for c, l in zip(curves, raw) if l == k]
        barrier = np.mean([np.max(potential.energy(np.asarray(c))) for c in members]) if potential else 0.
        return (-len(members), barrier)
    order = sorted(set(raw), key=rank)
    return np.array([order.index(l) for l in raw])


def representative(trajectories, start, end, settings, seed, potential=None):
    """Principal-curve smoothing of each arrival, then the mean neural consensus.

    With ``settings['channel'] == 'largest'`` the consensus is fitted only to the
    most populated channel (see :func:`channels`); otherwise to every arrival.
    Returns (consensus path, list of smoothed curves, channel label per curve);
    endpoints are pinned.
    """
    pc = principal_curve(settings)
    smooth = [pc.fit(t) for t in trajectories]
    labels = (channels(smooth, settings['channel_gap_nm'], potential)
              if settings.get('channel') == 'largest' else np.zeros(len(smooth), int))
    fitted = [c for c, l in zip(smooth, labels) if l == 0]
    fit = dict(epochs=settings['epochs'], lr=settings['lr'], patience=settings['patience'],
               smoothness_weight=settings['smoothness_weight'], consensus_mode=settings['consensus_mode'])
    if settings.get('backend', 'numpy') == 'numpy':
        model = NumpyConsensus(hidden_dim=settings['hidden_dim'], seed=seed).fit(fitted, start, end, **fit)
        path = model.transform(n_points=settings['nodes'])
    else:
        import torch
        from pathrefinement.ensemblerefiner import EnsemblePathRefinerFast
        torch.manual_seed(seed)
        model = EnsemblePathRefinerFast(hidden_dim=settings['hidden_dim'], device=settings.get('device', 'cpu'))
        model.fit([c[:, None, :] for c in fitted], start=np.asarray(start)[None, :], end=np.asarray(end)[None, :],
                  verbosity=False, **fit)
        path = model.transform(n_points=settings['nodes'])[:, 0, :].copy()
    path[0], path[-1] = start, end
    return path, smooth, labels


def _resample(points, n_images):
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    if arc[-1] < 1e-12:
        return np.repeat(points[:1], n_images, axis=0)
    target = np.linspace(0., 1., n_images)
    return np.column_stack([np.interp(target, arc / arc[-1], points[:, d]) for d in range(2)])


def zero_temperature_string(initial_path, potential, *, n_images=250, dt=1e-4, n_iter=3000, tol=1e-7,
                            gradient_step=1e-3):
    """Zero-temperature string: full-gradient descent, arc redistribution, pinned endpoints.

    A final relaxation of the learned curve, not a sampling update. Forces are
    centred finite differences of the NumPy energy.
    """
    if type(n_images) is not int or n_images < 2 or type(n_iter) is not int or n_iter < 1:
        raise ValueError('n_images >= 2 and n_iter >= 1 must be integers')
    for name, value in [('dt', dt), ('tol', tol), ('gradient_step', gradient_step)]:
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be finite and positive')
    points = np.asarray(initial_path, float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError('ZTS requires a finite path of shape (N >= 2, 2)')
    path = _resample(points, n_images)
    start, end = points[0].copy(), points[-1].copy()
    converged = False
    for iteration in range(n_iter):
        old = path.copy()
        gradient = np.column_stack([
            (potential.energy(path + gradient_step * axis) - potential.energy(path - gradient_step * axis))
            / (2 * gradient_step) for axis in np.eye(2)])
        path[1:-1] -= dt * gradient[1:-1]
        if not np.isfinite(path).all():
            raise RuntimeError('ZTS became nonfinite; reduce dt for this energy scale')
        path = _resample(path, n_images)
        path[0], path[-1] = start, end
        displacement = float(np.max(np.linalg.norm(path - old, axis=1)))
        if displacement < tol:
            converged = True
            break
    return path, dict(converged=converged, iterations=iteration + 1, max_displacement=displacement,
                      settings=dict(n_images=n_images, dt=dt, n_iter=n_iter, tol=tol, gradient_step=gradient_step))
