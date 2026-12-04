# PathGennie protocol explorer

A standalone local app for the PathGennie path-refinement protocol on 2D model
potentials: real OpenMM sampling, principal-curve smoothing, a PyTorch mean
consensus and a final zero-temperature string (ZTS). It needs no notebook and
imports nothing from the example scripts in `..`; only the `pathgennie` and
`pathrefinement` packages of this checkout.

```bash
./run.sh            # http://127.0.0.1:8765 (the next free port if that one is taken)
./run.sh --open     # also open the default browser
./run.sh --batch my-config.json [--out DIR]   # headless run of an exported configuration
./run.sh --help
```

## Install

The app needs Python ≥ 3.11 with OpenMM, PyTorch, SciPy and the `pathgennie` and
`pathrefinement` packages of [PathGennie](https://github.com/TeamSuman/PathGennie)
(both ship in its wheel):

```bash
conda create -n pathgennie -c conda-forge python=3.11 openmm pytorch scipy pyyaml
conda activate pathgennie
pip install "git+https://github.com/TeamSuman/PathGennie"
git clone https://github.com/dmighty007/pathgennie-protocol-explorer
cd pathgennie-protocol-explorer && ./run.sh --open
```

To run against a PathGennie checkout instead of the installed package, set
`PATHGENNIE_SOURCE=/path/to/PathGennie` (a copy placed at
`PathGennie/examples/refinement_protocol/protocol_web` finds its checkout by itself).
Tests: `python -m pytest tests/`. The Wolfe–Quapp protocol test compares against example
YAML files of the PathGennie development tree and is skipped where they are absent.

`run.sh` finds a Python with OpenMM, NumPy, PyYAML and PyTorch (`PATHGENNIE_PYTHON`,
the active conda env, then `~/Soft/miniconda3/envs/pathgennie`), checks that it
imports PathGennie from this checkout, and pins BLAS/OpenMP to one thread. Nothing
needs installing; Plotly 3.0.1 is bundled under its MIT licence, so the app works
offline.

## Using it

- **Stage strip.** Discovery, iterations 1…N and the final check; each chip shows
  arrived/attempted walkers (orange bar: some were capped). Use the ← → keys to
  step through the stages.
- **Energy surface.** 2D contours or a rotatable 3D surface. The side panel toggles
  layers (walkers, principal curves, previous path, consensus, ZTS, reference
  MEP) and selects a single walker; capped walkers are red. ▶ (or Space) replays
  walker progress.
- **Probe: draw the initial path.** *✎ Draw initial path* (or D) switches the surface
  to 2D drawing mode: press and drag a stroke; Esc cancels. The stroke is lightly
  smoothed (the live-trail moving average), thinned to at most 120 points and shown in
  long dashes. The sidebar box gives the highest ΔV along it on the 110×110 display
  grid (an estimate). The next run joins it to the start and end, resamples it to the
  path nodes and uses it in place of discovery (`initial_path` in the config and the
  exported JSON; stage chip *Guess*, G in the convergence plot). Redraw or Clear it from
  the sidebar. Changing the preset keeps it; changing the potential clears it.
- **Live view.** During a run a pulsing **Live** chip follows the ensemble being
  sampled (`runs/<id>/live.json`, rewritten at most every 0.25 s, polled every 0.4 s):
  the driving path, every finished walker, and the walker in flight with its head
  marker, on the 2D or 3D surface. *Smooth live trajectories* (on by default) shows
  finished arrivals as their principal curve (the same fit the consensus uses) over
  the faint raw trajectory, and the walker in flight as a Gaussian moving average along
  its arc length (window ±3.5 % of the trail, shrinking at the ends so both ends stay
  put). That trail is display only and feeds nothing. Click a stage chip (or ←) to
  leave the live view, Live (or → past the last stage) to return. Walkers that finish
  within 0.25 s (the three-hole ones take ~0.1 s) appear one by one, not mid-flight.
- **From trajectory to path.** The selected walkers' raw trajectories, their
  principal curves and the consensus. The slider interpolates between the recorded
  raw and smoothed curves; it does not refit.
- **Energy along the path.** V − V(start) against the normalised arc length,
  with the consensus barrier marked.
- **Convergence.** Maximum node update per iteration and the consensus barrier per
  stage, with the ZTS and reference-MEP barriers as lines. Click a point to jump to
  that stage.
- **Present** (or P, Esc to leave) hides the controls and enlarges the plots for
  a talk or a screen recording. The camera icon on each plot saves a 3× PNG.
- **New runs.** Choose a potential and the *Quick* (minutes on one core) or *Full*
  (15 walkers, 750 nodes, 10 iterations) preset, adjust the settings, then click Run
  protocol. A live bar tracks the walkers sampled; stages appear as they finish.
  Stop ends the worker process and keeps the partial results. One run at a time;
  runs survive a closed browser tab and are listed in the run menu.
- **Data.** Download data gives the run's arrays, diagnostics, config and log as a
  zip (the reference run as JSON). Export config saves the form, for `--batch`.

The app opens on a recorded reference run (`demo.json`: Müller–Brown, Full preset,
10 iterations, with the analytic reference MEP). Regenerate it from a completed run
directory with `model.import_recorded_run(run_dir, 'demo.json')`.

## Protocol and units

Coordinates nm, energy kJ/mol, temperature K, time ps, friction ps⁻¹, mass Da.
OpenMM (Reference platform; `LangevinMiddleIntegrator`, or `BrownianIntegrator` for the Wolfe–Quapp protocol) integrates the potential plus
a 50000·z² kJ/mol/nm² confinement term.

1. **Discovery**: walkers target the end point in (x, y) (τ₁=5, τ₂=2, 20 trials,
   σ=0.1); arrival within 0.15 nm. Arrivals are smoothed into the initial path.
2. **Iteration k**: walkers are driven with the whole-path CV [s, z] of the
   previous path. *CV sampling* chooses **Target** (default: head for [s, z] = [1, 0]
   from the start) or **Hybrid** (escape from the start in [s, z] until s ≥ the
   switch, then target [1, 0]; full OpenMM states pass between the phases). There is
   no stochastic resetting. A **z cap** (default 0.05 nm², 0 = off; at least the
   arrival |z| tolerance) subtracts 100 progress units per nm² of |z| above the cap
   from a trial's score, so softmax selection keeps walkers within a tube of radius
   ≈ √cap around the path. The unbiased τ₂ segment can overshoot slightly; each
   walker's max |z| is recorded and listed in the app. *Consensus from* (default
   **Largest channel**) clusters the smoothed arrivals by mean pointwise separation
   (average linkage, cut at the *channel gap*, default 0.3 nm) and fits the consensus
   only to the most populated channel, so two routes are never averaged into a
   path over the ridge between them. Walkers of other channels are drawn in orange.

   Why the default changed: uncapped hybrid escape rewards growing |z| as progress.
   On Wolfe–Quapp (Quick preset, one seed) walkers reached |z| = 10–15 nm² and only
   2/6 arrived, which stopped the run. Target with a 0.05 nm² cap kept max |z| ≤ 0.066
   with 6/6 arrivals in every ensemble. On Müller–Brown and the double well (since replaced by the three-hole) it also
   gave 24/24 arrivals with |z| ≤ 0.068 and the same barriers, where uncapped hybrid lost
   walkers (|z| up to 0.27 and 64.6 nm²). The recorded reference run used uncapped hybrid.
   Arrival: |s−1| < 0.001 and |z| < 0.05 nm² by default. Each arrival is smoothed
   with a principal curve, and a mean neural consensus is fitted with pinned
   endpoints. The first CV ensemble uses τ₁=5, τ₂=10, 5 trials and σ=10⁻⁶; later
   ones use the sidebar settings. Too few arrivals stops the run with diagnostics saved.
3. **Final check**: one more ensemble driven by the final path's CV. It feeds no
   consensus and never aborts the run; it shows whether walkers still arrive.
4. **ZTS**: the final consensus is relaxed on the potential (centred finite-difference
   gradients, arc-length redistribution, pinned endpoints). Its convergence flag is
   reported, never assumed.

**Wolfe–Quapp follows the repo's surface example protocol** (`../surface_generation.yaml`,
`../surface.yaml`), in physical units. Its toy energies are in units of the energy scale
E₀, and its kT values map to temperatures: refinement kT 0.3 → E₀ = k_B·300 K/0.3 =
8.314 kJ/mol; discovery kT 1.0 → 1000 K. The toy engine is overdamped Euler–Maruyama, the
same update as OpenMM's `BrownianIntegrator`, equal when dt/(m·γ) = 0.002/E₀
(24.06 fs at 10 Da, 10 ps⁻¹). The z restraint is lowered to m·γ/(2·dt) so that the
explicit step stays stable. The protocol:

- **Discovery:** one PathGennie trajectory at 1000 K (τ₁=2, τ₂=4, 10 trials, σ=0.1, arrival
  within 0.12 nm). That trajectory, resampled to 128 nodes, is the initial path.
- **Refinement:** walkers drive s → 1 only (arrival |s−1| ≤ 0.05), λ scale 0.3, τ₁=τ₂=5,
  8 trials, σ=0.1, 15 walkers, 5 iterations, median consensus (48 hidden units, 5000 epochs,
  lr 10⁻³, smoothness 10⁻²).

Nothing is added to the protocol. The route depends on where the stochastic discovery
trajectory crosses, so it changes with the seed (the app draws a new seed for each run).
Endpoints are the minima (−1.174, 1.477) and (1.124, −1.485). Barriers ÷ E₀: left route
5.50 (saddle (−1.022, −0.116), then an intermediate minimum), right route 6.12 (saddle
(0.941, 0.131)), central maximum 6.77. Full preset, one run per seed:

| seed | initial path | consensus barrier ÷ E₀, iterations 1→5 | ZTS ÷ E₀ | route |
|---|---|---|---|---|
| 42 | 6.44 | 6.30, 5.62, 5.51, 5.51, 5.51 | 5.51 | left |
| 2024 | 5.51 | 5.52, 5.52, 5.51, 5.55, 5.52 | 5.51 | left |
| 99991 | 6.68 | 6.11, 5.60, 5.51, 5.52, 5.51 | 5.51 | left |
| 1 | 6.76 | 6.23, 6.13, 6.13, 6.13, 6.12 | 6.13 | right |
| 7 | 6.26 | 6.13, 6.19, 6.13, 6.15, 6.31 | 6.13 | right |
| 123 | 6.64 | 6.14, 6.13, 6.13, 6.13, 6.15 | 6.13 | right |

Each run took 30–60 s on one core, and ZTS converged in every run. The Quick preset
(8 walkers, 2000 epochs, 16–23 s) finds both routes too, but is noisier: seed 42 ended on
the right route there.

Why the earlier setup stalled on the central maximum: it started from the mean of five
cold (300 K Langevin, 10 Da, 2 fs) discovery walkers. Those moved about 0.002 nm per step
against the protocol's 0.035 nm, so they ran nearly straight over the maximum, and the
mean of the walkers then held the path there.

Potentials: Müller–Brown (the standard four Gaussian terms, times the energy scale);
Wolfe–Quapp, s·(x⁴+y⁴−2x²−4y²+xy+tₓx+tᵧy); three-hole (Metzner, Schütte & Vanden-Eijnden,
J. Chem. Phys. 125, 084110, 2006), s·(3e^(−x²−(y−⅓)²) − 3e^(−x²−(y−5/3)²) − 5e^(−(x−1)²−y²)
− 5e^(−(x+1)²−y²) + 0.2x⁴ + 0.2(y−⅓)⁴ + tₓx + tᵧy). The NumPy energies and OpenMM forces use
the same expressions (checked in `tests/test_protocol_web.py`).

**Three-hole.** Endpoints are the deep minima (∓1.048, −0.042). Two channels join them: an
upper one over the saddles (±0.617, 1.103) through a shallow minimum (0, 1.537), barrier
2.348 s, and a direct lower one over the saddle (0, −0.316), barrier 2.610 s. At s = 10 kJ/mol
these are 23.47 and 26.10 kJ/mol, 1.05 kT apart at 300 K. The app computes both channel MEPs
by ZTS (pinned endpoints, about 0.1 s each) and shows them as the reference layer.
xy-targeted discovery takes the lower channel: 20/20 discovery walkers at 300, 600 and
1000 K, and 0/12, 1/12 and 2/12 upper crossings for the single hot Brownian trajectory at
1000, 2000 and 3000 K. Refinement is local, so a Full run (one seed) stays there: 15/15
arrivals every stage, consensus 26.12 kJ/mol, ZTS 26.10 (converged), 2.6 kJ/mol above the
upper-channel MEP. The surface shows which channel the protocol found against the one it missed.
Drawing an initial path through the upper channel changes the outcome: the run stays in
the upper channel and ZTS ends at 23.48 kJ/mol, converged. The Quick preset (headless, one
seed) gave a consensus of 23.50 to 23.64 and the Full preset 23.49 to 23.76, with 15/15
arrivals at every stage; a Quick run started from the browser gave 23.58 to 23.70, all 6/6.

Limits: capped walkers are shown but never enter a consensus. Energies are
potential energies, not free energies. Playback is normalised trajectory progress,
not physical time. 3D heights above the colour range are capped for readability;
the energy-profile plot is the quantitative comparison. The browser receives
downsampled curves; full arrays stay in `runs/<id>/`.

## Files

`run.sh` launcher · `server.py` loopback HTTP server, worker processes, batch mode
(gzip and ETag caching; the Plotly bundle is cached by the browser) · `model.py`
potentials, configuration and validation, the protocol driver, browser payloads ·
`protocol.py` numerical core (OpenMM engine, path CV, sampling, consensus, ZTS) ·
`static/` interface (monochrome: layers are told apart by grey level, width and dash
pattern) · `demo.json` recorded reference run · `runs/` your runs
(git-ignored). The server binds to 127.0.0.1 only and refuses cross-origin POSTs.
