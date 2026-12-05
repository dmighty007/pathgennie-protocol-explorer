# Protocol explorer implementation plan

1. Compute everything in the browser: plain JavaScript numerics, a Web Worker per run,
   runs kept in IndexedDB. No server-side code, build tool or framework; any static
   file server hosts the app.
2. Keep the numerical core self-contained in `static/lib/numerics.js`: a faithful port
   of the PathGennie driver, progress metrics, path CV, principal curve and ensemble
   refiner, plus the dynamics (LangevinMiddle / Brownian), clustering and ZTS that
   OpenMM, PyTorch, NumPy and SciPy provided. The same module runs under Node.js or gjs
   for batch runs and tests.
3. Offer Müller–Brown, Wolfe–Quapp and three-hole potentials (both three-hole channel MEPs as references) with
   analytic forces checked against the energies, explicit physical units, configurable
   endpoints and separate quick/reference presets.
4. Record real trajectories and smoothed curves per stage, and stream the ensemble being sampled onto the surface, raw or smoothed. Let the user draw the initial path on the surface (it replaces discovery). Support iteration
   selection, trajectory replay, raw/smoothed interpolation, 2D/3D surfaces,
   energy profiles and final ZTS comparison. Show a recorded full run
   as the initial replay, preserving failed arrivals; show the final-check ensemble.
5. Run computation off the main thread. Report actual progress, retain
   partial results on failure/cancellation, validate parameters and export data.
6. Verify forces against energies, back-propagation against finite differences, the
   integrators' temperature and drift, parameter validation, complete fresh runs and
   real browser interactions. Package a local launch command and document scientific
   limits and units.
