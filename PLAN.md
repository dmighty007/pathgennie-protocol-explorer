# Protocol explorer implementation plan

1. Run on NumPy alone (NumPy engine and consensus port); keep OpenMM/PyTorch as an optional backend. Serve a local
   browser interface without adding a Python web framework or a build tool.
2. Keep the numerical core self-contained in `protocol.py` (sampler, principal
   curve, neural consensus, ZTS) so the app runs without any notebook or example
   helper script; depend only on the pathgennie/pathrefinement packages.
3. Offer Müller–Brown, Wolfe–Quapp and three-hole potentials (both three-hole channel MEPs as references) with matching
   NumPy energies, analytic gradients and OpenMM forces, explicit physical units, configurable
   endpoints and separate quick/reference presets.
4. Record real trajectories and smoothed curves per stage, and stream the ensemble being sampled (live.json) onto the surface, raw or smoothed. Let the user draw the initial path on the surface (it replaces discovery). Support iteration
   selection, trajectory replay, raw/smoothed interpolation, 2D/3D surfaces,
   energy profiles and final ZTS comparison. Import a completed full run
   as the initial replay, preserving failed arrivals; show the final-check ensemble.
5. Run computation in an isolated subprocess. Report actual progress, retain
   partial results on failure/cancellation, validate parameters and export data.
6. Verify energy/force consistency, parameter validation, complete fresh runs,
   HTTP behavior and real browser interactions. Package a local launch command
   and document scientific limits and units.
