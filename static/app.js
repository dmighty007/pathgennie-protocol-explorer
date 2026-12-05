// The page: forms, plots and run control. All computation happens in the browser (backend.js, worker.js, lib/).
import * as backend from './backend.js';
const $ = id => document.getElementById(id);

// Distinct main-path colours; faint grey walker trails keep the surface readable.
const C = {other: '#444', walker: '#808080', walkerOnDark: '#6a6a6a', capped: '#000', smooth: '#2a2a2a', smoothLight: '#2a2a2a',
  driving: '#d55e00', consensus: '#0072b2', zts: '#cc79a7', reference: '#009e73', guess: '#e69f00', start: '#fff', end: '#000', ink: '#000'};
const REF_COLORS = [C.reference, '#7b3294'];
const SURFACE_SCALE = [[0, '#8f8f8f'], [.25, '#b0b0b0'], [.5, '#cdcdcd'], [.75, '#e7e7e7'], [1, '#ffffff']];
// [key, label, colour, Plotly dash, width]
const LAYERS = [
  ['walkers', 'Walkers', C.walker, 'solid', 1.2], ['smooth', 'Principal curves', C.smooth, 'solid', 1.6], ['driving', 'Previous path', C.driving, 'dash', 2],
  ['consensus', 'Consensus path', C.consensus, 'solid', 3.4], ['zts', 'ZTS (relaxed)', C.zts, 'dashdot', 2], ['reference', 'Reference MEP', C.reference, 'dot', 2.4]];
const SVG_DASH = {solid: '', dash: '6 3', dot: '1.6 2.4', dashdot: '6 2.4 1.6 2.4', longdash: '10 3', longdashdot: '10 2.4 1.6 2.4'};
const swatch = (color, dash, width) => `<svg viewBox="0 0 28 8" aria-hidden="true"><line x1="0" y1="4" x2="28" y2="4" stroke="${color}" stroke-width="${Math.min(width, 3.4)}" stroke-dasharray="${SVG_DASH[dash] || ''}"/></svg>`;
const SELECTS = [['protocol', 'protocol'], ['cv_mode', 'cv-mode'], ['integrator', 'integrator'], ['consensus_mode', 'consensus-mode'], ['channel', 'channel'],
  ['consensus_fit', 'consensus-fit'], ['network_init', 'network-init'], ['alignment', 'trajectory-alignment']];
const MONO = '"JetBrains Mono", "IBM Plex Mono", "DejaVu Sans Mono", Menlo, Consolas, monospace';
const FONT = {family: MONO, size: 11, color: '#000'};
const GRID = '#e4e4e4';
// Boxed axes with outside ticks, the convention of a journal figure.
const AX3 = {showline: true, linecolor: '#000', linewidth: 2, gridcolor: '#cfcfcf', showbackground: true, backgroundcolor: '#fafafa', zeroline: false};
const AX = {showline: true, linecolor: '#000', linewidth: 1.5, mirror: true, ticks: 'outside', tickcolor: '#000', ticklen: 5, tickwidth: 1.2, zeroline: false};
const plotConfig = name => ({responsive: true, displaylogo: false, scrollZoom: true,
  modeBarButtonsToRemove: ['lasso2d', 'select2d', 'autoScale2d'],
  toImageButtonOptions: {format: 'png', scale: 3, filename: `pathgennie-${name}`}});
const baseLayout = {font: FONT, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: '#fff', hovermode: 'closest',
  hoverlabel: {font: {family: MONO, size: 11, color: '#000'}, bgcolor: '#fff', bordercolor: '#000'}, showlegend: false};

const state = {catalog: null, config: null, data: null, stage: 0, view: '2d', walker: 'all', t: 1, job: null, starting: false, timer: null,
  anim: null, propagationAnim: null, propagationToken: null, propagationT: 0, propagationHold: null,
  lastStages: -1, source: 'preview', polling: false,
  live: null, liveTimer: null, livePolling: false, followLive: true, smoothLive: true, liveTotal: 0,
  layers: {walkers: true, smooth: false, driving: true, consensus: true, zts: true, reference: true},
  guess: null, draft: null, probe: false};

/* ---------- helpers ---------- */
const fmt = (v, d = 2) => v == null || !isFinite(v) ? '—' : Number(v).toFixed(d);
const xs = p => p.map(q => q[0]), ys = p => p.map(q => q[1]);
function showError(e) { $('error').hidden = false; $('error').textContent = String(e?.message || e); }
function clearError() { $('error').hidden = true; }
const stage = () => state.data?.stages[state.stage];
// Reference MEPs: one per channel where the potential defines them (three-hole), else the recorded run's one.
const REF_DASH = ['dot', 'longdashdot'];
const refs = (d = state.data) => d?.surface?.references?.length ? d.surface.references : d?.reference ? [{label: 'Reference MEP', ...d.reference}] : [];
const refText = (d = state.data) => refs(d).map(r => `${r.label.replace(/^Reference MEP$/, 'reference MEP').replace(/ MEP$/, '')} ${fmt(r.barrier)}`).join(', ');
const potentialName = key => state.catalog.potentials[key]?.name || key;
function activeWalkers() {
  const s = stage(); if (!s) return [];
  return state.walker === 'all' ? s.walkers : s.walkers[state.walker] ? [s.walkers[state.walker]] : s.walkers;
}
const slicePath = p => p.slice(0, Math.max(1, Math.ceil(p.length * state.t)));
// The surface shows the ensemble being sampled while a run is going and the Live chip is selected.
const liveView = () => !!(state.job && state.followLive && state.live);
function stopPropagationAnimation() {
  if (state.propagationAnim !== null) cancelAnimationFrame(state.propagationAnim);
  clearTimeout(state.propagationHold);
  state.propagationAnim = state.propagationHold = null;
}
function syncPropagationAnimation() {
  const live = state.live;
  if (!state.job || live?.mode !== 'propagation') { stopPropagationAnimation(); return; }
  if (state.propagationToken === live.token) return;
  stopPropagationAnimation();
  state.propagationToken = live.token; state.propagationT = 0;
  const id = state.job, token = live.token, begun = performance.now();
  let last = -Infinity, rendering = false;
  const active = () => state.job === id && state.live?.mode === 'propagation' && state.live.token === token;
  const finish = async () => {
    if (!active()) return;
    renderTimeline();
    if (liveView()) await renderSurface();
    if (!active()) return;
    state.propagationHold = setTimeout(() => {
      state.propagationHold = null;
      if (active()) backend.advanceEnsemble(id, token);
    }, 200);
  };
  const step = now => {
    if (!active()) { state.propagationAnim = null; return; }
    state.propagationT = Math.min(1, (now - begun) / 3000);
    if (state.propagationT === 1 && !rendering) {
      state.propagationAnim = null; finish().catch(showError); return;
    }
    if (liveView() && now - last >= 50 && !rendering) {
      rendering = true; last = now;
      Promise.resolve(renderSurface()).catch(showError).finally(() => { rendering = false; });
    }
    state.propagationAnim = requestAnimationFrame(step);
  };
  state.propagationAnim = requestAnimationFrame(step);
}
function partialTrail(points, t) {
  if (points.length < 2 || t >= 1) return points;
  const position = Math.max(0, t) * (points.length - 1), index = Math.floor(position), fraction = position - index;
  const trail = points.slice(0, index + 1);
  if (fraction > 0) trail.push(points[index].map((value, d) => value + fraction * (points[index + 1][d] - value)));
  return trail;
}
function smoothTrail(points) {
  // Display-only smoothing of a live trajectory: arc-length resampling, then a Gaussian moving average whose
  // window shrinks symmetrically at the ends, so both ends stay where the walker started and where it is now.
  if (points.length < 5) return points;
  const n = Math.min(240, Math.max(24, points.length)), p = resample(points, n);
  const h = Math.max(2, Math.round(n * .035)), sd = h / 2;
  return p.map((_, i) => {
    const k = Math.min(h, i, n - 1 - i); let wx = 0, wy = 0, w = 0;
    for (let j = -k; j <= k; j++) { const g = Math.exp(-.5 * (j / sd) ** 2); wx += g * p[i + j][0]; wy += g * p[i + j][1]; w += g; }
    return [wx / w, wy / w];
  });
}

/* ---------- configuration form ---------- */
function collect() {
  const c = {...state.config};
  for (const input of document.querySelectorAll('#config-form [name]')) c[input.name] = Number(input.value);
  c.start = [Number($('start-x').value), Number($('start-y').value)];
  c.end = [Number($('end-x').value), Number($('end-y').value)];
  for (const [key, id] of SELECTS) c[key] = $(id).value;
  c.initial_path = state.guess;
  return c;
}
function setForm(c) {
  // Older run files predate some settings; fill them from the defaults of their potential and preset.
  // Files from before the z-cap option were sampled hybrid and uncapped.
  c = {...state.catalog.defaults[c.potential][c.preset || 'quick'], cv_mode: 'hybrid', z_cap_nm2: 0, channel: 'all',
    protocol: 'whole_path', integrator: 'langevin', discovery_temperature_K: c.temperature_K, consensus_mode: 'mean', ...c};
  state.config = structuredClone(c);
  state.guess = c.initial_path || null; renderGuessBox();
  for (const [key, id] of SELECTS) $(id).value = c[key];
  for (const input of document.querySelectorAll('#config-form [name]')) input.value = c[input.name];
  [$('start-x').value, $('start-y').value] = c.start; [$('end-x').value, $('end-y').value] = c.end;
  $('potential').value = c.potential;
  for (const p of ['quick', 'reference']) { $(p).classList.toggle('active', c.preset === p); $(p).setAttribute('aria-pressed', String(c.preset === p)); }
  for (const el of document.querySelectorAll('.tilt')) el.style.display = c.potential === 'muller_brown' ? 'none' : '';
  $('formula').textContent = state.catalog.potentials[c.potential].formula;
  $('preset-note').textContent = `${c.walkers} walkers, ${c.nodes} nodes, ${c.iterations} iterations, ${c.hidden_dim} hidden units.`;
  updateEstimate(); updateCvNote();
}
function updateCvNote() {
  const mode = $('cv-mode').value, cap = Number(document.querySelector('[name=z_cap_nm2]').value);
  $('switch-field').classList.toggle('inactive', mode !== 'hybrid');
  document.querySelector('[name=hybrid_switch_s]').disabled = mode !== 'hybrid' || document.body.classList.contains('busy');
  const temporal = $('trajectory-alignment').value === 'dtw';
  for (const name of ['dtw_window', 'dtw_iterations', 'dtw_trim_radius_nm', 'dtw_smoothness'])
    document.querySelector(`[name=${name}]`).disabled = !temporal || document.body.classList.contains('busy');
  $('cv-note').textContent = ({s: 'Walkers drive s → 1; arrival tests s only, without requiring Cartesian proximity to the product.', target: 'Walkers head for [s, z] = [1, 0] from the start.',
    hybrid: 'Walkers first move away from the start in [s, z], then head for [1, 0].'})[mode]
    + (cap > 0 ? ` Soft |z| score cap ${cap} nm²; no hard distance bound.` : '')
    + ($('protocol').value === 'surface' ? ' Initial path: smoothed and fitted from discovery, so the route varies with the seed.' : ' Discovery arrivals are fitted into the initial consensus path.')
    + ' Changing protocol updates its default settings and keeps custom values.';
  if (temporal) $('cv-note').textContent += ' DTW preserves trajectory order and aligns the sampled paths before fitting; original raw walkers are retained. Use Largest channel to separate alternative routes.';
}
function updateEstimate() {
  const c = collect();
  const discovery = c.initial_path ? 0 : c.discovery_walkers;
  const total = discovery + c.walkers * (c.iterations + 1);
  const fits = c.iterations + (discovery ? 1 : 0);
  const discoveryCycles = c.protocol === 'surface' || c.potential === 'wolfe_quapp' ? 15000 : 5000;
  const cycles = discovery * discoveryCycles + (total - discovery) * c.max_cycle;
  $('estimate').textContent = `${total} walkers to sample · ${fits} consensus fits · up to ${(cycles / 1000).toFixed(0)}k cycles`;
}

/* ---------- header, timeline, metrics ---------- */
function setHeader() {
  const d = state.data, c = d.config;
  $('run-title').textContent = d.preview ? `${potentialName(c.potential)} · preview` : d.name || potentialName(c.potential);
  const mode = {s: 'drive s', target: 'target (s, z)', hybrid: 'hybrid (s, z)'}[c.cv_mode || 'hybrid'];
  const dyn = (c.integrator || 'langevin') === 'brownian' ? 'Brownian' : 'Langevin';
  const disc = c.discovery_temperature_K && c.discovery_temperature_K !== c.temperature_K ? ` (discovery ${c.discovery_temperature_K} K)` : '';
  $('run-subtitle').textContent = `${potentialName(c.potential)} · ${dyn} ${c.temperature_K} K${disc} · Δt ${+(c.timestep_ps * 1000).toFixed(2)} fs · `
    + `${c.walkers} walkers · ${c.nodes} nodes · ${mode}${c.z_cap_nm2 > 0 ? `, z cap ${c.z_cap_nm2} nm²` : ''} · ${c.consensus_mode || 'mean'} consensus${c.alignment === 'dtw' ? ' · DTW temporal alignment' : ''}${c.consensus_fit === 'spline' ? ' (direct fit)' : c.network_init === 'warm' ? ' (warm-started network)' : ''} · seed ${c.seed}`;
  const tag = $('source-tag');
  tag.textContent = state.job ? 'Live run' : d.preview ? 'Not sampled yet' : state.source === 'demo' ? 'Recorded reference run' : 'Saved run';
  tag.classList.toggle('live', !!state.job);
}
function renderTimeline() {
  const d = state.data, box = $('stages'); box.replaceChildren();
  const stages = d.stages.slice();
  const expected = d.preview ? 0 : d.config.iterations + 2;
  stages.forEach((s, i) => {
    const b = document.createElement('button'); b.type = 'button'; b.className = 'stage';
    const short = s.check ? 'Check' : s.guess ? 'Guess' : i === 0 ? 'Discovery' : String(i);
    const frac = s.guess ? 1 : s.walkers.length ? s.arrivals / s.walkers.length : 0;
    b.innerHTML = `<span>${short}</span><small>${s.guess ? 'drawn' : `${s.arrivals}/${s.walkers.length}`}</small><span class="bar"><i style="width:${(100 * frac).toFixed(0)}%"></i></span>`;
    b.title = s.guess ? 'Initial path drawn on the surface (no discovery)' : `${s.label}: ${s.arrivals} of ${s.walkers.length} walkers arrived`;
    if (frac < 1) b.classList.add('partial');
    if (s.check || i === 0) b.classList.add('special');
    if (i === state.stage && !liveView()) { b.classList.add('active'); b.setAttribute('aria-current', 'step'); }
    b.onclick = () => selectStage(i);
    box.append(b);
  });
  let next = stages.length;
  if (state.job && state.live) {
    const L = state.live, b = document.createElement('button');
    const walkers = L.mode === 'propagation' ? L.walkers : L.done;
    const clock = state.propagationT * Math.max(1, ...walkers.map(w => w.cycles));
    const completed = L.mode === 'propagation' ? walkers.filter(w => clock >= w.cycles) : walkers;
    const arrived = completed.filter(w => w.arrived).length;
    b.type = 'button'; b.className = 'stage live-chip' + (liveView() ? ' active' : '');
    b.innerHTML = `<span><i class="pulse"></i>${L.mode === 'fit' ? 'Fitting' : 'Live'}</span><small>${arrived}/${walkers.length || state.liveTotal}</small><span class="bar"><i style="width:${(100 * completed.length / Math.max(1, walkers.length || state.liveTotal)).toFixed(0)}%"></i></span>`;
    b.title = `${L.label}: ${L.mode === 'fit' ? 'fitting after ensemble arrival' : L.mode === 'propagation' ? 'all walkers propagating together' : 'computing the ensemble'}. Click to follow.`;
    if (liveView()) b.setAttribute('aria-current', 'step');
    b.onclick = () => selectStage(stages.length);
    box.append(b); next++;
  }
  for (let i = next; i < expected; i++) {
    const b = document.createElement('span'); b.className = 'stage pending';
    b.innerHTML = `<span>${i === expected - 1 ? 'Check' : i}</span><small>—</small><span class="bar"></span>`;
    box.append(b);
  }
  box.querySelector('.active')?.scrollIntoView({block: 'nearest', inline: 'nearest'});
}
function setMetric(id, value, note = '', cls = '') {
  $(id).textContent = value; const n = $(id + '-note'); n.textContent = note; n.className = cls;
}
function renderMetrics() {
  const d = state.data, s = stage();
  if (!s) { for (const id of ['m-arrivals', 'm-barrier', 'm-update', 'm-zts']) setMetric(id, '—', d?.preview ? 'run the protocol' : ''); return; }
  if (s.guess) {
    setMetric('m-arrivals', '—', 'drawn initial path: no walkers');
    setMetric('m-barrier', `${fmt(s.path.barrier)} kJ/mol`, 'along the drawn initial path');
    setMetric('m-update', '—', 'first path');
    if (!d.zts) setMetric('m-zts', '—', state.job ? 'after the last iteration' : 'not computed');
    else setMetric('m-zts', `${fmt(d.zts.barrier)} kJ/mol`, `${d.zts.converged ? 'update tolerance met' : 'update tolerance not met'} in ${d.zts.iterations} steps${refs().length ? ` · ${refText()}` : ''}`, d.zts.converged ? 'good' : 'bad');
    return;
  }
  const capped = s.walkers.length - s.arrivals;
  const split = s.channels > 1 ? `; ${s.used} in the consensus channel of ${s.channels}` : '';
  setMetric('m-arrivals', `${s.arrivals} / ${s.walkers.length}`, (capped ? `${capped} capped, excluded` : 'all arrived') + split, capped || split ? 'bad' : 'good');
  const prev = d.stages[state.stage - 1];
  setMetric('m-barrier', `${fmt(s.path.barrier)} kJ/mol`, s.check ? 'final consensus path' : prev && !prev.check
    ? `${s.path.barrier - prev.path.barrier >= 0 ? '+' : '−'}${fmt(Math.abs(s.path.barrier - prev.path.barrier))} vs previous stage` : 'initial path from discovery');
  if (s.displacement == null || state.stage === 0) setMetric('m-update', '—', s.check ? 'no new consensus at the check' : 'first path');
  else setMetric('m-update', `${fmt(s.displacement, 3)} nm`, 'largest node shift vs previous path');
  if (d.zts) {
    const ref = refs().length ? ` · ${refText()}` : '';
    setMetric('m-zts', `${fmt(d.zts.barrier)} kJ/mol`, `${d.zts.converged ? 'update tolerance met' : 'update tolerance not met'} in ${d.zts.iterations} steps${ref}`, d.zts.converged ? 'good' : 'bad');
  } else setMetric('m-zts', '—', state.job ? 'after the last iteration' : 'not computed');
}

/* ---------- side panel: layers and walkers ---------- */
function renderLayers() {
  const d = state.data, s = stage(), box = $('layers'); box.replaceChildren();
  const available = {walkers: !!s?.walkers.length, smooth: !!s?.walkers.some(w => w.smooth), driving: !!s && state.stage > 0 && !s.check,
    consensus: !!s, zts: !!d.zts, reference: refs().length > 0};
  for (const [key, label, color, dash, width] of LAYERS) {
    const row = document.createElement('label'); row.className = 'layer';
    row.classList.toggle('off', !state.layers[key]); row.classList.toggle('na', !available[key]);
    row.innerHTML = `<input type="checkbox" ${state.layers[key] ? 'checked' : ''}>${swatch(color, dash, width)}${key === 'consensus' && s?.initial_method ? s.initial_method : label}`;
    row.querySelector('input').onchange = e => { state.layers[key] = e.target.checked; renderLayers(); renderSurface(); renderSmoothing(); renderEnergy(); };
    box.append(row);
  }
  if (liveView()) {
    const row = document.createElement('label'); row.className = 'layer'; row.classList.toggle('off', !state.smoothLive);
    row.title = 'Show the configured principal curves for completed arrivals during fitting. Propagation retains the original raw trajectories.';
    row.innerHTML = `<input type="checkbox" ${state.smoothLive ? 'checked' : ''}>${swatch('#000', 'solid', 3.4)}Smooth live trajectories`;
    row.querySelector('input').onchange = e => { state.smoothLive = e.target.checked; renderLayers(); renderSurface(); };
    box.append(row);
  }
}
function renderWalkerList() {
  const s = stage(), box = $('walkers'); box.replaceChildren();
  $('walker-count').textContent = !s ? '' : s.guess ? 'none: drawn path' : `${s.arrivals} of ${s.walkers.length} arrived`;
  if (!s) return;
  const row = (label, note, key, capped) => {
    const b = document.createElement('button'); b.type = 'button'; b.className = 'walker' + (capped === 'other' ? ' other' : capped ? ' capped' : '') + (key === 'all' ? ' all' : '');
    b.classList.toggle('selected', state.walker === key); b.setAttribute('role', 'option'); b.setAttribute('aria-selected', String(state.walker === key));
    b.innerHTML = `<span class="dot"></span><span>${label}</span><small>${note}</small>`;
    b.onclick = () => { state.walker = state.walker === key && key !== 'all' ? 'all' : key; renderWalkerList(); renderSurface(); renderSmoothing(); };
    box.append(b);
    return b;
  };
  row('All walkers', `${s.walkers.length}`, 'all', false);
  s.walkers.forEach((w, i) => {
    const button = row(`Walker ${i + 1}`, `${w.cycles} cyc${w.max_z_nm2 != null ? ` · max sampled |z| ${fmt(w.max_z_nm2, w.max_z_nm2 < 1 ? 3 : 1)}` : ''}${w.arrived ? w.channel > 0 ? ' · other channel' : '' : ' · capped'}`, i, !w.arrived || (w.channel > 0 && 'other'));
    button.title = `Arrival test: ${w.arrival_criterion || 'see saved configuration'}. Final product distance: ${fmt(w.product_distance_nm, 3)} nm. Max |z| covers stored cycle endpoints only.`;
  });
}

/* ---------- surface plot ---------- */
function surfaceBackground2D(sf) {
  if (sf._contour) return sf._contour;
  const n = 26, size = (sf.ceiling - sf.floor) / n;
  return sf._contour = {type: 'contour', x: sf.x, y: sf.y, z: sf.z, colorscale: SURFACE_SCALE, zmin: sf.floor, zmax: sf.ceiling,
    contours: {start: sf.floor, end: sf.ceiling, size, coloring: 'fill', showlines: true}, line: {color: 'rgba(0,0,0,.3)', width: .7, smoothing: 1},
    colorbar: {title: {text: 'V − V(start)<br>kJ/mol', side: 'top', font: {size: 10.5}}, thickness: 12, len: .85, x: 1.01, xpad: 6, outlinewidth: 1.5, outlinecolor: '#000',
      ticks: 'outside', tickcolor: '#000', tickfont: {size: 10.5}},
    hovertemplate: 'x %{x:.3f} nm<br>y %{y:.3f} nm<br>ΔV %{z:.1f} kJ/mol<extra></extra>'};
}
function surfaceBackground3D(sf) {
  if (sf._surface) return sf._surface;
  const cap = sf.ceiling;
  return sf._surface = {type: 'surface', x: sf.x, y: sf.y, z: sf.z.map(r => r.map(z => Math.min(z, cap))), surfacecolor: sf.z.map(r => r.map(z => Math.min(z, cap))),
    customdata: sf.z, colorscale: SURFACE_SCALE, cmin: sf.floor, cmax: cap, opacity: .85, showscale: true,
    contours: {z: {show: true, usecolormap: false, color: 'rgba(0,0,0,.35)', width: 1, start: sf.floor, end: cap, size: (cap - sf.floor) / 18}},
    lighting: {ambient: .8, diffuse: .45, specular: 0, roughness: 1},
    colorbar: {title: {text: 'kJ/mol', font: {size: 10.5}}, thickness: 12, len: .7, outlinewidth: 1.5, outlinecolor: '#000'},
    hovertemplate: 'x %{x:.3f} nm<br>y %{y:.3f} nm<br>ΔV %{customdata:.1f} kJ/mol<extra></extra>'};
}
function energyAt(p) {
  const sf = state.data.surface, nx = sf.x.length, ny = sf.y.length;
  const ix = Math.max(0, Math.min(nx - 1, Math.round((p[0] - sf.x[0]) / (sf.x[nx - 1] - sf.x[0]) * (nx - 1))));
  const iy = Math.max(0, Math.min(ny - 1, Math.round((p[1] - sf.y[0]) / (sf.y[ny - 1] - sf.y[0]) * (ny - 1))));
  return sf.z[iy][ix];
}
function pathCurves() {
  // Curves drawn on top of the surface, back to front.
  const d = state.data, s = stage(), out = [];
  if (!s) return [...referenceCurves(), ...guessCurves()];
  const walkers = activeWalkers(), single = walkers.length === 1;
  if (state.layers.walkers) walkers.forEach(w => out.push({kind: 'walker', points: slicePath(w.raw), energy: w.raw_energy && slicePath(w.raw_energy),
    color: !w.arrived ? C.capped : w.channel > 0 ? C.other : state.view === '2d' ? C.walkerOnDark : '#5a5a5a', width: single ? 1.2 : .8, walker: true,
    dash: !w.arrived ? 'dot' : w.channel > 0 ? 'dash' : 'solid', opacity: single ? .7 : .35, name: !w.arrived ? `Walker ${w.walker + 1} (capped)` : w.channel > 0 ? `Walker ${w.walker + 1} (other channel)` : `Walker ${w.walker + 1}`}));
  if (state.layers.smooth) walkers.forEach(w => w.smooth && out.push({points: w.smooth, color: C.smooth, width: single ? 1.4 : .9, walker: true, name: 'Principal curve', opacity: single ? .7 : .4}));
  if (state.layers.driving && state.stage > 0 && !s.check) out.push({points: s.driving.points, energy: s.driving.energy, color: C.driving, width: 2.4, dash: 'dash', name: 'Previous path'});
  out.push(...referenceCurves());
  if (state.layers.zts && d.zts) out.push({points: d.zts.points, energy: d.zts.energy, color: C.zts, width: 2.4, dash: 'dashdot', name: 'ZTS', halo: true});
  if (state.layers.consensus) out.push({points: s.path.points, energy: s.path.energy, color: C.consensus, width: 3.4,
    name: s.check ? 'Final consensus' : s.guess ? 'Drawn initial path' : s.initial_method || 'Consensus path', halo: true});
  return out;
}
function referenceCurves() {
  return state.layers.reference ? refs().map((r, i) => ({points: r.points, energy: r.energy, color: REF_COLORS[i % REF_COLORS.length], width: 3, dash: REF_DASH[i % 2],
    name: `${r.label} (${fmt(r.barrier)} kJ/mol)`})) : [];
}
function guessCurves() {
  // The path drawn with the probe, joined to the endpoints, on the preview of the next run.
  const c = state.data?.config;
  if (!c || !(state.draft || state.guess)) return [];
  const pts = state.draft ? [c.start, ...state.draft] : [c.start, ...state.guess, c.end];
  return [{points: pts, color: C.guess, width: 2.8, dash: state.draft ? 'solid' : 'longdash', name: state.draft ? 'Drawing…' : 'Drawn initial path', halo: true}];
}
function liveCurves() {
  // The ensemble being sampled: driving path, finished walkers, and the walker in flight with its head.
  const L = state.live, out = referenceCurves(), sm = state.smoothLive, onDark = state.view === '2d';
  const fitting = L.mode === 'fit';
  if (L.driving) out.push({points: L.driving, color: C.driving, width: 2.4, dash: 'dash', name: 'Driving path'});
  for (const w of L.done) {
    const color = !w.arrived ? C.capped : onDark ? C.walkerOnDark : '#5a5a5a', name = `Walker ${w.walker + 1}${w.arrived ? '' : ' (capped)'}`;
    const dash = w.arrived ? 'solid' : 'dot';
    if (sm && w.smooth) {
      out.push({points: w.raw, color, width: .6, dash, name, opacity: .15, walker: true});
      out.push({points: w.smooth, color: C.smooth, width: .9, opacity: .4, walker: true, name: `${name}, principal curve`});
    } else out.push({points: w.raw, color, width: .8, dash, name, opacity: .35, walker: true});
    if (fitting) out.push({head: true, points: [w.raw.at(-1)], name});
  }
  if (fitting && L.fit_path && state.layers.consensus) out.push({points: L.fit_path,
    color: C.consensus, width: 3.4, name: `${L.method === 'spline' ? 'Direct' : 'Neural'} fit in progress`, halo: true});
  if (L.mode === 'propagation') {
    const clock = state.propagationT * Math.max(1, ...L.walkers.map(w => w.cycles));
    for (const w of L.walkers) {
      const name = `Walker ${w.walker + 1} (propagating)`;
      const raw = partialTrail(w.raw, Math.min(1, clock / Math.max(1, w.cycles)));
      out.push({points: raw, color: C.walker, width: .8, opacity: .35, name, walker: true,
        dash: !w.arrived && clock >= w.cycles ? 'dot' : 'solid'});
      out.push({head: true, points: [raw.at(-1)], name});
    }
  }
  return out;
}
function centredMargins(el, bounds, base) {
  // Equal x/y scaling: pad the sides so the colour bar sits next to the plot instead of at the card edge.
  const W = el.clientWidth, H = el.clientHeight, ratio = (bounds[1] - bounds[0]) / (bounds[3] - bounds[2]);
  const need = (H - base.t - base.b) * ratio + base.l + base.r, extra = Math.max(0, (W - need) / 2);
  return {...base, l: base.l + extra, r: base.r + extra};
}
function renderSurface() {
  const d = state.data; if (!d) return;
  const live = liveView(), sf = d.surface, s = stage(), el = $('surface-plot'), traces = [], c = d.config;
  const all = live ? liveCurves() : pathCurves(), curves = all.filter(cv => !cv.head);
  const heads = all.filter(cv => cv.head).map(cv => cv.points[0])
    .concat(live ? [] : curves.filter(cv => cv.kind === 'walker' && state.t < 1).map(cv => cv.points.at(-1)));
  let rendering;
  if (state.view === '2d') {
    traces.push(surfaceBackground2D(sf));
    for (const cv of curves) {
      if (cv.halo) traces.push({type: 'scatter', mode: 'lines', x: xs(cv.points), y: ys(cv.points), line: {color: 'rgba(255,255,255,.85)', width: cv.width + 3}, hoverinfo: 'skip'});
      traces.push({type: 'scatter', mode: 'lines', x: xs(cv.points), y: ys(cv.points), name: cv.name, opacity: cv.opacity ?? 1,
        line: {color: cv.color, width: cv.width, dash: cv.dash}, hovertemplate: `${cv.name}<br>(%{x:.3f}, %{y:.3f}) nm<extra></extra>`});
    }
    if (heads.length) traces.push({type: 'scatter', mode: 'markers', x: xs(heads), y: ys(heads),
      opacity: .65, marker: {size: live ? 5 : 4, symbol: 'square', color: live ? '#000' : '#fff', line: {color: live ? '#fff' : '#000', width: .7}}, hoverinfo: 'skip'});
    traces.push({type: 'scatter', mode: 'markers+text', x: [c.start[0], c.end[0]], y: [c.start[1], c.end[1]], text: ['Start', 'End'],
      textposition: 'top center', textfont: {color: '#000', size: 12, family: MONO}, marker: {size: 13, color: [C.start, C.end], line: {color: ['#000', '#fff'], width: 2}, symbol: ['circle', 'diamond']},
      hovertemplate: '%{text} (%{x:.3f}, %{y:.3f}) nm<extra></extra>'});
    const b = sf.bounds;
    rendering = Plotly.react(el, traces, {...baseLayout, uirevision: 'surface2d:' + c.potential, plot_bgcolor: '#fff', dragmode: state.probe ? false : 'zoom',
      margin: centredMargins(el, b, {l: 58, r: 92, t: 12, b: 46}),
      xaxis: {...AX, title: {text: '<i>x</i> (nm)', standoff: 6}, range: b.slice(0, 2), showgrid: false, constrain: 'domain'},
      yaxis: {...AX, title: {text: '<i>y</i> (nm)', standoff: 6}, range: b.slice(2), scaleanchor: 'x', scaleratio: 1, showgrid: false, constrain: 'domain'}},
      plotConfig('surface'));
  } else {
    const bg = surfaceBackground3D(sf), cap = sf.ceiling, lift = (cap - sf.floor) * .02;
    traces.push(bg);
    for (const cv of curves) {
      const e = cv.energy?.length === cv.points.length ? cv.energy : cv.points.map(energyAt);
      traces.push({type: 'scatter3d', mode: 'lines', x: xs(cv.points), y: ys(cv.points), z: e.map(v => Math.min(v, cap) + lift), name: cv.name,
        opacity: cv.opacity ?? 1, line: {color: cv.color, width: cv.walker ? Math.max(1, cv.width * 1.5) : cv.width + 2}, hovertemplate: `${cv.name}<br>ΔV %{z:.1f} kJ/mol<extra></extra>`});
    }
    if (heads.length) traces.push({type: 'scatter3d', mode: 'markers', x: xs(heads), y: ys(heads), z: heads.map(p => Math.min(energyAt(p), cap) + 3 * lift),
      opacity: .65, marker: {size: 3, symbol: 'square', color: live ? '#000' : '#fff', line: {color: '#000', width: .5}}, hoverinfo: 'skip'});
    traces.push({type: 'scatter3d', mode: 'markers+text', x: [c.start[0], c.end[0]], y: [c.start[1], c.end[1]],
      z: [c.start, c.end].map(p => Math.min(energyAt(p), cap) + 2 * lift), text: ['Start', 'End'], textfont: {color: '#000', family: MONO},
      marker: {color: [C.start, C.end], size: 6, symbol: ['circle', 'diamond'], line: {color: '#000', width: 1.5}}, hoverinfo: 'text'});
    rendering = Plotly.react(el, traces, {...baseLayout, uirevision: 'surface3d:' + c.potential, margin: {l: 0, r: 0, t: 0, b: 0},
      scene: {xaxis: {title: {text: 'x (nm)'}, ...AX3}, yaxis: {title: {text: 'y (nm)'}, ...AX3}, zaxis: {title: {text: 'ΔV (kJ/mol)'}, range: [sf.floor, cap + 4 * lift], ...AX3},
        aspectmode: 'manual', aspectratio: {x: 1.15, y: 1.15 * (sf.bounds[3] - sf.bounds[2]) / (sf.bounds[1] - sf.bounds[0]), z: .6},
        camera: {eye: {x: 1.35, y: -1.45, z: 1.1}}}}, plotConfig('surface-3d'));
  }
  const w = activeWalkers(), L = state.live;
  $('surface-caption').textContent = state.probe
    ? 'Probe: press and drag from near Start to near End to draw the initial path. It is joined to both endpoints. Esc cancels.'
    : live
    ? L.mode === 'fit'
      ? `${L.label} · arrivals complete; ${L.alignment === 'dtw' ? 'DTW temporal · ' : ''}${L.method === 'spline' ? 'direct' : 'neural'} fitting · epoch ${L.epoch} / ${L.epochs || c.epochs}${L.loss != null ? ` · loss ${L.loss.toExponential(3)}` : ''}. The bold curve is the current fit.`
      : L.mode === 'propagation'
      ? `${L.label} · ${L.walkers.length} walkers propagating together · ${Math.round(100 * state.propagationT)}%${state.propagationT === 1 ? ` · ensemble complete: ${L.walkers.filter(w => w.arrived).length} target arrivals, ${L.walkers.filter(w => !w.arrived).length} capped` : ''}. Fitting waits for the whole ensemble.`
      : `Live · ${L.label}: computing the ensemble · ${L.sampled ?? L.done.length} walkers sampled`
      + ` · ${L.done.filter(x => x.arrived).length} arrived${state.smoothLive ? ' · smoothed' : ''}`
    : d.preview ? (state.guess ? 'Preview with the drawn initial path (long dashes). The next run starts from it.' : 'Potential preview. Run the protocol to sample walkers, or draw an initial path.')
    : !s ? 'No completed stage is available. Download data contains the saved sampling diagnostics.'
    : `${s.label}: ${w.length === 1 ? `walker ${w[0].walker + 1}` : `${w.length} walkers`}`
      + (state.view === '3d' ? ' · heights above the colour range are capped · drag to rotate' : ' · scroll to zoom, double-click to reset');
  return rendering;
}

/* ---------- smoothing ---------- */
function resample(points, n) {
  const a = [0];
  for (let i = 1; i < points.length; i++) a.push(a[i - 1] + Math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]));
  const total = a.at(-1) || 1; let j = 1;
  return Array.from({length: n}, (_, i) => {
    const t = total * i / (n - 1); while (j < a.length - 1 && a[j] < t) j++;
    const f = (t - a[j - 1]) / Math.max(a[j] - a[j - 1], 1e-20);
    return [0, 1].map(k => points[j - 1][k] + f * (points[j][k] - points[j - 1][k]));
  });
}
function placeholder(id, text) {
  Plotly.react($(id), [], {...baseLayout, xaxis: {visible: false}, yaxis: {visible: false}, margin: {l: 0, r: 0, t: 0, b: 0},
    annotations: [{text, showarrow: false, x: .5, y: .5, xref: 'paper', yref: 'paper', font: {size: 13, color: '#8794a8'}}]}, plotConfig(id));
}
function renderSmoothing() {
  const d = state.data, s = stage();
  const fit = s?.fit;
  $('fit-note').textContent = fit?.rms_nm != null
    ? `${fit.alignment === 'dtw' ? `DTW temporal consensus · smoothing ${fit.smoothness_weight} · ` : ''}Fit RMS error ${fmt(fit.rms_nm, 4)} nm · maximum ${fmt(fit.max_error_nm, 4)} nm · ${fit.epochs} epochs · ${fit.stopping_reason}.${fit.temporal ? ` ${fit.temporal.residence_frames_removed} start-basin residence frames excluded from alignment.` : ''} Error measures agreement with the sampled consensus.`
    : s?.initial_method ? `${s.initial_method}. No ensemble fit has been performed at this discovery stage.` : '';
  if (!d || d.preview || !s) return placeholder('smoothing-plot', 'Run the protocol to see trajectories become a path');
  if (s.check) return placeholder('smoothing-plot', 'The final check samples walkers on the final path; nothing is smoothed');
  if (s.guess) return placeholder('smoothing-plot', 'The initial path was drawn by hand; nothing to smooth');
  const blend = Number($('blend').value) / 100, walkers = activeWalkers(), single = walkers.length === 1, traces = [];
  const all = [];
  traces.push({type: 'contour', x: d.surface.x, y: d.surface.y, z: d.surface.z, showscale: false, hoverinfo: 'skip',
    contours: {coloring: 'none', start: d.surface.floor, end: d.surface.ceiling, size: (d.surface.ceiling - d.surface.floor) / 18}, line: {color: '#d4d4d4', width: .8}});
  for (const w of walkers) {
    all.push(...w.raw);
    traces.push({type: 'scatter', mode: 'lines', x: xs(w.raw), y: ys(w.raw), name: 'Raw trajectory', opacity: single ? .9 : .5,
      line: {color: !w.arrived ? C.capped : w.channel > 0 ? C.other : C.walker, width: single ? 1.4 : 1, dash: !w.arrived ? 'dot' : 'solid'}, hovertemplate: `Walker ${w.walker + 1} (raw)<extra></extra>`});
    if (w.smooth) {
      const raw = resample(w.raw, w.smooth.length);
      const m = w.smooth.map((p, i) => [0, 1].map(k => blend * p[k] + (1 - blend) * raw[i][k]));
      traces.push({type: 'scatter', mode: 'lines', x: xs(m), y: ys(m), name: 'Principal curve', opacity: .95,
        line: {color: w.channel > 0 ? C.other : C.smoothLight, width: single ? 2.4 : 1.5, dash: w.channel > 0 ? 'dash' : 'solid'}, hovertemplate: `Walker ${w.walker + 1} (principal curve)<extra></extra>`});
    }
  }
  if (state.layers.consensus) traces.push({type: 'scatter', mode: 'lines', x: xs(s.path.points), y: ys(s.path.points), name: 'Consensus',
    line: {color: C.consensus, width: 3.4}, hovertemplate: 'Consensus<extra></extra>'});
  // A thin white core makes the thick consensus line read as distinct from the principal curves.
  if (state.layers.consensus) traces.push({type: 'scatter', mode: 'lines', x: xs(s.path.points), y: ys(s.path.points), line: {color: '#fff', width: .9}, hoverinfo: 'skip'});
  all.push(...s.path.points);
  // Frame the data rather than the whole domain, keeping equal axes.
  let [x0, x1, y0, y1] = [Math.min(...xs(all)), Math.max(...xs(all)), Math.min(...ys(all)), Math.max(...ys(all))];
  const pad = .06 * Math.max(x1 - x0, y1 - y0, .2); x0 -= pad; x1 += pad; y0 -= pad; y1 += pad;
  const el = $('smoothing-plot');
  Plotly.react(el, traces, {...baseLayout, uirevision: 'smoothing:' + state.stage + ':' + state.walker,
    margin: centredMargins(el, [x0, x1, y0, y1], {l: 50, r: 16, t: 8, b: 40}),
    xaxis: {...AX, title: {text: '<i>x</i> (nm)', standoff: 4}, range: [x0, x1], gridcolor: GRID, constrain: 'domain'},
    yaxis: {...AX, title: {text: '<i>y</i> (nm)', standoff: 4}, range: [y0, y1], gridcolor: GRID, scaleanchor: 'x', scaleratio: 1, constrain: 'domain'}},
    plotConfig('smoothing'));
}

/* ---------- energy profile ---------- */
function renderEnergy() {
  const d = state.data, s = stage();
  if (!d || d.preview || !s) { $('energy-note').textContent = ''; return placeholder('energy-plot', 'Energy profiles appear after sampling'); }
  const items = [];
  if (state.layers.driving && state.stage > 0 && !s.check) items.push(['Previous path', s.driving, C.driving, 'dash', 2]);
  if (state.layers.reference) refs().forEach((r, i) => items.push([r.label, r, REF_COLORS[i % REF_COLORS.length], REF_DASH[i % 2], 2.6]));
  if (state.layers.zts && d.zts) items.push(['ZTS', d.zts, C.zts, 'dashdot', 2.2]);
  if (state.layers.consensus) items.push([s.check ? 'Final consensus' : s.guess ? 'Drawn initial path' : s.initial_method || 'Consensus path', s.path, C.consensus, 'solid', 3]);
  const traces = items.map(([name, p, color, dash, width]) => ({type: 'scatter', mode: 'lines', x: p.arc, y: p.energy, name,
    line: {color, width, dash}, hovertemplate: `${name}<br>arc %{x:.3f} · ΔV %{y:.2f} kJ/mol<extra></extra>`}));
  const annotations = [];
  for (const [name, p, color] of items.filter(i => ['Consensus path', 'Final consensus', 'Drawn initial path', 'Raw discovery path', 'Temporal discovery path', 'ZTS'].includes(i[0]))) {
    const k = p.energy.indexOf(Math.max(...p.energy));
    traces.push({type: 'scatter', mode: 'markers', x: [p.arc[k]], y: [p.energy[k]], marker: {size: 9, symbol: name === 'ZTS' ? 'square-open' : 'square', color, line: {color: name === 'ZTS' ? '#000' : '#fff', width: 2}},
      showlegend: false, hovertemplate: `${name} barrier %{y:.2f} kJ/mol<extra></extra>`});
    if (name !== 'ZTS') annotations.push({x: p.arc[k], y: p.energy[k], text: `<b>${fmt(p.barrier)}</b> kJ/mol`, showarrow: false, yshift: 15, font: {size: 11, color}});
  }
  Plotly.react($('energy-plot'), traces, {...baseLayout, showlegend: true, uirevision: 'energy',
    legend: {orientation: 'h', x: 0, y: 1.02, yanchor: 'bottom', font: {size: 10.5}},
    margin: {l: 56, r: 16, t: 34, b: 42}, annotations,
    xaxis: {...AX, title: {text: 'normalised arc length', standoff: 4}, range: [0, 1], gridcolor: GRID},
    yaxis: {...AX, title: {text: '<i>V</i> − <i>V</i>(start) (kJ/mol)', standoff: 4}, gridcolor: GRID}}, plotConfig('energy'));
  const last = d.stages.filter(x => !x.check).at(-1);
  $('energy-note').textContent = d.zts
    ? `Final consensus barrier ${fmt(last.path.barrier)} → ZTS ${fmt(d.zts.barrier)} kJ/mol${refs().length ? ` (${refText()})` : ''}. ZTS ${d.zts.converged ? 'met' : 'did not meet'} its image-update tolerance after ${d.zts.iterations} steps.${d.zts.max_perpendicular_gradient != null ? ` Max normal gradient ${fmt(d.zts.max_perpendicular_gradient)} kJ/mol/nm (discrete tangent).` : ''}`
    : 'The relaxed (ZTS) comparison appears when the run finishes.';
}

/* ---------- convergence ---------- */
function renderHistory() {
  const d = state.data;
  if (!d || d.preview || !d.stages.length) return placeholder('history-plot', 'Convergence appears after the first consensus');
  const st = d.stages.map((s, i) => ({s, i})).filter(o => !o.s.check);
  const it = st.slice(1);
  const traces = [
    {type: 'scatter', mode: 'lines+markers', x: it.map(o => o.i), y: it.map(o => o.s.displacement), xaxis: 'x', yaxis: 'y',
      line: {color: '#000', width: 1.5}, marker: {size: 7, symbol: 'square', color: '#000'}, customdata: it.map(o => o.i), hovertemplate: 'Iteration %{x}<br>max update %{y:.4f} nm<extra></extra>'},
    {type: 'scatter', mode: 'lines+markers', x: st.map(o => o.i), y: st.map(o => o.s.path.barrier), xaxis: 'x2', yaxis: 'y2',
      line: {color: '#000', width: 1.5}, marker: {size: 7, symbol: 'circle-open', color: '#000', line: {width: 1.8}}, customdata: st.map(o => o.i), hovertemplate: '%{text}<br>barrier %{y:.2f} kJ/mol<extra></extra>',
      text: st.map(o => o.s.label)}];
  const shapes = [], annotations = [], N = st.length - 1;
  const hline = (y, color, dash, label, right) => {
    shapes.push({type: 'line', xref: 'x2 domain', x0: 0, x1: 1, yref: 'y2', y0: y, y1: y, line: {color, width: 1.5, dash}});
    annotations.push({xref: 'x2 domain', x: right ? 1 : .2, yref: 'y2', y, text: label, showarrow: false, xanchor: right ? 'right' : 'left',
      yanchor: right ? 'bottom' : 'top', font: {size: 10.5, color}});
  };
  if (d.zts) hline(d.zts.barrier, C.zts, 'dash', `ZTS ${fmt(d.zts.barrier)}`, false);
  refs().forEach((r, i) => hline(r.barrier, REF_COLORS[i % REF_COLORS.length], REF_DASH[i % 2], refText({surface: {references: [r]}}), true));
  const sel = stage();
  if (sel && !sel.check) for (const [xr, yr] of [['x', 'y domain'], ['x2', 'y2 domain']])
    shapes.push({type: 'rect', xref: xr, yref: yr, x0: state.stage - .4, x1: state.stage + .4, y0: 0, y1: 1, fillcolor: 'rgba(0,0,0,.08)', line: {width: 0}, layer: 'below'});
  const first = st[0]?.s.guess ? 'G' : 'D';
  const ticks = {...AX, tickvals: st.map(o => o.i), ticktext: st.map(o => o.i === 0 ? first : String(o.i)), range: [-.5, N + .5], gridcolor: GRID};
  Plotly.react($('history-plot'), traces, {...baseLayout, uirevision: 'history', shapes, annotations, margin: {l: 64, r: 18, t: 10, b: 40},
    xaxis: {...ticks, tickvals: ticks.tickvals.slice(1), ticktext: ticks.ticktext.slice(1), range: [.5, N + .5], domain: [0, .46], title: {text: 'iteration', standoff: 4}},
    yaxis: {...AX, title: {text: 'max node update (nm)', standoff: 4}, rangemode: 'tozero', gridcolor: GRID},
    xaxis2: {...ticks, domain: [.56, 1], title: {text: first === 'G' ? 'stage (G = drawn guess)' : 'stage (D = discovery)', standoff: 4}},
    yaxis2: {...AX, title: {text: 'barrier (kJ/mol)', standoff: 4}, gridcolor: GRID, anchor: 'x2'}}, plotConfig('convergence'));
}

/* ---------- orchestration ---------- */
function renderStage() { syncPropagationAnimation(); renderTimeline(); renderMetrics(); renderLayers(); renderWalkerList(); renderSurface(); renderSmoothing(); renderEnergy(); renderHistory(); }
function bindData(data, {keepStage = false} = {}) {
  if (data.config.protocol === 'surface' && data.stages[0]?.label === 'Discovery' && !data.stages[0].fit)
    data.stages[0].initial_method ??= 'Raw discovery path';
  state.data = data;
  const n = data.stages.length;
  state.stage = keepStage ? Math.min(state.stage, Math.max(0, n - 1)) : Math.max(0, data.stages.findLastIndex(s => !s.check));
  if (state.stage < 0) state.stage = 0;
  state.walker = 'all'; state.t = 1; syncTime();
  setHeader(); renderStage(); renderGuessBox();
}
function selectStage(i) {
  if (!state.data) return;
  const n = state.data.stages.length;
  if (i === n && state.job && state.live) { if (!state.followLive) { stopPlayback(); state.followLive = true; state.t = 1; syncTime(); renderStage(); } return; }
  if (i < 0 || i >= n || (i === state.stage && !liveView())) return;
  stopPlayback(); state.followLive = false; state.stage = i; state.t = 1; syncTime();
  if (state.walker !== 'all' && !stage().walkers[state.walker]) state.walker = 'all';
  renderStage();
}
function syncTime() { $('time').value = Math.round(state.t * 1000); $('time-label').textContent = Math.round(state.t * 100) + '%'; }
function stopPlayback() { if (state.anim) cancelAnimationFrame(state.anim); state.anim = null; $('play').textContent = '▶'; $('play').setAttribute('aria-label', 'Play walker progress'); }
function play() {
  if (state.anim) return stopPlayback();
  if (!stage()?.walkers.length) return;
  if (liveView()) { state.followLive = false; renderStage(); }
  if (state.t >= 1) state.t = 0;
  state.layers.walkers = true; renderLayers();
  $('play').textContent = '❚❚'; $('play').setAttribute('aria-label', 'Pause');
  const duration = 6000; let last = performance.now(), pending = false;
  const step = now => {
    state.t = Math.min(1, state.t + (now - last) / duration); last = now; syncTime();
    if (!pending) { pending = true; renderSurface(); pending = false; }
    state.anim = state.t < 1 ? requestAnimationFrame(step) : (stopPlayback(), null);
  };
  state.anim = requestAnimationFrame(step);
}
// `target`: a URL, or the id of a saved run, exported as one JSON file when clicked.
function setDownload(target, label, filename, run = null) {
  const a = $('download-run'); a.textContent = label; a.classList.remove('disabled');
  a.href = target || '#'; a.download = filename;
  a.onclick = run === null ? null : async e => {
    e.preventDefault();
    try {
      const url = URL.createObjectURL(await backend.exportRun(run)), link = document.createElement('a');
      link.href = url; link.download = filename; link.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (err) { showError(err); }
  };
}
const runFile = id => `pathgennie-run-${id}.json`;
function setBusy(busy) {
  document.body.classList.toggle('busy', busy);
  $('run').disabled = busy; $('stop').disabled = !busy || state.starting;
  for (const el of document.querySelectorAll('#config-form input, #config-form select, #quick, #reference, #saved, #probe, #guess button')) el.disabled = busy;
  if (busy) setProbe(false);
  if (!busy) updateCvNote();
}

/* ---------- probe: draw the initial path on the surface ---------- */
function guessBarrier() {
  // Highest ΔV on the energy grid along the drawn path (an estimate; the run reports the exact one).
  const c = state.data?.config; if (!c || !state.guess || !state.data.surface) return null;
  return Math.max(...resample([c.start, ...state.guess, c.end], 200).map(energyAt));
}
function renderGuessBox() {
  const box = $('guess'); if (!box) return;
  const g = state.guess, busy = document.body.classList.contains('busy');
  box.classList.toggle('empty', !g);
  box.innerHTML = g
    ? `<b>Initial path · drawn</b>${g.length} points, max ΔV ≈ ${fmt(guessBarrier(), 1)} kJ/mol on the grid. The next run starts from it; discovery is skipped.<br>`
      + `<button type="button" id="guess-redraw">Redraw</button> <button type="button" id="guess-clear">Clear</button>`
    : `<b>Initial path · discovery</b>Found by discovery walkers. Or draw one: <button type="button" id="guess-redraw">✎ Draw on the surface</button>`;
  $('guess-redraw').onclick = () => setProbe(true);
  if ($('guess-clear')) $('guess-clear').onclick = () => { state.guess = null; renderGuessBox(); updateEstimate(); renderSurface(); };
  for (const b of box.querySelectorAll('button')) b.disabled = busy;
}
async function setProbe(on) {
  if (on && (state.job || state.starting || !state.catalog)) return;
  state.probe = on; state.draft = null;
  $('probe').classList.toggle('on', on); $('probe').textContent = on ? '✎ Drawing… (Esc)' : '✎ Draw initial path';
  $('surface-plot').classList.toggle('drawing', on);
  document.body.classList.toggle('drawing', on); window.getSelection()?.removeAllRanges();
  if (on) {
    stopPlayback();
    if (state.view !== '2d') $('view-2d').click();
    // Endpoints and other form settings may have changed since the last preview.
    try { await preview(); await refreshRuns(); }
    catch (e) { await setProbe(false); showError(e); return; }
  }
  renderSurface();
}
function probePoint(ev) {
  const el = $('surface-plot'), fl = el._fullLayout, xa = fl?.xaxis, ya = fl?.yaxis;
  if (!xa || !ya) return null;
  const r = el.getBoundingClientRect(), b = state.data.surface.bounds;
  const x = xa.p2l(ev.clientX - r.left - xa._offset), y = ya.p2l(ev.clientY - r.top - ya._offset);
  return x >= b[0] && x <= b[1] && y >= b[2] && y <= b[3] ? [x, y] : null;
}
function bindProbe() {
  const el = $('surface-plot'); let frame = 0;
  const redraw = () => { if (!frame) frame = requestAnimationFrame(() => { frame = 0; renderSurface(); }); };
  el.addEventListener('pointerdown', e => {
    if (!state.probe || e.button !== 0) return;
    const p = probePoint(e); if (!p) return;
    e.preventDefault(); e.stopPropagation(); el.setPointerCapture(e.pointerId);
    state.draft = [p]; redraw();
  }, true);
  el.addEventListener('pointermove', e => {
    if (!state.draft) return;
    e.preventDefault(); e.stopPropagation();
    const p = probePoint(e), q = state.draft.at(-1);
    if (p && Math.hypot(p[0] - q[0], p[1] - q[1]) > .006) { state.draft.push(p); redraw(); }
  }, true);
  const finish = e => {
    if (!state.draft) return;
    e.stopPropagation();
    const d = state.draft; state.draft = null;
    if (d.length >= 4) {
      // Light smoothing of the hand stroke, then at most 120 points (the run resamples it to the path nodes).
      const sm = smoothTrail(d);
      state.guess = sm.filter((_, i) => i % Math.ceil(sm.length / 120) === 0 || i === sm.length - 1).map(q => q.map(v => +v.toFixed(4)));
    }
    setProbe(false); renderGuessBox(); updateEstimate();
  };
  el.addEventListener('pointerup', finish, true);
  el.addEventListener('pointercancel', e => {
    if (!state.draft) return;
    e.stopPropagation();
    setProbe(false);
  }, true);
}

async function loadDemo() {
  clearError(); stopPlayback();
  const d = await backend.demo();
  state.source = 'demo'; $('saved').value = 'demo';
  // The recorded run used 512 hidden units; a new run from this form uses the preset's (too slow otherwise).
  setForm({...d.config, hidden_dim: state.catalog.defaults[d.config.potential][d.config.preset || 'quick'].hidden_dim});
  bindData(d); setDownload('demo.json', 'Download data', 'pathgennie-reference-run.json');
}
async function loadRun(id) {
  clearError(); stopPlayback();
  const status = await backend.job(id); const d = await backend.jobData(id);
  if (!d) throw Error(`Run ${id.slice(0, 6)} has no completed stage to show (${status.status}${status.error ? ': ' + status.error : ''}).`);
  state.source = id; $('saved').value = id;
  d.name = d.name || `${potentialName(d.config.potential)} run`;
  setForm(d.config); bindData(d); setDownload(null, 'Download data', runFile(id), id);
  if (status.status !== 'complete') showError(`This run is ${status.status}${status.error ? ': ' + status.error : ''}. Completed stages are shown.`);
}
async function preview(c = collect()) {
  if (state.job) return;
  clearError(); stopPlayback();
  const sf = await backend.surface(c);
  state.source = 'preview';
  bindData({config: c, surface: sf, stages: [], zts: null, preview: true});
  $('download-run').classList.add('disabled');
}
async function refreshRuns() {
  const runs = await backend.runs(), sel = $('saved');
  sel.replaceChildren();
  if (state.catalog.demo) { const g = document.createElement('optgroup'); g.label = 'Recorded'; g.append(new Option('Reference run · Müller–Brown · 10 iterations', 'demo')); sel.append(g); }
  if (runs.length) {
    const g = document.createElement('optgroup'); g.label = 'Your runs';
    for (const r of runs) g.append(new Option(`${potentialName(r.potential)} · ${state.catalog.presets[r.preset] || ''} · ${r.status} · ${r.id.slice(0, 6)}`, r.id));
    sel.append(g);
  }
  if (state.source === 'preview') sel.append(new Option('Preview (not sampled)', 'preview'));
  sel.value = state.source;
  return runs;
}
function progressOf(st, c) {
  const D = c.initial_path ? 0 : c.discovery_walkers, W = c.walkers, total = D + W * (c.iterations + 1);
  let done = 0;
  if (st.phase === 'discovery') done = st.walker || 0;
  else if (st.phase === 'smoothing') done = D;
  else if (st.phase === 'sampling') done = D + (st.iteration || 0) * W + (st.walker || 0);
  else if (st.phase === 'consensus') done = st.fit_label === 'Discovery' ? D : D + ((st.iteration || 1) - 1) * W + W;
  else if (['relaxation', 'complete'].includes(st.phase)) done = total;
  return Math.min(1, done / total);
}
async function pollLive() {
  if (!state.job || state.livePolling) return;
  state.livePolling = true;
  try {
    const id = state.job, L = await backend.jobLive(id);
    if (state.job !== id) return;
    const changed = (L?.seq ?? -1) !== (state.live?.seq ?? -1) || L?.label !== state.live?.label || L?.mode !== state.live?.mode || L?.token !== state.live?.token;
    const modeChanged = L?.mode !== state.live?.mode;
    const appeared = !!L !== !!state.live;
    state.live = L;
    syncPropagationAnimation();
    if (appeared || modeChanged) { renderTimeline(); renderLayers(); }
    else if (changed && L && L.current === null) renderTimeline();   // a walker finished: update the chip count
    if (changed && (liveView() || appeared)) renderSurface();
  } catch (e) { /* the status poll reports errors */ } finally { state.livePolling = false; }
}
function startPolling() {
  clearInterval(state.timer); clearInterval(state.liveTimer);
  state.followLive = true;
  state.timer = setInterval(poll, 1500);
  state.liveTimer = setInterval(pollLive, 400);
  pollLive();
}
function stopPolling() {
  clearInterval(state.timer); clearInterval(state.liveTimer); state.timer = state.liveTimer = null; state.live = null;
  stopPropagationAnimation(); state.propagationToken = null;
}
const PHASE = {starting: 'Starting', setup: 'Setting up the dynamics', discovery: 'Discovery: walkers seek the end point',
  smoothing: 'Smoothing discovery trajectories', sampling: 'Sampling walkers along the path CV', consensus: 'Fitting the neural consensus',
  relaxation: 'Relaxing the final path (ZTS)', complete: 'Complete', cancelled: 'Cancelled', interrupted: 'Interrupted'};
async function poll() {
  if (!state.job || state.polling) return;
  state.polling = true;
  try {
    const id = state.job, st = await backend.job(id), c = st.config;
    const d = await backend.jobData(id);
    if (state.job !== id) return;
    if (d && (d.stages.length !== state.lastStages || st.status !== 'running')) {
      const follow = !state.data || state.data.preview || state.stage >= state.data.stages.length - 1 || state.data.stages[state.stage]?.check;
      state.lastStages = d.stages.length; bindData(d, {keepStage: !follow});
    }
    state.liveTotal = st.walkers || c.walkers;
    const ens = st.phase === 'discovery' ? 'discovery' : st.iteration === 0 ? 'first CV ensemble' : `iteration ${st.iteration} of ${c.iterations}`;
    $('live').hidden = st.status !== 'running';
    $('live-title').textContent = PHASE[st.phase] || st.phase;
    $('live-detail').textContent = `${ens} · walker ${st.walker || 0} / ${st.walkers || c.walkers} · ${Math.round(st.elapsed || 0)} s`;
    if (st.phase === 'consensus') {
      $('live-title').textContent = c.consensus_fit === 'spline' ? 'Fitting the direct consensus' : 'Fitting the neural consensus';
      $('live-detail').textContent = `${st.fit_label} · epoch ${st.epoch || 0} / ${st.epochs || c.epochs}${st.loss != null ? ` · loss ${st.loss.toExponential(3)}` : ''} · ${Math.round(st.elapsed || 0)} s`;
    }
    $('progress-bar').style.width = (100 * progressOf(st, c)).toFixed(1) + '%';
    if (st.storage_error) showError(st.storage_error);
    if (st.status !== 'running') {
      stopPolling(); state.job = null;
      state.source = id; await refreshRuns();
      setHeader(); setDownload(null, 'Download data', runFile(id), id);
      if (st.error) showError([st.error, st.storage_error].filter(Boolean).join(' '));
      setBusy(false); renderStage();
    }
  } catch (e) { showError(e); } finally { state.polling = false; }
}
async function startRun(event) {
  event.preventDefault();
  if (state.job || state.starting) return;
  if (!$('config-form').reportValidity()) return;
  clearError(); stopPlayback();
  state.starting = true;
  try {
    if ($('new-seed').checked) document.querySelector('[name=seed]').value = Math.floor(Math.random() * 2 ** 30);
    const c = collect();
    setBusy(true);
    await preview(c);
    const result = await backend.startJob(c);
    state.starting = false;
    state.config = c; state.job = result.id; state.lastStages = -1; state.source = result.id;
    setBusy(true); setHeader(); $('live').hidden = false; $('progress-bar').style.width = '0';
    await poll(); if (state.job) startPolling();
  } catch (e) { showError(e); }
  finally { state.starting = false; if (!state.job) setBusy(false); }
}
function togglePresent() {
  const on = document.body.classList.toggle('present');
  $('present').classList.toggle('on', on); $('present').textContent = on ? 'Exit' : 'Present';
  requestAnimationFrame(() => { renderSurface(); renderSmoothing(); for (const id of ['energy-plot', 'history-plot']) Plotly.Plots.resize($(id)); });
}

async function init() {
  state.catalog = await backend.catalog();
  setForm(state.catalog.defaults.muller_brown.quick);
  await preview();
  await refreshRuns();

  $('config-form').addEventListener('submit', startRun);
  $('config-form').addEventListener('input', () => { updateEstimate(); updateCvNote(); });
  $('potential').onchange = async () => { setForm(state.catalog.defaults[$('potential').value][state.config.preset]); try { await preview(); await refreshRuns(); } catch (e) { showError(e); } };
  for (const p of ['quick', 'reference']) $(p).onclick = async () => {
    const current = collect();
    setForm({...state.catalog.protocol_defaults[$('potential').value][$('protocol').value][p], initial_path: state.guess,
      alignment: current.alignment, dtw_window: current.dtw_window, dtw_iterations: current.dtw_iterations,
      dtw_trim_radius_nm: current.dtw_trim_radius_nm, dtw_smoothness: current.dtw_smoothness});
    try { await preview(); await refreshRuns(); } catch (e) { showError(e); } };
  $('protocol').onchange = async () => {
    try {
      const protocol = $('protocol').value;
      setForm(backend.switchProtocol({...collect(), protocol: state.config.protocol}, protocol));
      await preview(); await refreshRuns();
    } catch (e) { showError(e); }
  };
  $('probe').onclick = () => setProbe(!state.probe);
  bindProbe();
  let previewTimer;
  for (const name of ['energy_scale', 'tilt_x', 'tilt_y']) document.querySelector(`[name=${name}]`).addEventListener('change', () => {
    clearTimeout(previewTimer); previewTimer = setTimeout(() => preview().then(refreshRuns).catch(showError), 300); });
  $('saved').onchange = async () => { try { const v = $('saved').value; if (v === 'demo') await loadDemo(); else if (v !== 'preview') await loadRun(v); await refreshRuns(); } catch (e) { showError(e); } };
  for (const v of ['2d', '3d']) $('view-' + v).onclick = () => {
    state.view = v; for (const w of ['2d', '3d']) { $('view-' + w).classList.toggle('active', w === v); $('view-' + w).setAttribute('aria-pressed', String(w === v)); }
    renderSurface(); };
  $('view-2d').classList.add('active');
  $('time').oninput = () => { stopPlayback(); if (liveView()) { state.followLive = false; renderStage(); } state.t = Number($('time').value) / 1000; syncTime(); renderSurface(); };
  $('play').onclick = play;
  $('blend').oninput = renderSmoothing;
  $('stop').onclick = async () => { try { await backend.cancel(state.job); await poll(); } catch (e) { showError(e); } };
  $('present').onclick = togglePresent;
  $('download-config').onclick = () => {
    const blob = new Blob([JSON.stringify(collect(), null, 2)], {type: 'application/json'}), url = URL.createObjectURL(blob);
    const a = document.createElement('a'); a.href = url; a.download = `pathgennie-${state.config.potential}-${state.config.preset}.json`; a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000); };
  $('history-plot').on('plotly_click', e => { const p = e.points?.[0]; if (p && p.customdata != null) selectStage(p.customdata); });
  document.addEventListener('keydown', e => {
    if (e.target.closest('input, select, textarea') || e.metaKey || e.ctrlKey || e.altKey) return;
    const at = liveView() ? state.data.stages.length : state.stage;
    if (e.key === 'ArrowRight') { selectStage(at + 1); e.preventDefault(); }
    else if (e.key === 'ArrowLeft') { selectStage(at - 1); e.preventDefault(); }
    else if (e.key === ' ' && !e.target.closest('button')) { play(); e.preventDefault(); }
    else if (e.key === 'p' || e.key === 'P') togglePresent();
    else if (e.key === 'Escape' && state.probe) setProbe(false);
    else if (e.key === 'Escape' && document.body.classList.contains('present')) togglePresent();
    else if ((e.key === 'd' || e.key === 'D') && !state.job) setProbe(!state.probe);
  });
  let resizeTimer;
  window.addEventListener('resize', () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(() => { renderSurface(); renderSmoothing(); }, 120); });
}
// A run lives in this page's worker: leaving the page stops it (its completed stages stay saved).
window.addEventListener('beforeunload', e => { if (state.job) e.preventDefault(); });
window.addEventListener('pagehide', () => { stopPolling(); stopPlayback(); backend.shutdown(); });
window.addEventListener('pageshow', e => { if (e.persisted && state.job) { startPolling(); poll(); } });
window.addEventListener('DOMContentLoaded', () => init().catch(showError));
