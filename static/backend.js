// Everything the page used to ask the Python server for, done in the browser: the catalog and
// surface previews from lib/model.js, runs in a Web Worker, run records in IndexedDB.
import {catalog as modelCatalog, surface as modelSurface, validate} from './lib/model.js';

const DB_NAME = 'pathgennie-protocol-explorer', HEARTBEAT_MS = 2000;
// Runs and their (large) payloads live in separate stores so that listing runs stays cheap.
let dbPromise = null;
const memory = {runs: new Map(), payloads: new Map()};   // used where IndexedDB is unavailable

function openDb() {
  if (!dbPromise) dbPromise = new Promise(resolve => {
    let request;
    try { request = indexedDB.open(DB_NAME, 1); } catch { return resolve(null); }
    request.onupgradeneeded = () => {
      request.result.createObjectStore('runs', {keyPath: 'id'});
      request.result.createObjectStore('payloads', {keyPath: 'id'});
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => resolve(null);
  });
  return dbPromise;
}
async function tx(store, mode, fn) {
  const db = await openDb();
  if (!db) return fn(null, memory[store]);
  return new Promise((resolve, reject) => {
    const t = db.transaction(store, mode), request = fn(t.objectStore(store));
    t.oncomplete = () => resolve(request?.result);
    t.onerror = () => reject(t.error);
  });
}
const put = (store, value) => tx(store, 'readwrite', (s, m) => m ? m.set(value.id, structuredClone(value)) : s.put(value));
const get = (store, id) => tx(store, 'readonly', (s, m) => m ? m.get(id) : s.get(id));
const getAll = store => tx(store, 'readonly', (s, m) => m ? [...m.values()] : s.getAll());

/* ---------------------------------------------------------------- catalog, demo, preview */

export async function catalog() {
  const c = modelCatalog();
  c.demo = await fetch('demo.json', {method: 'HEAD'}).then(r => r.ok, () => false);
  return c;
}
export async function demo() {
  const r = await fetch('demo.json');
  if (!r.ok) throw Error(`Could not load the recorded run (${r.status})`);
  return r.json();
}
/** Energy surface and reference MEPs of a configuration (validated). */
export async function surface(config) { return modelSurface(validate(config)); }

/* ---------------------------------------------------------------- runs */

// The run going on in this page: its id, worker, latest live feed and status.
const active = {id: null, worker: null, live: null, record: null, heartbeat: null, writes: Promise.resolve()};

/** Saved runs, newest first. A run left 'running' by a closed page is shown as interrupted. */
export async function runs() {
  const list = (await getAll('runs')).sort((a, b) => b.updated - a.updated);
  for (const r of list) if (r.status === 'running' && r.id !== active.id && Date.now() - (r.heartbeat || 0) > 3 * HEARTBEAT_MS) {
    Object.assign(r, {status: 'interrupted', phase: 'interrupted'});
    await put('runs', r);
  }
  return list.filter(r => r.config?.potential in modelCatalog().potentials)
    .map(({id, status, phase, iteration, walker, walkers, elapsed, error, config}) =>
      ({id, potential: config.potential, preset: config.preset, status, phase, iteration, walker, walkers, elapsed, error}));
}

/** Status of a run, with its configuration. */
export async function job(id) {
  if (id === active.id && active.record) return structuredClone(active.record);
  const r = await get('runs', id);
  if (!r) throw Error('Run not found');
  return r;
}
export async function jobData(id) { return (await get('payloads', id))?.data ?? null; }
/** The ensemble being sampled, or null between ensembles and after the run. */
export async function jobLive(id) { return id === active.id ? active.live : null; }

function queue(fn) { active.writes = active.writes.then(fn).catch(e => console.error(e)); return active.writes; }

export async function startJob(rawConfig) {
  const config = validate(rawConfig);
  if (active.worker) throw Error('A run is already active. Stop it before starting another.');
  const id = Array.from(crypto.getRandomValues(new Uint8Array(6)), b => b.toString(16).padStart(2, '0')).join('');
  const record = {id, config, status: 'running', phase: 'starting', iteration: 0, walker: 0, elapsed: 0,
    created: Date.now(), updated: Date.now(), heartbeat: Date.now()};
  await put('runs', record);
  const worker = new Worker(new URL('./worker.js', import.meta.url), {type: 'module'});
  Object.assign(active, {id, worker, live: null, record, log: []});
  active.heartbeat = setInterval(() => { record.heartbeat = Date.now(); queue(() => put('runs', record)); }, HEARTBEAT_MS);
  const finish = () => { clearInterval(active.heartbeat); active.worker?.terminate(); Object.assign(active, {worker: null, live: null}); };
  worker.onmessage = ({data: m}) => {
    if (record.status !== 'running') return;   // stopped: late messages change nothing
    if (m.type === 'status') {
      Object.assign(record, m.status, {updated: Date.now()});
      queue(() => put('runs', record));
      if (m.status.status !== 'running') finish();
    } else if (m.type === 'save') {
      queue(() => put('payloads', {id, data: m.data, arrays: m.arrays}));
    } else if (m.type === 'live') {
      active.live = m.live;
    } else if (m.type === 'log') {
      active.log.push(m.text);
    } else if (m.type === 'failed') {
      Object.assign(record, {status: 'failed', error: m.error, updated: Date.now()});
      queue(async () => {
        if (m.arrays) { const p = await get('payloads', id); await put('payloads', {id, data: p?.data ?? null, arrays: m.arrays}); }
        await put('runs', record);
      });
      finish();
    }
  };
  worker.onerror = e => {
    e.preventDefault?.();
    Object.assign(record, {status: 'failed', error: e.message || 'The worker stopped unexpectedly.', updated: Date.now()});
    queue(() => put('runs', record));
    finish();
  };
  worker.postMessage({config});
  return {id};
}

/** Stop the active run; completed stages stay. */
export async function cancel(id) {
  if (id !== active.id || !active.worker) return {status: 'not running'};
  clearInterval(active.heartbeat);
  active.worker.terminate();
  Object.assign(active.record, {status: 'cancelled', phase: 'cancelled', updated: Date.now()});
  Object.assign(active, {worker: null, live: null});
  await queue(() => put('runs', active.record));
  return {status: 'cancelled'};
}

/** The whole run as one JSON file: status, configuration, page data and full-resolution arrays. */
export async function exportRun(id) {
  await active.writes;
  const [record, payload] = await Promise.all([get('runs', id), get('payloads', id)]);
  if (!record) throw Error('Run not found');
  const value = {format: 'pathgennie-protocol-explorer run', version: 1, id, status: record, config: record.config,
    data: payload?.data ?? null, arrays: payload?.arrays ?? null, log: id === active.id ? active.log : undefined};
  return new Blob([JSON.stringify(value)], {type: 'application/json'});
}

/** Stop a run in progress when the page goes away; it is then listed as interrupted. */
export function shutdown() {
  if (!active.worker) return;
  active.worker.terminate(); clearInterval(active.heartbeat);
  Object.assign(active.record, {status: 'interrupted', phase: 'interrupted', updated: Date.now()});
  put('runs', active.record);
}
