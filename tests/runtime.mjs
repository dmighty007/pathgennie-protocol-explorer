// Command-line and browser-backend regressions. Run with: node --test tests/runtime.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {mkdtempSync, readFileSync, writeFileSync, rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {runInNewContext} from 'node:vm';
import {defaults, runProtocol, runProtocolAsync} from '../static/lib/model.js';

const root = fileURLToPath(new URL('../', import.meta.url));
const cli = join(root, 'cli.js');
const config = {...defaults('three_hole'), consensus_fit: 'spline', iterations: 1, walkers: 3,
  discovery_walkers: 2, min_arrivals: 3, nodes: 64, principal_images: 64, max_cycle: 50, zts_iterations: 20};

test('browser computation waits for each displayed walker before starting the fit', async () => {
  const settings = {...config, min_arrivals: 2, max_cycle: 1000};
  let resume, ready = 0, acknowledged = 0, saved;
  const statuses = [];
  const result = runProtocolAsync(settings, {
    save: (data, arrays) => { saved = structuredClone(arrays); },
    status: status => {
      statuses.push(status);
      if (status.phase === 'consensus') assert.ok(acknowledged >= (status.iteration === 0 ? 2 : 5));
    },
    walker: async ({report, trajectory}) => {
      ready++;
      assert.equal(trajectory.length, report.cycles + 1);
      if (ready === 1) await new Promise(resolve => { resume = resolve; });
      acknowledged++;
    },
  });
  await new Promise(resolve => setTimeout(resolve, 20));
  assert.equal(ready, 1, 'the next walker must wait for the displayed arrival');
  assert.ok(!statuses.some(status => status.phase === 'consensus'));
  assert.equal(saved.ensembles.discovery.reports.length, 1, 'the waiting walker must be checkpointed');
  resume();
  const computed = await result;
  assert.equal(acknowledged, 8);
  assert.equal(computed.data.stages.length, 3);
  const batch = runProtocol(settings);
  assert.deepEqual(computed.arrays.iterations.map(value => value.path), batch.arrays.iterations.map(value => value.path));
});

test('a whole ensemble can animate together and must be acknowledged before fitting', async () => {
  const settings = {...config, min_arrivals: 2, max_cycle: 1000};
  let resume, ready = 0, acknowledged = 0, saved;
  const labels = [], statuses = [];
  const result = runProtocolAsync(settings, {
    save: (data, arrays) => { saved = structuredClone(arrays); },
    status: status => {
      statuses.push(status);
      if (status.phase === 'consensus') assert.ok(acknowledged >= (status.iteration === 0 ? 1 : 2));
    },
    ensemble: async ({label, reports, trajectories}) => {
      ready++; labels.push(label);
      assert.equal(reports.length, label === 'Discovery' ? 2 : 3);
      assert.equal(trajectories.length, reports.length);
      reports.forEach((report, i) => assert.equal(trajectories[i].length, report.cycles + 1));
      if (ready === 1) await new Promise(resolve => { resume = resolve; });
      acknowledged++;
    },
  });
  await new Promise(resolve => setTimeout(resolve, 20));
  assert.equal(ready, 1);
  assert.equal(saved.ensembles.discovery.reports.length, 2);
  assert.ok(!statuses.some(status => status.phase === 'consensus'));
  resume();
  const computed = await result;
  assert.deepEqual(labels, ['Discovery', 'Iteration 1', 'Final check']);
  const batch = runProtocol(settings);
  assert.deepEqual(computed.arrays.iterations.map(value => value.path), batch.arrays.iterations.map(value => value.path));
});

for (const [command, prefix] of [[process.execPath, []], ['gjs', ['-m']]]) {
  test(`${command}: arguments and failed-run export`, t => {
    if (spawnSync(command, ['--version']).error?.code === 'ENOENT') return t.skip('runtime unavailable');
    const dir = mkdtempSync(join(tmpdir(), 'protocol-cli-'));
    const run = args => spawnSync(command, [...prefix, cli, ...args], {cwd: dir, encoding: 'utf8'});
    try {
      assert.equal(run(['--help']).status, 0);
      for (const args of [[], ['config.json', '--out'], ['config.json', '--unknown'],
        ['config.json', '--out', '--help'], ['config.json', '--out', 'a', '--out', 'b']]) {
        assert.equal(run(args).status, 2, JSON.stringify(args));
      }
      writeFileSync(join(dir, 'config.json'), JSON.stringify(config));
      for (const args of [['config.json'], ['config.json', '--out', 'explicit.json']]) {
        const result = run(args);
        assert.equal(result.status, 1, result.stdout + result.stderr);
        const output = JSON.parse(readFileSync(join(dir, args.at(-1) === 'explicit.json'
          ? 'explicit.json' : 'run-three_hole-42.json'), 'utf8'));
        assert.equal(output.status.status, 'failed');
        assert.ok(output.arrays.ensembles.first_ensemble.reports.length);
      }
      writeFileSync(join(dir, 'config.json'), JSON.stringify({...config, max_cycle: 1000, min_arrivals: 2}));
      const success = run(['config.json']);
      assert.equal(success.status, 0, success.stdout + success.stderr);
      assert.match(success.stdout, /Done: 1 iterations/);
    } finally { rmSync(dir, {recursive: true, force: true}); }
  });
}

test('launcher rejects invalid ports cleanly', () => {
  for (const args of [['--port'], ['--port', '0'], ['--port', '65536'], ['--port', 'abc'], ['--port', '-1']]) {
    const result = spawnSync('bash', [join(root, 'run.sh'), ...args], {encoding: 'utf8'});
    assert.equal(result.status, 2);
    assert.match(result.stderr, /--port requires an integer/);
  }
});

test('an aborted storage transaction rejects instead of leaving a pending request', async () => {
  const original = globalThis.indexedDB;
  globalThis.indexedDB = {open() {
    const request = {result: {transaction() {
      const transaction = {objectStore: () => ({get: () => ({})})};
      queueMicrotask(() => transaction.onabort());
      return transaction;
    }}};
    queueMicrotask(() => request.onsuccess());
    return request;
  }};
  let timeout;
  try {
    const backend = await import('../static/backend.js?abort-test');
    await assert.rejects(Promise.race([backend.job('missing'), new Promise((_, reject) => {
      timeout = setTimeout(() => reject(Error('request never settled')), 500);
    })]), /Storage transaction aborted/);
  } finally {
    clearTimeout(timeout);
    globalThis.indexedDB = original;
  }
});

test('storage failures are reported and the current run remains downloadable', async () => {
  const originalDb = globalThis.indexedDB, originalWorker = globalThis.Worker, originalError = console.error;
  const stores = {runs: new Map(), payloads: new Map()};
  let worker;
  globalThis.Worker = class {
    constructor() { worker = this; }
    postMessage() {}
    terminate() {}
  };
  globalThis.indexedDB = {open() {
    const request = {result: {transaction(store, mode) {
      const transaction = {objectStore: () => ({
        put: value => { if (store !== 'payloads') stores[store].set(value.id, structuredClone(value)); return {}; },
        get: id => ({result: stores[store].get(id)}),
      })};
      queueMicrotask(() => {
        if (store === 'payloads' && mode === 'readwrite') {
          transaction.error = Error('quota exceeded');
          transaction.onabort();
        } else transaction.oncomplete();
      });
      return transaction;
    }}};
    queueMicrotask(() => request.onsuccess());
    return request;
  }};
  console.error = () => {};
  try {
    const backend = await import('../static/backend.js?quota-test');
    const {id} = await backend.startJob(config);
    worker.onmessage({data: {type: 'save', data: {stages: [], zts: {barrier: 2}}, arrays: {zts: [[0, 0], [1, 1]]}}});
    worker.onmessage({data: {type: 'status', status: {status: 'complete', phase: 'complete'}}});
    const record = await backend.job(id);
    assert.equal(record.status, 'complete');
    assert.match(record.storage_error, /quota exceeded/);
    assert.equal((await backend.jobData(id)).zts.barrier, 2);
    const exported = JSON.parse(await (await backend.exportRun(id)).text());
    assert.equal(exported.data.zts.barrier, 2);
    assert.equal(exported.arrays.zts.length, 2);
    assert.match(exported.status.storage_error, /quota exceeded/);
  } finally {
    globalThis.indexedDB = originalDb;
    globalThis.Worker = originalWorker;
    console.error = originalError;
  }
});

test('the surface renders a saved run that failed before its first completed stage', () => {
  const elements = new Map();
  const context = {
    document: {getElementById(id) {
      if (!elements.has(id)) elements.set(id, {clientWidth: 800, clientHeight: 500});
      return elements.get(id);
    }},
    window: {addEventListener() {}}, Plotly: {react() {}},
  };
  const source = readFileSync(join(root, 'static/app.js'), 'utf8').replace(/^import .*;$/m, '');
  runInNewContext(source + '\nglobalThis.app = {state, renderSurface, partialTrail};', context);
  context.app.state.data = {config, stages: [], surface: {bounds: [-2, 2, -1.5, 2.3],
    x: [-2, 2], y: [-1.5, 2.3], z: [[0, 1], [1, 0]], floor: 0, ceiling: 1}};
  context.app.renderSurface();
  assert.match(elements.get('surface-caption').textContent, /No completed stage/);
  const trail = t => JSON.parse(JSON.stringify(context.app.partialTrail([[0, 0], [10, 4]], t)));
  assert.deepEqual(trail(.25), [[0, 0], [2.5, 1]]);
  assert.deepEqual(trail(.5), [[0, 0], [5, 2]]);
  assert.deepEqual(trail(1), [[0, 0], [10, 4]]);
});

test('backend serializes startup and ignores stale worker failures', async () => {
  const original = globalThis.Worker;
  const workers = [];
  let failConstruction = false, failPost = false;
  globalThis.Worker = class {
    constructor() {
      if (failConstruction) throw Error('worker unavailable');
      workers.push(this);
    }
    postMessage() { if (failPost) throw Error('post failed'); }
    terminate() { this.terminated = true; }
  };
  const backend = await import('../static/backend.js');
  try {
    failConstruction = true;
    await assert.rejects(backend.startJob(config), /worker unavailable/);
    assert.equal((await backend.runs())[0].status, 'failed');
    failConstruction = false;
    failPost = true;
    await assert.rejects(backend.startJob(config), /post failed/);
    assert.ok(workers[0].terminated);
    failPost = false;
    const results = await Promise.allSettled([backend.startJob(config), backend.startJob(config)]);
    assert.deepEqual(results.map(r => r.status), ['fulfilled', 'rejected']);
    const first = results[0].value.id, oldWorker = workers.at(-1);
    await backend.cancel(first);
    const second = (await backend.startJob(config)).id, newWorker = workers.at(-1);
    oldWorker.onerror({message: 'late failure'});
    assert.equal((await backend.job(first)).status, 'cancelled');
    assert.equal((await backend.job(second)).status, 'running');
    assert.ok(!newWorker.terminated);
    await backend.cancel(second);
    assert.equal((await backend.job(second)).status, 'cancelled');

    const third = (await backend.startJob(config)).id, thirdWorker = workers.at(-1);
    thirdWorker.onmessage({data: {type: 'save', data: {stages: ['first']}, arrays: {}}});
    thirdWorker.onmessage({data: {type: 'save', data: {stages: ['first', 'final'], zts: {barrier: 1}}, arrays: {}}});
    thirdWorker.onmessage({data: {type: 'status', status: {status: 'complete', phase: 'complete'}}});
    assert.equal((await backend.job(third)).status, 'complete');
    assert.equal((await backend.jobData(third))?.stages.length, 2, 'terminal reads must include the final save');

    const fourth = (await backend.startJob(config)).id;
    backend.shutdown();
    assert.equal((await backend.job(fourth)).status, 'interrupted');
    const fifth = (await backend.startJob(config)).id;
    await backend.cancel(fifth);
  } finally {
    backend.shutdown();
    globalThis.Worker = original;
  }
});
