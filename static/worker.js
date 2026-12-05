// One protocol run, off the page's main thread. Messages out: {type: 'status' | 'save' | 'live' | 'log' | 'failed', ...}.
import {decimate, runProtocolAsync, roundArrays} from './lib/model.js';

let waiting = null, serial = 0, running = false;
self.onmessage = async ({data: message}) => {
  if (message.type === 'continue') {
    if (waiting && waiting.token === message.token) {
      const resume = waiting.resolve; waiting = null; resume();
    }
    return;
  }
  if (running) return;
  running = true;
  const {config} = message;
  let saved = null, latestLive = null;
  const hooks = {
    status: status => postMessage({type: 'status', status}),
    save: (data, arrays) => { saved = arrays; postMessage({type: 'save', data, arrays: roundArrays(arrays)}); },
    live: live => {
      if (live) latestLive = live;
      // Collect the whole ensemble before drawing its walkers on a shared animation clock.
      postMessage({type: 'live', live: live?.mode === 'sampling'
        ? {...live, sampled: live.done.length, done: [], current: null} : live});
    },
    ensemble: ({reports, trajectories}) => new Promise(resolve => {
      const token = ++serial;
      waiting = {token, resolve};
      postMessage({type: 'live', live: {...latestLive, mode: 'propagation', token,
        done: [], current: null,
        walkers: reports.map((report, i) => ({...report, raw: decimate(trajectories[i], 400)})),
        seq: (latestLive?.seq || 0) + 1}});
    }),
    log: text => postMessage({type: 'log', text}),
  };
  try {
    await runProtocolAsync(config, hooks);
  } catch (e) {
    console.error(e);
    postMessage({type: 'failed', error: String(e?.message || e), arrays: saved && roundArrays(saved)});
  } finally { running = false; waiting = null; }
};
