// One protocol run, off the page's main thread. Messages out: {type: 'status' | 'save' | 'live' | 'log' | 'failed', ...}.
import {runProtocol, roundArrays} from './lib/model.js';

self.onmessage = ({data: {config}}) => {
  let saved = null;
  const hooks = {
    status: status => postMessage({type: 'status', status}),
    save: (data, arrays) => { saved = arrays; postMessage({type: 'save', data, arrays: roundArrays(arrays)}); },
    live: live => postMessage({type: 'live', live}),
    log: text => postMessage({type: 'log', text}),
  };
  try {
    runProtocol(config, hooks);
  } catch (e) {
    console.error(e);
    postMessage({type: 'failed', error: String(e?.message || e), arrays: saved && roundArrays(saved)});
  }
};
