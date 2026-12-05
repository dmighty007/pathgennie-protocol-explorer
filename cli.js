// Headless run of a configuration exported from the app (Export config), without a browser.
//
//   node cli.js CONFIG.json [--out RUN.json]
//   gjs -m cli.js CONFIG.json [--out RUN.json]
//
// RUN.json has the same form as the app's Download data; the app does not list it as a saved run.
import {runProtocol, roundArrays, validate} from './static/lib/model.js';

const node = typeof process !== 'undefined' && !!process.versions?.node;
let args, read, write, say, exit;
if (node) {
  const fs = await import('node:fs');
  args = process.argv.slice(2);
  read = f => fs.readFileSync(f, 'utf8');
  write = (f, text) => fs.writeFileSync(f, text);
  say = text => console.log(text);
  exit = code => process.exit(code);
} else {
  const {default: GLib} = await import('gi://GLib');
  const {default: system} = await import('system');
  args = system.programArgs;
  read = f => new TextDecoder().decode(GLib.file_get_contents(f)[1]);
  write = (f, text) => { if (!GLib.file_set_contents(f, text)) throw Error(`Cannot write ${f}`); };
  say = text => print(text);
  exit = code => system.exit(code);
}

const usage = 'usage: node cli.js CONFIG.json [--out RUN.json]   (or: gjs -m cli.js ...)';
const outAt = args.indexOf('--out'), out = outAt >= 0 ? args[outAt + 1] : null;
const files = args.filter((a, i) => outAt < 0 || (i !== outAt && i !== outAt + 1));
if (args.length === 1 && ['-h', '--help'].includes(args[0])) {
  say(usage);
  exit(0);
}
if (files.length !== 1 || (outAt >= 0 && (!out || out.startsWith('-'))) || files[0].startsWith('-')) {
  say(usage);
  exit(2);
} else {
  const config = validate(JSON.parse(read(files[0])));
  const target = out || `run-${config.potential}-${config.seed}.json`;
  say(`Running ${config.potential} (${config.preset}) into ${target}`);
  let status = null, data = null, arrays = null;
  try {
    ({data, arrays} = runProtocol(config, {log: say, status: s => { status = s; }, save: (d, a) => { data = d; arrays = a; }}));
  } catch (e) {
    status = {...status, status: 'failed', error: String(e.message || e)};
    say(`Failed: ${status.error}`);
  }
  write(target, JSON.stringify({format: 'pathgennie-protocol-explorer run', version: 1, status, config, data,
    arrays: arrays && roundArrays(arrays)}));
  if (status.status === 'complete') {
    const last = data.stages.at(-1);
    say(`Done: ${config.iterations} iterations, ${last.arrivals}/${last.walkers.length} walkers arrived on the final path, `
      + `final barrier ${last.path.barrier.toFixed(2)} kJ/mol, ZTS ${data.zts.barrier.toFixed(2)} kJ/mol `
      + `(${data.zts.converged ? 'converged' : 'not converged'}), ${status.elapsed} s.`);
  } else exit(1);
}
