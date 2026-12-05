"""Run each case with both backends and print one JSON line per run (results: backend_comparison.jsonl).
Usage: python tests/compare_backends.py <scratch dir>"""
import json, sys, time, subprocess, tempfile, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import model
cases = [('muller_brown', 'quick', 42, None), ('muller_brown', 'reference', 42, None), ('three_hole', 'reference', 42, None),
         ('three_hole', 'reference', 42, [[-.9,.5],[-.6,1.2],[0,1.6],[.6,1.2],[.9,.5]]), ('wolfe_quapp', 'reference', 42, None), ('wolfe_quapp', 'reference', 1, None)]
for pot, preset, seed, guess in cases:
    for be in ('numpy', 'openmm'):
        c = model.defaults(pot, preset); c.update(seed=seed, backend=be, initial_path=guess)
        d = tempfile.mkdtemp(dir=sys.argv[1]); t = time.time()
        try:
            r = model.run_protocol(c, d)
            st = [s for s in r['stages'] if not s.get('check')]
            chk = r['stages'][-1]
            print(json.dumps(dict(pot=pot, preset=preset, seed=seed, guess=guess is not None, backend=be, s=round(time.time()-t),
                  arrivals=[f"{s['arrivals']}/{len(s['walkers'])}" for s in st[1:]] + [f"chk {chk['arrivals']}/{len(chk['walkers'])}"],
                  barriers=[round(s['path']['barrier'], 2) for s in st], zts=round(r['zts']['barrier'], 2), conv=r['zts']['converged'])), flush=True)
        except Exception as e:
            print(json.dumps(dict(pot=pot, preset=preset, seed=seed, backend=be, s=round(time.time()-t), error=str(e)[:150])), flush=True)
