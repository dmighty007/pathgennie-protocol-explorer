"""Scientific and configuration contracts for the local protocol explorer."""
from pathlib import Path
import sys,json
import numpy as np
import pytest
pytest.importorskip('openmm')
from openmm import unit
APP=Path(__file__).resolve().parents[1]
ROOT=APP.parent   # examples/refinement_protocol when this folder sits in the PathGennie checkout
sys.path[:0]=[str(APP)]
from model import defaults,validate,potential_for,run_protocol,surface
from protocol import make_engine


@pytest.mark.parametrize('kind',['muller_brown','wolfe_quapp','three_hole'])
def test_numpy_energy_and_openmm_force_match_for_switchable_potentials(kind):
    c=defaults(kind);p=potential_for(c)
    engine,_=make_engine(dict(energy_scale=c['energy_scale'],temperature_K=300.,friction_per_ps=10.,timestep_ps=.002,mass_Da=10.,z_restraint_kJ_mol_nm2=50000.,platform='Reference',seed=42),p)
    xy=np.array([.2,.3]);engine.create_state(np.array([[*xy,0.]])*unit.nanometer)
    s=engine.sim.context.getState(getEnergy=True,getForces=True)
    expected=float(np.asarray(p.energy(xy)).ravel()[0])
    np.testing.assert_allclose(s.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),expected,rtol=1e-12)
    h=1e-6
    g=np.array([(np.asarray(p.energy(xy+h*e)).ravel()[0]-np.asarray(p.energy(xy-h*e)).ravel()[0])/(2*h) for e in np.eye(2)])
    f=s.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer)[0,:2]
    np.testing.assert_allclose(f,-g,rtol=1e-6,atol=1e-6)
    sf=surface(c,20)
    assert np.isfinite(sf['z']).all() and np.shape(sf['z'])==(20,20)


@pytest.mark.parametrize('change',[{'temperature_K':float('nan')},{'iterations':2.5},{'walkers':1},{'epochs':True},{'start':[99,99]},{'end':[.623,.028]},{'nodes':100000},{'sigma':0},{'potential':'arbitrary-code'},{'anything':1}])
def test_invalid_parameters_are_rejected(change):
    with pytest.raises(ValueError):validate(dict(defaults(),**change))


def test_fresh_real_run_retains_raw_smoothed_and_fitted_paths(tmp_path):
    c=defaults('three_hole');c.update(iterations=1,walkers=3,discovery_walkers=2,min_arrivals=2,nodes=64,epochs=200,principal_images=64,max_cycle=1000,zts_iterations=20)
    d=run_protocol(c,tmp_path)
    assert [s['label'] for s in d['stages']]==['Discovery','Iteration 1','Final check']
    assert d['stages'][1]['arrivals']>=2
    assert d['stages'][2]['check'] and d['stages'][2]['displacement'] is None
    assert len(d['stages'][2]['walkers'])==3
    assert all(w['smooth'] is not None for w in d['stages'][1]['walkers'] if w['arrived'])
    walker=d['stages'][1]['walkers'][0]
    assert len(walker['raw_energy'])==len(walker['raw'])
    p=potential_for(c)
    np.testing.assert_allclose(walker['raw_energy'],p.energy(np.array(walker['raw']))-p.energy(np.array(c['start'])),atol=1e-3)
    assert d['zts']['settings']['n_iter']==20
    assert json.loads((tmp_path/'status.json').read_text())['status']=='complete'
    z=np.load(tmp_path/'iteration_01.npz')
    assert z['path'].shape==(64,2)
    np.testing.assert_array_equal(z['path'][[0,-1]],[c['start'],c['end']])
    assert z['smooth_00'].shape==(64,2)
    assert (tmp_path/'first_ensemble/walker_00.npz').exists()


def test_explorer_does_not_import_example_notebook_helpers():
    import subprocess
    code="import sys,server,model;print(sorted({'mb_figure_like','surface_zts','surface_generation'}&set(sys.modules)))"
    out=subprocess.run([sys.executable,'-c',code],cwd=APP,capture_output=True,text=True,check=True).stdout
    assert out.strip()=='[]'


@pytest.mark.parametrize('change',[{'cv_mode':'escape'},{'z_cap_nm2':-0.1},{'z_cap_nm2':0.01}])
def test_invalid_cv_sampling_options_are_rejected(change):
    with pytest.raises(ValueError):validate(dict(defaults('wolfe_quapp'),**change))


@pytest.mark.parametrize('kind',['muller_brown','three_hole'])
def test_new_runs_default_to_capped_target_sampling(kind):
    assert (defaults(kind)['cv_mode'],defaults(kind)['z_cap_nm2'])==('target',.05)


def test_recorded_reference_run_is_labelled_hybrid_uncapped():
    d=json.loads((APP/'demo.json').read_text())['config']
    assert (d['cv_mode'],d['z_cap_nm2'])==('hybrid',0.)


def test_z_cap_penalises_only_excess_z():
    from protocol import ZCapped,Z_CAP_SLOPE
    class Base:
        def metric(self,cv):return -abs(1-cv[0])
    m=ZCapped(Base(),.05)
    assert m.metric(np.array([.5,.04]))==m.metric(np.array([.5,-.05]))==-.5
    assert m.metric(np.array([.5,.15]))==pytest.approx(-.5-Z_CAP_SLOPE*.1)
    assert ZCapped(Base(),0.).metric(np.array([.5,9.]))==-.5


def test_capped_target_run_records_path_deviation(tmp_path):
    c=defaults('three_hole');c.update(cv_mode='target',z_cap_nm2=.05,iterations=1,walkers=3,discovery_walkers=2,min_arrivals=2,nodes=64,epochs=200,principal_images=64,max_cycle=1000,zts_iterations=20)
    d=run_protocol(c,tmp_path)
    z=[w['max_z_nm2'] for s in d['stages'][1:] for w in s['walkers']]
    assert all(v is not None and np.isfinite(v) for v in z)
    assert d['stages'][0]['walkers'][0]['max_z_nm2'] is None


def test_channels_keep_the_majority_route_and_never_average_two():
    from protocol import channels
    t=np.linspace(0,1,50);base=np.column_stack([t,np.zeros_like(t)]);bump=np.column_stack([np.zeros_like(t),np.sin(np.pi*t)])
    curves=[base+.6*bump+.01*k for k in range(3)]+[base-.6*bump+.01*k for k in range(5)]
    labels=channels(curves,.3)
    assert list(labels)==[1,1,1,0,0,0,0,0]
    assert list(channels(curves[:3],.3))==[0,0,0]


def test_wolfe_quapp_endpoints_are_minima():
    c=defaults('wolfe_quapp');p=potential_for(c);h=1e-5
    for q in (c['start'],c['end']):
        g=[(p.energy(np.array(q)+h*e)-p.energy(np.array(q)-h*e))/(2*h) for e in np.eye(2)]
        assert np.abs(g).max()<.05*c['energy_scale']
    assert c['protocol']=='surface' and c['cv_mode']=='s' and c['integrator']=='brownian'


def test_unknown_channel_mode_is_rejected():
    with pytest.raises(ValueError):validate(dict(defaults(),channel='smallest'))



def test_wolfe_quapp_follows_the_surface_example_protocol_in_physical_units():
    import yaml
    if not (ROOT/'surface_generation.yaml').exists():
        pytest.skip('needs the surface example YAML files of the PathGennie checkout')
    c=defaults('wolfe_quapp','reference');kB=.0083144626
    gen=yaml.safe_load((ROOT/'surface_generation.yaml').read_text());ref=yaml.safe_load((ROOT/'surface.yaml').read_text())
    assert c['energy_scale']==pytest.approx(kB*c['temperature_K']/ref['sampler']['options']['kT'],rel=1e-3)
    assert c['discovery_temperature_K']*kB/c['energy_scale']==pytest.approx(gen['kT'],rel=1e-3)
    assert c['timestep_ps']/(c['mass_Da']*c['friction_per_ps'])==pytest.approx(gen['dt']/c['energy_scale'],rel=1e-4)
    r=ref['refinement'];o=ref['sampler']['options']
    assert (c['iterations'],c['walkers'],c['min_arrivals'],c['hidden_dim'],c['epochs'],c['lambda_scale'])==(r['n_iterations'],r['n_trajectories'],r['min_trajectories'],r['nn_hidden_dim'],r['nn_epochs'],r['lambda_scale'])
    assert (c['tau1'],c['tau2'],c['max_trial'],c['max_cycle'],c['sigma'])==(o['tau1'],o['tau2'],o['max_trial'],o['max_cycle'],o['sigma'])
    assert (c['nodes'],c['discovery_walkers'],c['consensus_mode'])==(gen['nodes'],1,'median')


def test_brownian_engine_reproduces_the_toy_engine_drift():
    from protocol import make_engine
    from pathgennie.core.toy import wolfe_quapp_gradient
    c=defaults('wolfe_quapp')
    e,_=make_engine(dict(energy_scale=c['energy_scale'],temperature_K=1e-3,friction_per_ps=c['friction_per_ps'],timestep_ps=c['timestep_ps'],
        mass_Da=c['mass_Da'],z_restraint_kJ_mol_nm2=5e4,platform='Reference',seed=1,integrator='brownian'),potential_for(c))
    x=np.array([.3,-.4]);h=e.create_state(np.array([[*x,0.]])*unit.nanometer)
    got=e.get_coords(e.run_segment(h,10,randomize_velocities=False,seed=3))[0,:2]/10
    for _ in range(10):x=x-.002*wolfe_quapp_gradient(x)
    np.testing.assert_allclose(got,x,atol=5e-4)


def test_surface_protocol_run_starts_from_one_discovery_trajectory(tmp_path):
    c=defaults('wolfe_quapp');c.update(iterations=1,walkers=3,min_arrivals=2,epochs=100,zts_iterations=20)
    d=run_protocol(c,tmp_path)
    assert len(d['stages'][0]['walkers'])==1 and d['stages'][0]['arrivals']==1
    p=np.load(tmp_path/'initial.npy');assert p.shape==(c['nodes'],2)
    np.testing.assert_array_equal(p[[0,-1]],[c['start'],c['end']])
    assert [s['label'] for s in d['stages']]==['Discovery','Iteration 1','Final check']


def test_three_hole_stationary_points_and_channels():
    c=defaults('three_hole');p=potential_for(c);s=c['energy_scale'];h=1e-6
    grad=lambda q:np.array([(p.energy(np.array(q)+h*e)-p.energy(np.array(q)-h*e))/(2*h) for e in np.eye(2)])
    deep,shallow,upper,lower=[-1.0481,-.0421],[0.,1.5371],[.6173,1.1027],[0.,-.3158]
    for q in (c['start'],c['end'],shallow,upper,lower):
        assert np.abs(grad(q)).max()<1e-3*s
    e=lambda q:float(p.energy(np.array(q)))
    assert e(upper)-e(deep)==pytest.approx(2.348*s,abs=.01*s)   # upper channel, via the shallow minimum
    assert e(lower)-e(deep)==pytest.approx(2.610*s,abs=.01*s)   # direct lower channel


def test_live_feed_streams_every_committed_frame(tmp_path):
    from protocol import sample_ensemble
    c=defaults('three_hole');p=potential_for(c)
    engine,_=make_engine(dict(energy_scale=c['energy_scale'],temperature_K=300.,friction_per_ps=10.,timestep_ps=.002,mass_Da=10.,z_restraint_kJ_mol_nm2=50000.,platform='Reference',seed=3),p)
    seen={}
    def on_cycle(w,frames):seen[w]=np.array(frames)
    settings=dict(walkers=2,min_arrivals=0,tau1=5,tau2=2,max_trial=10,max_cycle=400,sigma=.1,arrival_radius_nm=.15)
    sample_ensemble(engine,np.array(c['start']),np.array(c['end']),settings,tmp_path/'e',7,on_cycle=on_cycle)
    for w in (0,1):
        np.testing.assert_allclose(seen[w],np.load(tmp_path/f'e/walker_{w:02d}.npz')['path'])


def test_run_writes_live_feed_and_removes_it_when_sampling_ends(tmp_path,monkeypatch):
    import model
    monkeypatch.setattr(model,'LIVE_INTERVAL_S',0.)   # these walkers finish faster than the display throttle
    writes=[]
    orig=model.LiveFeed.write
    def spy(self):orig(self);writes.append(json.loads(self.file.read_text()))
    model.LiveFeed.write=spy
    try:
        c=defaults('three_hole');c.update(iterations=1,walkers=3,discovery_walkers=2,min_arrivals=2,nodes=64,epochs=200,principal_images=64,max_cycle=1000,zts_iterations=20)
        run_protocol(c,tmp_path)
    finally:
        model.LiveFeed.write=orig
    assert [w['label'] for w in writes if w['seq']==1]==['Discovery','Iteration 1','Final check']
    assert any(w['current'] and len(w['current']['raw'])>1 for w in writes)
    done=[w for w in writes if w['label']=='Iteration 1'][-1]['done']
    assert len(done)==3 and all((d['smooth'] is not None)==d['arrived'] for d in done)
    assert not (tmp_path/'live.json').exists()


@pytest.mark.parametrize('bad',[[[0,0]],'path',[[0,0],[0]],[[0,0],[True,1]],[[0,0],[99,0]],[[0,0],[float('nan'),0]],[[0,0]]*401])
def test_invalid_initial_paths_are_rejected(bad):
    with pytest.raises(ValueError):validate(dict(defaults('three_hole'),initial_path=bad))


def test_drawn_initial_path_replaces_discovery(tmp_path):
    c=defaults('three_hole');guess=[[-.9,.5],[-.6,1.2],[0.,1.6],[.6,1.2],[.9,.5]]
    c.update(initial_path=guess,iterations=1,walkers=3,min_arrivals=2,nodes=64,epochs=200,principal_images=64,max_cycle=1000,zts_iterations=20)
    d=run_protocol(c,tmp_path)
    assert [s['label'] for s in d['stages']]==['Initial guess','Iteration 1','Final check']
    g=d['stages'][0];assert g['guess'] and g['walkers']==[] and g['displacement'] is None
    assert not (tmp_path/'discovery').exists()
    p=np.load(tmp_path/'initial.npy');assert p.shape==(64,2)
    np.testing.assert_array_equal(p[[0,-1]],[c['start'],c['end']])
    assert p[:,1].max()>1.4   # the drawn route through the upper channel is kept
    assert json.loads((tmp_path/'config.json').read_text())['initial_path']==guess
