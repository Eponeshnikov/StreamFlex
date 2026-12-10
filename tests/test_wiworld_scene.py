"""Vehicle attachment, requested TDD and native CIR provenance regressions."""

import copy
import json
import pickle
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import pytest

from pages.dynamic_scenario import attached_vehicle_motion
from pages.osm_scene.facades import FacadeOptions, FacadeStyle, pick_style
from pages.osm_scene.traffic import (
    sample_at,
    traffic_from_dict,
    traffic_to_dict,
)
from pages.wiworld_scene.scenario import (
    NATIVE_GAP_S,
    NATIVE_PERIOD_S,
    ego_plan,
    measured_schedule,
    positions_document,
    tdd_times,
)
from project_paths import PROJECT


def test_published_enhanced_scene_keeps_facades_and_crown_groups():
    from pages.wiworld_scene.enhanced import NAME, SOURCE
    from pages.wiworld_scene.wind import crown_group

    library = PROJECT / "sionna-scenes/measured/outdoor/wiworld"
    target = library / NAME / f"{NAME}.xml"
    if not target.is_file():
        pytest.skip("Enhanced scene assets are not installed")
    source = library / SOURCE / f"{SOURCE}.xml"

    def meshes(path):
        root = ET.parse(path).getroot()
        ids = [node.get("id") for node in root if node.get("id")]
        assert len(set(ids)) == len(ids), "Mitsuba IDs share a single namespace"
        files = {}
        for shape in root.findall("shape"):
            filename = shape.find("string[@name='filename']")
            assert filename is not None
            files[shape.attrib["id"]] = (path.parent / filename.attrib["value"]).resolve()
        return files

    enhanced = meshes(target)
    assert all(f.is_file() for f in enhanced.values())
    frontages = ("building_", "roof_", "window", "facade")
    assert {k: v for k, v in enhanced.items() if k.startswith(frontages)} == {
        k: v for k, v in meshes(source).items() if k.startswith(frontages)
    }
    assert {g for k in enhanced if (g := crown_group(k)) is not None} == set(range(8))


@pytest.fixture
def carrier():
    return ego_plan([-.05, 0, .05, .1, .15],
                    [[-.05,0], [0,0], [.05,0], [.05,.05], [.05,.1]],
                    dimensions={'length_m':3.8, 'width_m':1.65, 'height_m':1.7})


def test_tdd_uses_native_slots_and_two_slot_pause():
    a,b=tdd_times(.02)
    np.testing.assert_allclose(a,[0,.006141,.012282])
    np.testing.assert_allclose(b,[.002047,.008188,.014329])
    np.testing.assert_allclose(a[1:]-b[:-1],.004094)
    assert b[-1] <= .02 + 1e-12


def test_no_partial_or_invalid_tdd_pair():
    for args in [(.001,), (.1,.006,.002), (.1,0,.006)]:
        with pytest.raises(ValueError):
            tdd_times(*args)


def test_receiver_and_vehicle_share_interpolator_at_turn(carrier,tmp_path):
    doc=positions_document(carrier,[100,100,46],scene_name='test.xml')
    (tmp_path/'carrier.json').write_text(json.dumps(traffic_to_dict(carrier)))
    attachment={'traffic_file':'carrier.json','vehicle_index':0,
                'antenna_offset_body_m':[0,0,2.1]}
    b,v=attached_vehicle_motion(attachment,doc['rx_positions'],
                               doc['trajectory']['segments'],NATIVE_GAP_S,tmp_path)
    np.testing.assert_allclose(b,doc['duplex_rx_positions'],atol=1e-12)
    assert np.shape(v)==np.shape(b)
    # Native A49.128ms/B51.175ms crosses the original 50ms carrier knot.
    before=sample_at(carrier,[8*NATIVE_PERIOD_S]); after=sample_at(carrier,[8*NATIVE_PERIOD_S+NATIVE_GAP_S])
    np.testing.assert_allclose(b[8][:2],[after.x[0,0],after.y[0,0]])
    assert np.hypot(after.x[0,0]-before.x[0,0],after.y[0,0]-before.y[0,0])>0


def test_attachment_rejects_detached_positions_and_out_of_clock(carrier,tmp_path):
    doc=positions_document(carrier,[100,100,46],scene_name='test.xml')
    (tmp_path/'carrier.json').write_text(json.dumps(traffic_to_dict(carrier)))
    attachment={'traffic_file':'carrier.json','antenna_offset_body_m':[0,0,2.1]}
    wrong=copy.deepcopy(doc['rx_positions']);wrong[0][0]+=.01
    with pytest.raises(ValueError,match='differ'):
        attached_vehicle_motion(attachment,wrong,doc['trajectory']['segments'],.002,tmp_path)
    with pytest.raises(ValueError,match='clock'):
        attached_vehicle_motion(attachment,doc['rx_positions'],doc['trajectory']['segments'],1,tmp_path)
    with pytest.raises(ValueError,match='filename'):
        attached_vehicle_motion({**attachment,'traffic_file':'../carrier.json'},
                                doc['rx_positions'],doc['trajectory']['segments'],.002,tmp_path)


def test_attached_antenna_velocity_is_derivative_of_its_motion(carrier,tmp_path):
    saved=traffic_to_dict(carrier)
    (tmp_path/'carrier.json').write_text(json.dumps(saved))
    carrier=traffic_from_dict(saved)
    arm=np.array([.4,.2,2.1])
    t=.025
    state=sample_at(carrier,[t]);yaw=state.heading[0,0]
    pos=[[state.x[0,0]+arm[0]*np.cos(yaw)-arm[1]*np.sin(yaw),
          state.y[0,0]+arm[0]*np.sin(yaw)+arm[1]*np.cos(yaw),arm[2]]]
    seg=[{'rx_start_index':0,'n_points':1,'time_start_index':1,'dt':t}]
    mount={'traffic_file':'carrier.json','antenna_offset_body_m':arm.tolist()}
    eps=1e-6
    minus,_=attached_vehicle_motion(mount,pos,seg,.002-eps,tmp_path)
    plus,_=attached_vehicle_motion(mount,pos,seg,.002+eps,tmp_path)
    _,vel=attached_vehicle_motion(mount,pos,seg,.002,tmp_path)
    np.testing.assert_allclose((np.array(plus)-np.array(minus))/(2*eps),vel,atol=1e-8)


def test_source_gnss_is_not_extrapolated(carrier):
    doc=positions_document(carrier,[0,0,20],scene_name='test.xml')
    last=(len(doc['rx_positions'])-1)*NATIVE_PERIOD_S+NATIVE_GAP_S
    assert last <= (carrier.n_steps-1)*carrier.dt+1e-12
    with pytest.raises(ValueError):
        ego_plan([0,.1,.09],[[0,0],[1,0],[2,0]],dimensions={})


def test_native_tdd_preserves_actual_times_and_no_reuse():
    times=.00100303+np.arange(1000)*.002047
    index=pd.DataFrame({'t_s':times,'lat':39.96,'lon':116.35})
    result=measured_schedule(index,2)
    assert len(result)>300
    np.testing.assert_allclose(result.actual_gap_s,.002047,atol=1e-12)
    assert np.all(result.actual_gap_s!=.002)
    flat=result[['index_a','index_b']].to_numpy().ravel()
    assert len(np.unique(flat))==len(flat)
    np.testing.assert_array_equal(result.t_a_s,times[result.index_a])
    np.testing.assert_array_equal(result.t_b_s,times[result.index_b])
    assert result[['error_a_s','error_b_s']].abs().to_numpy().max()==0
    np.testing.assert_array_equal(result.index_a.to_numpy(),np.arange(0,976,3))
    np.testing.assert_array_equal(result.index_b.to_numpy(),result.index_a.to_numpy()+1)


def test_missing_native_sample_does_not_change_tdd_phase():
    i=np.arange(100)
    index=pd.DataFrame({'t_s':.00100303+i*NATIVE_GAP_S,'ordinal':49+i*100})
    index=index.drop(1).reset_index(drop=True)
    result=measured_schedule(index,.2)
    assert result.pair_id.iloc[0]==1
    assert index.ordinal.iloc[result.index_a.iloc[0]]==349
    np.testing.assert_allclose(result.actual_gap_s,NATIVE_GAP_S,atol=1e-14)


def test_verified_carrier_clock_accepts_two_sampling_rates_but_rejects_wrong_walk(carrier):
    from pages.dynamic_scenario import (
        carrier_clock_matches,
        scenario_save_problems,
        walk_clock,
    )
    from pages.eve_trajectory import points_digest
    doc=positions_document(carrier,[0,0,10],scene_name='test',start_s=.00100303)
    clock=walk_clock(doc['rx_positions'],doc['trajectory'],1)
    traffic=traffic_to_dict(carrier)
    digest=points_digest(doc['rx_positions'])
    traffic['sync']={'bob_positions_sha1':digest,'walkers_yielded_to':True,
                     'receiver_carrier':{'vehicle_index':0,'rx_clock':clock,
                       'duplex_interval_s':NATIVE_GAP_S,'time_offset_s':.00100303,
                       'antenna_offset_body_m':[0,0,2.1]}}
    assert carrier_clock_matches(traffic,clock,digest)
    assert scenario_save_problems(clock=clock,bob_sha=digest,eve=None,eve_sha=None,
                                  traffic=traffic,parked_json_now=None)==[]
    traffic['x'][0][1]+=.01
    assert not carrier_clock_matches(traffic,clock,digest)


def test_position_selector_scene_guard_accepts_absolute_and_relative_paths():
    import ast
    from pathlib import Path

    from pages.dynamic_scenario import same_scene
    root = Path(__file__).resolve().parents[1]
    tree=ast.parse((root / 'pages/private_position_selector.py').read_text(encoding='utf-8'))
    node=next(n for n in ast.walk(tree) if isinstance(n,ast.If) and
              'not same_scene(' in ast.unparse(n.test) and '_traffic_in' in ast.unparse(n.test))
    scope={'same_scene':same_scene,'_traffic_in':{'scene_name':'campus/campus.xml'},
           'scene_name':str(root / 'sionna-scenes/campus/campus.xml'),
           '_scn_problems':[]}
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<scene guard>','exec'),scope)  # noqa: S102
    assert scope['_scn_problems']==[]


def test_native_epoch_survives_playback_axes_and_receiver_clock(carrier):
    from pages.dynamic_scenario import receiver_walks
    from pages.position_selector.playback import walks_with_towers
    from utils.axis_metadata import build_axis_metadata
    epoch=.00100303
    doc=positions_document(carrier,[0,0,10],scene_name='test',start_s=epoch)
    assert walks_with_towers(doc['rx_positions'],doc['trajectory'],1)[0].offset_s==epoch
    assert receiver_walks(doc['rx_positions'],doc['trajectory'],1,offset_s=epoch)[0][2]==epoch
    axes=build_axis_metadata(batch_size=2,trajectory_segments=doc['trajectory']['segments'],
                              num_time_steps=len(doc['rx_positions']),dt=NATIVE_PERIOD_S)
    assert axes['time']['segments'][0]['time_offset_s']==epoch
    assert axes['time']['offset_s']==epoch


def test_saved_native_scenario_loads_as_one_consistent_scenario():
    from pages.dynamic_scenario import (
        load_scenario_files,
        same_scene,
        scenario_save_problems,
        walk_clock,
    )
    from pages.eve_trajectory import points_digest
    from pages.wiworld_scene.build import ROOT, WORK
    if not (WORK/'manifest.json').exists():
        pytest.skip('Local generated scene unavailable')
    manifest=json.loads((WORK/'manifest.json').read_text())
    saved=load_scenario_files(str(ROOT),manifest['positions'].split('/')[-1])
    bob=saved['bob']
    assert saved['missing']==[] and saved['traffic'] and saved['crowd']
    assert same_scene(saved['traffic']['scene_name'],str(ROOT/manifest['scene']))
    assert scenario_save_problems(clock=walk_clock(bob['rx_positions'],bob['trajectory'],1),
             bob_sha=points_digest(bob['rx_positions']),eve=None,eve_sha=None,
             traffic=saved['traffic'],crowd=saved['crowd'],parked_json_now=None)==[]


def test_native_tdd_does_not_invent_missing_gnss():
    times=.00100303+np.arange(1000)*.002047
    index=pd.DataFrame({'t_s':times,'lat':39.96,'lon':116.35})
    index.loc[index.t_s>.5,'lat']=np.nan
    result=measured_schedule(index,2)
    assert result.t_b_s.max()<=.5


def test_photo_profile_selected_by_building_identity():
    measured=FacadeStyle(name='photo',window_pitch=3.21)
    options=FacadeOptions(styles=('historic_lowrise',),building_profiles={'w123':measured})
    assert pick_style(options,key='w123') is measured
    fallback = pick_style(options, key='w456')
    assert fallback is not None and fallback.name != 'photo'


def test_archived_osm_build_does_not_contact_network(monkeypatch,tmp_path):
    from pages.osm_scene import builder
    def forbidden(*args,**kwargs):
        pytest.fail('An archived reconstruction tried to query OSM')
    monkeypatch.setattr(builder,'fetch_osm',forbidden)
    raw={'elements':[{'type':'way','id':123,'tags':{'building':'yes','height':'9'},
                       'geometry':[{'lat':lat,'lon':lon} for lat,lon in
                                   [(40,116),(40,116.0001),(40.0001,116.0001),
                                    (40.0001,116),(40,116)]]}]}
    report=builder.build_scene((39.9999,115.9999,40.0002,116.0002),
          builder.BuildOptions(scene_name='archived',include_vegetation=False),
          str(tmp_path),raw_osm=raw)
    assert report.num_buildings==1
    assert report.num_windows>0
    assert (tmp_path/'archived/archived.xml').exists()


def test_native_cir_payload_keeps_all_complex_taps_and_labels(monkeypatch):
    from pages.wiworld_scene import experiment
    pairs=pd.DataFrame({'pair_id':[2,3], 'index_a':[1,4], 'index_b':[2,5],
                         't_a_s':[.012,.018], 't_b_s':[.014047,.020047],
                         'actual_gap_s':[.002047,.002047]})
    h=(np.arange(4*4094).reshape(4,4094)+2j).astype(np.complex64)
    monkeypatch.setattr(experiment.wiworld,'_load_rows',lambda *args:h)
    result=experiment.measured_payload(pd.DataFrame({'x':np.arange(6)}),pairs)
    reim=result['results']['additional']['taps_analysis']
    recovered=reim['re']+1j*reim['im']
    np.testing.assert_array_equal(recovered[:,0,0,0,0],h.reshape(2,2,4094))
    assert recovered.shape==(2,1,1,1,1,2,4094)
    assert not result['results']['duplex_metadata']['physical_reverse_channel']
    assert result['config_info']['parameters']['measured_fs']==200e6
    assert result['results']['axis_metadata']['time']['t_b_s']==pairs.t_b_s.tolist()


def test_created_snapshot_does_not_contain_stale_results():
    from pages.wiworld_scene.build import ROOT, WORK
    from project_paths import resolve_project_path

    if not (WORK/'experiment_parameters.json').exists():
        pytest.skip('Local generated scene unavailable')
    params=json.loads((WORK/'experiment_parameters.json').read_text())
    path=ROOT/params['snapshot']
    if not path.is_file():
        path=resolve_project_path(path)
    if not path.is_file():
        pytest.skip('Local historical snapshot is archived')
    snapshot=pickle.loads(path.read_bytes())
    assert set(snapshot['data'])=={'gold_codes','iq_generator'}
    states=snapshot['widgets']
    assert states['CIR Generator']['config_0_frequency_single']==3.7e9
    assert states['CIR Generator']['config_0_duplex_interval_single']==NATIVE_GAP_S
    assert states['CIR Generator']['config_0_moving_cars_rx_dt_single']==NATIVE_PERIOD_S
    assert states['CIR Generator']['config_0_moving_cars_time_offset_s_single']==.00100303
    assert states['CIR Generator']['config_0_num_time_steps_single']==1
    assert states['Pulse-Shaping']['samples_per_symbol_0']==2
    assert states['Signal Channelizer']['symbol_rate_config_1']==100e6
    assert states['Signal Channelizer']['noise_figure_1']==7.0
    assert 'noise_bw_1' not in states['Signal Channelizer']
    assert all(not s.get('generate_trigger') for s in states.values())


def test_roof_carrier_envelope_matches_playback_and_rt(carrier):
    from pages.osm_scene.cars.meshes import (
        car_reference_mesh,
        instance_car_meshes,
    )
    from pages.position_selector.playback import _plan_frames

    doc = traffic_to_dict(carrier)
    doc["vehicle"]["kind"] = ["roof_carrier"]
    plan = traffic_from_dict(doc)
    layout = plan.at(0)
    layout.heading[:] = 0.0
    template = car_reference_mesh()
    verts, _ = instance_car_meshes(layout, np.zeros(1), template, exact=False)
    preview = _plan_frames(doc, np.array([0.0]), lambda x, y: np.zeros_like(x), "car")
    assert preview is not None
    envelope = [3.8, 1.65, 1.7]
    np.testing.assert_allclose(np.ptp(verts, axis=0), envelope, atol=1e-6)
    np.testing.assert_allclose(np.ptp(template[0], axis=0) * preview.scale[0], envelope, atol=1e-6)


def test_crown_pose_and_velocity_replay_after_scene_edits():
    from sionna import rt

    from pages.wiworld_scene.wind import CrownMotion, crown_offset

    scene = rt.Scene()
    mat = rt.ITURadioMaterial("wood", "wood", thickness=0.015)
    crown = rt.SceneObject(fname=rt.scene.sphere, name="enhanced_crown_03", radio_material=mat)
    scene.edit(add=crown)
    wind = CrownMotion(scene)
    origin = np.asarray(crown.position).ravel().copy()
    a, b = 32.0, 32.0 + NATIVE_GAP_S
    wind.place(b)
    expected_b = np.asarray(crown.position).ravel().copy()
    scene.edit(add=rt.SceneObject(fname=rt.scene.sphere, name="fixed", radio_material=mat))
    for t in (a, 0.0, b):
        wind.place(t)
        np.testing.assert_allclose(np.asarray(crown.position).ravel() - origin, crown_offset(3, t), atol=2e-6)
        velocity = (crown_offset(3, t + 1e-5) - crown_offset(3, t - 1e-5)) / 2e-5
        np.testing.assert_allclose(np.asarray(crown.velocity).ravel(), velocity, atol=2e-6)
    np.testing.assert_array_equal(np.asarray(crown.position).ravel(), expected_b)
