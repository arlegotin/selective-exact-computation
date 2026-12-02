"""Warmup covariance uses verified logical matches, never list position or min(SE)."""
import copy
import math
import numpy as np
import pytest
from sec.artifacts import canonical_sha256
from sec.pilot_calibration import warmup_trend


def window(values):
    methods={}
    for name,times in values.items():
        methods[name]=[]
        for i,value in enumerate(times):
            identity={'member':{'method_id':name,'repeat':i,'sample_id':7,'rng_seed':3,'state_id':'s',
                'document_id':'development','position':1,'tape_index':0,'session_id':'fixed','model_id':'qwen',
                'format_id':'q6-g64','regime':'warmup_trend','method_index':0},
                'block_number':i,'serial_position':0,'ordered_block_sha256':'c'*64,
                'hidden_sha256':'a'*64,'temperature_f32_bits':0x3f800000}
            methods[name].append({'pair_id':canonical_sha256(identity),'identity':identity,
                'elapsed_us':value,'raw_record_sha256':'d'*64})
    return {'format':'sec-warmup-window-v1','run_manifest_sha256':'b'*64,'methods':methods}


def test_positive_covariance_is_removed_by_explicit_matching():
    a=window({'dense':[100.,300.,500.,700.]});b=window({'dense':[110.,310.,510.,710.]})
    b['methods']['dense'].reverse()
    result=warmup_trend(a,b,precision_us=1000.,look=1)
    row=result['methods']['dense']
    assert row['difference_us']==10. and row['estimated_se_us']==0.
    assert row['difference_variance_us2']==0. and row['window_covariance_us2']==pytest.approx(200000/3)
    assert row['matched_pairs']==4 and result['stable'] and result['allowance_us']==250.


def test_negative_covariance_increases_paired_uncertainty():
    a=window({'dense':[100.,300.,500.,700.]});b=window({'dense':[700.,500.,300.,100.]})
    result=warmup_trend(a,b,precision_us=1000.,look=1);row=result['methods']['dense']
    assert row['difference_us']==0.
    assert row['difference_variance_us2']==pytest.approx(800000/3)
    assert row['window_covariance_us2']==pytest.approx(-200000/3)
    assert row['estimated_se_us']==pytest.approx(math.sqrt(200000/3))
    assert row['estimated_se_us']>row['unpaired_se_us']==pytest.approx(math.sqrt(100000/3))
    assert not result['stable']


@pytest.mark.parametrize('mutation',['missing','duplicate','repeat','order','hidden','tape','temperature','hash','manifest'])
def test_mismatched_window_identity_never_pairs_by_sorted_position(mutation):
    a=window({'dense':[100.,200.,300.,400.]});b=copy.deepcopy(a);rows=b['methods']['dense']
    if mutation=='missing':rows.pop()
    elif mutation=='duplicate':rows.append(copy.deepcopy(rows[0]))
    elif mutation=='manifest':b['run_manifest_sha256']='e'*64
    elif mutation=='hash':rows[0]['pair_id']='f'*64
    else:
        identity=rows[0]['identity']
        if mutation=='repeat':identity['member']['repeat']=99
        if mutation=='order':identity['serial_position']=1
        if mutation=='hidden':identity['hidden_sha256']='f'*64
        if mutation=='tape':identity['member']['sample_id']=9
        if mutation=='temperature':identity['temperature_f32_bits']=0x3f000000
        rows[0]['pair_id']=canonical_sha256(identity)
    with pytest.raises(ValueError):warmup_trend(a,b,precision_us=1000.,look=1)


def test_drift_and_each_method_still_control_stability():
    a=window({'dense':[100.]*4,'sec':[500.]*4})
    b=window({'dense':[101.]*4,'sec':[800.]*4})
    result=warmup_trend(a,b,precision_us=1000.,look=2)
    assert result['methods']['dense']['stable'] and not result['methods']['sec']['stable']
    assert not result['stable'] and result['allowance_us']==250.


@pytest.fixture
def journal_windows(tmp_path):
    from sec.benchmark import run_balanced_blocks
    from sec.pilot_measurement import make_schedule
    from sec.contracts import SampleResult
    class Method:
        config={};binding_id='fixture';guarantee='empirical_only'
        def __init__(self,name):self.method_id=name
        def sample(self,*args):return SampleResult(1,'native_finite',self.guarantee,None,{},None)
        def synchronize(self):pass
    methods=(Method('a'),Method('b'))
    states={'s':{'h':np.ones(2,np.float32),'provenance':{'document_id':'dev','position':3,'source_split':'validation'}}}
    schedule=make_schedule(methods,states,model='qwen',seed=1,session='fixed',repeats=4,tapes=1,
        used={},restart='original',format_id='q6-g64',regime='warmup_trend')
    paths=(tmp_path/'first',tmp_path/'second')
    for path in paths:run_balanced_blocks(methods,states,schedule,path)
    return paths


def test_real_window_normalization_matches_logical_identity_not_physical_path(journal_windows):
    from sec.pilot_measurement import normalize_warmup_window
    a,b=map(normalize_warmup_window,journal_windows)
    assert a['run_manifest_sha256']==b['run_manifest_sha256']
    assert a['directory']!=b['directory']
    for method in ('a','b'):
        assert {r['pair_id'] for r in a['methods'][method]}=={r['pair_id'] for r in b['methods'][method]}
        assert len(a['methods'][method])==4
        assert all(r['identity']['member']['method_id']==method for r in a['methods'][method])


@pytest.mark.parametrize('corruption',['hidden','raw_hash','order','manifest'])
def test_real_window_corruption_rejected_before_matching(journal_windows,corruption):
    from sec.pilot_measurement import normalize_warmup_window
    from sec.artifacts import read_verified_json,publish_json
    path=journal_windows[0]
    if corruption=='hidden':next(path.glob('hidden-*.npy')).write_bytes(b'changed bytes')
    elif corruption=='manifest':
        manifest=read_verified_json(path/'resume.json');manifest['method_order']['rule']['seed']+=1;publish_json(path/'resume.json',manifest)
    else:
        block=next((path/'blocks').iterdir());commit=read_verified_json(block/'commit.json');payload=read_verified_json(block/commit['payload'])
        if corruption=='raw_hash':payload['observations'][0]['raw_record_sha256']='f'*64
        else:payload['observations'].reverse()
        digest=canonical_sha256(payload);commit.update(sha256=digest,payload=f'observations-{digest}.json')
        publish_json(block/commit['payload'],payload);publish_json(block/'commit.json',commit)
    with pytest.raises(ValueError):normalize_warmup_window(path)


def test_zero_covariance_matches_independent_window_variance():
    a=window({'dense':[100.,100.,300.,300.]})
    b=window({'dense':[100.,300.,100.,300.]})
    row=warmup_trend(a,b,precision_us=1000.,look=1)['methods']['dense']
    assert row['window_covariance_us2']==0.
    assert row['estimated_se_us']==pytest.approx(math.sqrt(20000/3))
    assert row['estimated_se_us']==row['unpaired_se_us']
