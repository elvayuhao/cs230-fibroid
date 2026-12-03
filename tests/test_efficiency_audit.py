import pytest
from tests.test_paired_dashboard import write
from campaigns.elva_20261127.audit_efficiency import require_complete
from campaigns.elva_20261127.audit_efficiency import check_stream_exposure
from fibroid.paired_continuation import batches
from tests.test_efficiency_runner import fixture as tiny_fixture


def fixture(root):
    for name in ('EFFICIENCY_COMPLETE.json','results/EFFICIENCY_COMPLETE.json'):
        write(root/name,{'status':'complete','execution':'efficiency_random_v1'})
    for percent in (10,25,50,100):
        write(root/f'results/labels{percent}/COMPLETE.json',{'status':'complete','completed_epochs':12,'test_pixels_loaded':0})


def test_complete_gate(tmp_path):
    fixture(tmp_path);require_complete(tmp_path)


@pytest.mark.parametrize('fault',['root_failure','arm_failure','missing','epochs','test'])
def test_incomplete_gate(tmp_path,fault):
    fixture(tmp_path)
    if fault=='root_failure':write(tmp_path/'FAILED.json',{})
    elif fault=='arm_failure':write(tmp_path/'results/labels10/FAILED.json',{})
    elif fault=='missing':(tmp_path/'results/labels50/COMPLETE.json').unlink()
    else:
        x={'status':'complete','completed_epochs':11 if fault=='epochs' else 12,'test_pixels_loaded':1 if fault=='test' else 0}
        write(tmp_path/'results/labels100/COMPLETE.json',x)
    with pytest.raises((AssertionError,FileNotFoundError)):require_complete(tmp_path)


def test_independent_sampler_replay():
    train,_,_,_=tiny_fixture()
    stream=[r for _,_,r in batches(train,1,2,1,0,3)]
    check_stream_exposure(stream,train,1,steps=3,batch_size=2)
    stream[0]['identities'][0][1]=100
    with pytest.raises(AssertionError):check_stream_exposure(stream,train,1,steps=3,batch_size=2)


def test_changed_sampler_is_rejected():
    train,_,_,_=tiny_fixture()
    stream=[r for _,_,r in batches(train,1,2,2,0,3)]
    with pytest.raises(AssertionError):check_stream_exposure(stream,train,1,steps=3,batch_size=2)
