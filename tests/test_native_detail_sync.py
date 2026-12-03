import pytest
from campaigns.elva_20261127.sync_native_detail import allowed


@pytest.mark.parametrize('path',['review.json','NATIVE_AUDIT.json','PRODUCTION_PREFLIGHT.json',
    'results/TWO_ARMS_COMPLETE.json','results/reduced_detail/history.json',
    'results/native_detail/epoch_12.json','results/native_detail/qualitative_final.json'])
def test_expected_small_own_metadata(path):assert allowed(path)


@pytest.mark.parametrize('path',['../review.json','/review.json','results/native_detail/best.pt',
    'results/native_detail/qualitative/best/patient.npz','results/native_detail/qualitative/best/patient.jpg',
    'results/unknown/history.json','results/native_detail/streams/epoch_01.json',
    'results/native_detail/epoch_13.json','cache/patient/image.npy'])
def test_no_checkpoint_array_image_or_other_identity(path):assert not allowed(path)
