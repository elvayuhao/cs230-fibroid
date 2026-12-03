"""Synthetic check of the unchanged cache image path, not real raw-data audit."""
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from fibroid import data


@pytest.mark.parametrize('size', [8,16,24])
def test_cached_image_values_independent_of_valid_mask_contents(size):
    image=np.random.default_rng(2026).normal(size=(16,16,3)).astype(np.float32)
    masks=[np.zeros(image.shape,dtype=np.uint8),
           np.full(image.shape,3,dtype=np.uint8),
           np.random.default_rng(4).integers(0,5,size=image.shape,dtype=np.uint8)]
    outputs=[]
    for mask in masks:
        with patch.object(data,'_only',side_effect=[Path('fixture_t2.nii.gz'),Path('fixture_seg.nii.gz')]), \
             patch.object(data,'read_nifti',side_effect=[(image.copy(),(.8,.8,3.)),(mask,(1.,1.,1.))]):
            outputs.append(data.preprocess_case(Path('synthetic_unused_train'),size))
    assert all(np.array_equal(item['image'],outputs[0]['image']) for item in outputs[1:])
    assert outputs[0]['image'].shape==(3,size,size)
    assert not np.array_equal(outputs[0]['mask'],outputs[1]['mask'])


def test_historical_cache_creation_still_requires_annotation_validity():
    image=np.zeros((8,8,2),dtype=np.float32)
    mask=np.full_like(image,5,dtype=np.uint8)
    with patch.object(data,'_only',side_effect=[Path('fixture_t2.nii.gz'),Path('fixture_seg.nii.gz')]), \
         patch.object(data,'read_nifti',side_effect=[(image,(1.,1.,1.)),(mask,(1.,1.,1.))]), \
         pytest.raises(ValueError,match='mask values'):
        data.preprocess_case(Path('synthetic_unused_train'),8)
