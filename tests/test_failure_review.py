import numpy as np
import pytest
from campaigns.elva_20261127.build_failure_review import pixel_counts, failure_type

def test_counts_and_dice_are_exact():
    p=np.array([1,1,0,0],dtype=bool);g=np.array([1,0,1,0],dtype=bool)
    assert pixel_counts(p,g)=={'tp':1,'fp':1,'fn':1,'dice':.5}

def test_empty_case_convention_explicit():
    z=np.zeros((2,2),bool)
    assert pixel_counts(z,z)['dice']==1

def test_wrong_grid_refused():
    with pytest.raises(ValueError):pixel_counts(np.zeros((1,2),bool),np.zeros((2,2),bool))

@pytest.mark.parametrize('c,t',[(dict(tp=0,fn=9,fp=4),'complete miss'),(dict(tp=2,fn=10,fp=1),'under-segmentation'),(dict(tp=3,fn=1,fp=10),'over-segmentation / false positives'),(dict(tp=5,fn=5,fp=5),'mixed / boundary errors')])
def test_failure_categories(c,t):assert failure_type(c)==t
