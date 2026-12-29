import numpy as np
import pytest
import elworthy as e

def test_invalid_shape_and_nonfinite_rejected():
    states=np.ones((2,3)); good=np.ones((2,2)); bad=np.ones((1,2))
    for fn in [e.bel_weights_tangent_flow,e.bel_weights_tangent_flow_parallel]:
        with pytest.raises(ValueError):fn(states,bad,good,good,good,1.)
        with pytest.raises(ValueError):fn(states,good,good,good,good,np.inf)
        with pytest.raises(ValueError):fn(states,good,good*np.nan,good,good,1.)
        with pytest.raises(ValueError):fn(states,good,good*0.,good,good,1.)
    with pytest.raises(ValueError):e.price_and_delta_tangent_flow(states,bad,good,good,good,1.,"identity")
    with pytest.raises(ValueError):e.price_and_delta_constant_flow(np.ones(2),np.ones(2),np.inf,1.,"identity")
    with pytest.raises(ValueError):e.price_from_samples(np.array([np.nan]))

def test_parallel_snapshot_matches_serial_and_reference():
    rng=np.random.default_rng(62)
    states=np.ones((64,9))
    dw=rng.standard_normal((64,8))*np.sqrt(1/8)
    sg=np.full((64,8),0.5)
    dm=np.full((64,8),0.125)
    ds=np.full((64,8),0.25)
    # Verify non-contiguous views and caller-owned input never mutated.
    dw=dw[:,::-1]; old=dw.copy()
    y=np.ones(64); pi=np.zeros(64)
    for i in range(8):
        pi += y/sg[:,i]*dw[:,i]
        y += dm[:,i]*y/8+ds[:,i]*y*dw[:,i]
    a=e.bel_weights_tangent_flow(states,dw,sg,dm,ds,1.)
    b=e.bel_weights_tangent_flow_parallel(states,dw,sg,dm,ds,1.)
    np.testing.assert_array_equal(a,b)
    np.testing.assert_allclose(a,pi,rtol=1e-14,atol=1e-14)
    np.testing.assert_array_equal(dw,old)

def test_unbiased_sample_stderr_and_constant_weights():
    mean,se=e.price_from_samples(np.array([1.,3.]))
    assert mean==2. and se==1.
    _,se=e.price_from_samples(np.array([1.]))
    assert np.isnan(se)
    np.testing.assert_array_equal(e.bel_weights_constant_flow(np.array([1.,-2.]),2.,0.5),[1.,-2.])
