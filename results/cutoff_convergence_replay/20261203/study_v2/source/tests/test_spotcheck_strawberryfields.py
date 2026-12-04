import numpy as np
from experiments.spotcheck_strawberryfields import gaussian_map,plan_config


def test_sum_coordinate_convention_and_zero_loss():
    X,Y=gaussian_map(.5,0,"q")
    # xxpp=(q_data,q_anc,p_data,p_anc)
    v=np.array([1.,2.,3.,4.]);out=X@v
    np.testing.assert_allclose(out,[1.,2.5,1.,4.])
    np.testing.assert_allclose(Y,0,atol=1e-14)
    X,_=gaussian_map(.5,0,"p")
    np.testing.assert_allclose(X@v,[0.,2.,3.,5.5])


def test_loss_map_and_noise_covariance_units():
    X,Y=gaussian_map(0,.08,hbar=2)
    np.testing.assert_allclose(X,np.eye(4)*np.exp(-.04),atol=1e-14)
    np.testing.assert_allclose(Y,np.eye(4)*(1-np.exp(-.08)),atol=1e-14)
    _,Yone=gaussian_map(0,.08,hbar=1)
    np.testing.assert_allclose(Y,2*Yone,atol=1e-14)


def test_registered_scope_and_nonzero_refinements():
    cfg=plan_config()
    assert cfg["gkp"]["cutoffs"]==[48,72]
    assert cfg["dissipative"]["trajectories"]==1024
    assert cfg["physical"]["dephasing_rate"]==0
