import ast
import numpy as np
from experiments.spotcheck_gqf import repair_constructor_docstring,trace_distance,superposition_analytic


def test_docstring_repair_leaves_numerical_methods_unchanged():
    source="class MESolve:\n    def __init__(self):\n    '''\n    doc\n    '''\n        pass\n    def f_fast(self, x):\n        return x\n    def RK4(self, x):\n        return x\n"
    fixed=repair_constructor_docstring(source)
    ast.parse(fixed)
    assert fixed.split("    def f_fast",1)[1]==source.split("    def f_fast",1)[1]


def test_analytic_loss_state_is_positive_and_normalized():
    for eta in [0,.5,1]:
        rho=superposition_analytic(8,eta)
        np.testing.assert_allclose(np.trace(rho),1)
        assert np.linalg.eigvalsh(rho).min()>=-1e-15
        assert trace_distance(rho,rho)==0
