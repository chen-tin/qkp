import numpy as np
import qutip as qt
from experiments.spotcheck_open_system_native import conditional_density,trajectory_conditionals,trace_distance


def test_hidden_environment_must_be_averaged_before_conditional_normalization():
    # Orthogonal data components have very different outcome probabilities.
    states=np.stack([qt.tensor(qt.basis(3,0),qt.basis(4,0)).full().ravel(),
                     qt.tensor(qt.basis(3,1),qt.basis(4,1)).full().ravel()])
    rho=states.T@states.conj()/2
    for axis in ['q','p']:
        expected=conditional_density(rho,3,4,axis,[.2])
        kets=trajectory_conditionals(states,3,4,axis,[.2])
        actual=np.einsum('tyi,tyj->yij',kets,kets.conj())/2
        np.testing.assert_allclose(actual,expected,atol=1e-14)
        wrong=np.mean([np.outer(k[0],k[0].conj())/np.vdot(k[0],k[0]).real for k in kets],axis=0)
        correct=expected[0]/np.trace(expected[0])
        assert trace_distance(wrong,correct)>.3


def test_trace_distance_orthogonal_and_identical():
    a=np.diag([1.,0.]);b=np.diag([0.,1.])
    assert trace_distance(a,b)==1 and trace_distance(a,a)==0


def test_native_integer_seed_and_explicit_batched_child_mapping():
    from experiments.spotcheck_open_system_native import native_seed_sequence
    ket=(qt.basis(2,0)+qt.basis(2,1)).unit()
    c=[qt.destroy(2)]
    options=dict(progress_bar='',store_final_state=True,store_states=False,keep_runs_results=True)
    for seed in [2,7,19,42]:
        a=qt.mcsolve(0*qt.num(2),ket,[0,2],c,ntraj=1,seeds=seed,options=options).runs_final_states[0]
        b=qt.mcsolve(0*qt.num(2),ket,[0,2],c,ntraj=1,seeds=[native_seed_sequence(seed)],options=options).runs_final_states[0]
        assert abs(a.overlap(b))**2>1-1e-14


def test_zero_collapse_reference_density_remains_square():
    ket=(qt.basis(3,0)+.3j*qt.basis(3,2)).unit()
    # A ket/no-collapse request can dispatch to sesolve; an unconditional
    # density reference must explicitly start from the density matrix.
    density=qt.mesolve(qt.num(3),qt.ket2dm(ket),[0,.2],[],
                       options=dict(store_final_state=True,store_states=False)).final_state
    assert density.isoper and density.shape==(3,3)
    assert abs(density.tr()-1)<1e-12


def test_reporting_serializes_numpy_gate_and_na_without_stdout_failure(tmp_path,capsys):
    import json
    from experiments.spotcheck_open_system_native import write
    row=dict(key='ideal',all_job_gates_pass=np.bool_(True),
             gates=dict(reference_positive=np.bool_(True)),mean_ci95=None,
             frobenius_99pct_markov_bound=None,monte_carlo_applicable=False)
    write(tmp_path/'job.json',row)
    print(row['key'],row['all_job_gates_pass'],flush=True)
    stored=json.loads((tmp_path/'job.json').read_text())
    assert stored['gates']['reference_positive'] is True
    assert stored['mean_ci95'] is None and stored['frobenius_99pct_markov_bound'] is None
    assert 'ideal True' in capsys.readouterr().out
