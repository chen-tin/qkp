import numpy as np
from experiments.statistical_benchmark import config,dataset,paired,wilson,holm,sensitivity


def test_split_separation_and_shared_reproducible_noise():
    cfg=config("smoke")
    a,_=dataset(cfg,"train",0)
    b,_=dataset(cfg,"train",0)
    c,_=dataset(cfg,"validation",0)
    np.testing.assert_array_equal(a["d"],b["d"])
    assert not np.array_equal(a["d"][:len(c["d"])],c["d"])


def test_zero_counts_and_zero_discordance_keep_nonzero_uncertainty():
    ci=wilson(0,2048)
    assert 0 <= ci[0] < ci[1] < .01
    p=paired(np.zeros(100,bool),np.zeros(100,bool))
    assert p["difference"]==0 and p["ci95"][0]<0<p["ci95"][1]
    assert p["exact_mcnemar_p"]==1


def test_pair_direction_and_holm_multiplicity():
    p=paired(np.array([1,0,0,0]),np.array([1,1,1,0]))
    assert p["difference"]==-.5 and p["better"]==2 and p["worse"]==0
    rows=[{"paired_vs_nominal":{"exact_mcnemar_p":v}} for v in [.01,.04,.2]]
    holm(rows)
    np.testing.assert_allclose([r["paired_vs_nominal"]["holm_p"] for r in rows],[.03,.08,.2])


def test_resolution_sensitivity_is_not_sampling_uncertainty():
    s=sensitivity(np.array([[.1,.49],[.9,.8]]),np.array([[.1,.51],[.9,.8]]))
    assert s["terminal_decision_disagreements"]==1
    assert s["episodes"]==2 and "ci95" not in s


def test_end_to_end_smoke_keeps_all_arms_and_replayable_predictions(tmp_path):
    import json
    import torch
    from experiments.statistical_benchmark import write_json,run_benchmark
    cfg=config("smoke")
    write_json(tmp_path/"config.json",cfg)
    write_json(tmp_path/"source_manifest.json",{})
    write_json(tmp_path/"status.json",dict(status="prepared"))
    previous=torch.get_num_threads()
    try:
        run_benchmark(tmp_path)
    finally:
        torch.set_num_threads(previous)
    status=json.loads((tmp_path/"status.json").read_text())
    results=json.loads((tmp_path/"results.json").read_text())
    assert status["status"]=="complete" and not results["failures"]
    assert len(results["rows"])==2*(7+6*len(cfg["seeds"]))
    for row in results["rows"]:
        pred=np.load(tmp_path/row["prediction_file"])
        assert int(pred["errors"][:,-1].sum())==row["errors"]
        if "probabilities" in pred:
            truth=np.load(tmp_path/"raw"/(row["scenario"]+".npz"))["labels"]
            np.testing.assert_array_equal(truth^(pred["probabilities"]>.5),pred["errors"])
    adaptive=next(r for r in results["rows"] if r["method"]=="learned_markov")
    assert adaptive["inference_s"]>=adaptive["diagnostics"]["shared_expert_extraction_s"]
