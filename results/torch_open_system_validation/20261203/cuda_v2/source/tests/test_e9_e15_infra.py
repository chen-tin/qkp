"""Regression tests for the 2026-11-28 E9-E15 infrastructure fixes
(docs/e9_e15_audit_2026-11-28.md)."""

import json

import numpy as np

from experiments import archive_raw, common


def _ckpt(tmp_path, config, **extra):
    path = tmp_path / "m.pt"
    path.write_bytes(b"x")
    common.write_sidecar(path, config, extra=extra)
    return path


def test_time_capped_checkpoint_is_not_training_complete(tmp_path, monkeypatch):
    monkeypatch.setenv("QKP_MODE", "full")
    cfg = dict(name="lstm_hw_s0", time_cap=1800.0)
    capped = _ckpt(tmp_path, cfg, stop_reason="time_cap")
    assert common.is_complete(capped, cfg)          # digest matches ...
    assert not common.training_complete(capped, cfg)  # ... but it must retrain
    for reason in ("max_epochs", "early_stop", None):
        p = _ckpt(tmp_path, cfg, **({} if reason is None else dict(stop_reason=reason)))
        assert common.training_complete(p, cfg)
    assert not common.training_complete(tmp_path / "missing.pt", cfg)


def test_epoch_timing_flags_the_lstm_hw_s0_stall():
    # lstm_hw_s0's recorded per-epoch durations: 24 normal epochs, then a 33,755 s one.
    durs = [36, 43, 42, 43, 37, 36, 36, 36, 36, 38, 36, 38, 36, 36, 33, 27, 29, 28, 37, 39,
            39, 39, 39, 39, 33755]
    t = common.epoch_timing(np.cumsum(durs))
    assert t["epochs"] == 25 and t["stall_epochs"] == [24]
    assert t["epoch_seconds_max"] == 33755
    # lstm_hw_s1 (normal run, early epochs faster) has no stall
    s1 = [18, 18, 22] + [37] * 37
    assert common.epoch_timing(np.cumsum(s1))["stall_epochs"] == []
    assert common.epoch_timing([])["epochs"] == 0


def test_archive_raw_copies_and_verifies(tmp_path):
    root = tmp_path / "repo"
    (root / "results/cache/E14").mkdir(parents=True)
    (root / "results/cache/E14/a.npz").write_bytes(b"abc")
    (root / "results/cache/E14/a.npz.lock").write_bytes(b"")
    (root / "checkpoints").mkdir()
    (root / "checkpoints/m.pt").write_bytes(b"model")
    snap, m = archive_raw.archive(tmp_path / "arch", label="t", root=root)
    assert m["all_verified"] and m["n_files"] == 2 and m["total_bytes"] == 8
    paths = {f["path"] for f in m["files"]}
    assert paths == {"results/cache/E14/a.npz", "checkpoints/m.pt"}
    assert (snap / "results/cache/E14/a.npz").read_bytes() == b"abc"
    assert json.loads((snap / "MANIFEST.json").read_text())["n_files"] == 2


def test_e15_summary_gets_sidecar_and_e14_rows_carry_trials(tmp_path, monkeypatch):
    from experiments import run_binary, run_continuous
    monkeypatch.setenv("QKP_MODE", "quick")
    rng = np.random.default_rng(0)
    rec = lambda: rng.random((50, 30)) < 0.05
    monkeypatch.setattr(run_continuous, "out_dir", lambda *a, **k: tmp_path)
    monkeypatch.setattr(run_continuous, "load_point",
                        lambda p: {run_continuous.REF: rec(), "NL": rec()})
    run_continuous.analyze()
    out = tmp_path / "E15_summary.json"
    meta = json.loads(common.sidecar_path(out).read_text())
    assert meta["config"]["exp"] == "E15" and meta["config"]["code"] == run_continuous.CODE_HASH
    assert all(r["trials"] == 50 for r in json.loads(out.read_text()))

    monkeypatch.setattr(run_binary, "out_dir", lambda *a, **k: tmp_path)
    monkeypatch.setattr(run_binary, "load_point",
                        lambda pt: {run_binary.REF: rec(), "sBs": rec()})
    rows = run_binary.analyze()
    assert rows and all(r["trials"] == 50 and r["rounds"] == 30 for r in rows)
    assert common.sidecar_path(tmp_path / "E14_summary.json").exists()
