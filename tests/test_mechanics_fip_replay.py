"""Exercise the FIP replay-to-aggregation contract without external paper data."""

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

pytestmark = pytest.mark.mpi_skip()


@pytest.mark.parametrize(
    "command,limit,parity_error,checkpoint_change",
    [
        ("replay", None, False, "published"),
        ("evaluate", None, False, "published"),
        ("replay", 2, False, "published"),
        ("replay", 99, False, "published"),
        ("replay", None, True, "published"),
        ("replay", None, False, "valid"),
        ("evaluate", None, False, "valid"),
        ("replay", None, False, "repeat"),
        ("replay", None, False, "fold"),
        ("replay", None, False, "arm"),
        ("replay", None, False, "graphs"),
        ("replay", None, False, "partitions"),
        ("replay", None, False, "fitted_preprocessing.pkl"),
        ("replay", None, False, "fitting_statistics.npz"),
        ("replay", None, False, "preparation.json"),
        ("replay", None, False, "configuration"),
        ("replay", None, False, "missing_configuration"),
        ("replay", None, False, "missing_fingerprints"),
        ("replay", None, False, "missing_repeat"),
        ("replay", None, False, "missing_fold"),
        ("replay", None, False, "missing_arm"),
    ],
)
def test_fip_replay_calibration_and_aggregation(
    tmp_path, command, limit, parity_error, checkpoint_change
):
    # Isolate historical flat module names, while exercising the real evaluator,
    # Ridge calibration, checkpoint load, NPZ writer and aggregation reader.
    base = (
        Path(__file__).resolve().parents[1]
        / "examples/mechanics/fatigue_indicator_prediction"
    )
    script = """
import argparse
import copy
import json
import os
from pathlib import Path

import numpy as np
import torch
import aggregate
import run

root = Path(os.environ["FIP_REPLAY_TEST_ROOT"])
case = json.loads(os.environ["FIP_REPLAY_TEST_CASE"])
part = dict(stopping=list(range(12)), evaluation=[20, 22, 21])
inp = dict(part=part, cfg={"Architecture": {"hidden_dim": 8}}, stat=dict(
    grain_case_sd=np.ones(4), sd_by_size=np.ones((1, 4))))
calls, loaded = [], []
require_loaded = False
fingerprints = {name: "expected-" + name for name in (
    "graphs", "partitions", "fitted_preprocessing.pkl",
    "fitting_statistics.npz", "preparation.json")}
custom = case["checkpoint_change"] != "published"

class Model(torch.nn.Linear):
    def __init__(self):
        super().__init__(1, 1)

    def load_state_dict(self, state, strict=True):
        loaded.append(strict)
        return super().load_state_dict(state, strict=strict)

def infer(model, inputs, subset):
    if require_loaded:
        assert loaded == [True], "Inference must follow strict checkpoint loading"
    calls.append(subset)
    ids = np.asarray(inputs["part"][subset], dtype=np.int64)
    truth = ids[:, None].astype(float) + np.arange(4)[None, :]
    return dict(
        cases=np.asarray(aggregate.CASES),
        dataset_idx=ids,
        y_true=truth,
        direct_prediction=truth + 0.05,
        pred_peak=truth + 0.1,
        offsets=np.arange(len(ids) + 1),
        size_bucket=np.zeros(len(ids), dtype=np.int64),
        bridge_eligible=np.ones(truth.shape, dtype=bool),
        raw_eligible_bridge=truth * 2 + 1,
        fitting_maximum_mean=np.zeros((1, 4)),
    )

reference = infer(None, inp, "evaluation")
if case["parity_error"]:
    reference["direct_prediction"] += 1
calls.clear()
model = torch.nn.Linear(1, 1)
archive = root / "final_models/fixed_joint/repeat0_fold0/G"
(archive / "endpoints").mkdir(parents=True)
checkpoint = archive / "best_joint.pt"
torch.save(dict(model_state_dict=model.state_dict()), checkpoint)
(archive / "selection.json").write_text(json.dumps(
    {"candidates": {"best_joint": {"sha256": run.recipe.sha(checkpoint)}}}))
np.savez(archive / "endpoints/evaluation.npz", **reference)
run.data_path = lambda path: root / path
run.input_fingerprints = lambda args: fingerprints
run.recipe.read_inputs = lambda repeat, fold: copy.deepcopy(inp)
run.recipe.construct = lambda inputs, arm, device: (Model(), {})
run.outputs.infer = infer
out = root / "runs/repeat0_fold0"
out.mkdir(parents=True)
args = argparse.Namespace(
    command=case["command"], limit=case["limit"], repeat=0, fold=0, arm="G",
    checkpoint=None, prepared_root=None, device="cpu", out=out)

require_loaded = True
expected_error = None
if custom:
    state = dict(
        model_state_dict=model.state_dict(), repeat=0, fold=0, arm="G",
        input_fingerprints=copy.deepcopy(fingerprints),
        configuration=copy.deepcopy(inp["cfg"]))
    change = case["checkpoint_change"]
    if change in ("repeat", "fold", "arm"):
        state[change] = "GM" if change == "arm" else 1
        expected_error = "Checkpoint " + change + " does not match requested"
    elif change.startswith("missing_") and change[8:] in ("repeat", "fold", "arm"):
        name = change[8:]
        state.pop(name)
        expected_error = "Checkpoint " + name + " does not match requested"
    elif change in fingerprints:
        state["input_fingerprints"][change] = "different"
        expected_error = "Checkpoint data/preprocessing identities differ"
    elif change == "missing_fingerprints":
        state.pop("input_fingerprints")
        expected_error = "Checkpoint data/preprocessing identities differ"
    elif change == "configuration":
        state["configuration"]["Architecture"]["hidden_dim"] = 16
        expected_error = "Checkpoint configuration differs"
    elif change == "missing_configuration":
        state.pop("configuration")
        expected_error = "Checkpoint configuration differs"
    else:
        assert change == "valid"
    args.checkpoint = root / "custom.pt"
    torch.save(state, args.checkpoint)

    def reject_published_archive_access(path):
        raise AssertionError("Custom checkpoint consulted published archive: " + str(path))

    run.data_path = reject_published_archive_access

if expected_error:
    try:
        run.replay(args)
    except ValueError as exc:
        assert expected_error in str(exc)
    else:
        raise AssertionError("Accepted mismatched custom checkpoint")
    assert loaded == [], "Invalid checkpoint weights were applied"
    assert calls == [], "Invalid checkpoint reached inference"
    assert not list(out.iterdir()), "Invalid checkpoint wrote evaluation artifacts"
    raise SystemExit(0)

if case["parity_error"]:
    try:
        run.replay(args)
    except AssertionError as exc:
        assert "Published checkpoint parity failed" in str(exc)
    else:
        raise AssertionError("Accepted mismatched published predictions")
else:
    run.replay(args)

record = json.loads((out / "replay.json").read_text())
assert loaded == [True]
if custom:
    assert "published_parity_passed" not in record
    assert record["input_fingerprints"] == fingerprints
    assert record["checkpoint_sha256"] == run.recipe.sha(args.checkpoint)
else:
    assert record["published_parity_passed"] == (not case["parity_error"])
full = case["limit"] is None
assert record["full_evaluation"] == full
assert calls == (["stopping", "evaluation"] if full else ["evaluation"])
assert part["evaluation"] == [20, 22, 21]
with np.load(out / "predictions.npz", allow_pickle=False) as saved:
    assert ("calibrated_bridge" in saved) == full
    expected_ids = part["evaluation"] if full else part["evaluation"][:case["limit"]]
    np.testing.assert_array_equal(saved["dataset_idx"], expected_ids)
assert (out / "metrics.json").exists() == full
assert (out / "calibration.json").exists() == full
if full:
    calibration = json.loads((out / "calibration.json").read_text())
    assert len(calibration) == 4
    for fitted in calibration:
        assert fitted["calibration_ids"] == part["stopping"]
        assert not set(fitted["calibration_ids"]) & set(part["evaluation"])
    metrics = json.loads((out / "metrics.json").read_text())
    assert set(metrics) == {"direct_prediction", "calibrated_bridge"}

if full and not case["parity_error"]:
    path = aggregate.prediction_path(out.parent, 0, 0, "G")
    fields = aggregate.read_fold(path, part["evaluation"])
    assert np.isfinite(fields["calibrated_bridge"]).all()
else:
    try:
        aggregate.prediction_path(out.parent, 0, 0, "G")
    except ValueError as exc:
        expected = "Published checkpoint parity failed" if full else "Limited replay"
        assert expected in str(exc)
    else:
        raise AssertionError("Accepted incomplete or failed replay")
"""
    env = os.environ.copy()
    env.update(
        FIP_REPLAY_TEST_ROOT=str(tmp_path),
        FIP_REPLAY_TEST_CASE=json.dumps(
            dict(
                command=command,
                limit=limit,
                parity_error=parity_error,
                checkpoint_change=checkpoint_change,
            )
        ),
        PYTHONPATH=str(base) + os.pathsep + env.get("PYTHONPATH", ""),
        CUDA_VISIBLE_DEVICES="-1",
    )
    result = subprocess.run(
        [sys.executable, "-c", script], env=env, text=True, capture_output=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_fip_aggregation_explains_missing_calibrated_bridge(tmp_path):
    from examples.mechanics.fatigue_indicator_prediction.aggregate import (
        CASES,
        read_fold,
    )

    path = tmp_path / "predictions.npz"
    np.savez(
        path,
        cases=CASES,
        dataset_idx=[0, 1],
        y_true=np.ones((2, 4)),
        direct_prediction=np.ones((2, 4)),
    )
    with pytest.raises(
        ValueError, match="Missing prediction fields.*calibrated_bridge"
    ):
        read_fold(path, [0, 1])
