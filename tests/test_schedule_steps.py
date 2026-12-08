"""Per-stream denoising step counts (``video_steps`` / ``action_steps``).

Rule under test: each stream builds its own sigma grid at its own step
count; the paired schedule is the union of both streams' progress
boundaries ``k / n_stream``. At each event the stepping stream advances to
its next grid sigma while the other holds its current sigma (a plateau the
joint loop's ``video_stepping`` / ``action_stepping`` gates already
understand). The schedule ends with the ``(0.0, 0.0)`` sentinel, and
``video_steps == action_steps == num_steps`` reproduces the legacy
schedule bit-for-bit.
"""

import math

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from openwam.deploy.denoise_schedule import (
    make_schedule,
    resolve_step_counts,
    schedule_sync,
    schedule_variance_shift,
)


def _two_schedulers():
    from openwam.model.action_backbone.scheduler import ActionScheduler
    from openwam.model.video_backbone.wan.shared.diffusion import FlowMatchScheduler

    return FlowMatchScheduler("Wan"), ActionScheduler()


class _StubScheduler:
    num_train_timesteps = 1000


def _unique(series):
    """Collapse consecutive holds, leaving the stream's own grid values."""
    return [x for i, x in enumerate(series) if i == 0 or x != series[i - 1]]


# ---------------------------------------------------------------------------
# Equal counts: bit-for-bit legacy behavior
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_equal_explicit_counts_are_bitwise_legacy(mode):
    v, a = _two_schedulers()
    kwargs = {"num_steps": 20, "shift": 5.0, "shift_video": 3.0}
    if mode == "async":
        kwargs.update(lead="action", alpha=9.0, offset=0.3)
    legacy = make_schedule(mode, v, a, **kwargs)
    explicit = make_schedule(mode, v, a, video_steps=20, action_steps=20, **kwargs)
    assert explicit == legacy  # exact float equality, not approx


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_none_counts_are_bitwise_legacy(mode):
    v, a = _two_schedulers()
    kwargs = {"num_steps": 16, "shift": 5.0}
    if mode == "async":
        kwargs.update(lead="video", alpha=4.0)
    legacy = make_schedule(mode, v, a, **kwargs)
    assert make_schedule(mode, v, a, video_steps=None, action_steps=None, **kwargs) == legacy


def test_shared_num_steps_override_still_applies_to_both():
    v, a = _two_schedulers()
    baseline = make_schedule("sync", v, a, num_steps=12, shift=5.0)
    assert make_schedule("sync", v, a, num_steps=12, shift=5.0, video_steps=12, action_steps=12) == baseline


# ---------------------------------------------------------------------------
# Unequal counts: merged-grid structure
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("nv", "na"), [(10, 4), (4, 10), (3, 5), (7, 7)])
def test_unequal_sync_merges_own_grids(nv, na):
    v, a = _two_schedulers()
    res = make_schedule("sync", v, a, num_steps=99, shift=5.0, shift_video=3.0, video_steps=nv, action_steps=na)

    assert len(res) == nv + na - math.gcd(nv, na) + 1  # union of boundaries + sentinel
    assert res[-1] == (0.0, 0.0)

    v_ref, a_ref = _two_schedulers()
    v_ref.set_timesteps(nv, shift=3.0)
    a_ref.set_timesteps(na, shift=5.0)
    assert _unique([tv for tv, _ in res[:-1]]) == v_ref.timesteps.tolist()
    assert _unique([ta for _, ta in res[:-1]]) == a_ref.timesteps.tolist()

    v_ts = [tv for tv, _ in res[:-1]]
    a_ts = [ta for _, ta in res[:-1]]
    assert v_ts == sorted(v_ts, reverse=True)
    assert a_ts == sorted(a_ts, reverse=True)
    assert res[0] == (v_ref.timesteps[0].item(), a_ref.timesteps[0].item())


def test_unequal_sync_holds_frozen_stream_between_its_boundaries():
    """nv=4, na=2: action updates only at u=0.5 and u=1.0."""
    v, a = _two_schedulers()
    res = schedule_sync(v, a, num_steps=4, shift=5.0, video_steps=4, action_steps=2)
    # boundaries: 0, 1/4, 1/2, 3/4 -> 4 pairs + sentinel
    assert len(res) == 5
    a_ts = [ta for _, ta in res]
    assert a_ts[0] == a_ts[1]  # action held while video steps at u=1/4
    assert a_ts[1] > a_ts[2]  # action steps at u=1/2
    assert a_ts[2] == a_ts[3]  # action held while video steps at u=3/4
    assert a_ts[-1] == 0.0


@pytest.mark.parametrize("lead", ["video", "action"])
def test_unequal_async_alpha1_offset0_matches_unequal_sync_bitwise(lead):
    v, a = _two_schedulers()
    sync = make_schedule("sync", v, a, num_steps=50, shift=5.0, shift_video=3.0, video_steps=10, action_steps=4)
    async_ = make_schedule(
        "async", v, a, num_steps=50, shift=5.0, shift_video=3.0, video_steps=10, action_steps=4, lead=lead, alpha=1.0
    )
    assert async_ == sync  # exact float equality, not approx


@pytest.mark.parametrize("lead", ["video", "action"])
def test_unequal_async_each_stream_rides_own_curve_grid(lead):
    v, a = _StubScheduler(), _StubScheduler()
    nv, na, alpha = 10, 4, 9.0
    res = schedule_variance_shift(v, a, num_steps=50, lead=lead, alpha=alpha, video_steps=nv, action_steps=na)
    assert len(res) == nv + na - math.gcd(nv, na) + 1
    assert res[-1] == (0.0, 0.0)

    def _alpha_shift(u, shift):
        return shift * u / (1.0 + (shift - 1.0) * u)

    lead_n, lag_n = (nv, na) if lead == "video" else (na, nv)
    s_lead = torch.linspace(1.0, 0.0, lead_n + 1)[:-1]
    s_lag = torch.linspace(1.0, 0.0, lag_n + 1)[:-1]
    lead_grid = (_alpha_shift(_alpha_shift(s_lead, 1.0 / alpha), 5.0) * 1000).tolist()
    lag_grid = (_alpha_shift(s_lag, 5.0) * 1000).tolist()
    lead_idx = 0 if lead == "video" else 1
    lag_idx = 1 - lead_idx
    assert _unique([p[lead_idx] for p in res[:-1]]) == lead_grid
    assert _unique([p[lag_idx] for p in res[:-1]]) == lag_grid

    v_ts = [tv for tv, _ in res[:-1]]
    a_ts = [ta for _, ta in res[:-1]]
    assert v_ts == sorted(v_ts, reverse=True)
    assert a_ts == sorted(a_ts, reverse=True)
    # The lead curve is strictly cleaner somewhere on the trajectory.
    if lead == "action":
        assert any(ta < tv for tv, ta in res[:-1])
    else:
        assert any(tv < ta for tv, ta in res[:-1])


def test_unequal_async_offset_pins_lag_on_own_progress():
    v, a = _StubScheduler(), _StubScheduler()
    # na=4, offset=0.5: lag action sigma stays 1.0 for j/4 <= 0.5 (j=0,1,2),
    # i.e. at every merged event with progress < 0.75 (12 events at nv=16).
    res = make_schedule(
        "async", v, a, num_steps=50, lead="video", alpha=9.0, offset=0.5, video_steps=16, action_steps=4
    )
    a_ts = [ta for _, ta in res[:-1]]
    assert all(t == 1000.0 for t in a_ts[:12])
    assert all(t < 1000.0 for t in a_ts[12:])
    # The lag grid [1, 1, 1, 0.5] collapses to two unique values.
    assert len(_unique(a_ts)) == 2
    assert res[-1] == (0.0, 0.0)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["video_steps", "action_steps", "num_steps"])
@pytest.mark.parametrize("bad", [0, -3, 2.5, "8", True, float("nan")])
def test_invalid_step_counts_rejected(name, bad):
    v, a = _StubScheduler(), _StubScheduler()
    with pytest.raises(ValueError, match="positive integer"):
        make_schedule("sync", v, a, **{name: bad})


def test_resolve_step_counts():
    assert resolve_step_counts(8) == (8, 8)
    assert resolve_step_counts(8, None, None) == (8, 8)
    assert resolve_step_counts(8, 10, 4) == (10, 4)
    assert resolve_step_counts(8, video_steps=6) == (6, 8)
    with pytest.raises(ValueError, match="video_steps"):
        resolve_step_counts(8, 0, None)
    with pytest.raises(ValueError, match="action_steps"):
        resolve_step_counts(8, None, -1)


# ---------------------------------------------------------------------------
# action_solver forwarding (solver math itself is owned by ActionScheduler)
# ---------------------------------------------------------------------------


class _SolverRecordingScheduler:
    num_train_timesteps = 1000

    def __init__(self):
        self.seen_kwargs = None
        self.timesteps = None

    def set_timesteps(self, num_inference_steps, shift=5.0, **kwargs):
        self.seen_kwargs = dict(kwargs)
        sigmas = torch.linspace(1.0, 0.0, num_inference_steps + 1)[:-1]
        sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
        self.timesteps = sigmas * self.num_train_timesteps


def test_action_solver_forwarded_only_when_set():
    v, a = _SolverRecordingScheduler(), _SolverRecordingScheduler()
    make_schedule("sync", v, a, num_steps=4)
    assert "solver" not in a.seen_kwargs
    assert "solver" not in v.seen_kwargs

    make_schedule("sync", v, a, num_steps=4, action_solver="dpm2")
    assert a.seen_kwargs["solver"] == "dpm2"
    assert "solver" not in v.seen_kwargs


def test_action_solver_forwarded_with_unequal_counts():
    v, a = _SolverRecordingScheduler(), _SolverRecordingScheduler()
    make_schedule("sync", v, a, num_steps=10, video_steps=10, action_steps=2, action_solver="dpm2")
    assert a.seen_kwargs["solver"] == "dpm2"
    assert len(a.timesteps) == 2
    assert len(v.timesteps) == 10


def test_action_solver_rejected_under_async():
    v, a = _StubScheduler(), _StubScheduler()
    with pytest.raises(ValueError, match="action_solver"):
        make_schedule("async", v, a, num_steps=8, alpha=3.0, action_solver="dpm2")


# ---------------------------------------------------------------------------
# Engine plumbing: cfg.inference + per-request conditions
# ---------------------------------------------------------------------------


class _RecordingScheduler:
    num_train_timesteps = 1000

    def __init__(self):
        self.calls = []
        self.timesteps = None

    def set_timesteps(self, num_inference_steps, shift=5.0, **kwargs):
        self.calls.append((num_inference_steps, dict(kwargs)))
        sigmas = torch.linspace(1.0, 0.0, num_inference_steps + 1)[:-1]
        sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
        self.timesteps = sigmas * self.num_train_timesteps


class _RecordingArchitecture:
    def __init__(self):
        self.video_scheduler = _RecordingScheduler()
        self.action_scheduler = _RecordingScheduler()
        self.seen_kwargs = None

    def generate(self, **kwargs):
        self.seen_kwargs = kwargs
        return {"video": None, "actions": np.zeros((1, 4), dtype=np.float32)}


def _engine(inference):
    from openwam.deploy.engine import JointInferenceEngine

    cfg = OmegaConf.create({"inference": inference})
    arch = _RecordingArchitecture()
    return JointInferenceEngine(cfg=cfg, architecture=arch), arch


def test_engine_per_stream_steps_from_cfg():
    engine, arch = _engine({"denoise_steps": 10, "video_denoise_steps": 6, "action_denoise_steps": 2})
    engine.generate({})
    schedule = arch.seen_kwargs["schedule"]
    assert len(schedule) == 6 + 2 - math.gcd(6, 2) + 1
    assert arch.seen_kwargs["num_inference_steps"] == 6
    assert arch.video_scheduler.calls[-1][0] == 6
    assert arch.action_scheduler.calls[-1][0] == 2


def test_engine_conditions_override_cfg_steps():
    engine, arch = _engine({"denoise_steps": 10, "video_denoise_steps": 6, "action_denoise_steps": 2})
    engine.generate({"video_denoise_steps": 9, "action_denoise_steps": 3})
    assert len(arch.seen_kwargs["schedule"]) == 9 + 3 - math.gcd(9, 3) + 1
    assert arch.seen_kwargs["num_inference_steps"] == 9


def test_engine_denoise_steps_override_feeds_both_streams():
    engine, arch = _engine({"denoise_steps": 10})
    engine.generate({"denoise_steps": 5})
    assert len(arch.seen_kwargs["schedule"]) == 6  # 5 pairs + sentinel
    assert arch.seen_kwargs["num_inference_steps"] == 5


def test_engine_default_path_unchanged():
    engine, arch = _engine({"denoise_steps": 8})
    engine.generate({})
    v, a = _two_schedulers()
    legacy = make_schedule("sync", v, a, num_steps=8, shift=5.0)
    assert arch.seen_kwargs["schedule"] == legacy
    assert arch.seen_kwargs["num_inference_steps"] == 8


def test_engine_forwards_action_solver_from_cfg_and_conditions():
    engine, arch = _engine({"denoise_steps": 4, "action_solver": "dpm2"})
    engine.generate({})
    assert arch.action_scheduler.calls[-1][1].get("solver") == "dpm2"
    assert "solver" not in arch.video_scheduler.calls[-1][1]

    engine, arch = _engine({"denoise_steps": 4})
    engine.generate({"action_solver": "dpm2"})
    assert arch.action_scheduler.calls[-1][1].get("solver") == "dpm2"


@pytest.mark.parametrize(
    ("inference", "match"),
    [
        ({"denoise_steps": 8, "video_denoise_steps": 0}, "video_denoise_steps"),
        ({"denoise_steps": 8, "action_denoise_steps": 2.5}, "action_denoise_steps"),
        ({"denoise_steps": 0}, "denoise_steps"),
        ({"denoise_steps": 8, "denoise_mode": "async", "action_solver": "dpm2"}, "action_solver"),
    ],
)
def test_engine_rejects_invalid_step_config_at_startup(inference, match):
    with pytest.raises(ValueError, match=match):
        _engine(inference)
