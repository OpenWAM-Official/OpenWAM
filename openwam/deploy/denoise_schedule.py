"""Schedule generator composing two backbone-owned schedulers.

This module knows nothing about flow-matching math or specific backbone
formulas. It receives two scheduler references (video and action,
typically pulled from the architecture) and asks each to produce its own
timestep series via the duck-typed minimum interface:

    scheduler.set_timesteps(num_inference_steps, shift=...)
    scheduler.timesteps    # 1-D tensor / array

``schedule_sync`` returns a list of ``(t_video, t_action)`` pairs
describing the per-iteration noise levels for the joint denoising loop,
terminated with a ``(0.0, 0.0)`` sentinel.

Two denoising modes are supported:

- ``sync``           — both streams advance in lockstep on their own
  deterministic timestep series (default; unchanged behavior).
- ``async``          — Latent-Forcing-style trajectory: one
  stream denoises earlier than the other along an alpha-shift curve
  (``alpha``, arXiv:2602.11401) and/or a linear ``offset`` delaying the
  lag stream, with ``lead`` choosing which stream leads. Each stream
  rides its own ``alpha_shift`` grid (matching training), and
  ``alpha=1, offset=0`` reproduces ``sync`` bit-for-bit.

Each stream may run its own step count (``video_steps`` / ``action_steps``,
defaulting to the shared ``num_steps``). Every stream builds its own sigma
grid at its own count; the paired schedule is the union of both streams'
progress boundaries ``k / n_stream`` on ``[0, 1]``. At each boundary the
stepping stream advances to its next grid sigma while the other holds its
current value — a sigma plateau the joint loop's per-stream stepping gates
already understand. Equal counts collapse to the legacy lockstep zip
bit-for-bit, and the ``(0.0, 0.0)`` sentinel is preserved for any pair of
counts.
"""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass
from typing import List, Tuple

import torch

Schedule = List[Tuple[float, float]]
VALID_DENOISE_MODES = ("sync", "async")


@dataclass(frozen=True)
class DenoiseConfig:
    denoise_mode: str = "sync"
    lead_modality: str = "video"
    variance_shift_alpha: float = 1.0
    linear_offset: float = 0.0


def _config_value(cfg, name: str, default):
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(name, default)
    return getattr(cfg, name, default)


def _finite_float(value, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number, got {value!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return value


def _step_count(value, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    try:
        count = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a positive integer, got {value!r}") from exc
    if count < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return count


def resolve_step_counts(
    num_steps: int,
    video_steps: int = None,
    action_steps: int = None,
    *,
    names: Tuple[str, str, str] = ("num_steps", "video_steps", "action_steps"),
) -> Tuple[int, int]:
    """Resolve per-stream step counts against the shared default.

    ``None`` inherits ``num_steps``; every supplied count must be a positive
    integer. ``names`` lets config callers report their own key names (e.g.
    ``inference.video_denoise_steps``) in validation errors.
    """
    base_name, video_name, action_name = names
    base = _step_count(num_steps, base_name)
    nv = base if video_steps is None else _step_count(video_steps, video_name)
    na = base if action_steps is None else _step_count(action_steps, action_name)
    return nv, na


def normalize_denoise_config(cfg=None, *, reset_inactive: bool = False) -> DenoiseConfig:
    """Normalize and validate deploy denoising settings.

    ``reset_inactive`` drops the async-only controls back to their defaults
    under ``denoise_mode="sync"`` instead of rejecting them. Callers handed an
    already-resolved config — per-request ``conditions``, :func:`make_schedule`
    — cannot tell a user-written value from one inherited from the yaml, so
    they build what they are given; the config-shape check stays strict where
    "explicitly supplied" is knowable (startup validation and the CLI layer).
    """
    mode = str(_config_value(cfg, "denoise_mode", "sync")).strip().lower()
    if mode not in VALID_DENOISE_MODES:
        raise ValueError(f"Unsupported denoise mode {mode!r}; expected one of {VALID_DENOISE_MODES}")

    if mode == "sync" and reset_inactive:
        return DenoiseConfig()

    lead = str(_config_value(cfg, "lead_modality", "video")).strip().lower()
    if lead not in ("action", "video"):
        raise ValueError(f"lead_modality must be 'action' or 'video', got {lead!r}")

    alpha = _finite_float(_config_value(cfg, "variance_shift_alpha", 1.0), "variance_shift_alpha")
    if alpha < 1.0:
        raise ValueError(f"variance_shift_alpha must be >= 1, got {alpha!r}")

    offset = _finite_float(_config_value(cfg, "linear_offset", 0.0), "linear_offset")
    if not 0.0 <= offset < 1.0:
        raise ValueError(f"linear_offset must satisfy 0 <= value < 1, got {offset!r}")

    if mode == "sync":
        inactive = []
        if lead != "video":
            inactive.append("lead_modality")
        if alpha != 1.0:
            inactive.append("variance_shift_alpha")
        if offset != 0.0:
            inactive.append("linear_offset")
        if inactive:
            verb = "requires" if len(inactive) == 1 else "require"
            raise ValueError(f"{', '.join(inactive)} {verb} denoise_mode='async'")

    return DenoiseConfig(
        denoise_mode=mode,
        lead_modality=lead,
        variance_shift_alpha=alpha,
        linear_offset=offset,
    )


def denoise_async_is_noop(config: DenoiseConfig) -> bool:
    """True when ``async`` reproduces the ``sync`` trajectory bit-for-bit.

    ``alpha=1, offset=0`` is the diagonal, so a run labelled ``async`` at the
    shipped defaults produces exactly the ``sync`` schedule — worth a warning
    rather than silently attributing the numbers to a shifted trajectory.
    """
    defaults = DenoiseConfig()
    return (
        config.denoise_mode == "async"
        and config.variance_shift_alpha == defaults.variance_shift_alpha
        and config.linear_offset == defaults.linear_offset
    )


def _merge_stream_grids(v_ts: List[float], a_ts: List[float]) -> Schedule:
    """Pair two per-stream timestep grids on the union of their progress boundaries.

    Stream ``x`` with ``n_x`` steps owns boundaries ``k / n_x``; at each
    boundary it advances to its next grid value while the other stream holds
    its current value. Boundary order is decided by integer cross-products
    (no float progress arithmetic), so coincident boundaries advance both
    streams together and equal counts reproduce the legacy lockstep zip
    bit-for-bit. Once a stream exhausts its grid it rides 0.0; the final
    pair is the ``(0.0, 0.0)`` sentinel.
    """
    n_v, n_a = len(v_ts), len(a_ts)
    schedule = [(v_ts[0], a_ts[0])]
    k = j = 0
    while k < n_v or j < n_a:
        if k == n_v:
            j += 1
        elif j == n_a:
            k += 1
        else:
            lhs, rhs = (k + 1) * n_a, (j + 1) * n_v
            if lhs <= rhs:
                k += 1
            if rhs <= lhs:
                j += 1
        schedule.append((v_ts[k] if k < n_v else 0.0, a_ts[j] if j < n_a else 0.0))
    return schedule


def schedule_sync(
    video_scheduler,
    action_scheduler,
    num_steps: int = 50,
    shift: float = 5.0,
    *,
    shift_video: float = None,
    video_steps: int = None,
    action_steps: int = None,
    action_solver: str = None,
) -> Schedule:
    """Both streams advance on their own timestep series, paired by progress.

    ``shift_video`` (when set, typically from ``arch.video_backbone.shift_video``)
    overrides the video scheduler's α-shift independently of the action
    scheduler. Action always uses ``shift`` — by design, since the
    Reconstruction-or-Semantics recipe (arXiv:2605.06388) applies
    dim-dependent shift to non-VAE video encoders only. The model was
    trained on independent ``(sigma_v, sigma_a)`` samples (independent
    randint per stream in ``compute_loss``), so any per-stream shift
    combination is in-distribution.

    ``video_steps`` / ``action_steps`` (default: ``num_steps`` each) give the
    streams independent step counts; the grids are paired by
    :func:`_merge_stream_grids`. ``action_solver`` (when set) is forwarded to
    ``action_scheduler.set_timesteps(..., solver=...)``; ``None`` leaves the
    scheduler's own default untouched.
    """
    nv, na = resolve_step_counts(num_steps, video_steps, action_steps)
    sv = shift if shift_video is None else shift_video
    video_scheduler.set_timesteps(nv, shift=sv)
    if action_solver is None:
        action_scheduler.set_timesteps(na, shift=shift)
    else:
        action_scheduler.set_timesteps(na, shift=shift, solver=action_solver)
    v_ts = video_scheduler.timesteps.tolist()
    a_ts = action_scheduler.timesteps.tolist()
    return _merge_stream_grids(v_ts, a_ts)


def _alpha_shift(u, shift: float):
    """alpha-shift ``u`` (float or tensor) in [0, 1] into a shifted sigma.

    ``f_alpha(u) = shift*u / (1 + (shift - 1)*u)`` -- the time shift that
    is informationally equivalent to scaling the latent variance by
    ``shift`` (Esser et al. 2024, SD3; Latent Forcing arXiv:2602.11401
    Eq. 4). Same closed form, same operation order as the backbone
    schedulers' ``set_timesteps``, so float32 tensor input reproduces
    their grids bit-for-bit.
    """
    return shift * u / (1.0 + (shift - 1.0) * u)


def schedule_variance_shift(
    video_scheduler,
    action_scheduler,
    num_steps: int = 50,
    *,
    lead: str = "video",
    alpha: float = 1.0,
    offset: float = 0.0,
    shift_video: float = 5.0,
    shift_action: float = 5.0,
    video_steps: int = None,
    action_steps: int = None,
) -> Schedule:
    """Latent-Forcing-style ordered schedule: one stream denoises earlier.

    Each stream rides its own progress grid ``u = k / n_stream`` (both
    streams start at ``u=0`` and finish at ``u=1`` together). The **lead**
    stream takes cleanness ``f_alpha(u) >= u`` (Latent Forcing arXiv:2602.11401
    Eq. 4) so it reaches "clean" earlier; the **lag** stream takes ``u``,
    optionally delayed by ``offset``: cleanness stays 0 (sigma 1) until the
    lag stream's own progress passes ``offset``, then advances linearly (the
    piecewise variant). Each stream's sigma stays on the backbone's training
    grid via ``alpha_shift(1 - cleanness, shift_stream)``.

    Computed in float32 on each stream's own base grid
    (``linspace(1, 0, n_stream+1)[:-1]``), with the lead curve applied as the
    algebraically identical ``1 - f_alpha(1 - s) == f_{1/alpha}(s)`` -- exact
    at ``alpha=1`` in floating point -- and the ``offset == 0`` path leaving
    the lag grid untouched, so ``alpha=1, offset=0`` reproduces
    ``schedule_sync`` bit-for-bit for any pair of step counts.

    With unequal counts the per-stream grids are paired by
    :func:`_merge_stream_grids`: each stream keeps its own sigma between its
    own boundaries, so the lead/lag ordering holds at matched progress while
    a stream waiting for its next boundary holds its sigma.

    Sigma is monotonically decreasing and the schedule ends with the
    ``(0.0, 0.0)`` sentinel -- consumed by ``BaseWAMArchitecture.generate``
    exactly like ``sync`` (every supported architecture, unchanged).

    Args:
        video_scheduler: Video stream's scheduler (only its
            ``num_train_timesteps`` attribute is read).
        action_scheduler: Action stream's scheduler (only its
            ``num_train_timesteps`` attribute is read).
        num_steps: Shared default step count per stream.
        lead: Which stream denoises earlier -- ``"action"`` or ``"video"``.
        alpha: Lead-curve strength, must be ``>= 1`` (``>1`` leads;
            ``1`` = sync diagonal).
        offset: Fraction of the lag stream's own progress to delay its start;
            must satisfy ``0 <= offset < 1``.
        shift_video: alpha-shift for the video stream's sigma grid.
        shift_action: alpha-shift for the action stream's sigma grid.
        video_steps: Video stream step count (default: ``num_steps``).
        action_steps: Action stream step count (default: ``num_steps``).
    """
    options = normalize_denoise_config(
        {
            "denoise_mode": "async",
            "lead_modality": lead,
            "variance_shift_alpha": alpha,
            "linear_offset": offset,
        }
    )
    lead = options.lead_modality
    alpha = options.variance_shift_alpha
    offset = options.linear_offset
    nv, na = resolve_step_counts(num_steps, video_steps, action_steps)
    num_train_v = float(getattr(video_scheduler, "num_train_timesteps", 1000))
    num_train_a = float(getattr(action_scheduler, "num_train_timesteps", 1000))

    # s[k] = 1 - k/n_stream: each stream's float32 base sigma grid.
    s_v = torch.linspace(1.0, 0.0, nv + 1)[:-1]
    s_a = torch.linspace(1.0, 0.0, na + 1)[:-1]
    # Lead pre-shift sigma 1 - f_alpha(1-s) rewritten as f_{1/alpha}(s), which
    # leaves s bitwise untouched at alpha=1; the lag stream stays on s unless
    # delayed by offset below.
    if lead == "video":
        v_sigma = _alpha_shift(s_v, 1.0 / alpha)
        a_sigma = torch.clamp(s_a / (1.0 - offset), max=1.0) if offset > 0.0 else s_a
    else:
        a_sigma = _alpha_shift(s_a, 1.0 / alpha)
        v_sigma = torch.clamp(s_v / (1.0 - offset), max=1.0) if offset > 0.0 else s_v
    # Each stream's sigma rides its own alpha-shift grid (matches training).
    v_ts = (_alpha_shift(v_sigma, shift_video) * num_train_v).tolist()
    a_ts = (_alpha_shift(a_sigma, shift_action) * num_train_a).tolist()

    return _merge_stream_grids(v_ts, a_ts)


def make_schedule(
    mode: str,
    video_scheduler,
    action_scheduler,
    num_steps: int = 50,
    shift: float = 5.0,
    *,
    shift_video: float = None,
    lead: str = "video",
    alpha: float = 1.0,
    offset: float = 0.0,
    video_steps: int = None,
    action_steps: int = None,
    action_solver: str = None,
) -> Schedule:
    """Build the schedule for a synchronous or asynchronous denoising trajectory.

    Args:
        mode: ``"sync"`` (lockstep) or ``"async"`` (shifted trajectory).
        video_scheduler: Video stream's scheduler (e.g.
            ``architecture.video_scheduler``).
        action_scheduler: Action stream's scheduler (e.g.
            ``architecture.action_scheduler``).
        num_steps: Shared default denoising step count for both streams.
        shift: Global α-shift; used by the action scheduler always, and by
            the video scheduler when ``shift_video`` is ``None``.
        shift_video: Optional override of the video α-shift only. Typically
            sourced from ``arch.video_backbone.shift_video`` so train and
            inference sigma grids match.
        lead: ``async`` only -- which stream denoises earlier
            (``"action"`` or ``"video"``).
        alpha: ``async`` only -- lead-curve strength (``>1`` leads;
            ``1`` = diagonal = sync).
        offset: ``async`` only -- delay the lag stream's start
            (``0`` = pure curve; ``>0`` = piecewise offset).
        video_steps: Video stream step count; ``None`` inherits ``num_steps``.
        action_steps: Action stream step count; ``None`` inherits ``num_steps``.
            Fewer action steps than video steps cuts action-DiT updates without
            touching the video grid. Equal counts reproduce the shared-count
            schedule bit-for-bit.
        action_solver: ``sync`` only -- forwarded to
            ``action_scheduler.set_timesteps(..., solver=...)``; ``None`` keeps
            the scheduler's default. Rejected under ``async``: that schedule
            builds its grids analytically and never consults the solver.

    ``mode="sync"`` ignores the three ``async`` arguments rather than
    rejecting them: this is the one call on the per-request path, so a
    config-shape rule here would surface as a per-request ``ValueError``.
    The shape check lives at startup and in the CLI layer instead.
    """
    options = normalize_denoise_config(
        {
            "denoise_mode": mode,
            "lead_modality": lead,
            "variance_shift_alpha": alpha,
            "linear_offset": offset,
        },
        reset_inactive=True,
    )
    if action_solver is not None:
        if not isinstance(action_solver, str):
            raise ValueError(f"action_solver must be a string or None, got {action_solver!r}")
        if options.denoise_mode != "sync":
            raise ValueError(
                "action_solver requires denoise_mode='sync'; the async schedule builds its grids analytically"
            )
    nv, na = resolve_step_counts(num_steps, video_steps, action_steps)
    if options.denoise_mode == "sync":
        return schedule_sync(
            video_scheduler,
            action_scheduler,
            num_steps=nv,
            shift=shift,
            shift_video=shift_video,
            video_steps=nv,
            action_steps=na,
            action_solver=action_solver,
        )
    return schedule_variance_shift(
        video_scheduler,
        action_scheduler,
        num_steps=nv,
        lead=options.lead_modality,
        alpha=options.variance_shift_alpha,
        offset=options.linear_offset,
        shift_video=shift if shift_video is None else shift_video,
        shift_action=shift,
        video_steps=nv,
        action_steps=na,
    )


__all__ = [
    "Schedule",
    "DenoiseConfig",
    "VALID_DENOISE_MODES",
    "normalize_denoise_config",
    "denoise_async_is_noop",
    "resolve_step_counts",
    "schedule_sync",
    "schedule_variance_shift",
    "make_schedule",
]
