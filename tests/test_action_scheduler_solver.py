"""Higher-order flow-matching solver for the action stream.

Pins the opt-in ``solver`` knob on ``ActionScheduler.set_timesteps``:

- ``"euler"`` (default) stays bit-for-bit identical to the legacy path.
- ``"dpm_solver++"`` (DPM-Solver++ 2M, data prediction) integrates the same
  probability-flow ODE with fewer steps; on a known drift it must land
  closer to a fine-grid Euler reference than coarse Euler does.
- The solver keeps its multistep history inside the scheduler; history is
  reset by ``set_timesteps`` and by any non-contiguous ``flow_step`` call,
  so the engine's existing ``flow_step(pred, sigma, sigma_next, sample)``
  call sites work unchanged.

CPU-only math: no weights, no GPU markers.
"""

from __future__ import annotations

import math

import pytest
import torch

from openwam.model.action_backbone.scheduler import ActionScheduler


def _initial_sample() -> torch.Tensor:
    return torch.randn(2, 3, 4, generator=torch.Generator().manual_seed(0))


def _sigma_grid(num_steps: int, shift: float = 5.0, denoising_strength: float = 1.0) -> list[float]:
    s = ActionScheduler()
    s.set_timesteps(num_steps, denoising_strength=denoising_strength, shift=shift)
    return s.sigmas.tolist() + [0.0]


def _integrate(
    drift,
    num_steps: int,
    *,
    solver: str | None = None,
    shift: float = 5.0,
    denoising_strength: float = 1.0,
    scheduler: ActionScheduler | None = None,
) -> torch.Tensor:
    """Run a full denoising trajectory; ``drift(x, sigma)`` is the model pred."""
    s = scheduler if scheduler is not None else ActionScheduler()
    kwargs = {} if solver is None else {"solver": solver}
    s.set_timesteps(num_steps, denoising_strength=denoising_strength, shift=shift, **kwargs)
    grid = s.sigmas.tolist() + [0.0]
    x = _initial_sample()
    for sigma, sigma_next in zip(grid[:-1], grid[1:]):
        x = s.flow_step(drift(x, sigma), sigma, sigma_next, x)
    return x


def _quadratic_drift(x: torch.Tensor, sigma: float) -> torch.Tensor:
    # dx/dsigma = 2*sigma  =>  x(0) = x(sigma_start) - sigma_start**2 exactly.
    return torch.full_like(x, 2.0 * sigma)


def _cosine_drift(x: torch.Tensor, sigma: float) -> torch.Tensor:
    return torch.full_like(x, math.cos(math.pi * sigma))


# ---------------------------------------------------------------------------
# Euler default: bit-for-bit unchanged
# ---------------------------------------------------------------------------


def test_default_solver_is_euler():
    s = ActionScheduler()
    s.set_timesteps(4)
    assert s.solver == "euler"


def test_euler_flow_step_bitwise_unchanged():
    s = ActionScheduler()
    s.set_timesteps(4)
    x = _initial_sample()
    pred = torch.randn_like(x)
    for sigma, sigma_next in [(1.0, 0.9), (0.9, 0.5), (0.5, 0.0), (0.0, 0.0)]:
        expected = x + pred * (sigma_next - sigma)
        assert torch.equal(s.flow_step(pred, sigma, sigma_next, x), expected)
        x = expected


def test_euler_trajectory_bitwise_matches_manual_loop():
    grid = _sigma_grid(6)
    x_ref = _initial_sample()
    for sigma, sigma_next in zip(grid[:-1], grid[1:]):
        x_ref = x_ref + _quadratic_drift(x_ref, sigma) * (sigma_next - sigma)
    for solver in (None, "euler"):
        assert torch.equal(_integrate(_quadratic_drift, 6, solver=solver), x_ref)


def test_solver_does_not_touch_sigma_grid_or_training_weights():
    base = ActionScheduler()
    base.set_timesteps(8, shift=5.0, training=True)
    for solver in ("euler", "dpm_solver++"):
        s = ActionScheduler()
        s.set_timesteps(8, shift=5.0, training=True, solver=solver)
        assert torch.equal(s.sigmas, base.sigmas)
        assert torch.equal(s.timesteps, base.timesteps)
        assert torch.equal(s.linear_timesteps_weights, base.linear_timesteps_weights)


# ---------------------------------------------------------------------------
# Solver name validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["bogus", "rk4", "dpm", "unipc", "Euler", ""])
def test_invalid_solver_rejected(name):
    s = ActionScheduler()
    with pytest.raises(ValueError, match="Unsupported action solver"):
        s.set_timesteps(4, solver=name)


# ---------------------------------------------------------------------------
# Multistep accuracy against a fine-grid Euler reference
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("drift", [_quadratic_drift, _cosine_drift])
@pytest.mark.parametrize("num_steps", [4, 6, 8])
def test_multistep_closer_to_fine_grid_reference_than_euler(drift, num_steps):
    reference = _integrate(drift, 4000, solver="euler")
    euler = _integrate(drift, num_steps, solver="euler")
    dpm = _integrate(drift, num_steps, solver="dpm_solver++")
    err_euler = (euler - reference).abs().max().item()
    err_dpm = (dpm - reference).abs().max().item()
    assert err_dpm < err_euler, f"n={num_steps}: dpm err {err_dpm} !< euler err {err_euler}"


def test_multistep_matches_analytic_solution_better_than_euler():
    # shift=1 keeps sigma_start=1 for strength=1: x(0) = x(1) - 1 exactly.
    x0 = _initial_sample()
    analytic = x0 - 1.0
    euler = _integrate(_quadratic_drift, 4, solver="euler", shift=1.0)
    dpm = _integrate(_quadratic_drift, 4, solver="dpm_solver++", shift=1.0)
    assert (dpm - analytic).abs().max() < (euler - analytic).abs().max()


def test_constant_drift_is_exact_for_both_solvers():
    # v == const is a straight-line ODE: the multistep correction must vanish.
    def drift(x, sigma):
        return torch.full_like(x, 0.7)

    euler = _integrate(drift, 5, solver="euler")
    dpm = _integrate(drift, 5, solver="dpm_solver++")
    assert torch.allclose(dpm, euler, atol=1e-6, rtol=0.0)


# ---------------------------------------------------------------------------
# Determinism, edge sigmas, no NaNs
# ---------------------------------------------------------------------------


def test_deterministic_across_runs():
    a = _integrate(_quadratic_drift, 5, solver="dpm_solver++")
    b = _integrate(_quadratic_drift, 5, solver="dpm_solver++")
    assert torch.equal(a, b)


@pytest.mark.parametrize("num_steps", [1, 2, 3, 5, 10])
@pytest.mark.parametrize("denoising_strength", [1.0, 0.5, 0.999])
@pytest.mark.parametrize("shift", [1.0, 5.0])
def test_no_nans_for_edge_sigmas(num_steps, denoising_strength, shift):
    gen = torch.Generator().manual_seed(123)

    def drift(x, sigma):
        return torch.randn(x.shape, generator=gen)

    out = _integrate(drift, num_steps, solver="dpm_solver++", shift=shift, denoising_strength=denoising_strength)
    assert torch.isfinite(out).all()


def test_zero_sigma_step_matches_euler():
    s = ActionScheduler()
    s.set_timesteps(4, solver="dpm_solver++")
    x = _initial_sample()
    pred = torch.randn_like(x)
    assert torch.equal(s.flow_step(pred, 0.0, 0.0, x), x + pred * 0.0)
    assert torch.equal(s.flow_step(pred, 0.0, 0.5, x), x + pred * 0.5)


# ---------------------------------------------------------------------------
# Multistep state: reset between calls, contiguity gating
# ---------------------------------------------------------------------------


def test_set_timesteps_resets_history():
    s = ActionScheduler()
    first = _integrate(_quadratic_drift, 5, solver="dpm_solver++", scheduler=s)
    second = _integrate(_quadratic_drift, 5, solver="dpm_solver++", scheduler=s)
    assert torch.equal(first, second)


def test_reuse_without_reset_starts_fresh():
    # A finished trajectory ends at sigma_next=0; a new run starts at sigma=1,
    # which is non-contiguous, so history must be dropped automatically.
    s = ActionScheduler()
    first = _integrate(_quadratic_drift, 5, solver="dpm_solver++", scheduler=s)
    grid = _sigma_grid(5)
    x = _initial_sample()
    for sigma, sigma_next in zip(grid[:-1], grid[1:]):
        x = s.flow_step(_quadratic_drift(x, sigma), sigma, sigma_next, x)
    assert torch.equal(x, first)


def test_non_contiguous_call_falls_back_to_euler_bitwise():
    s = ActionScheduler()
    s.set_timesteps(4, solver="dpm_solver++")
    x = _initial_sample()
    pred = torch.randn_like(x)
    x = s.flow_step(pred, 1.0, 0.9, x)
    x = s.flow_step(pred, 0.9, 0.5, x)
    # Jump: incoming sigma (0.7) != previous sigma_next (0.5) -> first order.
    jumped = s.flow_step(pred, 0.7, 0.3, x)
    assert torch.equal(jumped, x + pred * (0.3 - 0.7))


def test_plateau_skips_keep_contiguity():
    # The async engine skips frozen steps (sigma == sigma_next) entirely; the
    # solver only sees the stepping pairs, so the result must equal a plain run.
    s = ActionScheduler()
    s.set_timesteps(4, solver="dpm_solver++")
    grid = _sigma_grid(4)
    pairs = []
    for sigma, sigma_next in zip(grid[:-1], grid[1:]):
        pairs.append((sigma, sigma))  # frozen step: engine calls nothing
        pairs.append((sigma, sigma_next))
    x = _initial_sample()
    for sigma, sigma_next in pairs:
        if sigma == sigma_next:
            continue
        x = s.flow_step(_quadratic_drift(x, sigma), sigma, sigma_next, x)
    plain = _integrate(_quadratic_drift, 4, solver="dpm_solver++")
    assert torch.equal(x, plain)
