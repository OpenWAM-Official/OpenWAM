"""Flow-matching scheduler for the action stream.

Owned by ``action_backbone``. The sigma curve is hardcoded as a
shifted-sigmoid schedule (conceptually equivalent to the Wan video
scheduler), but this class deliberately does not expose any "template"
abstraction — action_backbone owns its own scheduler.

Self-contained: users may bypass ``openwam.deploy.denoise_schedule`` and use
this class directly (e.g. in receding-horizon control loops):

    from openwam.model.action_backbone.scheduler import ActionScheduler

    s = ActionScheduler()
    s.set_timesteps(num_inference_steps=4, shift=5.0)
    timesteps = s.timesteps  # tensor shape (4,)

Inference defaults to the legacy Euler step. An opt-in higher-order solver
(``solver="dpm_solver++"``, DPM-Solver++ 2M with data prediction) integrates
the same flow-matching ODE more accurately at low step counts, with no
retraining and no change to the sigma grid or training math:

    s.set_timesteps(num_inference_steps=4, shift=5.0, solver="dpm_solver++")

The solver is selected per ``set_timesteps`` call and applied inside
``flow_step`` (same signature), so existing engine call sites work unchanged.
"""

from __future__ import annotations

import math

import torch

SUPPORTED_SOLVERS = ("euler", "dpm_solver++")


def _half_log_snr(sigma: float) -> float:
    """λ(σ) = log((1-σ)/σ), the half log-SNR of the flow-matching path."""
    if sigma >= 1.0:
        return float("-inf")
    if sigma <= 0.0:
        return float("inf")
    return math.log1p(-sigma) - math.log(sigma)


class ActionScheduler:
    """Flow-matching noise scheduler for the action stream.

    Provides the full math needed by both training and inference:
    timestep/sigma series generation, forward noise injection,
    training target/weight, and a flow-matching denoising step.

    The shifted-sigmoid sigma curve is intentionally hardcoded — there
    is no template knob. The ``num_train_timesteps = 1000`` constant
    matches the Wan video scheduler convention.
    """

    num_train_timesteps: int = 1000

    def __init__(self):
        self.timesteps: torch.Tensor | None = None
        self.sigmas: torch.Tensor | None = None
        self.linear_timesteps_weights: torch.Tensor | None = None
        self.training: bool = False
        self.solver: str = "euler"
        # DPM-Solver++ 2M multistep history (inference only): the previous
        # step's data prediction x0_hat = sample - sigma*pred, plus the sigma
        # pair it was produced on, used to gate contiguity and compute the
        # lambda-space interval ratio. Reset by every set_timesteps call.
        self._prev_data: torch.Tensor | None = None
        self._prev_sigma: float = 0.0
        self._prev_sigma_next: float = 0.0

    def set_timesteps(
        self,
        num_inference_steps: int = 100,
        denoising_strength: float = 1.0,
        shift: float = 5.0,
        training: bool = False,
        solver: str = "euler",
    ) -> None:
        """Generate the sigma/timestep series for ``num_inference_steps`` steps.

        Args:
            num_inference_steps: Number of discrete steps in the series
                (training typically passes 1000; inference passes 4-50).
            denoising_strength: Scales the sigma start point (1.0 = full
                noise; <1 when continuing from a partially denoised state).
            shift: Shifted-sigmoid shape parameter.
            training: If True, also computes ``linear_timesteps_weights``
                used for per-timestep loss weighting.
            solver: Inference ODE solver used by ``flow_step`` — ``"euler"``
                (default, legacy behavior bit-for-bit) or ``"dpm_solver++"``
                (DPM-Solver++ 2M, data prediction). Does not affect the
                sigma grid or any training-side math. Resets the multistep
                history.
        """
        if solver not in SUPPORTED_SOLVERS:
            raise ValueError(f"Unsupported action solver {solver!r}; expected one of {SUPPORTED_SOLVERS}")
        self.solver = solver
        self._prev_data = None
        sigma_start = 1.0 * denoising_strength
        sigmas = torch.linspace(sigma_start, 0.0, num_inference_steps + 1)[:-1]
        sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
        self.sigmas = sigmas
        self.timesteps = sigmas * self.num_train_timesteps
        if training:
            self._set_training_weight()
            self.training = True
        else:
            self.training = False

    def _set_training_weight(self) -> None:
        """Compute BSMNTW loss weights over ``self.timesteps``.

        Mirrors the legacy ``FlowMatchScheduler.set_training_weight``
        used by Wan-family video schedulers, so action and video losses
        share consistent timestep weighting.
        """
        steps = self.num_train_timesteps
        x = self.timesteps
        y = torch.exp(-2 * ((x - steps / 2) / steps) ** 2)
        y_shifted = y - y.min()
        bsmntw = y_shifted * (steps / y_shifted.sum())
        if len(self.timesteps) != steps:
            bsmntw = bsmntw * (len(self.timesteps) / steps)
            bsmntw = bsmntw + bsmntw[1]
        self.linear_timesteps_weights = bsmntw

    # ------------------------------------------------------------------
    # Training-side math
    # ------------------------------------------------------------------

    def add_noise(
        self,
        original_samples: torch.Tensor,
        noise: torch.Tensor,
        sigma: torch.Tensor,
    ) -> torch.Tensor:
        """Flow-matching forward noise injection: ``(1-σ)·orig + σ·noise``.

        Args:
            original_samples: Clean target tensor.
            noise: Gaussian noise tensor (same shape as ``original_samples``).
            sigma: Pre-broadcast sigma tensor.

        Returns:
            Noisy samples on the same device/dtype as inputs.
        """
        return (1 - sigma) * original_samples + sigma * noise

    def training_target(
        self,
        original_samples: torch.Tensor,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        """Flow-matching training target: ``noise - original``."""
        return noise - original_samples

    def training_weight(self, timestep_ids: torch.Tensor) -> torch.Tensor:
        """Look up per-timestep loss weights by integer ID.

        Requires ``set_timesteps(..., training=True)`` to have been called.
        """
        if self.linear_timesteps_weights is None:
            raise RuntimeError("ActionScheduler.training_weight called before set_timesteps(..., training=True)")
        return self.linear_timesteps_weights[timestep_ids]

    # ------------------------------------------------------------------
    # Inference-side math
    # ------------------------------------------------------------------

    def flow_step(
        self,
        pred: torch.Tensor,
        sigma: float | torch.Tensor,
        sigma_next: float | torch.Tensor,
        sample: torch.Tensor,
    ) -> torch.Tensor:
        """One denoising step in flow-matching form.

        With the default ``solver="euler"`` this is the legacy Euler step:

        ``sample(σ_next) = sample(σ) + (σ_next - σ) · pred``

        With ``solver="dpm_solver++"`` it is a DPM-Solver++ 2M (data
        prediction) update on the same ODE, using the previous step's data
        prediction when the calls are contiguous (``sigma`` equals the
        previous call's ``sigma_next``); otherwise it falls back to a
        first-order step. See ``_dpm_solver_pp_2m_step`` for the state kept.

        ``sigma`` / ``sigma_next`` are taken directly (no internal lookup
        in ``self.timesteps``), because the joint inference loop in
        ``BaseWAMArchitecture.generate`` drives its own (t_v, t_a)
        schedule whose timesteps are not necessarily indices into this
        scheduler's series.
        """
        if self.solver == "euler":
            return sample + pred * (sigma_next - sigma)
        return self._dpm_solver_pp_2m_step(pred, float(sigma), float(sigma_next), sample)

    def _dpm_solver_pp_2m_step(
        self,
        pred: torch.Tensor,
        sigma: float,
        sigma_next: float,
        sample: torch.Tensor,
    ) -> torch.Tensor:
        """DPM-Solver++ 2M update expressed directly in sigma space.

        Flow matching has α(σ) = 1-σ, so with λ = log((1-σ)/σ) and
        h = λ_next - λ the exact data-prediction solution

            x_next = (σ_next/σ)·x + (1 - σ_next/σ)·x0_hat
                     + [(1 - σ_next/σ) - h·(1-σ)·(σ_next/σ)] / h_last
                       · (x0_hat - x0_hat_prev)

        where x0_hat = x - σ·pred and h_last is the previous lambda
        interval. The first-order part is algebraically the Euler step, so
        it is computed with the legacy expression. Boundary behavior:

        - σ = 1 (λ = -inf): first step has no history; the second step sees
          h_last = inf and degrades to first order (finite/inf = 0).
        - σ_next = 0 (λ = +inf): the correction coefficient tends to
          1/h_last, applied directly to avoid inf·0.
        - Non-contiguous calls (sigma != previous sigma_next, e.g. a new
          trajectory or an external schedule jump) drop the history.

        State kept between calls: ``_prev_data`` (previous x0_hat, cloned),
        ``_prev_sigma``, ``_prev_sigma_next``. ``set_timesteps`` resets it.
        """
        euler = sample + pred * (sigma_next - sigma)
        if sigma <= 0.0 or sigma_next == sigma:
            return euler
        data = sample - sigma * pred
        if self._prev_data is not None and sigma == self._prev_sigma_next:
            h_last = _half_log_snr(sigma) - _half_log_snr(self._prev_sigma)
            if math.isfinite(h_last) and h_last > 0.0:
                if sigma_next == 0.0:
                    correction = 1.0 / h_last
                else:
                    h = _half_log_snr(sigma_next) - _half_log_snr(sigma)
                    ratio = sigma_next / sigma
                    correction = ((1.0 - ratio) - h * (1.0 - sigma) * ratio) / h_last
                euler = euler + correction * (data - self._prev_data)
        self._prev_data = data.detach().clone()
        self._prev_sigma = sigma
        self._prev_sigma_next = sigma_next
        return euler
