from dataclasses import dataclass
import numpy as np
from .config import SimConfig


@dataclass
class TrialData:
    seed: int
    t: np.ndarray
    truth: np.ndarray
    truth_velocity: np.ndarray
    uwb_ranges: np.ndarray
    uwb_abnormal_truth: np.ndarray
    uwb_quality_flag: np.ndarray
    gnss_positions: np.ndarray
    gnss_valid: np.ndarray
    baro_height: np.ndarray


def analytic_trajectory(t: np.ndarray):
    """Report Eq. (9-1), ENU position in metres."""
    e = 10.0 + 5.0 * np.sin(0.12 * t)
    n = 7.0 + 3.0 * np.sin(0.17 * t + 0.4)
    u = 1.8 + 0.09 * t + 0.5 * np.sin(0.15 * t)
    p = np.column_stack([e, n, u])

    ve = 5.0 * 0.12 * np.cos(0.12 * t)
    vn = 3.0 * 0.17 * np.cos(0.17 * t + 0.4)
    vu = 0.09 + 0.5 * 0.15 * np.cos(0.15 * t)
    v = np.column_stack([ve, vn, vu])
    return p, v


def generate_trial(seed: int, cfg: SimConfig = SimConfig(), *, truth=None,
                   blocked=None, dropout=False) -> TrialData:
    """
    Generate one common observation set for M0-M3.
    Random draw order follows Appendix C of the project report.
    """
    rng = np.random.default_rng(seed)
    t = cfg.times
    if truth is None:
        truth, truth_velocity = analytic_trajectory(t)
    else:
        truth = np.asarray(truth, dtype=float)
        if truth.shape != (len(t), 3) or not np.isfinite(truth).all():
            raise ValueError("Expected one finite ENU position per epoch")
        truth_velocity = np.gradient(truth, cfg.dt, axis=0)
    n, m = cfg.n_steps, cfg.anchors.shape[0]

    # 1) LOS Gaussian range noise: 400 x 6.
    los_noise = rng.normal(0.0, cfg.uwb_sigma, size=(n, m))

    # 2) Persistent NLOS bias for A0 and A1, active only in [12, 28) s.
    nlos_draw = rng.uniform(cfg.nlos_min, cfg.nlos_max, size=(n, 2))
    nlos_bias = np.zeros((n, m), dtype=float)
    nlos_active = (t >= cfg.nlos_start) & (t < cfg.nlos_end)
    nlos_bias[nlos_active, 0] = nlos_draw[nlos_active, 0]
    nlos_bias[nlos_active, 1] = nlos_draw[nlos_active, 1]
    if blocked is not None:
        if blocked.shape != (n, m):
            raise ValueError("遮挡矩阵与观测维度不一致。")
        draws = np.random.default_rng([seed, 301]).uniform(cfg.nlos_min, cfg.nlos_max, (n, m))
        nlos_bias = np.where(blocked, draws, 0.)

    # 3) Independent gross-error occurrence and amplitudes.
    gross_occurrence = rng.random((n, m)) < cfg.gross_probability
    gross_amplitude = rng.uniform(cfg.gross_min, cfg.gross_max, size=(n, m))
    # Report specifies magnitude but not sign; this baseline uses positive additive gross errors.
    gross_error = gross_occurrence * gross_amplitude

    true_ranges = np.linalg.norm(
        truth[:, None, :] - cfg.anchors[None, :, :], axis=2
    )
    uwb_ranges = true_ranges + los_noise + nlos_bias + gross_error
    abnormal_truth = (nlos_bias > 0.0) | gross_occurrence
    if blocked is not None and dropout:
        uwb_ranges[blocked] = np.nan

    # 4) Simulated auxiliary quality flags (not a learned CIR classifier).
    flag_probability = np.where(
        abnormal_truth,
        cfg.abnormal_detection_probability,
        cfg.normal_false_alarm_probability,
    )
    uwb_quality_flag = rng.random((n, m)) < flag_probability
    # True means the quality flag says "abnormal / reject".

    # 5) GNSS noise: generated for all epochs; only valid epochs are consumed.
    gnss_noise = rng.normal(0.0, cfg.gnss_sigma_array, size=(n, 3))
    gnss_positions = truth + gnss_noise
    gnss_valid = (np.arange(n) % cfg.gnss_period_epochs) == 0
    gnss_outage = (t >= cfg.gnss_outage_start) & (t < cfg.gnss_outage_end)
    gnss_valid &= ~gnss_outage

    gnss_fault = (t >= cfg.gnss_fault_start) & (t < cfg.gnss_fault_end)
    gnss_positions[gnss_fault] += cfg.gnss_fault_array

    # 6) Barometric noise.
    baro_noise = rng.normal(0.0, cfg.baro_sigma, size=n)
    baro_bias = cfg.baro_bias_amplitude * np.sin(cfg.baro_bias_frequency * t)
    baro_height = truth[:, 2] + baro_bias + baro_noise

    return TrialData(
        seed=seed,
        t=t,
        truth=truth,
        truth_velocity=truth_velocity,
        uwb_ranges=uwb_ranges,
        uwb_abnormal_truth=abnormal_truth,
        uwb_quality_flag=uwb_quality_flag,
        gnss_positions=gnss_positions,
        gnss_valid=gnss_valid,
        baro_height=baro_height,
    )
