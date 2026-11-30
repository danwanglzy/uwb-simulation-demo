import numpy as np
from scipy.optimize import least_squares


STATE_DIM = 7


def transition_and_process_noise(dt: float, q_acc: float, q_baro_bias: float):
    """
    Continuous white-acceleration CV model.
    State order: [E, N, U, VE, VN, VU, baro_bias].
    q_acc has units m^2/s^3; q_baro_bias has units m^2/s.
    """
    F = np.eye(STATE_DIM)
    for axis in range(3):
        F[axis, axis + 3] = dt

    Q = np.zeros((STATE_DIM, STATE_DIM), dtype=float)
    for axis in range(3):
        p, v = axis, axis + 3
        Q[p, p] = q_acc * dt**3 / 3.0
        Q[p, v] = q_acc * dt**2 / 2.0
        Q[v, p] = q_acc * dt**2 / 2.0
        Q[v, v] = q_acc * dt
    Q[6, 6] = q_baro_bias * dt
    return F, Q


def ekf_update(x, P, z, h, H, R):
    """Numerically stable EKF update using Joseph covariance form."""
    innovation = np.atleast_1d(z - h)
    H = np.atleast_2d(H)
    R = np.atleast_2d(R)
    S = H @ P @ H.T + R
    try:
        nis = float(innovation.T @ np.linalg.solve(S, innovation))
        K = np.linalg.solve(S, H @ P).T
    except np.linalg.LinAlgError:
        return x, P, np.inf, False

    x_new = x + K @ innovation
    I_KH = np.eye(P.shape[0]) - K @ H
    P_new = I_KH @ P @ I_KH.T + K @ R @ K.T
    P_new = 0.5 * (P_new + P_new.T)
    return x_new, P_new, nis, True


def uwb_measurement(x, anchor):
    delta = x[:3] - anchor
    distance = float(np.linalg.norm(delta))
    if distance < 1e-10:
        H = np.zeros((1, STATE_DIM))
    else:
        H = np.zeros((1, STATE_DIM))
        H[0, :3] = delta / distance
    return distance, H


def run_m0_uwb_nls(data, anchors, max_nfev=40):
    """Per-epoch UWB-only nonlinear least squares (LM), no quality screening."""
    n = len(data.t)
    estimates = np.full((n, 3), np.nan)
    # Report specifies previous-epoch initialization but not the first guess.
    # Use the anchor centroid so M0 remains UWB-only.
    guess = np.mean(anchors, axis=0)

    for k in range(n):
        ranges = data.uwb_ranges[k]
        available = np.isfinite(ranges)
        if available.sum() < 4:
            continue
        measured_anchors = anchors[available]
        measured_ranges = ranges[available]

        def residual(p):
            return np.linalg.norm(p[None, :] - measured_anchors, axis=1) - measured_ranges

        try:
            result = least_squares(
                residual, guess, method="lm", max_nfev=max_nfev
            )
            if np.all(np.isfinite(result.x)):
                guess = result.x
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            pass
        estimates[k] = guess
    return estimates


def run_ekf(data, anchors, cfg, method="M1"):
    """
    M1: all GNSS and UWB updates, no gates, no barometer.
    M2: quality-flag screening + scalar UWB and 3D GNSS NIS gates.
    M3: M2 + barometric height and bias-state update.
    """
    if method not in {"M1", "M2", "M3"}:
        raise ValueError("method must be M1, M2 or M3")

    n = len(data.t)
    estimates = np.zeros((n, 3), dtype=float)
    covariances = np.zeros((n, 7, 7), dtype=float)
    accepted_uwb = np.zeros((n, len(anchors)), dtype=bool)
    accepted_gnss = np.zeros(n, dtype=bool)
    accepted_baro = np.zeros(n, dtype=bool)
    nis_uwb = np.full((n, len(anchors)), np.nan)
    nis_gnss = np.full(n, np.nan)

    # First GNSS position initializes M1-M3; initial velocity is zero.
    x = np.zeros(STATE_DIM, dtype=float)
    x[:3] = data.gnss_positions[0] if data.gnss_valid[0] else np.mean(anchors, axis=0)
    P = np.diag([
        0.04**2, 0.04**2, 0.08**2,
        1.0, 1.0, 1.0,
        0.3**2,
    ])

    R_gnss = np.diag(np.asarray(cfg.gnss_sigma, dtype=float) ** 2)
    R_uwb = np.array([[cfg.uwb_sigma**2]], dtype=float)
    R_baro = np.array([[cfg.baro_sigma**2]], dtype=float)
    H_gnss = np.zeros((3, STATE_DIM))
    H_gnss[:, :3] = np.eye(3)
    H_baro = np.zeros((1, STATE_DIM))
    H_baro[0, 2] = 1.0
    H_baro[0, 6] = 1.0

    estimates[0] = x[:3]
    covariances[0] = P

    q_bias = cfg.baro_bias_random_walk_std**2

    for k in range(1, n):
        F, Q = transition_and_process_noise(
            cfg.dt, cfg.acceleration_noise_spectral_density, q_bias
        )
        x = F @ x
        P = F @ P @ F.T + Q

        # Fixed update order: GNSS -> UWB A0...A5 -> barometer.
        if data.gnss_valid[k]:
            x_new, P_new, nis, ok = ekf_update(
                x, P, data.gnss_positions[k], x[:3], H_gnss, R_gnss
            )
            nis_gnss[k] = nis
            if ok and (method == "M1" or nis <= cfg.gnss_nis_threshold):
                x, P = x_new, P_new
                accepted_gnss[k] = True

        for j, anchor in enumerate(anchors):
            if not np.isfinite(data.uwb_ranges[k, j]):
                continue
            # M2/M3 first apply the simulated auxiliary quality flag.
            if method in {"M2", "M3"} and data.uwb_quality_flag[k, j]:
                continue

            h, H = uwb_measurement(x, anchor)
            x_new, P_new, nis, ok = ekf_update(
                x, P, float(data.uwb_ranges[k, j]), h, H, R_uwb
            )
            nis_uwb[k, j] = nis
            if not ok:
                continue
            if method in {"M2", "M3"} and nis > cfg.scalar_nis_threshold:
                continue
            x, P = x_new, P_new
            accepted_uwb[k, j] = True

        if method == "M3":
            x_new, P_new, nis, ok = ekf_update(
                x, P, float(data.baro_height[k]), float(x[2] + x[6]),
                H_baro, R_baro
            )
            if ok:
                x, P = x_new, P_new
                accepted_baro[k] = True

        estimates[k] = x[:3]
        covariances[k] = P

    return {
        "position": estimates,
        "covariance": covariances,
        "accepted_uwb": accepted_uwb,
        "accepted_gnss": accepted_gnss,
        "accepted_baro": accepted_baro,
        "nis_uwb": nis_uwb,
        "nis_gnss": nis_gnss,
    }
