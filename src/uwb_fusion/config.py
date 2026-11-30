from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class SimConfig:
    dt: float = 0.1
    n_steps: int = 400
    seed_start: int = 20261115
    n_trials: int = 30

    uwb_sigma: float = 0.05
    nlos_start: float = 12.0
    nlos_end: float = 28.0
    nlos_min: float = 0.75
    nlos_max: float = 1.05
    gross_probability: float = 0.02
    gross_min: float = 0.8
    gross_max: float = 1.8

    gnss_period_epochs: int = 5
    gnss_outage_start: float = 12.0
    gnss_outage_end: float = 28.0
    gnss_sigma: tuple = (0.04, 0.04, 0.08)
    gnss_fault_start: float = 32.0
    gnss_fault_end: float = 33.0
    gnss_fault_offset: tuple = (1.5, -1.0, 0.6)

    baro_sigma: float = 0.10
    baro_bias_amplitude: float = 0.2
    baro_bias_frequency: float = 0.02

    abnormal_detection_probability: float = 0.85
    normal_false_alarm_probability: float = 0.05

    acceleration_noise_spectral_density: float = 0.15
    baro_bias_random_walk_std: float = 0.01

    scalar_nis_threshold: float = 10.83
    gnss_nis_threshold: float = 16.27

    main_start_epoch: int = 20
    gnss_outage_eval_start: float = 12.0
    gnss_outage_eval_end: float = 28.0
    common_outage_start: float = 20.0
    common_outage_end: float = 25.0

    @property
    def times(self):
        return np.arange(self.n_steps, dtype=float) * self.dt

    @property
    def anchors(self):
        # ENU, m. Table 9-1 in the project report.
        return np.array([
            [0.0, 0.0, 0.5],   # A0
            [20.0, 0.0, 0.5],  # A1
            [20.0, 15.0, 0.5], # A2
            [0.0, 15.0, 0.5],  # A3
            [5.0, 5.0, 9.0],   # A4
            [16.0, 12.0, 8.0], # A5
        ], dtype=float)

    @property
    def gnss_sigma_array(self):
        return np.asarray(self.gnss_sigma, dtype=float)

    @property
    def gnss_fault_array(self):
        return np.asarray(self.gnss_fault_offset, dtype=float)


DEFAULT_CONFIG = SimConfig()
