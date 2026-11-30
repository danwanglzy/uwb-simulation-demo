"""多源融合三维定位仿真工作台。"""
import argparse
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from uwb_fusion.config import SimConfig
from uwb_fusion.filters import run_ekf, run_m0_uwb_nls
from uwb_fusion.simulation import generate_trial


def load_trajectory(path, dt):
    samples = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2, encoding="utf-8-sig")
    if samples.shape[1] != 4 or len(samples) < 2 or not np.isfinite(samples).all():
        raise ValueError("Trajectory CSV needs at least two finite t,E,N,U rows")
    time = samples[:, 0] - samples[0, 0]
    if np.any(np.diff(time) <= 0) or time[-1] < dt:
        raise ValueError("Trajectory timestamps must increase and span at least one step")
    grid = np.arange(int(np.floor(time[-1] / dt + 1e-9)) + 1) * dt
    return np.column_stack([np.interp(grid, time, column) for column in samples[:, 1:].T])


def load_obj_edges(path, scale, offset):
    vertices, edges = [], []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        fields = line.split("#", 1)[0].split()
        if fields and fields[0] == "v":
            vertices.append([float(v) for v in fields[1:4]])
        elif fields and fields[0] in ("f", "l"):
            indices = [int(v.split("/")[0]) for v in fields[1:]]
            indices = [i - 1 if i > 0 else len(vertices) + i for i in indices]
            if fields[0] == "f" and indices:
                indices.append(indices[0])
            edges.extend(zip(indices, indices[1:]))
    if not edges:
        raise ValueError("OBJ needs faces or lines")
    xyz = np.asarray(vertices) * scale + offset
    return xyz[np.asarray(edges)]


def calculate(args, cfg=None, *, blocked=None, dropout=False):
    cfg = cfg or SimConfig()
    truth = load_trajectory(args.trajectory, cfg.dt) if args.trajectory else None
    if truth is not None:
        cfg = replace(cfg, n_steps=len(truth))
    data = generate_trial(args.seed, cfg, truth=truth, blocked=blocked, dropout=dropout)
    methods = args.methods
    estimates = {}
    for method in methods:
        if method == "M0":
            estimates[method] = run_m0_uwb_nls(data, cfg.anchors)
        else:
            estimates[method] = run_ekf(data, cfg.anchors, cfg, method)["position"]
    errors = {name: np.linalg.norm(xyz - data.truth, axis=1)
              for name, xyz in estimates.items()}
    return cfg, data, estimates, errors


def export_csv(path, cfg, data, estimates, errors):
    columns = [data.t, *data.truth.T, *data.uwb_ranges.T,
               *data.uwb_quality_flag.T, data.gnss_valid,
               *np.where(data.gnss_valid[:, None], data.gnss_positions, np.nan).T,
               data.baro_height]
    names = ["t_s", "truth_E_m", "truth_N_m", "truth_U_m",
             *[f"A{i}_range_m" for i in range(len(cfg.anchors))],
             *[f"A{i}_reject" for i in range(len(cfg.anchors))],
             "gnss_valid", "gnss_E_m", "gnss_N_m", "gnss_U_m", "baro_m"]
    for name in estimates:
        columns.extend([*estimates[name].T, errors[name]])
        names.extend([f"{name}_{axis}_m" for axis in ("E", "N", "U", "error_3d")])
    np.savetxt(path, np.column_stack(columns), delimiter=",",
               header=",".join(names), comments="")
def run(args):
    if not args.headless:
        from platform_ui import launch
        launch(args)
        return
    result = calculate(args)
    if args.csv:
        export_csv(args.csv, *result)
    if args.tower:
        load_obj_edges(args.tower, args.tower_scale, args.tower_offset)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", type=Path)
    parser.add_argument("--tower", type=Path)
    parser.add_argument("--tower-scale", type=float, default=1)
    parser.add_argument("--tower-offset", type=float, nargs=3, default=(0, 0, 0))
    parser.add_argument("--seed", type=int, default=SimConfig().seed_start)
    parser.add_argument("--methods", nargs="+", choices=["M0", "M1", "M2", "M3"],
                        default=["M0", "M1", "M2", "M3"])
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--headless", action="store_true")
    run(parser.parse_args())
