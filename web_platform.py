"""本地浏览器仿真工作台。"""
from argparse import Namespace
from dataclasses import asdict, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from run_platform import SimConfig, calculate, export_csv, load_obj_edges, load_trajectory
from uwb_fusion.occlusion import align, blocked_links, obj_triangles
from uwb_fusion.simulation import analytic_trajectory


METHODS = ("M0", "M1", "M2", "M3")
COLORS = dict(zip(METHODS, ("#c94c45", "#8250aa", "#2663ba", "#0d8467")))


def experiment(cfg, seed, methods, trajectory, tower, scale, offset, *, model_suffix=".obj",
               geometry_mode="仅展示", yaw=0., comparison=None):
    with TemporaryDirectory() as directory:
        work = Path(directory)
        reference = work / "reference.csv" if trajectory is not None else None
        if reference:
            reference.write_bytes(trajectory)
        args = Namespace(seed=seed, methods=methods, trajectory=reference)
        geometric = geometry_mode != "仅展示"
        if geometric and tower is None:
            raise ValueError("请上传带面的 FBX 或三角面 OBJ，再运行遮挡对照。")
        edges = None
        if tower is not None:
            if model_suffix not in {".obj", ".fbx"}:
                raise ValueError("模型文件必须为 OBJ 或 FBX。")
            model = work / ("tower" + model_suffix)
            model.write_bytes(tower)
            if model_suffix == ".fbx":
                from fbx_model import load_fbx_edges
                geometry = load_fbx_edges(model, include_triangles=geometric)
                if geometric:
                    edges, triangles = geometry
                else:
                    edges = geometry
            else:
                edges = load_obj_edges(model, 1., (0., 0., 0.))
                if geometric:
                    triangles = obj_triangles(model)
            edges = align(edges, scale, offset, yaw)
        if geometric:
            truth = load_trajectory(reference, cfg.dt) if reference else analytic_trajectory(cfg.times)[0]
            blocked = blocked_links(truth, cfg.anchors, align(triangles, scale, offset, yaw))
            baseline = calculate(args, cfg, blocked=np.zeros_like(blocked))
            result = calculate(args, cfg, blocked=blocked, dropout=geometry_mode == "遮挡时丢测")
            if comparison is not None:
                baseline_csv = work / "unblocked.csv"
                export_csv(baseline_csv, *baseline)
                comparison.update(mask=blocked, baseline=baseline[3], csv=baseline_csv.read_bytes())
        else:
            result = calculate(args, cfg)
        csv = work / "trial.csv"
        export_csv(csv, *result)
        return result, edges, csv.read_bytes()


def trajectory_plot(data, cfg, estimates, edges, epoch, view, revision):
    fig = go.Figure()
    if edges is not None:
        segments = np.full((len(edges), 3, 3), np.nan)
        segments[:, :2] = edges
        fig.add_scatter3d(x=segments.reshape(-1, 3)[:, 0], y=segments.reshape(-1, 3)[:, 1],
                         z=segments.reshape(-1, 3)[:, 2], mode="lines", name="铁塔",
                         line=dict(color="#8f9caf", width=2))
    fig.add_scatter3d(x=data.truth[:, 0], y=data.truth[:, 1], z=data.truth[:, 2],
                     mode="lines", name="参考轨迹", line=dict(color="#526175", dash="dash"))
    fig.add_scatter3d(x=cfg.anchors[:, 0], y=cfg.anchors[:, 1], z=cfg.anchors[:, 2],
                     text=[f"A{i}" for i in range(len(cfg.anchors))], mode="markers+text",
                     textposition="top center", name="UWB 锚点",
                     marker=dict(size=6, color="#db8822", symbol="diamond"))
    for method, points in estimates.items():
        x, y, z = points[:epoch + 1].T
        fig.add_scatter3d(x=x, y=y, z=z, mode="lines+markers", name=method,
                         marker=dict(size=2), line=dict(color=COLORS[method], width=4))
    point = data.truth[epoch]
    fig.add_scatter3d(x=[point[0]], y=[point[1]], z=[point[2]], mode="markers",
                     name="当前位置（参考）", marker=dict(size=6, color="#162234"))
    eye, up = {
        "三维": ((1.55, 1.55, 1.1), (0, 0, 1)),
        "俯视 E–N": ((0, 0, 2), (0, 1, 0)),
        "正视 E–U": ((0, -2, 0), (0, 0, 1)),
        "侧视 N–U": ((2, 0, 0), (0, 0, 1)),
    }[view]
    fig.update_layout(height=510, margin=dict(l=0, r=0, t=35, b=0),
                      uirevision=f"{revision}:{view}",
                      legend=dict(orientation="h", y=1.05),
                      scene=dict(xaxis_title="东向 E（米）", yaxis_title="北向 N（米）",
                                 zaxis_title="天向 U（米）", aspectmode="data",
                                 camera=dict(eye=dict(zip("xyz", eye)), up=dict(zip("xyz", up)),
                                             projection=dict(type="orthographic"))))
    return fig


def error_plot(data, cfg, errors, epoch):
    fig = go.Figure()
    for name, error in errors.items():
        fig.add_scatter(x=data.t[:epoch + 1], y=error[:epoch + 1], mode="lines",
                        name=name, line=dict(color=COLORS[name]))
    end = min(data.t[-1], cfg.gnss_outage_end)
    if end > cfg.gnss_outage_start:
        fig.add_vrect(x0=cfg.gnss_outage_start, x1=end, fillcolor="#ffb454",
                      opacity=.22, line_width=0, annotation_text="GNSS 中断")
    fig.add_vline(x=data.t[epoch], line_dash="dot")
    fig.update_layout(height=255, margin=dict(l=0, r=0, t=26, b=0),
                      legend=dict(orientation="h", y=1.16),
                      xaxis=dict(title="仿真时间（秒）", range=[0, data.t[-1]]),
                      yaxis_title="三维误差（米）")
    return fig


def statistics(data, cfg, errors):
    cdf = go.Figure()
    rows = []
    for name, error in errors.items():
        values = np.sort(error[cfg.main_start_epoch:])
        values = values[np.isfinite(values)]
        if len(values):
            cdf.add_scatter(x=values, y=np.arange(1, len(values) + 1) / len(values),
                            name=name, mode="lines", line=dict(color=COLORS[name]))
        rows.append({"算法": name, "样本数": len(values),
                     "三维 RMSE（米）": np.sqrt(np.mean(values ** 2)) if len(values) else None,
                     "P95（米）": np.percentile(values, 95) if len(values) else None})
    cdf.update_layout(height=280, xaxis_title="三维误差（米）", yaxis_title="累计概率",
                      margin=dict(l=0, r=0, t=20, b=0))
    st.caption(f"本次实验主统计区间：历元 {cfg.main_start_epoch} 起（从 0 编号）。")
    if cfg.main_start_epoch >= len(data.t):
        st.info("轨迹过短，主统计区间没有样本。可在播放面板查看逐历元误差。")
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.plotly_chart(cdf, width="stretch")


def dashboard():
    st.set_page_config(page_title="三维定位仿真工作台", layout="wide")
    st.title("多源融合三维定位仿真工作台")
    st.caption("UWB · GNSS/RTK · 气压高度　/　M0–M3")
    defaults = SimConfig()
    main, controls = st.columns([3, 1], gap="large")
    with controls:
        st.subheader("场景与观测")
        with st.form("parameters"):
            track = st.file_uploader("参考轨迹 CSV", type="csv", help="四列 t,E,N,U。时间为秒，坐标为米。")
            tower = st.file_uploader(
                "三维场景模型（OBJ / FBX）", type=["obj", "fbx"],
                help="FBX 按厘米、Y 轴向上读取为轻量线框。可在下方调整缩放和偏移。")
            with st.expander("模型坐标对齐"):
                scale = st.number_input("模型缩放", min_value=0.000001, value=1.0)
                offset = [st.number_input(f"{axis} 偏移（米）", value=0.0) for axis in "ENU"]
                yaw = st.number_input("绕天轴旋转（度）", value=0.)
                st.caption("参考轨迹和固定锚点使用 ENU 米坐标。请用现场对应点核对模型位置和朝向。")
            geometry_mode = st.selectbox("UWB 场景遮挡", ("仅展示", "遮挡时加偏差", "遮挡时丢测"))
            seed = st.number_input("随机种子", min_value=0, value=defaults.seed_start)
            with st.expander("观测与故障参数", expanded=True):
                uwb = st.number_input("UWB 噪声（米）", min_value=.001, value=defaults.uwb_sigma, step=.01)
                baro = st.number_input("气压高度噪声（米）", min_value=.001, value=defaults.baro_sigma, step=.01)
                start = st.number_input("GNSS 中断开始（秒）", min_value=0., value=defaults.gnss_outage_start)
                end = st.number_input("GNSS 中断结束（秒）", min_value=0., value=defaults.gnss_outage_end)
            methods = st.multiselect("对比算法", METHODS, default=METHODS)
            submitted = st.form_submit_button("运行仿真", type="primary", width="stretch")
        if submitted or "trial" not in st.session_state:
            try:
                if end < start or not methods:
                    raise ValueError("请选择算法，并确保 GNSS 中断结束时间不早于开始时间。")
                cfg = replace(defaults, uwb_sigma=uwb, baro_sigma=baro,
                              gnss_outage_start=start, gnss_outage_end=end)
                comparison = {}
                with st.spinner("正在计算定位结果…"):
                    result = experiment(cfg, seed, methods, track.getvalue() if track else None,
                                        tower.getvalue() if tower else None, scale, offset,
                                        model_suffix=Path(tower.name).suffix.lower() if tower else ".obj",
                                        geometry_mode=geometry_mode, yaw=yaw, comparison=comparison)
                st.session_state.trial = result
                st.session_state.comparison = comparison
                cfg, data, estimates, _ = result[0]
                st.session_state.metadata = json.dumps({
                    "seed": int(data.seed), "methods": list(estimates), "configuration": asdict(cfg),
                    "anchor_enu_m": cfg.anchors.tolist(), "trajectory": track.name if track else None,
                    "tower": tower.name if tower else None, "tower_scale": scale, "tower_offset_m": offset,
                    "tower_yaw_deg": yaw, "geometry_mode": geometry_mode,
                }, ensure_ascii=False, indent=2)
                st.session_state.revision = st.session_state.get("revision", 0) + 1
                st.session_state.playing = False
            except (ValueError, IndexError, OSError) as exc:
                st.error(f"仿真失败：{exc}")
        if "trial" not in st.session_state:
            return
        (_, _, _, _), _, csv = st.session_state.trial
        st.download_button("下载观测与误差 CSV", csv, "trial.csv", "text/csv", width="stretch")
        st.download_button("下载实验配置 JSON", st.session_state.metadata, "trial.json",
                           "application/json", width="stretch")
        comparison = st.session_state.get("comparison", {})
        if comparison:
            st.download_button("下载无遮挡对照 CSV", comparison["csv"], "unblocked.csv", "text/csv")

    with main:
        playback, summary = st.tabs(["场景与误差回放", "统计与 CDF"])
        with playback:
            show_playback()
        with summary:
            (cfg, data, _, errors), _, _ = st.session_state.trial
            statistics(data, cfg, errors)
            if comparison:
                show_comparison(cfg, data, errors, comparison)


def show_comparison(cfg, data, errors, comparison):
    st.subheader("有遮挡与无遮挡对照")
    mask = comparison["mask"]
    st.caption(f"有 {mask.sum()} 条历元—锚点链路被遮挡，涉及 {mask.any(axis=1).sum()} 个历元。"
               " 两组使用同一轨迹、随机种子和 GNSS 配置，并关闭固定时窗 UWB NLOS 注入。")
    if not mask.any():
        st.info("没有检测到模型面遮挡链路。请检查坐标对齐，或确认线路确实无遮挡。")
    rows = []
    for label, window in (("主统计区间", np.arange(len(data.t)) >= cfg.main_start_epoch),
                          ("有遮挡的历元", mask.any(axis=1))):
        for scenario, values in (("无遮挡", comparison["baseline"]), ("有遮挡", errors)):
            for name, error in values.items():
                valid = error[window & np.isfinite(error)]
                rows.append({"统计范围": label, "场景": scenario, "算法": name, "有效历元": len(valid),
                             "RMSE（米）": np.sqrt(np.mean(valid ** 2)) if len(valid) else None,
                             "P95（米）": np.percentile(valid, 95) if len(valid) else None})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    mask_csv = pd.DataFrame(mask.astype(int), columns=[f"A{i}_blocked" for i in range(mask.shape[1])])
    mask_csv.insert(0, "t_s", data.t)
    st.download_button("下载逐历元遮挡标志", mask_csv.to_csv(index=False), "blocked_links.csv", "text/csv")


@st.fragment(run_every=.2)
def show_playback():
    (cfg, data, estimates, errors), edges, _ = st.session_state.trial
    revision = st.session_state.revision
    key = f"epoch_{revision}"
    last = len(data.t) - 1
    left, right = st.columns([1, 4])
    with left:
        playing = st.session_state.get("playing", False)
        if st.button("暂停" if playing else "播放", width="stretch"):
            if not playing:
                current = st.session_state.get(key, 0)
                st.session_state.start_epoch = 0 if current >= last else current
                st.session_state.started = monotonic()
            playing = not playing
            st.session_state.playing = playing
    with right:
        view = st.radio("视角", ("三维", "俯视 E–N", "正视 E–U", "侧视 N–U"),
                        horizontal=True, label_visibility="collapsed")
    if playing:
        position = st.session_state.start_epoch + int((monotonic() - st.session_state.started) / cfg.dt)
        st.session_state[key] = min(last, position)
        if position >= last:
            st.session_state.playing = False
    epoch = st.slider("历元", 0, last, key=key, disabled=playing)
    cells = st.columns(len(estimates) + 1)
    cells[0].metric("仿真时间", f"{data.t[epoch]:.1f} 秒")
    for cell, (name, error) in zip(cells[1:], errors.items()):
        value = error[epoch]
        cell.metric(name, f"{value:.3f} 米" if np.isfinite(value) else "—")
    st.plotly_chart(trajectory_plot(data, cfg, estimates, edges, epoch, view, revision),
                    width="stretch", key="scene")
    st.plotly_chart(error_plot(data, cfg, errors, epoch), width="stretch", key="error_curve")


if __name__ == "__main__":
    dashboard()
