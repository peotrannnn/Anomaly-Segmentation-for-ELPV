"""Interactive Streamlit Tuning Lab for ELPV Weighted Pseudo-GT Voting."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from elpv_seg.calibration import CalibrationStats, load_calibrations
from elpv_seg.config import ModelSpec, load_config
from elpv_seg.data import load_image_batch
from elpv_seg.ensemble import (
    compute_effective_weights,
    resolve_voting_config,
    vote_single_image,
)
from elpv_seg.web.helpers import (
    adjust_calibration_stats,
    build_hysteresis_rgb,
    build_overlay_rgb,
    colorize_heatmap_rgb,
    sample_batch_ids,
    save_tuned_configs,
    summarize_batch_results,
)

st.set_page_config(
    page_title="ELPV Pseudo-GT Tuning Lab",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def _load_cached_artifacts(
    manifest_p: str,
    calib_p: str,
    summary_p: str,
    m_mtime: int,
    c_mtime: int,
    s_mtime: int,
):
    del m_mtime, c_mtime, s_mtime
    manifest = pd.read_csv(manifest_p)
    calibs = load_calibrations(Path(calib_p))
    summary = pd.read_csv(summary_p) if Path(summary_p).is_file() else None
    return manifest, calibs, summary


def _load_workspace():
    cfg = load_config()
    out_dir = cfg.path("outputs_dir")
    manifest_p = out_dir / "splits" / "dataset_manifest.csv"
    calib_p = out_dir / "calibration" / "calibration.json"
    summary_p = out_dir / "pseudo_gt" / "summary.csv"

    if not manifest_p.is_file() or not calib_p.is_file():
        return cfg, None, None, None

    manifest, calibs, summary = _load_cached_artifacts(
        str(manifest_p),
        str(calib_p),
        str(summary_p),
        manifest_p.stat().st_mtime_ns,
        calib_p.stat().st_mtime_ns,
        summary_p.stat().st_mtime_ns if summary_p.is_file() else 0,
    )
    return cfg, manifest, calibs, summary


def _available_heatmap_models(cfg, stem: str) -> list[str]:
    hm_root = cfg.path("outputs_dir") / "heatmaps"
    return [name for name in cfg.models if (hm_root / name / f"{stem}.npy").is_file()]


def _run_vote_for_image(
    cfg,
    row: pd.Series,
    calibs: dict[tuple[str, str], CalibrationStats],
    active_specs: list[ModelSpec],
    weights: dict[str, float],
    offsets: dict[str, float],
    ensemble_cfg: dict[str, Any],
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    iid = str(row["image_id"])
    stem = Path(iid).stem
    ct = str(row["cell_type"])
    split_ct = bool(ensemble_cfg.get("calibration", {}).get("split_by_cell_type", True))
    dom = ct if split_ct else "all"
    hm_root = cfg.path("outputs_dir") / "heatmaps"

    raw_gray = load_image_batch(cfg, [iid], input_mode="raw")[0]
    cal_maps: dict[str, np.ndarray] = {}
    row_calibs: dict[str, CalibrationStats] = {}
    for spec in active_specs:
        hm_p = hm_root / spec.name / f"{stem}.npy"
        if hm_p.is_file() and (spec.name, dom) in calibs:
            cal_maps[spec.name] = np.load(hm_p).astype(np.float32)
            row_calibs[spec.name] = calibs[(spec.name, dom)]

    adj_calibs = adjust_calibration_stats(row_calibs, offsets)
    res = vote_single_image(
        calibrated_maps=cal_maps,
        calibrations=adj_calibs,
        weights=weights,
        is_dead_cell=bool(row.get("is_dead_cell", False)),
        ensemble_cfg=ensemble_cfg,
        output_size=cfg.image_size,
    )
    return raw_gray, cal_maps, res


def main() -> None:
    st.title("ELPV Pseudo-GT Interactive Tuning Lab")
    cfg, manifest, calibs, summary = _load_workspace()

    if manifest is None or calibs is None:
        st.error(
            "Chưa có dữ liệu `outputs/splits/dataset_manifest.csv` hoặc "
            "`outputs/calibration/calibration.json`. Hãy chạy `uv run elpv infer` trước."
        )
        return

    # ------------------------------------------------------------------ Sidebar: Sample selector
    if st.sidebar.button("Nạp lại config từ ổ đĩa (Reset sliders)", use_container_width=True):
        st.cache_data.clear()
        st.session_state.clear()
        st.rerun()

    st.sidebar.header("1. Chọn mẫu kiểm tra")
    col_ct, col_grp = st.sidebar.columns(2)
    ct_filter = col_ct.selectbox("Loại cell", ["all", "mono", "poly"])
    grp_filter = col_grp.selectbox("Nhóm nhãn", ["all", "defect", "borderline", "normal"])

    edge_filter = "all"
    if summary is not None:
        edge_filter = st.sidebar.selectbox(
            "Lọc ca đặc biệt",
            ["all", "dead_cell", "fallback", "missed_defect", "normal_fp"],
        )

    pool = summary if summary is not None else manifest
    if ct_filter != "all":
        pool = pool[pool["cell_type"] == ct_filter]
    if grp_filter != "all":
        pool = pool[pool["prob_group"] == grp_filter]
    if summary is not None and edge_filter != "all":
        if edge_filter == "dead_cell":
            pool = pool[pool["is_dead_cell"]]
        elif edge_filter == "fallback":
            pool = pool[pool["used_fallback"]]
        elif edge_filter == "missed_defect":
            pool = pool[(pool["prob_group"] == "defect") & (pool["final_area"] == 0)]
        elif edge_filter == "normal_fp":
            pool = pool[(pool["prob_group"] == "normal") & (pool["final_area"] > 0.005)]

    pool = pool.reset_index(drop=True)
    if pool.empty:
        st.warning("Không có ảnh nào khớp bộ lọc hiện tại.")
        return

    ids_list = pool["image_id"].tolist()
    default_idx = ids_list.index("ELPV_01455.png") if "ELPV_01455.png" in ids_list else 0
    if st.sidebar.button("Chọn ngẫu nhiên 1 ảnh"):
        st.session_state["selected_id"] = str(
            ids_list[int(np.random.default_rng().integers(0, len(ids_list)))]
        )
    current_id = st.session_state.get("selected_id", ids_list[default_idx])
    if current_id not in ids_list:
        current_id = ids_list[default_idx]
    selected_id = st.sidebar.selectbox(
        f"Ảnh ({len(ids_list)} mẫu)", ids_list, index=ids_list.index(current_id)
    )
    st.session_state["selected_id"] = selected_id
    row = pool[pool["image_id"] == selected_id].iloc[0]

    # ------------------------------------------------------------------ Sidebar: Models & Weights
    st.sidebar.header("2. Trọng số & Bật/Tắt Model")
    edit_profile = st.sidebar.radio(
        "Hồ sơ tham số (Domain Profile)",
        ["all (chung)", "mono", "poly"],
        horizontal=True,
        help="Chọn 'mono' hoặc 'poly' để chỉnh và lưu riêng cấu hình cho từng loại cell.",
    )
    dom_key = None if edit_profile.startswith("all") else edit_profile
    v_cfg = resolve_voting_config(cfg.ensemble, cell_type=dom_key)
    p_cfg = cfg.ensemble.get("postprocess", {})
    dom_w_map = (
        v_cfg.get("model_weights", {})
        if isinstance(v_cfg.get("model_weights"), dict)
        else {}
    )

    norm_family = st.sidebar.checkbox(
        "Cân bằng theo family (normalize_by_family)",
        value=bool(v_cfg.get("normalize_by_family", True)),
        key=f"nf_{edit_profile}",
    )
    avail = set(_available_heatmap_models(cfg, Path(selected_id).stem))
    model_enabled: dict[str, bool] = {}
    model_weights: dict[str, float] = {}
    model_offsets: dict[str, float] = {}

    for name, spec in sorted(cfg.models.items()):
        has_hm = name in avail
        default_w = float(dom_w_map.get(name, spec.weight))
        with st.sidebar.expander(
            f"{name} ({spec.family})" + ("" if has_hm else " [chưa infer]"),
            expanded=spec.enabled and has_hm,
        ):
            en = st.checkbox(
                "Bật",
                value=spec.enabled and has_hm,
                key=f"en_{edit_profile}_{name}",
            )
            w = st.slider(
                "Trọng số (weight)",
                0.0,
                3.0,
                default_w,
                0.05,
                key=f"w_{edit_profile}_{name}",
            )
            off = st.slider(
                "Dịch ngưỡng seed/grow",
                -0.25,
                0.25,
                0.0,
                0.01,
                key=f"off_{edit_profile}_{name}",
            )
            model_enabled[name] = en
            model_weights[name] = w
            model_offsets[name] = off

    # ------------------------------------------------------------------ Sidebar: Voting & Post
    st.sidebar.header("3. Nút vặn Voting & Hysteresis")
    min_seed_w = st.sidebar.slider(
        "min_seed_weight",
        0.05,
        0.90,
        float(v_cfg.get("min_seed_weight", 0.45)),
        0.01,
        key=f"msw_{edit_profile}",
    )
    min_grow_w = st.sidebar.slider(
        "min_grow_weight",
        0.05,
        0.90,
        float(v_cfg.get("min_grow_weight", 0.36)),
        0.01,
        key=f"mgw_{edit_profile}",
    )
    soft_seed_t = st.sidebar.slider(
        "soft_seed_threshold",
        0.15,
        0.95,
        float(v_cfg.get("soft_seed_threshold", 0.60)),
        0.01,
        key=f"sst_{edit_profile}",
    )
    soft_grow_t = st.sidebar.slider(
        "soft_grow_threshold",
        0.10,
        0.90,
        float(v_cfg.get("soft_grow_threshold", 0.34)),
        0.01,
        key=f"sgt_{edit_profile}",
    )
    grow_bridge = st.sidebar.select_slider(
        "grow_bridge_kernel (nối busbar)",
        options=[0, 3, 5, 7],
        value=int(v_cfg.get("grow_bridge_kernel", 5)),
        key=f"gbk_{edit_profile}",
    )

    use_anti_veto = st.sidebar.checkbox(
        "Bật Anti-Veto (feature models tự đồng thuận)",
        value=float(v_cfg.get("feature_min_seed_weight", 1.1)) <= 1.0,
        key=f"av_en_{edit_profile}",
    )
    feat_seed_min = st.sidebar.slider(
        "feature_min_seed_weight",
        0.25,
        0.95,
        float(min(0.95, v_cfg.get("feature_min_seed_weight", 0.56))),
        0.01,
        disabled=not use_anti_veto,
        key=f"av_s_{edit_profile}",
    )
    feat_grow_min = st.sidebar.slider(
        "feature_min_grow_weight",
        0.20,
        0.90,
        float(min(0.90, v_cfg.get("feature_min_grow_weight", 0.44))),
        0.01,
        disabled=not use_anti_veto,
        key=f"av_g_{edit_profile}",
    )

    g_cfg = v_cfg.get("gating", {}) if isinstance(v_cfg.get("gating"), dict) else {}
    use_gating = st.sidebar.checkbox(
        "Bật Image-Level Gating (Normal/Border/Defect)",
        value=bool(g_cfg.get("enabled", False)),
        key=f"gat_en_{edit_profile}",
    )
    norm_upper = st.sidebar.slider(
        "gating normal_upper",
        0.10,
        0.75,
        float(g_cfg.get("normal_upper", 0.42)),
        0.01,
        disabled=not use_gating,
        key=f"gat_nu_{edit_profile}",
    )
    def_lower = st.sidebar.slider(
        "gating defect_lower",
        max(0.15, round(norm_upper + 0.02, 2)),
        0.90,
        float(max(norm_upper + 0.02, float(g_cfg.get("defect_lower", 0.58)))),
        0.01,
        disabled=not use_gating,
        key=f"gat_dl_{edit_profile}",
    )
    norm_strict = st.sidebar.slider(
        "gating normal_strict_delta",
        0.0,
        0.25,
        float(g_cfg.get("normal_strict_delta", 0.09)),
        0.01,
        disabled=not use_gating,
        key=f"gat_ns_{edit_profile}",
    )
    def_relax = st.sidebar.slider(
        "gating defect_relax_delta",
        0.0,
        0.25,
        float(g_cfg.get("defect_relax_delta", 0.09)),
        0.01,
        disabled=not use_gating,
        key=f"gat_dr_{edit_profile}",
    )

    use_rescue = st.sidebar.checkbox(
        "Bật Thin-Crack Rescue",
        value=bool(v_cfg.get("rescue_model", "crack_dark")),
        key=f"res_en_{edit_profile}",
    )
    rescue_model = str(v_cfg.get("rescue_model", "crack_dark")) or "crack_dark"
    rescue_seed_t = st.sidebar.slider(
        "rescue_seed_threshold",
        0.50,
        0.98,
        float(v_cfg.get("rescue_seed_threshold", 0.85)),
        0.01,
        disabled=not use_rescue,
        key=f"res_s_{edit_profile}",
    )
    rescue_grow_w = st.sidebar.slider(
        "rescue_min_grow_weight",
        0.05,
        0.60,
        float(v_cfg.get("rescue_min_grow_weight", 0.25)),
        0.01,
        disabled=not use_rescue,
        key=f"res_g_{edit_profile}",
    )

    st.sidebar.header("4. Hậu xử lý Mask")
    close_k = st.sidebar.select_slider(
        "close_kernel_size", options=[0, 3, 5], value=int(p_cfg.get("close_kernel_size", 3))
    )
    close_iter = st.sidebar.slider(
        "close_iterations", 0, 3, int(p_cfg.get("close_iterations", 1)), 1
    )
    min_px = st.sidebar.slider(
        "min_component_pixels", 5, 150, int(p_cfg.get("min_component_pixels", 30)), 5
    )
    min_span = st.sidebar.slider(
        "min_crack_span", 4, 40, int(p_cfg.get("min_crack_span", 10)), 1
    )
    max_area = st.sidebar.slider(
        "max_area_pct (fallback)", 0.20, 0.95, float(p_cfg.get("max_area_pct", 0.65)), 0.05
    )

    active_specs = [
        replace(cfg.models[n], enabled=True, weight=model_weights[n])
        for n, en in model_enabled.items()
        if en and n in avail
    ]
    if not active_specs:
        st.warning("Hãy bật ít nhất 1 model có heatmap sẵn.")
        return

    weights = compute_effective_weights(active_specs, normalize_by_family=norm_family)
    tuned_ensemble = {
        "calibration": dict(cfg.ensemble.get("calibration", {})),
        "voting": {
            "normalize_by_family": norm_family,
            "min_seed_weight": min_seed_w,
            "min_grow_weight": min_grow_w,
            "soft_seed_threshold": soft_seed_t,
            "soft_grow_threshold": soft_grow_t,
            "grow_bridge_kernel": grow_bridge,
            "feature_min_seed_weight": feat_seed_min if use_anti_veto else 1.1,
            "feature_min_grow_weight": feat_grow_min if use_anti_veto else 1.1,
            "rescue_model": rescue_model if use_rescue else "",
            "rescue_seed_threshold": rescue_seed_t,
            "rescue_min_grow_weight": rescue_grow_w,
            "gating": {
                "enabled": use_gating,
                "top_pct": 0.01,
                "normal_upper": norm_upper,
                "defect_lower": def_lower,
                "normal_strict_delta": norm_strict,
                "defect_relax_delta": def_relax,
            },
        },
        "postprocess": {
            "close_kernel_size": close_k,
            "close_iterations": close_iter,
            "min_component_pixels": min_px,
            "min_crack_span": min_span,
            "max_area_pct": max_area,
            "n_vis_per_group": int(p_cfg.get("n_vis_per_group", 6)),
        },
    }

    # ------------------------------------------------------------------ Main view
    tab_batch, tab_single = st.tabs(
        ["Tổng quát nhiều ảnh (Batch & Shuffle)", "Soi chi tiết 1 ảnh"]
    )

    with tab_batch:
        ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([2.2, 1.2, 1.2, 1.4])
        batch_mode = ctrl1.selectbox(
            "Nguồn lô ảnh",
            ["Cân bằng (Defect / Borderline / Normal)", "Theo bộ lọc sidebar", "Chọn thủ công"],
        )
        batch_n = ctrl2.slider(
            "Số ảnh xem cùng lúc",
            4,
            24,
            12,
            4,
            disabled=(batch_mode == "Chọn thủ công"),
        )
        if "batch_seed" not in st.session_state:
            st.session_state["batch_seed"] = 42
        ctrl3.write("")
        if ctrl3.button("Shuffle lô ảnh mới", use_container_width=True):
            st.session_state["batch_seed"] = int(st.session_state["batch_seed"]) + 1
        view_style = ctrl4.selectbox(
            "Hiển thị",
            ["Overlay Pseudo-GT", "Weighted Map", "Ảnh gốc + Overlay"],
        )

        seed = int(st.session_state["batch_seed"])
        if batch_mode == "Cân bằng (Defect / Borderline / Normal)":
            strat_pool = (
                manifest
                if ct_filter == "all"
                else manifest[manifest["cell_type"] == ct_filter]
            )
            batch_ids = sample_batch_ids(strat_pool, batch_n, seed=seed, stratified=True)
        elif batch_mode == "Theo bộ lọc sidebar":
            batch_ids = sample_batch_ids(pool, batch_n, seed=seed, stratified=False)
        else:
            default_cmp = [
                x
                for x in ["ELPV_01455.png", "ELPV_02445.png", "ELPV_02050.png", "ELPV_02197.png"]
                if x in manifest["image_id"].values
            ]
            batch_ids = st.multiselect(
                "Chọn danh sách ảnh kiểm tra chéo",
                manifest["image_id"].tolist(),
                default=default_cmp,
            )

        if not batch_ids:
            st.info("Chọn ít nhất 1 ảnh để hiển thị.")
        else:
            batch_items = []
            batch_records = []
            for cid in batch_ids:
                crow = manifest[manifest["image_id"] == cid].iloc[0]
                craw, _, cres = _run_vote_for_image(
                    cfg, crow, calibs, active_specs, weights, model_offsets, tuned_ensemble
                )
                area = float((cres["final_mask"] > 0).mean())
                batch_items.append((cid, crow, craw, cres, area))
                batch_records.append(
                    {
                        "prob_group": str(crow["prob_group"]),
                        "area": area,
                        "status": str(cres["status"]),
                    }
                )

            bstats = summarize_batch_results(batch_records)
            k1, k2, k3, k4 = st.columns(4)
            k1.metric(
                "Defect bắt được (area > 0)",
                f"{bstats['defect_detected']}/{bstats['defect_total']}",
                f"TB {100.0 * bstats['defect_mean_area']:.1f}% diện tích",
            )
            k2.metric(
                "Normal bị dính (>0.5%)",
                f"{bstats['normal_fp']}/{bstats['normal_total']}",
                f"TB {100.0 * bstats['normal_mean_area']:.2f}% diện tích",
            )
            k3.metric(
                "Số ca fallback",
                f"{bstats['fallback_count']}/{bstats['total']}",
            )
            k4.metric("Lô Shuffle Seed", f"#{seed}", "Giữ cố định khi kéo slider")

            if view_style == "Ảnh gốc + Overlay":
                gcols = st.columns(4)
                for idx, (cid, crow, craw, cres, area) in enumerate(batch_items):
                    slot = (idx * 2) % 4
                    if idx > 0 and slot == 0:
                        gcols = st.columns(4)
                    raw_rgb = (np.clip(craw, 0, 1) * 255).astype(np.uint8)
                    gcols[slot].image(
                        raw_rgb,
                        caption=f"{cid} ({crow['cell_type']}, {crow['prob_group']})",
                        use_container_width=True,
                    )
                    gcols[slot + 1].image(
                        build_overlay_rgb(craw, cres["final_mask"]),
                        caption=f"p={crow['defect_probability']:.2f} | {100 * area:.1f}%",
                        use_container_width=True,
                    )
            else:
                gcols = st.columns(4)
                for idx, (cid, crow, craw, cres, area) in enumerate(batch_items):
                    if idx > 0 and idx % 4 == 0:
                        gcols = st.columns(4)
                    img_show = (
                        colorize_heatmap_rgb(cres["weighted_map"])
                        if view_style == "Weighted Map"
                        else build_overlay_rgb(craw, cres["final_mask"])
                    )
                    cap = (
                        f"{cid} | {crow['cell_type']} | {crow['prob_group']} -> "
                        f"đoán {cres['pred_grade']} ({cres['image_score']:.2f}) | "
                        f"{100 * area:.1f}%"
                    )
                    gcols[idx % 4].image(img_show, caption=cap, use_container_width=True)

    with tab_single:
        raw_gray, cal_maps, res = _run_vote_for_image(
            cfg, row, calibs, active_specs, weights, model_offsets, tuned_ensemble
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Ảnh", f"{selected_id} ({row['cell_type']})")
        m2.metric(
            "Nhãn gốc ELPV",
            f"{float(row['defect_probability']):.2f} ({row['prob_group']})",
        )
        m3.metric(
            "Dự đoán Gating / Điểm",
            f"{res['pred_grade']} ({res['image_score']:.2f})",
        )
        m4.metric(
            "Diện tích Mask",
            f"{100.0 * (res['final_mask'] > 0).mean():.2f}%",
            str(res["status"]),
        )

        c1, c2, c3, c4 = st.columns(4)
        raw_u8 = (np.clip(raw_gray, 0, 1) * 255).astype(np.uint8)
        c1.image(raw_u8, caption="1. Ảnh gốc", use_container_width=True)
        wmap_rgb = colorize_heatmap_rgb(res["weighted_map"])
        c2.image(wmap_rgb, caption="2. Weighted Map", use_container_width=True)
        c3.image(
            build_hysteresis_rgb(raw_gray, res["seed_mask"], res["grow_mask"], res["kept_mask"]),
            caption="3. Đỏ=Seed | Vàng=Giữ | Xanh=Loại",
            use_container_width=True,
        )
        c4.image(
            build_overlay_rgb(raw_gray, res["final_mask"]),
            caption="4. Pseudo-GT cuối",
            use_container_width=True,
        )

        with st.expander("Xem Heatmap từng Model & Trọng số hiệu dụng", expanded=True):
            cols = st.columns(min(5, len(cal_maps)))
            for idx, (m_name, hm) in enumerate(cal_maps.items()):
                cols[idx % len(cols)].image(
                    colorize_heatmap_rgb(hm),
                    caption=f"{m_name} (w_eff={weights[m_name]:.3f})",
                    use_container_width=True,
                )

    st.divider()
    save_col, info_col = st.columns([1, 3])
    save_label = (
        f"Lưu cấu hình ({edit_profile}) vào configs/"
        if dom_key
        else "Lưu cấu hình hiện tại vào configs/"
    )
    if save_col.button(save_label, type="primary"):
        written = save_tuned_configs(
            cfg,
            model_enabled,
            model_weights,
            tuned_ensemble,
            domain_profile=dom_key,
        )
        st.success(
            f"Đã lưu {len(written)} file config ({edit_profile})! "
            "Chạy `uv run elpv vote` để áp dụng cho 2624 ảnh."
        )
    info_col.caption(
        "Mọi thay đổi thanh trượt chạy tức thời từ heatmap đã lưu. "
        "Lưu ý: nếu có dịch ngưỡng model riêng (`off`), phần đó chỉ để xem thử nhanh; "
        "trọng số model và toàn bộ tham số Voting/Hậu xử lý sẽ được lưu trực tiếp vào YAML."
    )


if __name__ == "__main__":
    main()
