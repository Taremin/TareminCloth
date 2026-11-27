# -*- coding: utf-8 -*-
"""Milestone 2: 2D型紙中間表現 (IR) & ノッチ同期分割 & 中継ガイド縫合Loose Edge生成 (Blender非依存)."""

from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass
class NotchPointIR:
    """境界ループ上の固定点（コーナー頂点または合印ノッチ）."""

    uid: str
    arc_length_ratio: float  # 外周ループ全体の弧長比率 [0.0, 1.0)
    position_2d: np.ndarray  # shape (2,), float32 [u, v] (単位: メートル)
    is_sharp_corner: bool = False


@dataclass
class BoundarySegmentIR:
    """隣接する2つのNotch/Cornerで区切られた1つの境界区間."""

    segment_id: str
    start_uid: str
    end_uid: str
    polyline_2d: np.ndarray  # 区間を構成する点列 shape [M, 2], float32
    arc_length: float  # 区間の実寸弧長 (m)
    target_subdivisions: Optional[int] = None  # 縫合ペア同期で決定された分割数 N (頂点数は N+1)
    notch_ratios: list[float] = field(default_factory=list)  # 区間内の合印比率 [0.0, 1.0]
    base_segment_id: str = ""
    t_start: float = 0.0
    t_end: float = 1.0
    path_id: str = ""


@dataclass
class PatternContour2D:
    """単一2D型紙パーツの輪郭中間表現."""

    piece_name: str
    outer_segments: list[BoundarySegmentIR]
    internal_lines: list[np.ndarray] = field(default_factory=list)
    internal_paths: list[tuple[str, bool, list[BoundarySegmentIR]]] = field(default_factory=list)
    target_edge_length: float = 0.015
    layer_id: int = 0
    arrangement_matrix: np.ndarray = field(
        default_factory=lambda: np.eye(4, dtype=np.float32)
    )
    piece_id: str = ""

    @property
    def uid(self) -> str:
        return self.piece_id if self.piece_id else self.piece_name


@dataclass
class WaypointGuideIR:
    """3D空間上で縫合エッジをアバター周囲へ迂回させる中継ガイド曲線."""

    guide_id: str
    polyline_3d: np.ndarray  # shape [P, 3], float32
    notch_ratios: list[float] = field(default_factory=list)


@dataclass
class SeamPairIR:
    """2つの境界区間（および任意の中継ガイド群）を結ぶ縫合定義."""

    pair_id: str
    piece_a: str
    segment_a_id: str
    piece_b: str
    segment_b_id: str
    reverse_b: bool = False
    waypoint_guides: list[WaypointGuideIR] = field(default_factory=list)


def synchronize_seam_subdivisions(
    contours: list[PatternContour2D],
    seams: list[SeamPairIR],
) -> None:
    """縫合ペアで結ばれた境界区間の分割数 N を相互同期し、未設定区間には目標長から分割数を設定する."""
    contour_map = {c.piece_name: c for c in contours}
    segment_map: dict[tuple[str, str], BoundarySegmentIR] = {}
    for c in contours:
        for seg in c.outer_segments:
            segment_map[(c.piece_name, seg.segment_id)] = seg

    # 1. 縫合ペアごとの同期
    for seam in seams:
        seg_a = segment_map.get((seam.piece_a, seam.segment_a_id))
        seg_b = segment_map.get((seam.piece_b, seam.segment_b_id))
        if not seg_a or not seg_b:
            continue

        c_a = contour_map.get(seam.piece_a)
        c_b = contour_map.get(seam.piece_b)
        l_a = c_a.target_edge_length if c_a else 0.015
        l_b = c_b.target_edge_length if c_b else 0.015
        l_eff = 0.5 * (l_a + l_b)

        l_total = seg_a.arc_length + seg_b.arc_length
        n_seg = max(1, int(round(l_total / (2.0 * l_eff))))

        seg_a.target_subdivisions = n_seg
        seg_b.target_subdivisions = n_seg

    # 2. 縫合ペアに属さない自由区間の分割数を設定
    for c in contours:
        for seg in c.outer_segments:
            if seg.target_subdivisions is None:
                n_free = max(1, int(round(seg.arc_length / max(1e-6, c.target_edge_length))))
                seg.target_subdivisions = n_free


def _resample_polyline_2d(
    pts: np.ndarray,
    num_subdivisions: int,
    *,
    notch_ratios: Optional[list[float]] = None,
) -> np.ndarray:
    """2D折れ線を累積弧長等間隔で num_subdivisions 等分 (頂点数 num_subdivisions + 1) にリサンプリングする.
    
    notch_ratios が指定された場合、各ノッチ比率位置に必ずサンプリング頂点が配置されるように区間分割する.
    """
    n_pts = len(pts)
    if n_pts == 0:
        return np.empty((0, 2), dtype=np.float32)
    if n_pts == 1:
        return np.tile(pts[0], (num_subdivisions + 1, 1)).astype(np.float32)

    diffs = pts[1:] - pts[:-1]
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum_dist = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = cum_dist[-1]

    if total_len < 1e-9:
        return np.tile(pts[0], (num_subdivisions + 1, 1)).astype(np.float32)

    # ノッチ比率による区間分割
    valid_notches = sorted(list({float(r) for r in (notch_ratios or []) if 0.001 < r < 0.999}))
    if not valid_notches:
        target_dists = np.linspace(0.0, total_len, num_subdivisions + 1)
        rx = np.interp(target_dists, cum_dist, pts[:, 0])
        ry = np.interp(target_dists, cum_dist, pts[:, 1])
        return np.column_stack([rx, ry]).astype(np.float32)

    breakpoints = [0.0] + valid_notches + [1.0]
    sub_counts: list[int] = []
    for i in range(len(breakpoints) - 1):
        span = breakpoints[i + 1] - breakpoints[i]
        c = max(1, int(round(num_subdivisions * span)))
        sub_counts.append(c)

    # 合計分割数の微調整（num_subdivisions と一致させる）
    diff = sum(sub_counts) - num_subdivisions
    if diff != 0:
        # 最大の区間で調整
        max_idx = int(np.argmax(sub_counts))
        sub_counts[max_idx] = max(1, sub_counts[max_idx] - diff)

    result_points: list[np.ndarray] = []
    for i, c in enumerate(sub_counts):
        d0 = breakpoints[i] * total_len
        d1 = breakpoints[i + 1] * total_len
        d_vals = np.linspace(d0, d1, c + 1)
        x_vals = np.interp(d_vals, cum_dist, pts[:, 0])
        y_vals = np.interp(d_vals, cum_dist, pts[:, 1])
        seg_res = np.column_stack([x_vals, y_vals]).astype(np.float32)
        if i == 0:
            result_points.append(seg_res)
        else:
            result_points.append(seg_res[1:])

    return np.concatenate(result_points, axis=0)


def _resample_polyline_3d(pts: np.ndarray, num_points: int) -> np.ndarray:
    """3D折れ線を累積弧長等間隔で num_points 個の点にリサンプリングする."""
    n_pts = len(pts)
    if n_pts == 0:
        return np.empty((0, 3), dtype=np.float32)
    if n_pts == 1 or num_points == 1:
        return np.tile(pts[0], (num_points, 1)).astype(np.float32)

    diffs = pts[1:] - pts[:-1]
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum_dist = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = cum_dist[-1]

    if total_len < 1e-9:
        return np.tile(pts[0], (num_points, 1)).astype(np.float32)

    target_dists = np.linspace(0.0, total_len, num_points)
    rx = np.interp(target_dists, cum_dist, pts[:, 0])
    ry = np.interp(target_dists, cum_dist, pts[:, 1])
    rz = np.interp(target_dists, cum_dist, pts[:, 2])
    return np.column_stack([rx, ry, rz]).astype(np.float32)


def sample_pattern_boundary_loop(
    contour: PatternContour2D,
) -> tuple[np.ndarray, dict[str, list[int]]]:
    """各 outer_segments を target_subdivisions 等分し、単一反時計回り境界ループと頂点インデックス辞書を返す."""
    segments = contour.outer_segments
    if not segments:
        return np.empty((0, 2), dtype=np.float32), {}

    loop_points: list[np.ndarray] = []
    seg_vertex_map: dict[str, list[int]] = {}

    num_segs = len(segments)

    for k, seg in enumerate(segments):
        n_sub = seg.target_subdivisions
        if n_sub is None:
            n_sub = max(1, int(round(seg.arc_length / max(1e-6, contour.target_edge_length))))

        sampled_pts = _resample_polyline_2d(
            seg.polyline_2d,
            n_sub,
            notch_ratios=seg.notch_ratios,
        )
        seg_indices: list[int] = []

        if k == 0:
            # 最初の区間の始点
            loop_points.append(sampled_pts[0])
            start_idx = 0
        else:
            # 前の区間の終点インデックス
            prev_seg_id = segments[k - 1].segment_id
            start_idx = seg_vertex_map[prev_seg_id][-1]

        seg_indices.append(start_idx)

        # 中間点 1..n_sub-1 を追加
        for i in range(1, n_sub):
            idx = len(loop_points)
            loop_points.append(sampled_pts[i])
            seg_indices.append(idx)

        # 終点
        if k == num_segs - 1:
            # 最終区間の終点は第0区間の始点 (0) に一致
            end_idx = 0
        else:
            # 次の区間と共有する新規頂点
            end_idx = len(loop_points)
            loop_points.append(sampled_pts[n_sub])

        seg_indices.append(end_idx)
        seg_vertex_map[seg.segment_id] = seg_indices

    boundary_loop_2d = np.array(loop_points, dtype=np.float32)
    return boundary_loop_2d, seg_vertex_map


def sample_internal_path_constraints(
    contour: PatternContour2D,
) -> tuple[list[np.ndarray], dict[str, np.ndarray]]:
    """internal_paths を target_subdivisions 等分し、CDT 拘束点列群とセグメント別サンプル座標辞書を返す."""
    if not contour.internal_paths:
        fallback = [
            np.ascontiguousarray(line, dtype=np.float32)
            for line in contour.internal_lines
            if len(line) >= 2
        ]
        return fallback, {}

    constraints: list[np.ndarray] = []
    seg_sampled_pts: dict[str, np.ndarray] = {}

    for _, closed, segments in contour.internal_paths:
        if not segments:
            continue
        poly_pts: list[np.ndarray] = []
        for k, seg in enumerate(segments):
            n_sub = seg.target_subdivisions
            if n_sub is None:
                n_sub = max(1, int(round(seg.arc_length / max(1e-6, contour.target_edge_length))))
            sampled_pts = _resample_polyline_2d(
                seg.polyline_2d,
                n_sub,
                notch_ratios=seg.notch_ratios,
            )
            seg_sampled_pts[seg.segment_id] = sampled_pts
            if len(sampled_pts) == 0:
                continue
            if k == 0:
                poly_pts.extend(sampled_pts)
            else:
                poly_pts.extend(sampled_pts[1:])

        if len(poly_pts) >= 2:
            if closed and len(poly_pts) >= 3:
                poly_pts[-1] = poly_pts[0]
            constraints.append(np.ascontiguousarray(np.array(poly_pts, dtype=np.float32)))

    return constraints, seg_sampled_pts


def build_sewing_loose_edges(
    base_positions: np.ndarray,
    segment_vertex_map: dict[str, dict[str, list[int]]],
    *,
    seams: list[SeamPairIR],
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """統合メッシュの頂点配列と縫合定義から直線縫合および中継ガイド付き Loose Edge 列を生成する."""
    all_positions = [base_positions[i].copy() for i in range(len(base_positions))]
    loose_edges: list[tuple[int, int]] = []

    # Pass 1: 各縫合ペアの対応頂点を解決し、布頂点の縫合次数 (接続回数) を集計
    resolved_seams: list[tuple[SeamPairIR, list[int], list[int]]] = []
    cloth_degree: dict[int, int] = {}

    for seam in seams:
        map_a = segment_vertex_map.get(seam.piece_a, {})
        map_b = segment_vertex_map.get(seam.piece_b, {})
        idx_a = map_a.get(seam.segment_a_id)
        idx_b = map_b.get(seam.segment_b_id)

        if not idx_a or not idx_b:
            continue

        idx_b_eff = list(reversed(idx_b)) if seam.reverse_b else list(idx_b)
        m = min(len(idx_a), len(idx_b_eff))
        if m == 0:
            continue

        resolved_seams.append((seam, idx_a[:m], idx_b_eff[:m]))
        for i in range(m):
            va = idx_a[i]
            vb = idx_b_eff[i]
            cloth_degree[va] = cloth_degree.get(va, 0) + 1
            cloth_degree[vb] = cloth_degree.get(vb, 0) + 1

    # Pass 2: Loose Edge 生成 (中継点付きで共有端点を持つ場合は直接縫合にフォールバック)
    seen_direct: set[tuple[int, int]] = set()

    for seam, list_a, list_b in resolved_seams:
        m = len(list_a)
        if not seam.waypoint_guides:
            # 直線縫合エッジ
            for i in range(m):
                pair = (min(list_a[i], list_b[i]), max(list_a[i], list_b[i]))
                if pair not in seen_direct:
                    seen_direct.add(pair)
                    loose_edges.append((list_a[i], list_b[i]))
        else:
            num_guides = len(seam.waypoint_guides)
            sampled_guides = [
                _resample_polyline_3d(g.polyline_3d, m)
                for g in seam.waypoint_guides
            ]

            for i in range(m):
                va = list_a[i]
                vb = list_b[i]

                # 共有端点（他の縫合線と端点を共有）の場合は直接縫合エッジにフォールバックして分岐を防止
                if cloth_degree.get(va, 1) > 1 or cloth_degree.get(vb, 1) > 1:
                    pair = (min(va, vb), max(va, vb))
                    if pair not in seen_direct:
                        seen_direct.add(pair)
                        loose_edges.append((va, vb))
                    continue

                chain_nodes = [va]
                for g_idx in range(num_guides):
                    wp_pos = sampled_guides[g_idx][i]
                    node_idx = len(all_positions)
                    all_positions.append(wp_pos)
                    chain_nodes.append(node_idx)
                chain_nodes.append(vb)

                for k in range(len(chain_nodes) - 1):
                    loose_edges.append((chain_nodes[k], chain_nodes[k + 1]))

    all_pos_arr = np.array(all_positions, dtype=np.float32)
    return all_pos_arr, loose_edges
