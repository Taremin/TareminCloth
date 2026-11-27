# -*- coding: utf-8 -*-
"""型紙エディタのメッシュビルドデータモデルおよびジオメトリ生成 (Blender非依存)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional
import numpy as np

try:
    import taremin_cloth_core as core
except ImportError:
    from .. import taremin_cloth_core as core
from ..utils.pattern_ir import (
    BoundarySegmentIR,
    PatternContour2D,
    SeamPairIR,
    WaypointGuideIR,
    sample_internal_path_constraints,
    sample_pattern_boundary_loop,
)
from .document import Document, EdgeRange, Path, PathRole, Piece, Seam, SeamRouting
from .placement import compute_piece_outline_centroid_2d, project_2d_points_to_bone_plane
from .geometry import (
    build_arc_table,
    point_in_polygon,
    arc_length_at_t,
    sample_sub_segment_points,
    merge_breakpoints_by_arc_length,
)


@dataclass
class ElasticBandGeometry:
    """ビルド済み衣服メッシュ上の伸縮バンド（型紙 ElasticBand または Seam.shrink 由来）."""
    band_id: str
    name: str
    edge_vertex_pairs: list[tuple[int, int]]
    scale: float = 0.85
    stiffness_multiplier: float = 0.05
    shrink_rate: float = 0.08
    wait_sewing_closure: float = 0.85
    enabled: bool = True
    color: tuple[float, float, float, float] = (0.2, 0.7, 1.0, 1.0)
    source: str = "pattern_elastic"


@dataclass
class GarmentMeshGeometry:
    """統合衣服メッシュの幾何・トポロジー・属性データコンテナ (Blender非依存)."""
    # 頂点3D座標 (N, 3)
    vertices_3d: list[tuple[float, float, float]]
    # 面インデックス (F, 3)
    faces: list[tuple[int, int, int]]
    # 縫合エッジ (E, 2)
    sewing_edges: list[tuple[int, int]]
    # 各面のループ頂点UV座標 (F * 3, 2) [0.0, 1.0]
    face_uvs: list[tuple[float, float]]
    # 面ごとのピース番号 (F,)
    face_piece_indices: list[int]
    # 面ごとのレイヤー番号 (F,)
    face_layer_ids: list[int]
    # ピース名 -> 頂点インデックスリスト
    piece_vertex_map: dict[str, list[int]]
    # ピン留め対象頂点インデックスリスト
    pin_vertex_indices: list[int]
    # 型紙および Seam.shrink 由来の伸縮バンド群
    elastic_bands: list[ElasticBandGeometry] = field(default_factory=list)


def _euler_to_rotation_matrix(euler: tuple[float, float, float]) -> np.ndarray:
    """Euler角 (XYZ) から 3x3 回転行列を算出する."""
    rx, ry, rz = euler
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    R_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    R_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    R_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)

    return (R_z @ R_y @ R_x).astype(np.float32)


def _build_path_boundary_segments(
    doc: Document,
    piece: Piece,
    *,
    path: Path,
) -> list[BoundarySegmentIR]:
    """指定パス（外周・内部線・穴）をノッチおよび部分縫合ブレークポイントで区間分割し BoundarySegmentIR 列を返す."""
    nodes = path.nodes
    n_nodes = len(nodes)
    num_segs = n_nodes if path.closed else n_nodes - 1
    segments: list[BoundarySegmentIR] = []

    for i in range(num_segs):
        curr_node = nodes[i]
        next_node = nodes[(i + 1) % n_nodes]

        ctrls = path.get_segment_controls(i)
        table = build_arc_table(*ctrls)
        base_seg_id = f"{curr_node.id}_{next_node.id}"

        raw_ratios: set[float] = {
            n.t for n in doc.notches.values()
            if n.piece_id == piece.id
            and n.path_id == path.id
            and n.segment_start_id == curr_node.id
            and 0.001 < n.t < 0.999
        }

        for seam in doc.seams.values():
            for er in seam.iter_unique_edge_ranges():
                if er.piece_id == piece.id and (not er.path_id or er.path_id == path.id):
                    if er.start_node_id == curr_node.id and er.end_node_id == next_node.id:
                        if 0.001 < er.t0 < 0.999:
                            raw_ratios.add(er.t0)
                        if 0.001 < er.t1 < 0.999:
                            raw_ratios.add(er.t1)
                    elif er.start_node_id == next_node.id and er.end_node_id == curr_node.id:
                        if 0.001 < er.t0 < 0.999:
                            raw_ratios.add(1.0 - er.t0)
                        if 0.001 < er.t1 < 0.999:
                            raw_ratios.add(1.0 - er.t1)

        for eb in doc.elastic_bands.values():
            for er in eb.edge_ranges:
                if er.piece_id == piece.id and (not er.path_id or er.path_id == path.id):
                    if er.start_node_id == curr_node.id and er.end_node_id == next_node.id:
                        if 0.001 < er.t0 < 0.999:
                            raw_ratios.add(er.t0)
                        if 0.001 < er.t1 < 0.999:
                            raw_ratios.add(er.t1)
                    elif er.start_node_id == next_node.id and er.end_node_id == curr_node.id:
                        if 0.001 < er.t0 < 0.999:
                            raw_ratios.add(1.0 - er.t0)
                        if 0.001 < er.t1 < 0.999:
                            raw_ratios.add(1.0 - er.t1)

        merged_breakpoints = merge_breakpoints_by_arc_length(table, list(raw_ratios), min_arc_gap=0.001)

        if len(merged_breakpoints) == 2:
            poly_pts = np.array(table.points, dtype=np.float32)
            segments.append(
                BoundarySegmentIR(
                    segment_id=base_seg_id,
                    start_uid=curr_node.id,
                    end_uid=next_node.id,
                    polyline_2d=poly_pts,
                    arc_length=table.total_length,
                    base_segment_id=base_seg_id,
                    t_start=0.0,
                    t_end=1.0,
                    path_id=path.id,
                )
            )
        else:
            num_subs = len(merged_breakpoints) - 1
            for j in range(num_subs):
                t_a = merged_breakpoints[j]
                t_b = merged_breakpoints[j + 1]
                sub_seg_id = f"{base_seg_id}@sub{j}"
                start_u = curr_node.id if j == 0 else f"{base_seg_id}_notch_{j}"
                end_u = next_node.id if j == num_subs - 1 else f"{base_seg_id}_notch_{j + 1}"

                sub_pts = sample_sub_segment_points(
                    ctrls[0], ctrls[1], ctrls[2], ctrls[3],
                    t0=t_a, t1=t_b,
                    steps=max(2, int(round(16 * (t_b - t_a)))),
                )
                sub_poly = np.array(sub_pts, dtype=np.float32)
                sub_len = abs(arc_length_at_t(table, t_b) - arc_length_at_t(table, t_a))

                segments.append(
                    BoundarySegmentIR(
                        segment_id=sub_seg_id,
                        start_uid=start_u,
                        end_uid=end_u,
                        polyline_2d=sub_poly,
                        arc_length=sub_len,
                        base_segment_id=base_seg_id,
                        t_start=t_a,
                        t_end=t_b,
                        path_id=path.id,
                    )
                )

    return segments


def document_to_contours_and_seams(
    doc: Document,
) -> tuple[list[PatternContour2D], list[SeamPairIR]]:
    """Document から PatternContour2D リストおよび SeamPairIR リストへ変換する."""
    contours: list[PatternContour2D] = []

    for piece_id, piece in doc.pieces.items():
        outer_path = piece.paths.get(piece.outer_path_id)
        if not outer_path or len(outer_path.nodes) < 3:
            continue

        segments = _build_path_boundary_segments(doc, piece, path=outer_path)

        # 内部線および穴輪郭拘束の抽出（分割同期対応の internal_paths と後方互換用 internal_lines を構築）
        internal_lines: list[np.ndarray] = []
        internal_paths: list[tuple[str, bool, list[BoundarySegmentIR]]] = []
        for path in piece.paths.values():
            if path.role in (PathRole.INTERNAL, PathRole.HOLE) and len(path.nodes) >= 2:
                int_segs = _build_path_boundary_segments(doc, piece, path=path)
                if int_segs:
                    internal_paths.append((path.id, path.closed, int_segs))
                    int_pts: list[tuple[float, float]] = []
                    for k, seg in enumerate(int_segs):
                        pts_arr = seg.polyline_2d.tolist()
                        if k == 0:
                            int_pts.extend((float(p[0]), float(p[1])) for p in pts_arr)
                        else:
                            int_pts.extend((float(p[0]), float(p[1])) for p in pts_arr[1:])
                    if len(int_pts) >= 2:
                        internal_lines.append(np.array(int_pts, dtype=np.float32))

        contours.append(
            PatternContour2D(
                piece_name=piece.name,
                piece_id=piece.id,
                outer_segments=segments,
                internal_lines=internal_lines,
                internal_paths=internal_paths,
                target_edge_length=piece.target_edge_length,
                layer_id=piece.layer_id,
            )
        )

    # 縫合ペアの変換
    seam_pairs: list[SeamPairIR] = []
    # ピースIDと名前の相互引当て
    piece_name_map = {pid: p.name for pid, p in doc.pieces.items()}

    for seam in doc.seams.values():
        sid = seam.id
        p_name_a = piece_name_map.get(seam.a.piece_id)
        p_name_b = piece_name_map.get(seam.b.piece_id)
        if not p_name_a or not p_name_b:
            continue

        seg_id_a = f"{seam.a.start_node_id}_{seam.a.end_node_id}"
        seg_id_b = f"{seam.b.start_node_id}_{seam.b.end_node_id}"

        # 中継点ガイド
        wps = [
            WaypointGuideIR(
                guide_id=wp.id,
                polyline_3d=np.array([wp.position_3d], dtype=np.float32),
            )
            for wp in seam.waypoints
        ]

        seam_pairs.append(
            SeamPairIR(
                pair_id=sid,
                piece_a=p_name_a,
                segment_a_id=seg_id_a,
                piece_b=p_name_b,
                segment_b_id=seg_id_b,
                reverse_b=seam.reverse,
                waypoint_guides=wps,
            )
        )

    return (contours, seam_pairs)


def _resolve_edge_range_sub_segments(
    er: EdgeRange,
    contour: Optional[PatternContour2D],
) -> tuple[list[BoundarySegmentIR], bool]:
    """EdgeRange に該当するサブセグメント列 (走行順) とパス走行方向に対する逆走フラグ is_backward を返す."""
    if not contour:
        return ([], False)

    all_segs = list(contour.outer_segments) + [
        s for _, _, segs in contour.internal_paths for s in segs
    ]
    if er.path_id:
        path_segs = [s for s in all_segs if s.path_id == er.path_id]
        candidates = path_segs if path_segs else all_segs
    else:
        candidates = all_segs

    fwd_id = f"{er.start_node_id}_{er.end_node_id}"
    matching = [
        s for s in candidates
        if (s.base_segment_id or s.segment_id.split("@sub")[0]) == fwd_id
    ]
    seg_reversed = False
    if not matching:
        rev_id = f"{er.end_node_id}_{er.start_node_id}"
        matching = [
            s for s in candidates
            if (s.base_segment_id or s.segment_id.split("@sub")[0]) == rev_id
        ]
        if matching:
            seg_reversed = True

    if not matching:
        return ([], False)

    raw_t0 = max(0.0, min(1.0, float(er.t0)))
    raw_t1 = max(0.0, min(1.0, float(er.t1)))
    p_t0 = (1.0 - raw_t0) if seg_reversed else raw_t0
    p_t1 = (1.0 - raw_t1) if seg_reversed else raw_t1
    is_backward = p_t0 > p_t1

    if len(matching) == 1:
        return (matching, is_backward)

    t_min = min(p_t0, p_t1)
    t_max = max(p_t0, p_t1)
    selected = [
        s for s in matching
        if t_min - 1e-6 <= 0.5 * (s.t_start + s.t_end) <= t_max + 1e-6
    ]
    res = selected if selected else list(matching)
    if is_backward:
        res = list(reversed(res))
    return (res, is_backward)


def _distribute_subdivisions(
    sub_segs: list[BoundarySegmentIR],
    n_total: int,
) -> list[int]:
    """累積弧長比率の丸めによりサブセグメントへ分割数を均等配分する（各区間最低1ステップ）."""
    k = len(sub_segs)
    if k == 0:
        return []
    if k == 1:
        return [max(1, int(n_total))]

    target_total = max(k, int(n_total))
    lengths = [max(0.0, float(s.arc_length)) for s in sub_segs]
    total_len = sum(lengths)
    if total_len <= 1e-9:
        base, rem = divmod(target_total, k)
        return [base + (1 if i < rem else 0) for i in range(k)]

    bounds = [0]
    cum = 0.0
    for length in lengths:
        cum += length
        bounds.append(int(round(target_total * cum / total_len)))
    bounds[-1] = target_total
    counts = [bounds[i + 1] - bounds[i] for i in range(k)]

    # 各区間が最低1ステップを持つよう、減少後ステップ長が最小の区間から1ずつ再配分する
    for i in range(k):
        while counts[i] < 1:
            donor = min(
                (j for j in range(k) if counts[j] > 1),
                key=lambda j: lengths[j] / (counts[j] - 1),
            )
            counts[donor] -= 1
            counts[i] += 1
    return counts


def _synchronize_document_seams(
    doc: Document,
    contours: list[PatternContour2D],
) -> None:
    """Document の Seam 定義（部分縫合・鎖縫合を含む）に基づき、各セグメントの目標分割数を完全同期する."""
    contour_map = {c.uid: c for c in contours}

    for seam in doc.seams.values():
        edges_a = seam.chain_a if seam.chain_a else [seam.a]
        edges_b = seam.chain_b if seam.chain_b else [seam.b]

        sub_segs_a: list[BoundarySegmentIR] = []
        for er in edges_a:
            subs_a, _ = _resolve_edge_range_sub_segments(er, contour_map.get(er.piece_id))
            sub_segs_a.extend(subs_a)

        sub_segs_b: list[BoundarySegmentIR] = []
        for er in edges_b:
            subs_b, _ = _resolve_edge_range_sub_segments(er, contour_map.get(er.piece_id))
            sub_segs_b.extend(subs_b)

        if not sub_segs_a or not sub_segs_b:
            continue

        len_a = sum(s.arc_length for s in sub_segs_a)
        len_b = sum(s.arc_length for s in sub_segs_b)

        if len_a < 1e-6 or len_b < 1e-6:
            continue

        c_a = contour_map.get(edges_a[0].piece_id)
        c_b = contour_map.get(edges_b[0].piece_id)
        target_len = 0.5 * ((c_a.target_edge_length if c_a else 0.015) + (c_b.target_edge_length if c_b else 0.015))
        n_total = max(
            len(sub_segs_a),
            len(sub_segs_b),
            int(round((len_a + len_b) / (2.0 * target_len))),
        )

        # 両側のサブセグメント数が等しく、複数ある場合 (ノッチ同士での合印合わせ)
        if len(sub_segs_a) == len(sub_segs_b) and len(sub_segs_a) > 1:
            sub_segs_b_eff = list(reversed(sub_segs_b)) if seam.reverse else list(sub_segs_b)
            for sa, sb in zip(sub_segs_a, sub_segs_b_eff):
                l_pair = sa.arc_length + sb.arc_length
                n_pair = max(1, int(round(l_pair / (2.0 * target_len))))
                sa.target_subdivisions = n_pair
                sb.target_subdivisions = n_pair
        else:
            # 一般の場合: 累積弧長丸めにより各区間へ均等配分
            counts_a = _distribute_subdivisions(sub_segs_a, n_total)
            for s, c in zip(sub_segs_a, counts_a):
                s.target_subdivisions = c

            counts_b = _distribute_subdivisions(sub_segs_b, n_total)
            for s, c in zip(sub_segs_b, counts_b):
                s.target_subdivisions = c

    # 自由区間の目標分割数設定（外周および内部線）
    for c in contours:
        for seg in c.outer_segments:
            if seg.target_subdivisions is None:
                seg.target_subdivisions = max(1, int(round(seg.arc_length / max(1e-6, c.target_edge_length))))
        for _, _, int_segs in c.internal_paths:
            for seg in int_segs:
                if seg.target_subdivisions is None:
                    seg.target_subdivisions = max(1, int(round(seg.arc_length / max(1e-6, c.target_edge_length))))


def _extract_internal_segment_verts_from_mesh(
    verts_2d: np.ndarray,
    tris: np.ndarray,
    *,
    sampled_pts: np.ndarray,
) -> list[int]:
    """CDT メッシュ頂点群から内部線セグメントに対応する連続した頂点インデックス列を抽出する."""
    if len(sampled_pts) == 0 or len(verts_2d) == 0:
        return []

    tri_edge_set: set[tuple[int, int]] = set()
    for tri in tris:
        ia, ib, ic = int(tri[0]), int(tri[1]), int(tri[2])
        tri_edge_set.add((min(ia, ib), max(ia, ib)))
        tri_edge_set.add((min(ib, ic), max(ib, ic)))
        tri_edge_set.add((min(ic, ia), max(ic, ia)))

    matched: list[int] = []
    for pt in sampled_pts:
        dists = np.linalg.norm(verts_2d - pt, axis=1)
        best_i = int(np.argmin(dists))
        if float(dists[best_i]) <= 1e-4:
            if not matched or matched[-1] != best_i:
                matched.append(best_i)

    if len(matched) < 2:
        return matched

    result: list[int] = [matched[0]]
    for k in range(len(matched) - 1):
        u = matched[k]
        v = matched[k + 1]
        if u != v and (min(u, v), max(u, v)) not in tri_edge_set:
            p_u = verts_2d[u]
            p_v = verts_2d[v]
            d = p_v - p_u
            l2 = float(np.dot(d, d))
            if l2 > 1e-12:
                rel = verts_2d - p_u
                t_vals = (rel @ d) / l2
                proj = p_u + t_vals[:, None] * d
                perp = np.linalg.norm(verts_2d - proj, axis=1)
                mid_indices = np.flatnonzero((t_vals > 0.001) & (t_vals < 0.999) & (perp < 1e-4))
                if len(mid_indices) > 0:
                    order = np.argsort(t_vals[mid_indices])
                    for m_idx in mid_indices[order]:
                        mi = int(m_idx)
                        if result[-1] != mi:
                            result.append(mi)
        if result[-1] != v:
            result.append(v)

    return result


def _extract_edge_range_verts(
    edge_range: EdgeRange,
    segment_global_map: dict[str, dict[str, list[int]]],
    *,
    piece_name_map: dict[str, str],
    contours: Optional[list[PatternContour2D]] = None,
) -> list[int]:
    """EdgeRange から頂点インデックス列を抽出する (サブセグメント完全対応)."""
    p_name = piece_name_map.get(edge_range.piece_id, edge_range.piece_id)
    seg_map = segment_global_map.get(edge_range.piece_id) or segment_global_map.get(p_name, {})

    contour = next((c for c in contours if c.uid == edge_range.piece_id or c.piece_name == p_name), None) if contours else None
    sub_segs, is_backward = _resolve_edge_range_sub_segments(edge_range, contour)

    all_verts: list[int] = []
    for s in sub_segs:
        raw_v_list = seg_map.get(s.segment_id)
        if not raw_v_list:
            continue
        v_list = list(reversed(raw_v_list)) if is_backward else list(raw_v_list)
        if all_verts and v_list and all_verts[-1] == v_list[0]:
            all_verts.extend(v_list[1:])
        else:
            all_verts.extend(v_list)

    if not all_verts:
        fwd_id = f"{edge_range.start_node_id}_{edge_range.end_node_id}"
        if fwd_id in seg_map:
            raw_list = seg_map[fwd_id]
            return list(reversed(raw_list)) if edge_range.t0 > edge_range.t1 else list(raw_list)
        rev_id = f"{edge_range.end_node_id}_{edge_range.start_node_id}"
        if rev_id in seg_map:
            raw_list = seg_map[rev_id]
            is_back = not (edge_range.t0 > edge_range.t1)
            return list(reversed(raw_list)) if is_back else list(raw_list)
        return []

    return all_verts


def _extract_chain_verts(
    primary_edge: EdgeRange,
    chain: list[EdgeRange],
    *,
    segment_global_map: dict[str, dict[str, list[int]]],
    piece_name_map: dict[str, str],
    contours: Optional[list[PatternContour2D]] = None,
) -> list[int]:
    """主EdgeRangeまたはchainリストから連続した頂点インデックス列を結合して抽出する."""
    edges = chain if chain else [primary_edge]
    all_verts: list[int] = []
    for edge in edges:
        v_list = _extract_edge_range_verts(
            edge,
            segment_global_map,
            piece_name_map=piece_name_map,
            contours=contours,
        )
        if not v_list:
            continue
        if all_verts and v_list and all_verts[-1] == v_list[0]:
            all_verts.extend(v_list[1:])
        else:
            all_verts.extend(v_list)
    return all_verts


def _extract_edge_vertex_pairs_from_ranges(
    edge_ranges: list[EdgeRange],
    *,
    segment_global_map: dict[str, dict[str, list[int]]],
    piece_name_map: dict[str, str],
    contours: Optional[list[PatternContour2D]],
    valid_face_edges: set[tuple[int, int]],
) -> list[tuple[int, int]]:
    """EdgeRange 群からメッシュ有効面エッジ上の正規化頂点ペア (min(u,v), max(u,v)) を重複なく抽出する."""
    pairs: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for er in edge_ranges:
        v_list = _extract_edge_range_verts(
            er,
            segment_global_map,
            piece_name_map=piece_name_map,
            contours=contours,
        )
        for i in range(len(v_list) - 1):
            u, v = int(v_list[i]), int(v_list[i + 1])
            if u == v:
                continue
            key = (min(u, v), max(u, v))
            if key in valid_face_edges and key not in seen:
                seen.add(key)
                pairs.append(key)
    return pairs


def _build_document_sewing_loose_edges(
    base_positions: np.ndarray,
    segment_global_map: dict[str, dict[str, list[int]]],
    *,
    doc: Document,
    bones: Optional[dict[str, Any]] = None,
    contours: Optional[list[PatternContour2D]] = None,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """DocumentのSeam定義（部分縫合、鎖縫合、中継点、ボーン巻付けBONE_WRAP含む）からLoose Edge列を生成する."""
    all_positions = [base_positions[i].copy() for i in range(len(base_positions))]
    loose_edges: list[tuple[int, int]] = []
    piece_name_map = {p.id: p.name for p in doc.pieces.values()}

    # Pass 1: 各縫合ペアの頂点対応を解決し、布頂点の縫合次数 (接続回数) を集計
    resolved_seams: list[tuple[Seam, list[int], list[int]]] = []
    cloth_degree: dict[int, int] = {}

    for seam in doc.seams.values():
        verts_a = _extract_chain_verts(
            seam.a,
            seam.chain_a,
            segment_global_map=segment_global_map,
            piece_name_map=piece_name_map,
            contours=contours,
        )
        verts_b = _extract_chain_verts(
            seam.b,
            seam.chain_b,
            segment_global_map=segment_global_map,
            piece_name_map=piece_name_map,
            contours=contours,
        )

        if not verts_a or not verts_b:
            continue

        if seam.reverse:
            verts_b = list(reversed(verts_b))

        na = len(verts_a)
        nb = len(verts_b)
        num_steps = max(na, nb)

        step_pairs: list[tuple[int, int]] = []
        for step in range(num_steps):
            ia = int(round((step / max(1, num_steps - 1)) * (na - 1)))
            ib = int(round((step / max(1, num_steps - 1)) * (nb - 1)))
            va = verts_a[ia]
            vb = verts_b[ib]
            step_pairs.append((va, vb))
            cloth_degree[va] = cloth_degree.get(va, 0) + 1
            cloth_degree[vb] = cloth_degree.get(vb, 0) + 1

        resolved_seams.append((seam, [p[0] for p in step_pairs], [p[1] for p in step_pairs]))

    # Pass 2: Loose Edge 生成 (迂回付きで共有端点を持つ場合は直接縫合にフォールバック)
    seen_direct: set[tuple[int, int]] = set()
    from .placement import compute_tubular_waypoints_for_pair, resolve_seam_bone_wrap_target

    for seam, list_a, list_b in resolved_seams:
        num_steps = len(list_a)
        has_manual_waypoints = bool(seam.waypoints)
        bone_info = None
        pl_ref = None
        if not has_manual_waypoints and seam.routing == SeamRouting.BONE_WRAP:
            bone_info, pl_ref = resolve_seam_bone_wrap_target(doc, seam, bones=bones)

        use_bone_wrap = (bone_info is not None and pl_ref is not None)
        manual_wp_positions = (
            [np.array(wp.position_3d, dtype=np.float32) for wp in seam.waypoints]
            if has_manual_waypoints
            else []
        )

        for step in range(num_steps):
            va = list_a[step]
            vb = list_b[step]

            pair = (min(va, vb), max(va, vb))
            if pair in seen_direct:
                continue
            seen_direct.add(pair)

            # 共有端点（他の縫合線と端点を共有）または中継点なし直接縫合の場合は直接接続
            is_branched = cloth_degree.get(va, 1) > 1 or cloth_degree.get(vb, 1) > 1
            if (not has_manual_waypoints and not use_bone_wrap) or is_branched:
                loose_edges.append((va, vb))
                continue

            if has_manual_waypoints:
                mid_points = manual_wp_positions
            else:
                wp1, wp2 = compute_tubular_waypoints_for_pair(
                    all_positions[va],
                    all_positions[vb],
                    head_3d=bone_info.head_3d,
                    tail_3d=bone_info.tail_3d,
                    bone_t=pl_ref.bone_t,
                    bone_angle_deg=pl_ref.bone_angle_deg,
                    surface_offset=pl_ref.surface_offset,
                )
                mid_points = [wp1, wp2]

            chain_nodes = [va]
            for wp_pos in mid_points:
                node_idx = len(all_positions)
                all_positions.append(wp_pos)
                chain_nodes.append(node_idx)
            chain_nodes.append(vb)

            for k in range(len(chain_nodes) - 1):
                loose_edges.append((chain_nodes[k], chain_nodes[k + 1]))

    all_pos_arr = np.array(all_positions, dtype=np.float32)
    return all_pos_arr, loose_edges


def build_garment_mesh_geometry(
    doc: Document,
    *,
    bones: Optional[dict[str, Any]] = None,
) -> GarmentMeshGeometry:
    """Document から完全な衣服メッシュ幾何データを構築して返す (Blender非依存)."""
    contours, seam_pairs = document_to_contours_and_seams(doc)
    if not contours:
        return GarmentMeshGeometry(
            vertices_3d=[],
            faces=[],
            sewing_edges=[],
            face_uvs=[],
            face_piece_indices=[],
            face_layer_ids=[],
            piece_vertex_map={},
            pin_vertex_indices=[],
        )

    # 1. 縫合ペアの分割数同期 (鎖縫合・部分縫合を含む完全同期)
    _synchronize_document_seams(doc, contours)

    all_3d_positions: list[np.ndarray] = []
    all_uvs_2d: list[np.ndarray] = []
    all_local_2d: list[np.ndarray] = []
    all_triangles: list[tuple[int, int, int]] = []
    piece_vert_indices: dict[str, list[int]] = {}
    piece_face_layers: list[int] = []
    piece_face_indices: list[int] = []
    segment_global_map: dict[str, dict[str, list[int]]] = {}

    global_vert_offset = 0

    for piece_idx, contour in enumerate(contours):
        piece = doc.pieces.get(contour.uid) or next((p for p in doc.pieces.values() if p.name == contour.piece_name), None)
        placement = doc.placements.get(piece.id) if piece else None

        bnd_loop, seg_map = sample_pattern_boundary_loop(contour)
        target_len = contour.target_edge_length

        # 内部拘束リストの変換（同期済み internal_paths 優先、後方互換フォールバック込み）
        constraints_list, internal_seg_sampled = sample_internal_path_constraints(contour)

        # Rust CDT 2D remesh
        verts_2d, tris = core.remesh_pattern_2d(
            np.ascontiguousarray(bnd_loop, dtype=np.float32),
            constraints_list if constraints_list else None,
            target_edge_length=target_len,
            iterations=6,
        )
        verts_2d = np.asarray(verts_2d, dtype=np.float32)
        tris = np.asarray(tris, dtype=np.uint32)

        # 内部線セグメントの頂点インデックス列を CDT メッシュから回収し seg_map へ登録
        for seg_id, sampled_pts in internal_seg_sampled.items():
            int_v_indices = _extract_internal_segment_verts_from_mesh(
                verts_2d,
                tris,
                sampled_pts=sampled_pts,
            )
            if int_v_indices:
                seg_map[seg_id] = int_v_indices

        # 3D 空間への平面配置（外周サンプリング重心で統一し、ボーン追従またはオイラー角指定で変換）
        if piece is not None and piece.outer_path_id in piece.paths:
            centroid_2d = compute_piece_outline_centroid_2d(piece)
        elif len(verts_2d) > 0:
            centroid_2d = (float(np.mean(verts_2d[:, 0])), float(np.mean(verts_2d[:, 1])))
        else:
            centroid_2d = (0.0, 0.0)

        target_bone_name = placement.target_bone if placement else None
        bone_info = bones.get(target_bone_name) if (bones and target_bone_name) else None

        if bone_info is not None and placement is not None:
            world_3d = project_2d_points_to_bone_plane(
                verts_2d,
                head_3d=bone_info.head_3d,
                tail_3d=bone_info.tail_3d,
                bone_t=placement.bone_t,
                bone_angle_deg=placement.bone_angle_deg,
                surface_offset=placement.surface_offset,
                pattern_up_angle_deg=placement.pattern_up_angle_deg,
                bone_tilt_deg=placement.bone_tilt_deg,
                centroid_2d=centroid_2d,
            )
        else:
            offset_3d = np.array(placement.offset_3d if placement else (0.0, 0.0, 0.0), dtype=np.float32)
            euler_3d = placement.euler_3d if placement else (0.0, 0.0, 0.0)
            R = _euler_to_rotation_matrix(euler_3d)

            du = verts_2d[:, 0] - centroid_2d[0]
            dv = verts_2d[:, 1] - centroid_2d[1]
            local_3d = np.column_stack([du, np.zeros(len(verts_2d), dtype=np.float32), dv])
            world_3d = (local_3d @ R.T) + offset_3d

        # UV展開用: ピースの2Dキャンバス配置変換を適用したワールド2D座標
        uv_2d = piece.transform.apply_array(verts_2d) if piece else verts_2d

        # 閉じた穴パス (HOLE) のポリゴン境界を抽出（CDT拘束と一致するリサンプリング頂点列を優先）
        hole_polygons: list[list[tuple[float, float]]] = []
        if piece:
            sampled_hole_path_ids: set[str] = set()
            for path_id, closed, int_segs in contour.internal_paths:
                path_obj = piece.paths.get(path_id)
                if path_obj is None or path_obj.role != PathRole.HOLE or not closed:
                    continue
                sampled_hole_path_ids.add(path_id)
                h_pts: list[tuple[float, float]] = []
                for k, seg in enumerate(int_segs):
                    s_arr = internal_seg_sampled.get(seg.segment_id)
                    if s_arr is None or len(s_arr) == 0:
                        continue
                    pts_list = [(float(p[0]), float(p[1])) for p in s_arr]
                    if k == 0 or not h_pts:
                        h_pts.extend(pts_list)
                    else:
                        h_pts.extend(pts_list[1:])
                if len(h_pts) >= 3:
                    hole_polygons.append(h_pts)

            for path in piece.paths.values():
                if path.id in sampled_hole_path_ids:
                    continue
                if path.role == PathRole.HOLE and path.closed and len(path.nodes) >= 2:
                    h_pts = []
                    num_h_segs = len(path.nodes)
                    for k in range(num_h_segs):
                        ctrls = path.get_segment_controls(k)
                        table = build_arc_table(*ctrls)
                        if k == 0:
                            h_pts.extend(table.points)
                        else:
                            h_pts.extend(table.points[1:])
                    if len(h_pts) >= 3:
                        hole_polygons.append(h_pts)

        kept_local_tris: list[tuple[int, int, int]] = []
        for tri in tris:
            ia, ib, ic = int(tri[0]), int(tri[1]), int(tri[2])
            va = verts_2d[ia]
            vb = verts_2d[ib]
            vc = verts_2d[ic]
            centroid = ((va[0] + vb[0] + vc[0]) / 3.0, (va[1] + vb[1] + vc[1]) / 3.0)

            # 穴内部の三角形を除去
            in_hole = False
            for h_poly in hole_polygons:
                if point_in_polygon(centroid, h_poly):
                    in_hole = True
                    break

            if not in_hole:
                kept_local_tris.append((ia, ib, ic))

        if not kept_local_tris:
            continue

        # 穴除去等によりどの三角形にも属さなくなった孤立頂点をコンパクションする
        used_local_set = {idx for tri in kept_local_tris for idx in tri}
        if len(used_local_set) < len(verts_2d):
            used_sorted = sorted(used_local_set)
            remap = {old_i: new_i for new_i, old_i in enumerate(used_sorted)}
            verts_2d_comp = verts_2d[used_sorted]
            world_3d_comp = world_3d[used_sorted]
            uv_2d_comp = uv_2d[used_sorted]
            kept_local_tris = [(remap[ia], remap[ib], remap[ic]) for ia, ib, ic in kept_local_tris]
            seg_map_comp = {
                seg_id: [remap[idx] for idx in local_indices if idx in remap]
                for seg_id, local_indices in seg_map.items()
            }
        else:
            verts_2d_comp = verts_2d
            world_3d_comp = world_3d
            uv_2d_comp = uv_2d
            seg_map_comp = seg_map

        n_verts = len(verts_2d_comp)
        p_indices = list(range(global_vert_offset, global_vert_offset + n_verts))
        piece_vert_indices[contour.piece_name] = p_indices

        seg_global: dict[str, list[int]] = {}
        for seg_id, local_indices in seg_map_comp.items():
            seg_global[seg_id] = [idx + global_vert_offset for idx in local_indices]
        segment_global_map[contour.piece_name] = seg_global
        if piece:
            segment_global_map[piece.id] = seg_global

        all_3d_positions.append(world_3d_comp)
        all_local_2d.append(verts_2d_comp)
        all_uvs_2d.append(uv_2d_comp)

        for ia, ib, ic in kept_local_tris:
            all_triangles.append((
                ia + global_vert_offset,
                ib + global_vert_offset,
                ic + global_vert_offset,
            ))
            piece_face_layers.append(contour.layer_id)
            piece_face_indices.append(piece_idx)

        global_vert_offset += n_verts

    if not all_3d_positions or not all_triangles:
        return GarmentMeshGeometry(
            vertices_3d=[],
            faces=[],
            sewing_edges=[],
            face_uvs=[],
            face_piece_indices=[],
            face_layer_ids=[],
            piece_vertex_map={},
            pin_vertex_indices=[],
        )

    base_positions_3d = np.concatenate(all_3d_positions, axis=0)
    all_uvs = np.concatenate(all_uvs_2d, axis=0)
    all_locals = np.concatenate(all_local_2d, axis=0)

    # 2. 縫合 Loose Edge の生成 (部分縫合・鎖縫合・中継点・ボーン巻付けBONE_WRAP対応)
    final_positions_3d, sewing_edges = _build_document_sewing_loose_edges(
        base_positions_3d,
        segment_global_map,
        doc=doc,
        bones=bones,
        contours=contours,
    )

    # 3. UV 全体正規化 (2% 余白 [0.02, 0.98] 適用)
    min_uv = np.min(all_uvs, axis=0)
    max_uv = np.max(all_uvs, axis=0)
    span = np.maximum(max_uv - min_uv, 1e-6)
    max_span = float(max(span[0], span[1]))
    normalized_uvs = 0.02 + 0.96 * ((all_uvs - min_uv) / max_span)

    # 各面のループ頂点 UV
    face_uvs: list[tuple[float, float]] = []
    for tri in all_triangles:
        for v_idx in tri:
            uv = normalized_uvs[v_idx]
            face_uvs.append((float(uv[0]), float(uv[1])))

    # 4. アンカーピン頂点の検索（ピースローカル座標での最近傍頂点）
    pin_indices: list[int] = []
    for anchor in doc.anchors.values():
        piece = doc.pieces.get(anchor.piece_id)
        if piece and piece.name in piece_vert_indices:
            v_idxs = piece_vert_indices[piece.name]
            p_locals = all_locals[v_idxs]
            target_pos = np.array([anchor.position[0], anchor.position[1]], dtype=np.float32)
            dists = np.linalg.norm(p_locals - target_pos, axis=1)
            closest_local_idx = int(np.argmin(dists))
            pin_indices.append(v_idxs[closest_local_idx])

    vertices_list = [tuple(p) for p in final_positions_3d]

    # 5. 型紙 ElasticBand および Seam.shrink 由来の伸縮バンド出力
    valid_face_edges: set[tuple[int, int]] = set()
    for t0, t1, t2 in all_triangles:
        valid_face_edges.add((min(t0, t1), max(t0, t1)))
        valid_face_edges.add((min(t1, t2), max(t1, t2)))
        valid_face_edges.add((min(t2, t0), max(t2, t0)))

    piece_name_map = {p.id: p.name for p in doc.pieces.values()}
    elastic_bands_geom: list[ElasticBandGeometry] = []

    for seam in doc.seams.values():
        shrink_val = float(getattr(seam, "shrink", 1.0))
        if abs(shrink_val - 1.0) <= 1e-4:
            continue
        seam_ranges = list(seam.effective_a()) + list(seam.effective_b())
        pairs = _extract_edge_vertex_pairs_from_ranges(
            seam_ranges,
            segment_global_map=segment_global_map,
            piece_name_map=piece_name_map,
            contours=contours,
            valid_face_edges=valid_face_edges,
        )
        if pairs:
            elastic_bands_geom.append(
                ElasticBandGeometry(
                    band_id=f"seam_shrink:{seam.id}",
                    name=f"SeamShrink_{seam.id[:6]}",
                    edge_vertex_pairs=pairs,
                    scale=max(0.05, min(5.0, shrink_val)),
                    stiffness_multiplier=1.0,
                    shrink_rate=0.10,
                    wait_sewing_closure=0.85,
                    enabled=True,
                    color=(1.0, 0.55, 0.2, 1.0),
                    source="seam_shrink",
                )
            )

    # ユーザー明示の ElasticBand を後方へ配置し、同一エッジ重複時は seam_shrink より優先する
    for eb in doc.elastic_bands.values():
        pairs = _extract_edge_vertex_pairs_from_ranges(
            eb.edge_ranges,
            segment_global_map=segment_global_map,
            piece_name_map=piece_name_map,
            contours=contours,
            valid_face_edges=valid_face_edges,
        )
        if pairs:
            elastic_bands_geom.append(
                ElasticBandGeometry(
                    band_id=eb.id,
                    name=eb.name,
                    edge_vertex_pairs=pairs,
                    scale=float(eb.scale),
                    stiffness_multiplier=float(eb.stiffness_multiplier),
                    shrink_rate=float(eb.shrink_rate),
                    wait_sewing_closure=float(eb.wait_sewing_closure),
                    enabled=bool(eb.enabled),
                    color=tuple(eb.color),
                    source="pattern_elastic",
                )
            )

    return GarmentMeshGeometry(
        vertices_3d=vertices_list,
        faces=all_triangles,
        sewing_edges=sewing_edges,
        face_uvs=face_uvs,
        face_piece_indices=piece_face_indices,
        face_layer_ids=piece_face_layers,
        piece_vertex_map=piece_vert_indices,
        pin_vertex_indices=pin_indices,
        elastic_bands=elastic_bands_geom,
    )


def transfer_vertex_weights_by_uv(
    *,
    old_tri_uvs: np.ndarray,
    old_tri_weights: dict[str, np.ndarray],
    new_uvs: np.ndarray,
    old_point_uvs: Optional[np.ndarray] = None,
    old_point_weights: Optional[dict[str, np.ndarray]] = None,
) -> dict[str, np.ndarray]:
    """旧メッシュ三角形群のUVとウェイトから新頂点群のUVへ重心補間（および最近傍フォールバック）でウェイトを転写する."""
    new_uvs_arr = np.asarray(new_uvs, dtype=np.float64)
    if new_uvs_arr.ndim != 2 or new_uvs_arr.shape[0] == 0:
        return {name: np.zeros(0, dtype=np.float32) for name in old_tri_weights}

    m = new_uvs_arr.shape[0]
    tri_uvs_arr = np.asarray(old_tri_uvs, dtype=np.float64)
    group_names = list(old_tri_weights.keys())
    if not group_names:
        return {}

    result: dict[str, np.ndarray] = {
        name: np.zeros(m, dtype=np.float32) for name in group_names
    }

    if tri_uvs_arr.ndim == 3 and tri_uvs_arr.shape[0] > 0:
        a = tri_uvs_arr[:, 0, :]
        b = tri_uvs_arr[:, 1, :]
        c = tri_uvs_arr[:, 2, :]
        v0 = c - a
        v1 = b - a
        d00 = np.sum(v0 * v0, axis=1)
        d01 = np.sum(v0 * v1, axis=1)
        d11 = np.sum(v1 * v1, axis=1)
        denom = d00 * d11 - d01 * d01
        valid_tri = np.abs(denom) > 1e-12
        safe_denom = np.where(valid_tri, denom, 1.0)

        # フォールバック用のフラット点群（未指定時は旧三角形頂点）
        if old_point_uvs is not None and old_point_weights is not None and len(old_point_uvs) > 0:
            ref_pts = np.asarray(old_point_uvs, dtype=np.float64)
            ref_wts = {
                name: np.asarray(old_point_weights.get(name, np.zeros(len(ref_pts))), dtype=np.float64)
                for name in group_names
            }
        else:
            ref_pts = tri_uvs_arr.reshape(-1, 2)
            ref_wts = {
                name: np.asarray(old_tri_weights[name], dtype=np.float64).reshape(-1)
                for name in group_names
            }

        tri_wt_arrays = {
            name: np.asarray(old_tri_weights[name], dtype=np.float64)
            for name in group_names
        }

        chunk_size = 512
        for start in range(0, m, chunk_size):
            end = min(start + chunk_size, m)
            pts = new_uvs_arr[start:end]
            b_len = end - start

            v2 = pts[:, None, :] - a[None, :, :]
            d20 = np.sum(v2 * v0[None, :, :], axis=2)
            d21 = np.sum(v2 * v1[None, :, :], axis=2)
            u = (d11[None, :] * d20 - d01[None, :] * d21) / safe_denom[None, :]
            v = (d00[None, :] * d21 - d01[None, :] * d20) / safe_denom[None, :]
            w = 1.0 - u - v

            violation = np.maximum.reduce([np.zeros_like(u), -u, -v, -w])
            violation = np.where(valid_tri[None, :], violation, np.inf)

            row_idx = np.arange(b_len)
            best_tri = np.argmin(violation, axis=1)
            best_viol = violation[row_idx, best_tri]

            inside_mask = best_viol <= 1e-3
            if np.any(inside_mask):
                in_rows = np.flatnonzero(inside_mask)
                in_tris = best_tri[in_rows]
                w0 = np.clip(w[in_rows, in_tris], 0.0, 1.0)
                w1 = np.clip(v[in_rows, in_tris], 0.0, 1.0)
                w2 = np.clip(u[in_rows, in_tris], 0.0, 1.0)
                w_sum = np.maximum(w0 + w1 + w2, 1e-12)
                w0 /= w_sum
                w1 /= w_sum
                w2 /= w_sum
                for name in group_names:
                    tri_w = tri_wt_arrays[name][in_tris]
                    interp_w = w0 * tri_w[:, 0] + w1 * tri_w[:, 1] + w2 * tri_w[:, 2]
                    result[name][start + in_rows] = np.clip(interp_w, 0.0, 1.0).astype(np.float32)

            outside_mask = ~inside_mask
            if np.any(outside_mask) and len(ref_pts) > 0:
                out_rows = np.flatnonzero(outside_mask)
                out_pts = pts[out_rows]
                diff = out_pts[:, None, :] - ref_pts[None, :, :]
                dist_sq = np.sum(diff * diff, axis=2)
                nearest_idx = np.argmin(dist_sq, axis=1)
                for name in group_names:
                    result[name][start + out_rows] = np.clip(
                        ref_wts[name][nearest_idx], 0.0, 1.0
                    ).astype(np.float32)
    elif old_point_uvs is not None and old_point_weights is not None and len(old_point_uvs) > 0:
        ref_pts = np.asarray(old_point_uvs, dtype=np.float64)
        for name in group_names:
            ref_w = np.asarray(old_point_weights.get(name, np.zeros(len(ref_pts))), dtype=np.float64)
            diff = new_uvs_arr[:, None, :] - ref_pts[None, :, :]
            dist_sq = np.sum(diff * diff, axis=2)
            nearest_idx = np.argmin(dist_sq, axis=1)
            result[name] = np.clip(ref_w[nearest_idx], 0.0, 1.0).astype(np.float32)

    return result
