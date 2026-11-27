# -*- coding: utf-8 -*-
"""パターンエディタの公式機能のみを用いた4種類の検証用衣服ワークフローレシピ."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import numpy as np

from taremin_cloth.pattern.document import EdgeRange, Node, NodeKind, NotchKind, Piece, SeamRouting
from taremin_cloth.pattern.placement import project_piece_world2d_to_3d
from taremin_cloth.pattern.session import BoneInfo3D

from .pipeline import GarmentSimSpec, run_build_sim_remesh
from .recorder import GarmentWorkflowResult, WorkflowRecorder


# ----------------------------------------------------------------------
# ピース内ノード・辺検索＆2D重複回避配置ヘルパー
# ----------------------------------------------------------------------
def _outer_nodes_world(piece: Piece) -> list[tuple[Node, tuple[float, float]]]:
    """外周パスの各ノードと2Dワールド座標のリストを返す."""
    path = piece.paths[piece.outer_path_id]
    return [(nd, piece.transform.apply(nd.position)) for nd in path.nodes]


def _piece_bbox_world(piece: Piece) -> tuple[float, float, float, float]:
    """ピース外周の 2D ワールド BBox (min_x, max_x, min_y, max_y) を返す."""
    pts = [p for _, p in _outer_nodes_world(piece)]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return (min(xs), max(xs), min(ys), max(ys))


def _move_piece_center_to(
    rec: WorkflowRecorder,
    *,
    piece: Piece,
    target_xy: tuple[float, float],
) -> None:
    """公式モーダル移動を使って、他ピースと重ならない指定位置へピース中心を移動する."""
    min_x, max_x, min_y, max_y = _piece_bbox_world(piece)
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    dx = float(target_xy[0]) - cx
    dy = float(target_xy[1]) - cy
    if abs(dx) > 1e-5 or abs(dy) > 1e-5:
        rec.translate_piece(piece.id, (dx, dy))


def _find_node_near(piece: Piece, target_xy: tuple[float, float]) -> Node:
    """指定ワールド座標に最も近い外周ノードを返す."""
    nodes = _outer_nodes_world(piece)
    return min(
        nodes,
        key=lambda item: (item[1][0] - target_xy[0]) ** 2 + (item[1][1] - target_xy[1]) ** 2,
    )[0]


def _find_edge_midpoint_near(
    piece: Piece,
    target_xy: tuple[float, float],
    *,
    recorder: WorkflowRecorder,
) -> tuple[float, float]:
    """指定ワールド座標に最も近い外周セグメント中点のワールド座標を返す."""
    path = piece.paths[piece.outer_path_id]
    n = len(path.nodes)
    best_mid = (0.0, 0.0)
    best_d2 = float("inf")
    for idx in range(n):
        mid = recorder.outer_edge_midpoint(piece, idx, t=0.5)
        d2 = (mid[0] - target_xy[0]) ** 2 + (mid[1] - target_xy[1]) ** 2
        if d2 < best_d2:
            best_d2 = d2
            best_mid = mid
    return best_mid


def _find_edge_range_near(
    piece: Piece,
    target_xy: tuple[float, float],
    *,
    recorder: WorkflowRecorder,
) -> EdgeRange:
    """指定ワールド座標に最も近い外周 EdgeRange を返す."""
    path = piece.paths[piece.outer_path_id]
    n = len(path.nodes)
    best_idx = 0
    best_d2 = float("inf")
    for idx in range(n):
        mid = recorder.outer_edge_midpoint(piece, idx, t=0.5)
        d2 = (mid[0] - target_xy[0]) ** 2 + (mid[1] - target_xy[1]) ** 2
        if d2 < best_d2:
            best_d2 = d2
            best_idx = idx
    return recorder.find_outer_edge_range(piece, best_idx)


def _split_edge_near(
    rec: WorkflowRecorder,
    *,
    piece: Piece,
    target_xy: tuple[float, float],
) -> str:
    """指定座標に最も近い外周直線辺上の厳密最短点を探し SplitEdgeTool で分割する."""
    path = piece.paths[piece.outer_path_id]
    n = len(path.nodes)
    best_pt = target_xy
    best_d2 = float("inf")
    tx, ty = target_xy
    for idx in range(n):
        a = piece.transform.apply(path.nodes[idx].position)
        b = piece.transform.apply(path.nodes[(idx + 1) % n].position)
        vx, vy = b[0] - a[0], b[1] - a[1]
        len2 = vx * vx + vy * vy
        if len2 < 1e-12:
            continue
        t = ((tx - a[0]) * vx + (ty - a[1]) * vy) / len2
        t = max(0.08, min(0.92, t))
        px, py = a[0] + t * vx, a[1] + t * vy
        d2 = (px - tx) ** 2 + (py - ty) ** 2
        if d2 < best_d2:
            best_d2 = d2
            best_pt = (px, py)
    return rec.split_edge_at(best_pt)


def _edge_mid_rel(
    piece: Piece,
    *,
    rx: float,
    ry: float,
    recorder: WorkflowRecorder,
) -> tuple[float, float]:
    """ピース外周BBoxの相対位置 (rx, ry in [0, 1]) に最も近い辺の中点ワールド座標を返す."""
    min_x, max_x, min_y, max_y = _piece_bbox_world(piece)
    target_x = min_x + float(rx) * max(max_x - min_x, 1e-6)
    target_y = min_y + float(ry) * max(max_y - min_y, 1e-6)
    return _find_edge_midpoint_near(piece, (target_x, target_y), recorder=recorder)


def _node_near_rel(piece: Piece, *, rx: float, ry: float) -> Node:
    """ピース外周BBoxの相対位置 (rx, ry) に最も近い外周ノードを返す."""
    min_x, max_x, min_y, max_y = _piece_bbox_world(piece)
    tx = min_x + float(rx) * max(max_x - min_x, 1e-6)
    ty = min_y + float(ry) * max(max_y - min_y, 1e-6)
    return _find_node_near(piece, (tx, ty))


def _project_world2d_to_3d(
    rec: WorkflowRecorder,
    *,
    piece_id: str,
    world2d_pt: tuple[float, float],
    bones: dict[str, BoneInfo3D],
) -> np.ndarray:
    """配置済みピース上の 2D ワールド点を実際の 3D 空間座標へ投影する."""
    return np.asarray(
        project_piece_world2d_to_3d(
            rec.doc,
            piece_id,
            world_pt_2d=world2d_pt,
            bones=bones,
        ),
        dtype=np.float32,
    )


def _align_seams_by_3d_preview(
    rec: WorkflowRecorder,
    *,
    bones: dict[str, BoneInfo3D],
    protected_seam_ids: Optional[set[str]] = None,
) -> int:
    """3D配置後に各縫合の端点距離を確認し、ねじれている縫合を公式 flip_selected_seams() で反転修正する."""
    flipped_count = 0
    for sid, seam in list(rec.doc.seams.items()):
        if protected_seam_ids and sid in protected_seam_ids:
            continue
        try:
            wa0, _, wa1, wb0, _, wb1 = rec.doc.get_seam_geometry(seam)
        except Exception:
            continue
        edges_a = seam.chain_a if seam.chain_a else [seam.a]
        edges_b = seam.chain_b if seam.chain_b else [seam.b]
        pid_a0 = edges_a[0].piece_id
        pid_a1 = edges_a[-1].piece_id
        if seam.reverse:
            pid_b0 = edges_b[-1].piece_id
            pid_b1 = edges_b[0].piece_id
        else:
            pid_b0 = edges_b[0].piece_id
            pid_b1 = edges_b[-1].piece_id
        pa0 = _project_world2d_to_3d(rec, piece_id=pid_a0, world2d_pt=wa0, bones=bones)
        pa1 = _project_world2d_to_3d(rec, piece_id=pid_a1, world2d_pt=wa1, bones=bones)
        pb0 = _project_world2d_to_3d(rec, piece_id=pid_b0, world2d_pt=wb0, bones=bones)
        pb1 = _project_world2d_to_3d(rec, piece_id=pid_b1, world2d_pt=wb1, bones=bones)
        d_same = float(np.linalg.norm(pa0 - pb0) + np.linalg.norm(pa1 - pb1))
        d_flip = float(np.linalg.norm(pa0 - pb1) + np.linalg.norm(pa1 - pb0))
        if d_flip + 0.015 < d_same:
            rec.controller.selection.select_seam(sid)
            rec.controller.flip_selected_seams()
            flipped_count += 1

    return flipped_count


# ======================================================================
# 1. 半袖クルーネック Tシャツ (tshirt)
# ======================================================================
def build_tshirt_workflow(
    rec: WorkflowRecorder,
    *,
    bones: dict[str, BoneInfo3D],
    collider_tris: Optional[np.ndarray],
    sim_frames: Optional[int] = None,
    quad_size: Optional[float] = None,
    edge_length_cm: Optional[float] = None,
) -> dict[str, object]:
    """Tシャツ（半身展開＋曲線袖ぐり・襟ぐり＋チェーン袖付け＋左右袖）を作成する."""
    res_cm = float(edge_length_cm) if edge_length_cm is not None else 1.0
    rec.set_preview_camera(camera_pos=(0.0, -1.25, 0.92), camera_target=(0.0, 0.0, 0.90))

    # --- Step 1: 前・後身頃の半身矩形作図 & 中心線展開 ---
    p_front = rec.draw_rectangle((0.0, 0.0), (0.16, 0.34))
    rec.rename_piece(p_front.id, "TShirt_Front")
    rec.unfold_edge(_find_edge_range_near(p_front, (0.0, 0.17), recorder=rec))

    p_back = rec.draw_rectangle((0.46, 0.0), (0.62, 0.34))
    rec.rename_piece(p_back.id, "TShirt_Back")
    rec.unfold_edge(_find_edge_range_near(p_back, (0.46, 0.17), recorder=rec))

    rec.capture_step(
        phase="DRAFTING",
        title="前後身頃の基本矩形作図と中心線展開",
        description="RectangleTool で半身 (16cm x 34cm) を描き、unfold_selected() で左右対称の前身頃・後身頃を展開。",
        operations=["RectangleTool", "unfold_selected()"],
    )

    # --- Step 2: 襟ぐり・肩傾斜・袖ぐり成形とベジェ曲線化 ---
    fn_cf_top = _find_node_near(p_front, (0.0, 0.34))
    rec.set_node_position(p_front.id, node_id=fn_cf_top.id, new_world_pos=(0.0, 0.285))

    fn_fr_neck = _split_edge_near(rec, piece=p_front, target_xy=(0.065, 0.312))
    rec.set_node_position(p_front.id, node_id=fn_fr_neck, new_world_pos=(0.065, 0.335))
    fn_fl_neck = _split_edge_near(rec, piece=p_front, target_xy=(-0.065, 0.312))
    rec.set_node_position(p_front.id, node_id=fn_fl_neck, new_world_pos=(-0.065, 0.335))

    fn_fr_sh = _find_node_near(p_front, (0.16, 0.34))
    rec.set_node_position(p_front.id, node_id=fn_fr_sh.id, new_world_pos=(0.120, 0.318))
    fn_fl_sh = _find_node_near(p_front, (-0.16, 0.34))
    rec.set_node_position(p_front.id, node_id=fn_fl_sh.id, new_world_pos=(-0.120, 0.318))

    fn_fr_arm = _split_edge_near(rec, piece=p_front, target_xy=(0.145, 0.195))
    rec.set_node_position(p_front.id, node_id=fn_fr_arm, new_world_pos=(0.155, 0.195))
    fn_fl_arm = _split_edge_near(rec, piece=p_front, target_xy=(-0.145, 0.195))
    rec.set_node_position(p_front.id, node_id=fn_fl_arm, new_world_pos=(-0.155, 0.195))

    rec.convert_node_bezier(p_front.id, fn_cf_top.id, kind=NodeKind.SMOOTH, in_handle=(-0.032, 0.0), out_handle=(0.032, 0.0))
    rec.convert_node_bezier(p_front.id, fn_fr_arm, kind=NodeKind.CORNER, in_handle=(0.0, 0.0), out_handle=(-0.028, 0.045))
    rec.convert_node_bezier(p_front.id, fn_fl_arm, kind=NodeKind.CORNER, in_handle=(0.028, 0.045), out_handle=(0.0, 0.0))

    bn_cb_top = _find_node_near(p_back, (0.46, 0.34))
    rec.set_node_position(p_back.id, node_id=bn_cb_top.id, new_world_pos=(0.46, 0.320))
    bn_br_neck = _split_edge_near(rec, piece=p_back, target_xy=(0.525, 0.330))
    rec.set_node_position(p_back.id, node_id=bn_br_neck, new_world_pos=(0.525, 0.335))
    bn_bl_neck = _split_edge_near(rec, piece=p_back, target_xy=(0.395, 0.330))
    rec.set_node_position(p_back.id, node_id=bn_bl_neck, new_world_pos=(0.395, 0.335))

    bn_br_sh = _find_node_near(p_back, (0.62, 0.34))
    rec.set_node_position(p_back.id, node_id=bn_br_sh.id, new_world_pos=(0.580, 0.318))
    bn_bl_sh = _find_node_near(p_back, (0.30, 0.34))
    rec.set_node_position(p_back.id, node_id=bn_bl_sh.id, new_world_pos=(0.340, 0.318))

    bn_br_arm = _split_edge_near(rec, piece=p_back, target_xy=(0.605, 0.195))
    rec.set_node_position(p_back.id, node_id=bn_br_arm, new_world_pos=(0.615, 0.195))
    bn_bl_arm = _split_edge_near(rec, piece=p_back, target_xy=(0.315, 0.195))
    rec.set_node_position(p_back.id, node_id=bn_bl_arm, new_world_pos=(0.305, 0.195))

    rec.convert_node_bezier(p_back.id, bn_cb_top.id, kind=NodeKind.SMOOTH, in_handle=(-0.032, 0.0), out_handle=(0.032, 0.0))
    rec.convert_node_bezier(p_back.id, bn_br_arm, kind=NodeKind.CORNER, in_handle=(0.0, 0.0), out_handle=(-0.020, 0.045))
    rec.convert_node_bezier(p_back.id, bn_bl_arm, kind=NodeKind.CORNER, in_handle=(0.020, 0.045), out_handle=(0.0, 0.0))

    rec.capture_step(
        phase="SHAPING",
        title="前後襟ぐり・肩傾斜・アームホール曲線成形",
        description="SplitEdgeTool とモーダル MOVE 移動・ベジェ制御点調整により、クルーネック襟ぐりと袖ぐりカーブを形成。",
        operations=["SplitEdgeTool", "start_modal_transform('MOVE')", "NodeKind.SMOOTH"],
    )

    # --- Step 3: 左右袖ピースの作図・ミラー複製・ノッチ追加（相互非重複レイアウト） ---
    p_sleeve_l = rec.draw_polygon(
        [
            (-0.500, 0.00),  # 前袖口下 (袖口幅 20.0cm)
            (-0.300, 0.00),  # 後袖口下
            (-0.290, 0.11),  # 後袖下 (袖幅 22.0cm)
            (-0.400, 0.170), # 袖山頂
            (-0.510, 0.11),  # 前袖下
        ]
    )
    rec.rename_piece(p_sleeve_l.id, "TShirt_Sleeve_L")
    sl_top = _find_node_near(p_sleeve_l, (-0.400, 0.170))
    rec.convert_node_bezier(p_sleeve_l.id, sl_top.id, kind=NodeKind.SMOOTH, in_handle=(0.040, 0.0), out_handle=(-0.040, 0.0))

    p_sleeve_r = rec.duplicate_piece(p_sleeve_l.id, mirror_horizontal=True)
    rec.rename_piece(p_sleeve_r.id, "TShirt_Sleeve_R")
    _move_piece_center_to(rec, piece=p_sleeve_r, target_xy=(0.90, 0.088))

    rec.add_notch(_edge_mid_rel(p_front, rx=0.50, ry=0.0, recorder=rec), kind=NotchKind.V)
    rec.add_notch(_edge_mid_rel(p_sleeve_l, rx=0.50, ry=0.0, recorder=rec), kind=NotchKind.SLIT)

    rec.capture_step(
        phase="DETAILING",
        title="半袖パーツ作図・ミラー複製・合印ノッチ追加",
        description="PolygonTool で袖山カーブを持つ袖パターンを作成し、duplicate_selected_pieces(mirror_horizontal=True) と NotchTool を実行。",
        operations=["PolygonTool", "duplicate_selected_pieces(mirror_horizontal=True)", "NotchTool"],
    )

    # --- Step 4: 縫合作成 ---

    # 肩線（左: Front +X <-> Back -X側, 右: Front -X <-> Back +X側）
    rec.create_seam(
        [_edge_mid_rel(p_front, rx=0.80, ry=0.96, recorder=rec)],
        [_edge_mid_rel(p_back, rx=0.20, ry=0.96, recorder=rec)],
    )
    rec.create_seam(
        [_edge_mid_rel(p_front, rx=0.20, ry=0.96, recorder=rec)],
        [_edge_mid_rel(p_back, rx=0.80, ry=0.96, recorder=rec)],
    )
    # 脇線
    rec.create_seam(
        [_edge_mid_rel(p_front, rx=0.98, ry=0.30, recorder=rec)],
        [_edge_mid_rel(p_back, rx=0.02, ry=0.30, recorder=rec)],
    )
    rec.create_seam(
        [_edge_mid_rel(p_front, rx=0.02, ry=0.30, recorder=rec)],
        [_edge_mid_rel(p_back, rx=0.98, ry=0.30, recorder=rec)],
    )
    # 袖下 BONE_WRAP（左右とも後側(+Y)を Side A、前側(-Y)を Side B へ揃えて鏡像対称に閉じる）
    rec.create_seam(
        [_edge_mid_rel(p_sleeve_l, rx=0.96, ry=0.30, recorder=rec)],
        [_edge_mid_rel(p_sleeve_l, rx=0.04, ry=0.30, recorder=rec)],
        routing=SeamRouting.BONE_WRAP,
    )
    rec.create_seam(
        [_edge_mid_rel(p_sleeve_r, rx=0.04, ry=0.30, recorder=rec)],
        [_edge_mid_rel(p_sleeve_r, rx=0.96, ry=0.30, recorder=rec)],
        routing=SeamRouting.BONE_WRAP,
    )
    # 左袖付け (多ピースまたぎチェーン: 前脇->肩->後脇 <-> 後袖下->袖山頂->前袖下 に連続順で接続)
    arm_l_seam = rec.create_seam(
        [
            _edge_mid_rel(p_front, rx=0.90, ry=0.80, recorder=rec),
            _edge_mid_rel(p_back, rx=0.10, ry=0.80, recorder=rec),
        ],
        [
            _edge_mid_rel(p_sleeve_l, rx=0.75, ry=0.85, recorder=rec),
            _edge_mid_rel(p_sleeve_l, rx=0.25, ry=0.85, recorder=rec),
        ],
    )
    rec.controller.selection.select_seam(arm_l_seam.id)
    matched_ok = rec.controller.match_selected_seam(source_side="A")
    if not matched_ok:
        rec.record_gap(
            category="SEAMING",
            severity="HIGH",
            title="多ピースまたぎ鎖縫合（チェーン）に対する形状・辺長一致 (match_seam_shape_and_length) が失敗",
            detail=(
                "Front アームホールと Back アームホールのように異なる2ピースをまたぐ CHAIN 縫合に対して "
                "`match_selected_seam` を呼び出すと、内部の `order_edge_chain` が単一 Path のみ前提としているため False を返します。"
            ),
            workaround="袖山側を手動座標調整するか、単一ピース単位で個別調整して長さを揃える。",
            source_location="python/taremin_cloth/pattern/document.py:match_seam_shape_and_length",
        )
    # 右袖付け（ミラー反転済みの Sleeve_R は rx=0.75 が前(-Y)、rx=0.25 が後(+Y) に対応）
    rec.create_seam(
        [_edge_mid_rel(p_front, rx=0.10, ry=0.80, recorder=rec)],
        [_edge_mid_rel(p_sleeve_r, rx=0.75, ry=0.85, recorder=rec)],
    )
    rec.create_seam(
        [_edge_mid_rel(p_back, rx=0.90, ry=0.80, recorder=rec)],
        [_edge_mid_rel(p_sleeve_r, rx=0.25, ry=0.85, recorder=rec)],
    )

    rec.capture_step(
        phase="SEAMING",
        title="肩・脇・袖下 (BONE_WRAP)・チェーン袖付け縫合",
        description="SewTool で前後身頃の肩線・脇線、袖下のボーン回り込み (BONE_WRAP) 縫合、前後跨ぎの鎖袖付けを作成。",
        operations=["SewTool", "SeamRouting.BONE_WRAP", "match_selected_seam(CHAIN)"],
    )

    # --- Step 5: 3Dボーン配置 & 公式反転による3D向き整合 ---
    # Back に GAP-07 のチルト角 (bone_tilt_deg=+6.0) を設定して BUILD 時腰部貫通を防ぎ、
    # 両袖は UpperArm_L/R bone_t=0.80, surface_offset_cm=3.8 で肩先・腕表面へ適正配置する
    rec.configure_piece_placement(
        p_front.id,
        target_bone="Chest",
        bone_t=0.22,
        bone_angle_deg=0.0,
        surface_offset_cm=11.2,
        pattern_up_angle_deg=0.0,
        target_edge_length_cm=res_cm,
    )
    rec.configure_piece_placement(
        p_back.id,
        target_bone="Chest",
        bone_t=0.23,
        bone_angle_deg=180.0,
        surface_offset_cm=11.8,
        pattern_up_angle_deg=0.0,
        bone_tilt_deg=6.0,
        target_edge_length_cm=res_cm,
    )
    rec.configure_piece_placement(
        p_sleeve_l.id,
        target_bone="UpperArm_L",
        bone_t=0.80,
        bone_angle_deg=-90.0,
        surface_offset_cm=3.8,
        pattern_up_angle_deg=180.0,
        target_edge_length_cm=res_cm,
    )
    rec.configure_piece_placement(
        p_sleeve_r.id,
        target_bone="UpperArm_R",
        bone_t=0.80,
        bone_angle_deg=90.0,
        surface_offset_cm=3.8,
        pattern_up_angle_deg=180.0,
        target_edge_length_cm=res_cm,
    )
    _align_seams_by_3d_preview(rec, bones=bones)

    rec.capture_step(
        phase="PLACEMENT",
        title="3Dボーン配置 (Chest / UpperArm_L・R) と縫合向き整合",
        description="HUD Pick Bone とインライン数値編集で前後に胸部、両腕上側に袖を配置し、ねじれ縫合を flip_selected_seams() で反転調整。",
        operations=["HUD Pick Bone", "HUD Inline Edit", "flip_selected_seams()"],
    )

    spec = GarmentSimSpec(
        sim_frames=sim_frames or 42,
        target_quad_size=quad_size or 0.01,
        bending_stiffness=30.0,
        air_damping=1.5,
        solver_iterations=1,
        camera_pos=(0.0, -1.25, 0.92),
        camera_target=(0.0, 0.0, 0.90),
        back_camera_pos=(0.0, 1.25, 0.92),
        sim_snapshots=(1, 12, 26, sim_frames or 42),
    )
    return run_build_sim_remesh(rec, bones=bones, collider_tris=collider_tris, spec=spec)


# ======================================================================
# 2. ダーツ入りテーパードパンツ (pants)
# ======================================================================
def build_pants_workflow(
    rec: WorkflowRecorder,
    *,
    bones: dict[str, BoneInfo3D],
    collider_tris: Optional[np.ndarray],
    sim_frames: Optional[int] = None,
    quad_size: Optional[float] = None,
    edge_length_cm: Optional[float] = None,
) -> dict[str, object]:
    """パンツ（多角形＋ダーツ＋ノッチ＋対称複製＋ウエスト伸縮バンド＋股下縫合）を作成する."""
    res_cm = float(edge_length_cm) if edge_length_cm is not None else 1.0
    rec.set_preview_camera(camera_pos=(0.0, -1.35, 0.56), camera_target=(0.0, 0.0, 0.52))

    # --- Step 1: 左前パンツ & 左後パンツ作図 (PolygonTool) ---
    p_front_l = rec.draw_polygon(
        [
            (-0.114, 0.00),  # 内股裾
            (0.056, 0.00),   # 外裾
            (0.066, 0.32),   # ヒップ脇
            (0.048, 0.50),   # ウエスト脇
            (-0.080, 0.50),  # 前中心ウエスト
            (-0.085, 0.34),  # 前股ぐり底
            (-0.115, 0.30),  # 前股先
        ]
    )
    rec.rename_piece(p_front_l.id, "Pants_Front_L")

    p_back_l = rec.draw_polygon(
        [
            (0.304, 0.00),   # 脇裾
            (0.500, 0.00),   # 内股裾
            (0.505, 0.29),   # 後股先
            (0.468, 0.35),   # 後股ぐり底
            (0.450, 0.51),   # 後中心ウエスト
            (0.312, 0.50),   # ウエスト脇
            (0.296, 0.32),   # ヒップ脇
        ]
    )
    rec.rename_piece(p_back_l.id, "Pants_Back_L")

    rec.capture_step(
        phase="DRAFTING",
        title="左前・左後パンツ基本パネル作図",
        description="PolygonTool により脚周長を考慮した左前パンツ・左後パンツの半身型紙を作図。",
        operations=["PolygonTool"],
    )

    # --- Step 2: 股ぐりベジェ成形 & ウエストダーツ挿入 & 裾ノッチ ---
    fn_crotch = _find_node_near(p_front_l, (-0.085, 0.34))
    bn_crotch = _find_node_near(p_back_l, (0.468, 0.35))
    rec.convert_node_bezier(p_front_l.id, fn_crotch.id, kind=NodeKind.SMOOTH, in_handle=(0.005, 0.028), out_handle=(-0.015, -0.025))
    rec.convert_node_bezier(p_back_l.id, bn_crotch.id, kind=NodeKind.SMOOTH, in_handle=(0.025, -0.028), out_handle=(-0.005, 0.032))

    rec.add_dart((-0.02, 0.50), (-0.02, 0.40), width_cm=2.0)
    rec.add_dart((0.385, 0.505), (0.385, 0.38), width_cm=2.0)

    rec.add_notch(_edge_mid_rel(p_front_l, rx=0.50, ry=0.0, recorder=rec), kind=NotchKind.V)
    rec.add_notch(_edge_mid_rel(p_back_l, rx=0.50, ry=0.0, recorder=rec), kind=NotchKind.V)

    rec.capture_step(
        phase="DETAILING",
        title="股ぐり曲線成形・ウエストダーツ・裾合印ノッチ",
        description="前後股ぐりのベジェ曲面化、DartTool でのウエストダーツ挿入、および裾合印ノッチを追加。",
        operations=["NodeKind.SMOOTH", "DartTool", "NotchTool"],
    )

    # --- Step 3: 右半身ミラー複製 & 非重複レイアウト配置 ---
    p_front_r = rec.duplicate_piece(p_front_l.id, mirror_horizontal=True)
    rec.rename_piece(p_front_r.id, "Pants_Front_R")
    _move_piece_center_to(rec, piece=p_front_r, target_xy=(-0.42, 0.25))

    p_back_r = rec.duplicate_piece(p_back_l.id, mirror_horizontal=True)
    rec.rename_piece(p_back_r.id, "Pants_Back_R")
    _move_piece_center_to(rec, piece=p_back_r, target_xy=(0.88, 0.25))

    rec.capture_step(
        phase="SHAPING",
        title="右脚パーツ（Front_R / Back_R）ミラー複製",
        description="duplicate_selected_pieces(mirror_horizontal=True) とモーダル移動で左右4パネルを並べる。",
        operations=["duplicate_selected_pieces(mirror_horizontal=True)", "start_modal_transform('MOVE')"],
    )

    # --- Step 4: 縫合 ---
    # 前中心（直線辺 + 前股ぐりカーブ）
    rec.create_seam(
        [_edge_mid_rel(p_front_l, rx=0.18, ry=0.84, recorder=rec)],
        [_edge_mid_rel(p_front_r, rx=0.82, ry=0.84, recorder=rec)],
    )
    rec.create_seam(
        [_edge_mid_rel(p_front_l, rx=0.08, ry=0.63, recorder=rec)],
        [_edge_mid_rel(p_front_r, rx=0.92, ry=0.63, recorder=rec)],
    )
    # 後中心（直線辺 + 後股ぐりカーブ）
    rec.create_seam(
        [_edge_mid_rel(p_back_l, rx=0.78, ry=0.84, recorder=rec)],
        [_edge_mid_rel(p_back_r, rx=0.22, ry=0.84, recorder=rec)],
    )
    rec.create_seam(
        [_edge_mid_rel(p_back_l, rx=0.91, ry=0.62, recorder=rec)],
        [_edge_mid_rel(p_back_r, rx=0.09, ry=0.62, recorder=rec)],
    )
    # 左脚: 脇線 (連続逆向き防止のため下辺・上辺を個別縫合) + 内股 DIRECT
    rec.create_seam(
        [_edge_mid_rel(p_front_l, rx=0.97, ry=0.30, recorder=rec)],
        [_edge_mid_rel(p_back_l, rx=0.02, ry=0.30, recorder=rec)],
    )
    rec.create_seam(
        [_edge_mid_rel(p_front_l, rx=0.95, ry=0.82, recorder=rec)],
        [_edge_mid_rel(p_back_l, rx=0.04, ry=0.82, recorder=rec)],
    )
    rec.create_seam(
        [_edge_mid_rel(p_front_l, rx=0.01, ry=0.28, recorder=rec)],
        [_edge_mid_rel(p_back_l, rx=0.99, ry=0.28, recorder=rec)],
    )
    # 右脚: 脇線 (下辺・上辺個別) + 内股 DIRECT
    rec.create_seam(
        [_edge_mid_rel(p_front_r, rx=0.03, ry=0.30, recorder=rec)],
        [_edge_mid_rel(p_back_r, rx=0.98, ry=0.30, recorder=rec)],
    )
    rec.create_seam(
        [_edge_mid_rel(p_front_r, rx=0.05, ry=0.82, recorder=rec)],
        [_edge_mid_rel(p_back_r, rx=0.96, ry=0.82, recorder=rec)],
    )
    rec.create_seam(
        [_edge_mid_rel(p_front_r, rx=0.99, ry=0.28, recorder=rec)],
        [_edge_mid_rel(p_back_r, rx=0.01, ry=0.28, recorder=rec)],
    )

    rec.add_elastic_band_on_edges(
        [
            _edge_mid_rel(p_front_l, rx=0.33, ry=1.0, recorder=rec),
            _edge_mid_rel(p_front_l, rx=0.74, ry=1.0, recorder=rec),
            _edge_mid_rel(p_back_l, rx=0.23, ry=0.98, recorder=rec),
            _edge_mid_rel(p_back_l, rx=0.61, ry=1.0, recorder=rec),
            _edge_mid_rel(p_front_r, rx=0.26, ry=1.0, recorder=rec),
            _edge_mid_rel(p_front_r, rx=0.67, ry=1.0, recorder=rec),
            _edge_mid_rel(p_back_r, rx=0.39, ry=1.0, recorder=rec),
            _edge_mid_rel(p_back_r, rx=0.77, ry=0.98, recorder=rec),
        ],
        name="Pants_Waist",
        scale=0.90,
        stiffness_multiplier=0.05,
        shrink_rate=0.08,
        wait_sewing_closure=0.85,
    )

    rec.capture_step(
        phase="SEAMING",
        title="前後中心・左右脇・左右内股縫合とウエスト伸縮バンド設定",
        description="4面筒状構成の前後股上・左右脇・左右内股 DIRECT 縫合に加え、前後4パネルのウエスト上辺8辺へ型紙連動 ElasticBand (Pants_Waist) を設定。",
        operations=["SewTool", "ElasticBand"],
    )

    # --- Step 5: 3D配置 & 向き自動整合 ---
    for pid, bname, ang, surf in (
        (p_front_l.id, "UpperLeg_L", 20.0, 9.2),
        (p_back_l.id, "UpperLeg_L", 156.0, 10.6),
        (p_front_r.id, "UpperLeg_R", -20.0, 9.2),
        (p_back_r.id, "UpperLeg_R", -156.0, 10.6),
    ):
        rec.configure_piece_placement(
            pid,
            target_bone=bname,
            bone_t=0.36,
            bone_angle_deg=ang,
            surface_offset_cm=surf,
            pattern_up_angle_deg=0.0,
            target_edge_length_cm=res_cm,
        )
    _align_seams_by_3d_preview(rec, bones=bones)

    rec.capture_step(
        phase="PLACEMENT",
        title="左右脚ボーン (UpperLeg_L/R) への 3D 配置と向き整合",
        description="全4パネルを UpperLeg_L/R へ前後個別角度・オフセット (±20°/9.2cm, ±156°/10.6cm) で配置して初期内股交差を回避し、ねじれ縫合を反転調整。",
        operations=["HUD Pick Bone", "HUD Inline Edit", "flip_selected_seams()"],
    )

    spec = GarmentSimSpec(
        sim_frames=sim_frames or 60,
        target_quad_size=quad_size or 0.01,
        sewing_shrink_speed=0.35,
        sewing_stiffness=1200.0,
        coupled_collider=False,
        camera_pos=(0.0, -1.35, 0.56),
        camera_target=(0.0, 0.0, 0.52),
        back_camera_pos=(0.0, 1.35, 0.56),
        sim_snapshots=(1, 18, 38, sim_frames or 60),
        pin_piece_names=(),
        pin_top_margin_m=0.0,
    )
    return run_build_sim_remesh(rec, bones=bones, collider_tris=collider_tris, spec=spec)


# ======================================================================
# 3. 襟付き Yシャツ (shirt)
# ======================================================================
def build_shirt_workflow(
    rec: WorkflowRecorder,
    *,
    bones: dict[str, BoneInfo3D],
    collider_tris: Optional[np.ndarray],
    sim_frames: Optional[int] = None,
    quad_size: Optional[float] = None,
    edge_length_cm: Optional[float] = None,
) -> dict[str, object]:
    """襟付きYシャツ（CutToolヨーク/前立て分割・InternalLineポケット不可検証・楕円系襟・長袖）を作成する."""
    res_cm = float(edge_length_cm) if edge_length_cm is not None else 1.0
    rec.set_preview_camera(camera_pos=(0.0, -1.30, 0.94), camera_target=(0.0, 0.0, 0.90))

    # --- Step 1: 前身頃＆後身頃作図 -> CutTool で前開き左右分割 & バックヨーク分割 ---
    rec.draw_rectangle((-0.16, 0.00), (0.16, 0.35))
    split_fronts = rec.cut_piece((0.0, -0.02), (0.0, 0.37))
    split_fronts.sort(
        key=lambda pc: float(np.mean([pos[0] for _, pos in _outer_nodes_world(pc)]))
    )
    p_front_r, p_front_l = split_fronts[0], split_fronts[1]
    rec.rename_piece(p_front_r.id, "Shirt_Front_R")
    rec.rename_piece(p_front_l.id, "Shirt_Front_L")
    _move_piece_center_to(rec, piece=p_front_r, target_xy=(-0.12, 0.175))
    _move_piece_center_to(rec, piece=p_front_l, target_xy=(0.12, 0.175))

    rec.draw_rectangle((0.36, 0.00), (0.68, 0.35))
    split_backs = rec.cut_piece((0.34, 0.22), (0.70, 0.22))
    split_backs.sort(
        key=lambda pc: float(np.mean([pos[1] for _, pos in _outer_nodes_world(pc)]))
    )
    p_back_lower, p_yoke = split_backs[0], split_backs[1]
    rec.rename_piece(p_back_lower.id, "Shirt_Back_Lower")
    rec.rename_piece(p_yoke.id, "Shirt_Back_Yoke")
    _move_piece_center_to(rec, piece=p_yoke, target_xy=(0.52, 0.36))

    rec.capture_step(
        phase="DRAFTING",
        title="CutTool による前立て左右分割＆バックヨーク分割",
        description="前身頃を中央で左右分割し、後身頃上部（アームホール下端 Y=0.22）を CutTool でバックヨークピースへ切り離し、CutTool 自動縫合を生成。",
        operations=["RectangleTool", "CutTool"],
    )

    # --- Step 2: 胸ポケット内部線・ポケットパーツ・長袖・Ellipse襟（完全非重複レイアウト） ---
    fl_min_x, fl_max_x, fl_min_y, fl_max_y = _piece_bbox_world(p_front_l)
    pocket_path = rec.draw_internal_line(
        p_front_l.id,
        [
            (fl_min_x + 0.05, fl_min_y + 0.18),
            (fl_min_x + 0.05, fl_min_y + 0.12),
            (fl_min_x + 0.11, fl_min_y + 0.12),
            (fl_min_x + 0.11, fl_min_y + 0.18),
        ],
        as_hole=False,
        close_loop=False,
    )
    p_pocket = rec.draw_rectangle((-0.30, 0.36), (-0.24, 0.42))
    rec.rename_piece(p_pocket.id, "Shirt_Pocket")
    # 襟を重ならない左上空き領域へ作図
    p_collar = rec.draw_ellipse((-0.09, 0.44), (0.09, 0.485))
    rec.rename_piece(p_collar.id, "Shirt_Collar")

    # 長袖（左袖・右袖）
    p_sleeve_l = rec.draw_polygon(
        [
            (-0.58, 0.00),
            (-0.40, 0.00),
            (-0.38, 0.21),
            (-0.49, 0.28),
            (-0.60, 0.21),
        ]
    )
    rec.rename_piece(p_sleeve_l.id, "Shirt_Sleeve_L")
    sl_top = _find_node_near(p_sleeve_l, (-0.49, 0.28))
    rec.convert_node_bezier(p_sleeve_l.id, sl_top.id, kind=NodeKind.SMOOTH, in_handle=(0.04, 0.0), out_handle=(-0.04, 0.0))

    p_sleeve_r = rec.duplicate_piece(p_sleeve_l.id, mirror_horizontal=True)
    rec.rename_piece(p_sleeve_r.id, "Shirt_Sleeve_R")
    _move_piece_center_to(rec, piece=p_sleeve_r, target_xy=(0.98, 0.14))

    # 前身頃の肩傾斜とアームホール分割
    n_fl_sh = _node_near_rel(p_front_l, rx=1.0, ry=1.0)
    rec.set_node_position(p_front_l.id, node_id=n_fl_sh.id, new_world_pos=(n_fl_sh.position[0] + p_front_l.transform.tx - 0.03, n_fl_sh.position[1] + p_front_l.transform.ty - 0.02))
    n_fl_nk = _node_near_rel(p_front_l, rx=0.0, ry=1.0)
    rec.set_node_position(p_front_l.id, node_id=n_fl_nk.id, new_world_pos=(n_fl_nk.position[0] + p_front_l.transform.tx, n_fl_nk.position[1] + p_front_l.transform.ty - 0.035))
    _split_edge_near(rec, piece=p_front_l, target_xy=(fl_max_x - 0.005, fl_min_y + 0.22))

    fr_min_x, _, fr_min_y, _ = _piece_bbox_world(p_front_r)
    n_fr_sh = _node_near_rel(p_front_r, rx=0.0, ry=1.0)
    rec.set_node_position(p_front_r.id, node_id=n_fr_sh.id, new_world_pos=(n_fr_sh.position[0] + p_front_r.transform.tx + 0.03, n_fr_sh.position[1] + p_front_r.transform.ty - 0.02))
    n_fr_nk = _node_near_rel(p_front_r, rx=1.0, ry=1.0)
    rec.set_node_position(p_front_r.id, node_id=n_fr_nk.id, new_world_pos=(n_fr_nk.position[0] + p_front_r.transform.tx, n_fr_nk.position[1] + p_front_r.transform.ty - 0.035))
    _split_edge_near(rec, piece=p_front_r, target_xy=(fr_min_x + 0.005, fr_min_y + 0.22))

    # ヨーク上辺を左肩・左襟・右襟・右肩の4区間に分割
    yk_min_x, yk_max_x, yk_min_y, yk_max_y = _piece_bbox_world(p_yoke)
    _split_edge_near(rec, piece=p_yoke, target_xy=(yk_min_x + 0.095, yk_max_y))
    _split_edge_near(rec, piece=p_yoke, target_xy=(0.5 * (yk_min_x + yk_max_x), yk_max_y))
    _split_edge_near(rec, piece=p_yoke, target_xy=(yk_max_x - 0.095, yk_max_y))

    rec.capture_step(
        phase="DETAILING",
        title="胸ポケット内部線・Ellipse襟・長袖の作図と袖ぐり分割",
        description="InternalLineTool で胸ポケットガイドを描き、EllipseTool でシャツカラー、PolygonTool で長袖を作図、ヨーク上辺を肩・左右襟に分割。",
        operations=["InternalLineTool", "EllipseTool", "PolygonTool", "SplitEdgeTool", "duplicate_selected_pieces"],
    )

    # --- Step 3: 縫合 ---
    # 胸ポケット U字3辺 <-> Front_L 内部線 U字3辺 (公式内部線チェーン縫合)
    pk_n0, pk_n1, pk_n2, pk_n3 = pocket_path.nodes[0], pocket_path.nodes[1], pocket_path.nodes[2], pocket_path.nodes[3]
    internal_pocket_pts = [
        rec.find_edge_point_by_node_ids(p_front_l, start_node_id=pk_n0.id, end_node_id=pk_n1.id, path_id=pocket_path.id, t=0.5),
        rec.find_edge_point_by_node_ids(p_front_l, start_node_id=pk_n1.id, end_node_id=pk_n2.id, path_id=pocket_path.id, t=0.5),
        rec.find_edge_point_by_node_ids(p_front_l, start_node_id=pk_n2.id, end_node_id=pk_n3.id, path_id=pocket_path.id, t=0.5),
    ]
    shirt_pocket_seam = rec.create_seam(
        internal_pocket_pts,
        [
            _edge_mid_rel(p_pocket, rx=0.02, ry=0.50, recorder=rec),
            _edge_mid_rel(p_pocket, rx=0.50, ry=0.02, recorder=rec),
            _edge_mid_rel(p_pocket, rx=0.98, ry=0.50, recorder=rec),
        ],
    )

    # CutTool 自動縫合（前合わせ中央・ヨーク下端）に加えて肩線・脇線を追加
    # 肩線 (Front_L +X端は外、0.0端は襟。Yoke 左端は体左+X, 右端は体右-X)
    rec.create_seam(
        [_edge_mid_rel(p_front_l, rx=0.50, ry=0.96, recorder=rec)],
        [_edge_mid_rel(p_yoke, rx=0.14, ry=1.0, recorder=rec)],
    )
    rec.create_seam(
        [_edge_mid_rel(p_front_r, rx=0.50, ry=0.96, recorder=rec)],
        [_edge_mid_rel(p_yoke, rx=0.86, ry=1.0, recorder=rec)],
    )
    # 脇線
    rec.create_seam(
        [_edge_mid_rel(p_front_l, rx=0.98, ry=0.35, recorder=rec)],
        [_edge_mid_rel(p_back_lower, rx=0.02, ry=0.50, recorder=rec)],
    )
    rec.create_seam(
        [_edge_mid_rel(p_front_r, rx=0.02, ry=0.35, recorder=rec)],
        [_edge_mid_rel(p_back_lower, rx=0.98, ry=0.50, recorder=rec)],
    )
    # 袖下 BONE_WRAP & 左右袖付け（前袖ぐり + ヨーク外辺 <-> 袖山）
    rec.create_seam(
        [_edge_mid_rel(p_sleeve_l, rx=0.04, ry=0.38, recorder=rec)],
        [_edge_mid_rel(p_sleeve_l, rx=0.96, ry=0.38, recorder=rec)],
        routing=SeamRouting.BONE_WRAP,
    )
    rec.create_seam(
        [_edge_mid_rel(p_sleeve_r, rx=0.04, ry=0.38, recorder=rec)],
        [_edge_mid_rel(p_sleeve_r, rx=0.96, ry=0.38, recorder=rec)],
        routing=SeamRouting.BONE_WRAP,
    )
    # 左右袖付け（前袖山<->前袖ぐり、後袖山<->ヨーク外辺を個別に縫合し、向きを保護）
    protected_seams: set[str] = {shirt_pocket_seam.id}
    if shirt_pocket_seam.reverse:
        rec.controller.selection.select_seam(shirt_pocket_seam.id)
        rec.controller.flip_selected_seams()
    protected_seams.add(rec.create_seam(
        [_edge_mid_rel(p_front_l, rx=0.92, ry=0.82, recorder=rec)],
        [_edge_mid_rel(p_sleeve_l, rx=0.25, ry=0.90, recorder=rec)],
    ).id)
    protected_seams.add(rec.create_seam(
        [_edge_mid_rel(p_yoke, rx=0.02, ry=0.50, recorder=rec)],
        [_edge_mid_rel(p_sleeve_l, rx=0.75, ry=0.90, recorder=rec)],
    ).id)
    protected_seams.add(rec.create_seam(
        [_edge_mid_rel(p_front_r, rx=0.08, ry=0.82, recorder=rec)],
        [_edge_mid_rel(p_sleeve_r, rx=0.75, ry=0.90, recorder=rec)],
    ).id)
    protected_seams.add(rec.create_seam(
        [_edge_mid_rel(p_yoke, rx=0.98, ry=0.50, recorder=rec)],
        [_edge_mid_rel(p_sleeve_r, rx=0.25, ry=0.90, recorder=rec)],
    ).id)
    # 襟とヨーク左右襟ぐり（Neck ang=180 により Collar 2D左側(0.25)が体左+X、右側(0.75)が体右-Xへ対応）
    protected_seams.add(rec.create_seam(
        [_edge_mid_rel(p_collar, rx=0.25, ry=0.20, recorder=rec)],
        [_edge_mid_rel(p_yoke, rx=0.40, ry=1.0, recorder=rec)],
    ).id)
    protected_seams.add(rec.create_seam(
        [_edge_mid_rel(p_collar, rx=0.75, ry=0.20, recorder=rec)],
        [_edge_mid_rel(p_yoke, rx=0.60, ry=1.0, recorder=rec)],
    ).id)

    rec.capture_step(
        phase="SEAMING",
        title="肩・脇・長袖・左右対称襟・胸ポケット内部線縫合",
        description="CutTool の自動縫合（前合わせ・ヨーク）を活かしつつ、肩線・脇線・袖下・袖付け・左右対称襟に加え、SewTool で胸ポケットを Front_L 内部線へチェーン縫合。",
        operations=["SewTool(INTERNAL_PATH)", "SeamRouting.BONE_WRAP"],
    )

    # --- Step 4: 3D 配置（前立てレイヤー + 胸ポケット層 + 両腕上側袖配置 + 縫合向き自動整合） ---
    rec.configure_piece_placement(
        p_front_l.id,
        target_bone="Chest",
        bone_t=0.22,
        bone_angle_deg=38.0,
        surface_offset_cm=11.0,
        pattern_up_angle_deg=0.0,
        target_edge_length_cm=res_cm,
        layer_id=1,
    )
    rec.configure_piece_placement(
        p_pocket.id,
        target_bone="Chest",
        bone_t=0.06,
        bone_angle_deg=38.0,
        surface_offset_cm=13.2,
        pattern_up_angle_deg=0.0,
        target_edge_length_cm=res_cm,
        layer_id=3,
    )
    rec.configure_piece_placement(
        p_front_r.id,
        target_bone="Chest",
        bone_t=0.22,
        bone_angle_deg=-38.0,
        surface_offset_cm=11.5,
        pattern_up_angle_deg=0.0,
        target_edge_length_cm=res_cm,
        layer_id=2,
    )
    rec.configure_piece_placement(
        p_back_lower.id,
        target_bone="Chest",
        bone_t=0.02,
        bone_angle_deg=180.0,
        surface_offset_cm=12.0,
        pattern_up_angle_deg=0.0,
        target_edge_length_cm=res_cm,
    )
    rec.configure_piece_placement(
        p_yoke.id,
        target_bone="Chest",
        bone_t=0.72,
        bone_angle_deg=180.0,
        surface_offset_cm=11.5,
        pattern_up_angle_deg=0.0,
        target_edge_length_cm=res_cm,
    )
    rec.configure_piece_placement(
        p_collar.id,
        target_bone="Neck",
        bone_t=0.22,
        bone_angle_deg=180.0,
        surface_offset_cm=4.8,
        pattern_up_angle_deg=0.0,
        target_edge_length_cm=res_cm,
    )
    rec.configure_piece_placement(
        p_sleeve_l.id,
        target_bone="UpperArm_L",
        bone_t=1.0,
        bone_angle_deg=-90.0,
        surface_offset_cm=4.6,
        pattern_up_angle_deg=180.0,
        target_edge_length_cm=res_cm,
    )
    rec.configure_piece_placement(
        p_sleeve_r.id,
        target_bone="UpperArm_R",
        bone_t=1.0,
        bone_angle_deg=90.0,
        surface_offset_cm=4.6,
        pattern_up_angle_deg=180.0,
        target_edge_length_cm=res_cm,
    )
    _align_seams_by_3d_preview(rec, bones=bones, protected_seam_ids=protected_seams)

    rec.capture_step(
        phase="PLACEMENT",
        title="シャツ各パーツと前立てレイヤー (layer_id 1/2) の3D配置",
        description="Chest / Neck / UpperArm_L・R へのボーン配置、前立て layer_id 設定、縫合向き反転調整を実施。",
        operations=["HUD Pick Bone", "HUD layer_id", "HUD Inline Edit", "flip_selected_seams()"],
    )

    spec = GarmentSimSpec(
        sim_frames=sim_frames or 42,
        target_quad_size=quad_size or 0.01,
        camera_pos=(0.0, -1.30, 0.94),
        camera_target=(0.0, 0.0, 0.90),
        back_camera_pos=(0.0, 1.30, 0.94),
        sim_snapshots=(1, 12, 26, sim_frames or 42),
        pin_piece_names=(),
        pin_top_margin_m=0.0,
    )
    return run_build_sim_remesh(rec, bones=bones, collider_tris=collider_tris, spec=spec)


# ======================================================================
# 4. カンガルーポケット付きプルオーバーパーカー (hoodie)
# ======================================================================
def build_hoodie_workflow(
    rec: WorkflowRecorder,
    *,
    bones: dict[str, BoneInfo3D],
    collider_tris: Optional[np.ndarray],
    sim_frames: Optional[int] = None,
    quad_size: Optional[float] = None,
    edge_length_cm: Optional[float] = None,
) -> dict[str, object]:
    """パーカー（ゆったり身頃＋長袖＋カンガルーポケット層＋2枚ハギフード非ボーン斜め配置）を作成する."""
    res_cm = float(edge_length_cm) if edge_length_cm is not None else 1.0
    rec.set_preview_camera(camera_pos=(0.0, -1.38, 0.96), camera_target=(0.0, 0.0, 0.94))

    # --- Step 1: ゆったり身頃前後・長袖作図（完全非重複レイアウト） ---
    p_front = rec.draw_rectangle((0.0, 0.0), (0.175, 0.36))
    rec.rename_piece(p_front.id, "Hoodie_Front")
    rec.unfold_edge(_find_edge_range_near(p_front, (0.0, 0.18), recorder=rec))

    p_back = rec.draw_rectangle((0.52, 0.0), (0.695, 0.36))
    rec.rename_piece(p_back.id, "Hoodie_Back")
    rec.unfold_edge(_find_edge_range_near(p_back, (0.52, 0.18), recorder=rec))

    fn_cf = _find_node_near(p_front, (0.0, 0.36))
    rec.set_node_position(p_front.id, node_id=fn_cf.id, new_world_pos=(0.0, 0.31))
    _split_edge_near(rec, piece=p_front, target_xy=(0.085, 0.335))
    _split_edge_near(rec, piece=p_front, target_xy=(-0.085, 0.335))
    # 前中心から左右 ±2cm にフード前端の付け止め点を設け、左右フード前角の1点衝突を防ぐ
    _split_edge_near(rec, piece=p_front, target_xy=(0.020, 0.315))
    _split_edge_near(rec, piece=p_front, target_xy=(-0.020, 0.315))
    rec.set_node_position(p_front.id, node_id=_find_node_near(p_front, (0.175, 0.36)).id, new_world_pos=(0.150, 0.335))
    rec.set_node_position(p_front.id, node_id=_find_node_near(p_front, (-0.175, 0.36)).id, new_world_pos=(-0.150, 0.335))
    rec.convert_node_bezier(p_front.id, fn_cf.id, kind=NodeKind.SMOOTH, in_handle=(-0.035, 0.0), out_handle=(0.035, 0.0))

    rec.set_node_position(p_back.id, node_id=_find_node_near(p_back, (0.695, 0.36)).id, new_world_pos=(0.670, 0.335))
    rec.set_node_position(p_back.id, node_id=_find_node_near(p_back, (0.345, 0.36)).id, new_world_pos=(0.370, 0.335))

    p_sleeve_l = rec.draw_polygon(
        [
            (-0.58, 0.00),
            (-0.40, 0.00),
            (-0.38, 0.21),
            (-0.49, 0.28),
            (-0.60, 0.21),
        ]
    )
    rec.rename_piece(p_sleeve_l.id, "Hoodie_Sleeve_L")
    p_sleeve_r = rec.duplicate_piece(p_sleeve_l.id, mirror_horizontal=True)
    rec.rename_piece(p_sleeve_r.id, "Hoodie_Sleeve_R")
    _move_piece_center_to(rec, piece=p_sleeve_r, target_xy=(1.02, 0.14))

    rec.capture_step(
        phase="DRAFTING",
        title="パーカー前後身頃と長袖パーツの作図",
        description="肩傾斜付きのゆったり身頃を展開し、長袖を作図・左右複製。",
        operations=["RectangleTool", "unfold_selected()", "PolygonTool", "duplicate_selected_pieces"],
    )

    # --- Step 2: 1枚前身頃裾＆内部線・カンガルーポケット・2枚ハギフード作図 ---
    _split_edge_near(rec, piece=p_front, target_xy=(-0.12, 0.0))
    _split_edge_near(rec, piece=p_front, target_xy=(0.12, 0.0))

    p_pocket = rec.draw_polygon(
        [
            (-0.12, -0.22),
            (0.12, -0.22),
            (0.09, -0.05),
            (-0.09, -0.05),
        ]
    )
    rec.rename_piece(p_pocket.id, "Hoodie_Pocket")
    # 1枚前身頃の裾中央24cm・高さ17cmの内部線に対応させてポケット底辺中心と内部線を構成
    _split_edge_near(rec, piece=p_pocket, target_xy=(0.0, -0.22))
    hoodie_pocket_int = rec.draw_internal_line(
        p_front.id,
        [
            (-0.09, 0.17),
            (-0.06, 0.17),
            (-0.03, 0.17),
            (0.00, 0.17),
            (0.03, 0.17),
            (0.06, 0.17),
            (0.09, 0.17),
        ],
        as_hole=False,
        close_loop=False,
    )

    p_hood_l = rec.draw_polygon(
        [
            (-0.070, 0.45),  # 首付け前（前襟中心寄り）
            (0.000, 0.45),   # 首付け肩点（前後襟境界）
            (0.070, 0.45),   # 首付け後（後襟中心）
            (0.078, 0.60),   # 後頭部丸み
            (0.005, 0.63),   # 頭頂
            (-0.078, 0.60),  # 顔回り上（前髪上）
        ]
    )
    rec.rename_piece(p_hood_l.id, "Hoodie_Hood_L")
    hl_crown = _find_node_near(p_hood_l, (0.078, 0.60))
    hl_top = _find_node_near(p_hood_l, (0.005, 0.63))
    rec.convert_node_bezier(
        p_hood_l.id,
        hl_crown.id,
        kind=NodeKind.SMOOTH,
        in_handle=(0.0, -0.03),
        out_handle=(-0.025, 0.028),
    )
    rec.convert_node_bezier(
        p_hood_l.id,
        hl_top.id,
        kind=NodeKind.SMOOTH,
        in_handle=(0.025, 0.0),
        out_handle=(-0.025, 0.0),
    )

    p_hood_r = rec.duplicate_piece(p_hood_l.id, mirror_horizontal=True)
    rec.rename_piece(p_hood_r.id, "Hoodie_Hood_R")
    _move_piece_center_to(rec, piece=p_hood_r, target_xy=(0.52, 0.56))

    # 後身頃上辺を肩・襟へ、前・後身頃脇を袖ぐり下端 Y=0.23 で分割（(0.52, 0.36)はunfold中心ノードとして既存）
    _split_edge_near(rec, piece=p_back, target_xy=(0.45, 0.35))
    _split_edge_near(rec, piece=p_back, target_xy=(0.59, 0.35))
    _split_edge_near(rec, piece=p_front, target_xy=(0.165, 0.23))
    _split_edge_near(rec, piece=p_front, target_xy=(-0.165, 0.23))
    _split_edge_near(rec, piece=p_back, target_xy=(0.355, 0.23))
    _split_edge_near(rec, piece=p_back, target_xy=(0.685, 0.23))

    rec.capture_step(
        phase="DETAILING",
        title="1枚前身頃・カンガルーポケット・内部線・フード左右パネル作図",
        description="1枚パネルの前身頃にポケット用内部線・裾分割・袖ぐりを設け、カンガルーポケットと2枚ハギフードを作図。",
        operations=["PolygonTool", "InternalLineTool", "SplitEdgeTool", "NodeKind.SMOOTH", "duplicate_selected_pieces"],
    )

    # --- Step 3: 縫合 & 型紙伸縮バンド / Seam.shrink 設定 ---
    # カンガルーポケット上辺 <-> 1枚前身頃 内部線チェーン (公式内部線縫合)
    hp_nodes = hoodie_pocket_int.nodes
    hp_int_pts = [
        rec.find_edge_point_by_node_ids(p_front, start_node_id=hp_nodes[k].id, end_node_id=hp_nodes[k + 1].id, path_id=hoodie_pocket_int.id, t=0.5)
        for k in range(len(hp_nodes) - 1)
    ]
    hoodie_int_pocket_seam = rec.create_seam(
        hp_int_pts,
        [_edge_mid_rel(p_pocket, rx=0.50, ry=1.0, recorder=rec)],
    )

    # 肩線
    rec.create_seam(
        [_edge_mid_rel(p_front, rx=0.85, ry=0.96, recorder=rec)],
        [_edge_mid_rel(p_back, rx=0.15, ry=0.98, recorder=rec)],
    )
    rec.create_seam(
        [_edge_mid_rel(p_front, rx=0.15, ry=0.96, recorder=rec)],
        [_edge_mid_rel(p_back, rx=0.85, ry=0.98, recorder=rec)],
    )
    # 脇線（Front <-> Back 左右各1本）
    rec.create_seam(
        [_edge_mid_rel(p_front, rx=0.98, ry=0.30, recorder=rec)],
        [_edge_mid_rel(p_back, rx=0.02, ry=0.30, recorder=rec)],
    )
    rec.create_seam(
        [_edge_mid_rel(p_front, rx=0.02, ry=0.30, recorder=rec)],
        [_edge_mid_rel(p_back, rx=0.98, ry=0.30, recorder=rec)],
    )
    # ポケット底辺左右 <-> 1枚前身頃裾 中央24cm区間
    rec.create_seam(
        [_edge_mid_rel(p_pocket, rx=0.25, ry=0.0, recorder=rec)],
        [_edge_mid_rel(p_front, rx=0.33, ry=0.0, recorder=rec)],
    )
    rec.create_seam(
        [_edge_mid_rel(p_pocket, rx=0.75, ry=0.0, recorder=rec)],
        [_edge_mid_rel(p_front, rx=0.67, ry=0.0, recorder=rec)],
    )
    # 長袖 BONE_WRAP & 袖付け
    rec.create_seam(
        [_edge_mid_rel(p_sleeve_l, rx=0.04, ry=0.38, recorder=rec)],
        [_edge_mid_rel(p_sleeve_l, rx=0.96, ry=0.38, recorder=rec)],
        routing=SeamRouting.BONE_WRAP,
    )
    rec.create_seam(
        [_edge_mid_rel(p_sleeve_r, rx=0.04, ry=0.38, recorder=rec)],
        [_edge_mid_rel(p_sleeve_r, rx=0.96, ry=0.38, recorder=rec)],
        routing=SeamRouting.BONE_WRAP,
    )
    # 左右袖付け（ミラー反転済みの Sleeve_R は rx=0.75 が前、rx=0.25 が後に対応。後身頃-袖等は幾何順で保護）
    protected_seams: set[str] = {hoodie_int_pocket_seam.id}
    if not hoodie_int_pocket_seam.reverse:
        rec.controller.selection.select_seam(hoodie_int_pocket_seam.id)
        rec.controller.flip_selected_seams()
    protected_seams.add(rec.create_seam(
        [_edge_mid_rel(p_front, rx=0.95, ry=0.82, recorder=rec)],
        [_edge_mid_rel(p_sleeve_l, rx=0.25, ry=0.90, recorder=rec)],
    ).id)
    protected_seams.add(rec.create_seam(
        [_edge_mid_rel(p_back, rx=0.04, ry=0.85, recorder=rec)],
        [_edge_mid_rel(p_sleeve_l, rx=0.75, ry=0.90, recorder=rec)],
    ).id)
    protected_seams.add(rec.create_seam(
        [_edge_mid_rel(p_front, rx=0.05, ry=0.82, recorder=rec)],
        [_edge_mid_rel(p_sleeve_r, rx=0.75, ry=0.90, recorder=rec)],
    ).id)
    protected_seams.add(rec.create_seam(
        [_edge_mid_rel(p_back, rx=0.96, ry=0.85, recorder=rec)],
        [_edge_mid_rel(p_sleeve_r, rx=0.25, ry=0.90, recorder=rec)],
    ).id)
    # フード中央ハギ線（後頭下・後頭上〜頭頂・頭頂〜前髪上の全3辺）& 前後襟ぐりへの付け
    hl_n0 = _find_node_near(p_hood_l, (-0.070, 0.45))
    hl_n1 = _find_node_near(p_hood_l, (0.000, 0.45))
    hl_n2 = _find_node_near(p_hood_l, (0.070, 0.45))
    hl_n3 = _find_node_near(p_hood_l, (0.078, 0.60))
    hl_n4 = _find_node_near(p_hood_l, (0.005, 0.63))
    hl_n5 = _find_node_near(p_hood_l, (-0.078, 0.60))

    hr_n0 = _find_node_near(p_hood_r, (0.590, 0.47))
    hr_n1 = _find_node_near(p_hood_r, (0.520, 0.47))
    hr_n2 = _find_node_near(p_hood_r, (0.450, 0.47))
    hr_n3 = _find_node_near(p_hood_r, (0.442, 0.62))
    hr_n4 = _find_node_near(p_hood_r, (0.515, 0.65))
    hr_n5 = _find_node_near(p_hood_r, (0.598, 0.62))

    hood_seam_specs = [
        (hl_n2, hl_n3, hr_n2, hr_n3),  # 後頭下
        (hl_n3, hl_n4, hr_n3, hr_n4),  # 後頭丸み〜頭頂
        (hl_n4, hl_n5, hr_n4, hr_n5),  # 頭頂〜前髪上
    ]
    for a0, a1, b0, b1 in hood_seam_specs:
        rec.create_seam(
            [rec.find_edge_point_by_node_ids(p_hood_l, start_node_id=a0.id, end_node_id=a1.id)],
            [rec.find_edge_point_by_node_ids(p_hood_r, start_node_id=b0.id, end_node_id=b1.id)],
        )

    bk_n_l = _find_node_near(p_back, (0.45, 0.35))
    bk_n_c = _find_node_near(p_back, (0.52, 0.36))
    bk_n_r = _find_node_near(p_back, (0.59, 0.35))
    fr_n_c_l = _find_node_near(p_front, (0.020, 0.315))
    fr_n_c_r = _find_node_near(p_front, (-0.020, 0.315))
    fr_n_l = _find_node_near(p_front, (0.090, 0.335))
    fr_n_r = _find_node_near(p_front, (-0.090, 0.335))

    hood_neck_back_l = rec.create_seam(
        [rec.find_edge_point_by_node_ids(p_hood_l, start_node_id=hl_n1.id, end_node_id=hl_n2.id)],
        [rec.find_edge_point_by_node_ids(p_back, start_node_id=bk_n_l.id, end_node_id=bk_n_c.id)],
    )
    hood_neck_back_r = rec.create_seam(
        [rec.find_edge_point_by_node_ids(p_hood_r, start_node_id=hr_n1.id, end_node_id=hr_n2.id)],
        [rec.find_edge_point_by_node_ids(p_back, start_node_id=bk_n_c.id, end_node_id=bk_n_r.id)],
    )
    hood_neck_front_l = rec.create_seam(
        [rec.find_edge_point_by_node_ids(p_hood_l, start_node_id=hl_n0.id, end_node_id=hl_n1.id)],
        [rec.find_edge_point_by_node_ids(p_front, start_node_id=fr_n_c_l.id, end_node_id=fr_n_l.id)],
    )
    hood_neck_front_r = rec.create_seam(
        [rec.find_edge_point_by_node_ids(p_hood_r, start_node_id=hr_n0.id, end_node_id=hr_n1.id)],
        [rec.find_edge_point_by_node_ids(p_front, start_node_id=fr_n_r.id, end_node_id=fr_n_c_r.id)],
    )
    protected_seams.update({
        hood_neck_back_l.id,
        hood_neck_back_r.id,
        hood_neck_front_l.id,
        hood_neck_front_r.id,
    })

    # Seam.shrink (フード後襟ぐりギャザー) と型紙連動伸縮バンド（両袖口リブ・後裾リブ）を HUD から適用
    rec.set_seam_shrink(hood_neck_back_l.id, 0.94)
    rec.set_seam_shrink(hood_neck_back_r.id, 0.94)
    rec.add_elastic_band_on_edges(
        [_edge_mid_rel(p_sleeve_l, rx=0.50, ry=0.0, recorder=rec)],
        name="Hoodie_Cuff_L",
        scale=0.85,
        stiffness_multiplier=0.05,
        shrink_rate=0.08,
        wait_sewing_closure=0.85,
    )
    rec.add_elastic_band_on_edges(
        [_edge_mid_rel(p_sleeve_r, rx=0.50, ry=0.0, recorder=rec)],
        name="Hoodie_Cuff_R",
        scale=0.85,
        stiffness_multiplier=0.05,
        shrink_rate=0.08,
        wait_sewing_closure=0.85,
    )
    rec.add_elastic_band_on_edges(
        [
            _edge_mid_rel(p_back, rx=0.25, ry=0.0, recorder=rec),
            _edge_mid_rel(p_back, rx=0.75, ry=0.0, recorder=rec),
        ],
        name="Hoodie_Back_Hem",
        scale=0.90,
        stiffness_multiplier=0.05,
        shrink_rate=0.08,
        wait_sewing_closure=0.85,
    )

    rec.capture_step(
        phase="SEAMING",
        title="パーカー本体・ポケット内部線縫合・伸縮バンド・Seam.shrink 設定",
        description="1枚前身頃・長袖・ポケット上辺の内部線＆裾縫合・フード中央ハギ＆襟ぐり縫合（shrink=94%）・袖口/裾リブ伸縮バンドを設定。",
        operations=["SewTool(INTERNAL_PATH)", "SeamRouting.BONE_WRAP", "ElasticBand", "Seam.shrink"],
    )

    # --- Step 4: 3D配置 & 向き自動整合 ---
    rec.configure_piece_placement(
        p_front.id,
        target_bone="Spine",
        bone_t=0.92,
        bone_angle_deg=0.0,
        surface_offset_cm=10.6,
        pattern_up_angle_deg=0.0,
        bone_tilt_deg=-4.0,
        target_edge_length_cm=res_cm,
        layer_id=0,
    )
    rec.configure_piece_placement(
        p_back.id,
        target_bone="Chest",
        bone_t=0.30,
        bone_angle_deg=180.0,
        surface_offset_cm=11.2,
        pattern_up_angle_deg=0.0,
        bone_tilt_deg=8.0,
        target_edge_length_cm=res_cm,
        layer_id=0,
    )
    rec.configure_piece_placement(
        p_pocket.id,
        target_bone="Hips",
        bone_t=0.70,
        bone_angle_deg=0.0,
        surface_offset_cm=13.0,
        pattern_up_angle_deg=0.0,
        target_edge_length_cm=res_cm,
        layer_id=2,
    )
    rec.configure_piece_placement(
        p_sleeve_l.id,
        target_bone="UpperArm_L",
        bone_t=0.95,
        bone_angle_deg=-90.0,
        surface_offset_cm=3.6,
        pattern_up_angle_deg=180.0,
        target_edge_length_cm=res_cm,
    )
    rec.configure_piece_placement(
        p_sleeve_r.id,
        target_bone="UpperArm_R",
        bone_t=0.95,
        bone_angle_deg=90.0,
        surface_offset_cm=3.6,
        pattern_up_angle_deg=180.0,
        target_edge_length_cm=res_cm,
    )

    rec.configure_piece_placement(
        p_hood_l.id,
        offset_3d_cm=(4.5, 4.5, 117.0),
        euler_3d_deg=(0.0, 0.0, 92.0),
        target_edge_length_cm=res_cm,
    )
    rec.configure_piece_placement(
        p_hood_r.id,
        offset_3d_cm=(-4.5, 4.5, 117.0),
        euler_3d_deg=(0.0, 0.0, -92.0),
        target_edge_length_cm=res_cm,
    )
    _align_seams_by_3d_preview(rec, bones=bones, protected_seam_ids=protected_seams)

    rec.capture_step(
        phase="PLACEMENT",
        title="パーカー本体・ポケット(layer_id=2)・フード非ボーン配置と向き整合",
        description="1枚前身頃・後身頃・両袖上側のボーン配置に加え、ポケットを腹部前面層(layer_id=2)、左右フードを offset_3d/euler_3d 配置、縫合向き反転整合。",
        operations=["HUD Pick Bone", "HUD layer_id", "HUD offset_3d/euler_3d", "flip_selected_seams()"],
    )

    spec = GarmentSimSpec(
        sim_frames=sim_frames or 44,
        target_quad_size=quad_size or 0.01,
        compression_stiffness=500.0,
        shear_stiffness=250.0,
        bending_stiffness=40.0,
        air_damping=1.8,
        solver_iterations=1,
        sewing_shrink_speed=1.0,
        sewing_stiffness=8000.0,
        camera_pos=(0.0, -1.38, 0.96),
        camera_target=(0.0, 0.0, 0.94),
        back_camera_pos=(0.0, 1.38, 0.96),
        sim_snapshots=(1, 12, 26, sim_frames or 44),
        pin_piece_names=(),
        pin_top_margin_m=0.0,
    )
    return run_build_sim_remesh(rec, bones=bones, collider_tris=collider_tris, spec=spec)


# ======================================================================
# 公開ビルダーレジストリおよび実行関数
# ======================================================================
GarmentBuilderFn = Callable[..., dict[str, object]]

GARMENT_BUILDERS: dict[str, tuple[str, GarmentBuilderFn]] = {
    "tshirt": ("半袖クルーネックTシャツ", build_tshirt_workflow),
    "pants": ("ダーツ入りテーパードパンツ", build_pants_workflow),
    "shirt": ("襟付きYシャツ", build_shirt_workflow),
    "hoodie": ("カンガルーポケット付きパーカー", build_hoodie_workflow),
}


def run_garment_workflow(
    garment_id: str,
    *,
    output_dir: Path,
    bones: dict[str, BoneInfo3D],
    collider_tris: Optional[np.ndarray],
    sim_frames: Optional[int] = None,
    quad_size: Optional[float] = None,
    edge_length_cm: Optional[float] = None,
    render_images: bool = True,
) -> GarmentWorkflowResult:
    """指定された衣服ワークフローを最後まで実行し GarmentWorkflowResult を返す."""
    if garment_id not in GARMENT_BUILDERS:
        raise KeyError(f"未定義の衣服IDです: {garment_id} (選択肢: {list(GARMENT_BUILDERS)})")
    garment_name, builder_fn = GARMENT_BUILDERS[garment_id]
    rec = WorkflowRecorder(
        garment_id=garment_id,
        garment_name=garment_name,
        output_dir=Path(output_dir),
        bones=bones,
        collider_tris=collider_tris,
        render_images=render_images,
    )
    summary = builder_fn(
        rec,
        bones=bones,
        collider_tris=collider_tris,
        sim_frames=sim_frames,
        quad_size=quad_size,
        edge_length_cm=edge_length_cm,
    )
    return rec.build_result(summary=summary)
