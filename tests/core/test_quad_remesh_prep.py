# -*- coding: utf-8 -*-
"""Quadリメッシュ拡張コア・前処理・縫合結合の統合テスト (Blender不要)"""

import math
import os
import sys
import unittest

import numpy as np

# パス設定
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
PYTHON_DIR = os.path.join(ROOT_DIR, "python")
if PYTHON_DIR not in sys.path:
    sys.path.insert(0, PYTHON_DIR)

import taremin_cloth_core as core
from taremin_cloth.utils.mesh_extract import extract_sewing_topology
from taremin_cloth.utils.quad_remesh_prep import (
    ElasticGroupTransferSpec,
    compute_residual_elastic_scale,
    merge_island_outputs,
    prepare_quad_remesh_islands,
    remap_elastic_groups_to_quad_mesh,
)


def _make_grid_panel(
    *,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z: float,
    nx: int,
    ny: int,
    uv_x0: float,
    uv_x1: float,
    uv_y0: float,
    uv_y1: float,
):
    pos = []
    uv = []
    for j in range(ny + 1):
        ty = j / ny
        for i in range(nx + 1):
            tx = i / nx
            pos.append([x0 + tx * (x1 - x0), y0 + ty * (y1 - y0), z])
            uv.append([uv_x0 + tx * (uv_x1 - uv_x0), uv_y0 + ty * (uv_y1 - uv_y0)])
    tris = []
    stride = nx + 1
    for j in range(ny):
        for i in range(nx):
            v0 = j * stride + i
            v1 = v0 + 1
            v2 = v0 + stride + 1
            v3 = v0 + stride
            tris.append([v0, v1, v2])
            tris.append([v0, v2, v3])
    pos_arr = np.array(pos, dtype=np.float32)
    uv_arr = np.array(uv, dtype=np.float32)
    tri_arr = np.array(tris, dtype=np.uint32)
    tri_uvs = uv_arr[tri_arr]
    return pos_arr, uv_arr, tri_arr, tri_uvs


def _poly_signed_area_2d(pts: np.ndarray) -> float:
    x = pts[:, 0].astype(np.float64)
    y = pts[:, 1].astype(np.float64)
    return float(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


class TestQuadRemeshPrepAndHybrid(unittest.TestCase):
    """前処理・縫合結合・拡張Hybrid充填コアの総合検証"""

    def test_prepare_uv_split_and_multiple_islands(self):
        # 3Dでは一部頂点を共有しているが UV では別アイランドに分かれた2パネル
        pos = np.array(
            [
                [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
                [2.0, 0.0, 0.0], [2.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        )
        tris = np.array([[0, 1, 2], [0, 2, 3], [1, 4, 5], [1, 5, 2]], dtype=np.uint32)
        # アイランドA (left [0.05..0.45]) と アイランドB (right [0.55..0.95])
        tri_uvs = np.array(
            [
                [[0.05, 0.05], [0.45, 0.05], [0.45, 0.95]],
                [[0.05, 0.05], [0.45, 0.95], [0.05, 0.95]],
                [[0.55, 0.05], [0.95, 0.05], [0.95, 0.95]],
                [[0.55, 0.05], [0.95, 0.95], [0.55, 0.95]],
            ],
            dtype=np.float32,
        )
        scene = prepare_quad_remesh_islands(pos, tris, triangle_uvs=tri_uvs)
        self.assertEqual(len(scene.islands), 2)
        for isl in scene.islands:
            self.assertEqual(len(isl.boundary_loop_2d), 4)
            self.assertEqual(len(isl.hole_loops_2d), 0)

    def test_prepare_hole_classification_and_nonmanifold_error(self):
        # 外周 0..3 に 1..2 の穴を持つメッシュ (4x4 のうち中央4マスをくり抜いた形状)
        xs = np.linspace(0.0, 4.0, 5, dtype=np.float32)
        ys = np.linspace(0.0, 4.0, 5, dtype=np.float32)
        pos = []
        uv = []
        for y in ys:
            for x in xs:
                pos.append([x, y, 0.0])
                uv.append([x / 4.0, y / 4.0])
        pos_arr = np.array(pos, dtype=np.float32)
        uv_arr = np.array(uv, dtype=np.float32)
        tris = []
        for j in range(4):
            for i in range(4):
                if 1 <= i <= 2 and 1 <= j <= 2:
                    continue
                v0 = j * 5 + i
                v1 = v0 + 1
                v2 = v0 + 6
                v3 = v0 + 5
                tris.append([v0, v1, v2])
                tris.append([v0, v2, v3])
        tri_arr = np.array(tris, dtype=np.uint32)
        tri_uvs = uv_arr[tri_arr]

        scene = prepare_quad_remesh_islands(pos_arr, tri_arr, triangle_uvs=tri_uvs)
        self.assertEqual(len(scene.islands), 1)
        isl = scene.islands[0]
        self.assertEqual(len(isl.boundary_loop_2d), 16)
        self.assertEqual(len(isl.hole_loops_2d), 1)
        self.assertEqual(len(isl.hole_loops_2d[0]), 8)

        # 非多様体（同じ向きの辺を共有する重複三角形）は ValueError
        bad_tris = np.vstack([tri_arr, tri_arr[:1]])
        bad_uvs = uv_arr[bad_tris]
        with self.assertRaises(ValueError):
            prepare_quad_remesh_islands(pos_arr, bad_tris, triangle_uvs=bad_uvs)

    def test_static_merged_and_pin_interpolation_with_normalized_uv(self):
        # 1m x 1m のパネル2枚（前後の身頃、z=0 と z=0.2）、正規化 UV 空間 [0.02..0.48], [0.52..0.98]
        p1, _, t1, uv1 = _make_grid_panel(
            x0=0.0, x1=1.0, y0=0.0, y1=1.0, z=0.0, nx=8, ny=8,
            uv_x0=0.02, uv_x1=0.48, uv_y0=0.02, uv_y1=0.48,
        )
        p2, _, t2, uv2 = _make_grid_panel(
            x0=0.0, x1=1.0, y0=0.0, y1=1.0, z=0.2, nx=8, ny=8,
            uv_x0=0.52, uv_x1=0.98, uv_y0=0.02, uv_y1=0.48,
        )
        n1 = len(p1)
        pos = np.vstack([p1, p2])
        tris = np.vstack([t1, t2 + np.uint32(n1)])
        tri_uvs = np.concatenate([uv1, uv2], axis=0)
        tri_pieces = np.concatenate([np.zeros(len(t1), dtype=np.int32), np.ones(len(t2), dtype=np.int32)])
        # 左右辺の頂点同士を縫合線 (Loose Edges) で接続
        sewing = []
        for j in range(9):
            left_1 = j * 9
            left_2 = n1 + j * 9
            right_1 = j * 9 + 8
            right_2 = n1 + j * 9 + 8
            sewing.append((left_1, left_2))
            sewing.append((right_1, right_2))

        # 上端 y=1.0 がピン重み 1.0、下端 y=0.0 が 0.0
        pins = pos[:, 1].astype(np.float32)

        scene = prepare_quad_remesh_islands(
            pos,
            tris,
            triangle_uvs=tri_uvs,
            loose_edges=sewing,
            triangle_piece_ids=tri_pieces,
            vertex_pin_weights=pins,
        )
        self.assertEqual(len(scene.islands), 2)

        outs = []
        for isl in scene.islands:
            out = core.remesh_cloth_to_quad_3d_ext(
                sim_positions_3d=isl.positions_3d,
                sim_uvs_2d=isl.uvs_2d,
                sim_triangles=isl.triangles.astype(np.uint32),
                boundary_loop_2d=isl.boundary_loop_2d,
                hole_loops_2d=isl.hole_loops_2d,
                target_quad_size=0.125,  # 1m / 8 = 0.125m -> 構造化 8x8 = 64 Quads になるはず
                boundary_belt_loops=1,
                smoothing_iterations=5,
                keep_structured_when_possible=True,
                target_size_in_3d=True,
            )
            outs.append(out)

        merged = merge_island_outputs(scene, outs, mode="STATIC_MERGED")
        self.assertEqual(len(merged.loose_edges), 0)
        self.assertEqual(len(merged.quads), 128)
        self.assertEqual(len(merged.triangles), 0)

        # 全シームが結合されたため、頂点数が (81 + 81 - 18) = 144 になっていること
        self.assertEqual(len(merged.positions_3d), 144)

        # コーナー UV はアイランド間で混ざっていないこと
        for qi in range(len(merged.quads)):
            isl_id = int(merged.quad_island_ids[qi])
            us = merged.quad_corner_uvs[qi, :, 0]
            if isl_id == 0:
                self.assertTrue(np.all(us <= 0.49))
            else:
                self.assertTrue(np.all(us >= 0.51))

        # ピンウェイト補間が 0..1 で連続保持されていること
        top_mask = merged.positions_3d[:, 1] > 0.99
        bot_mask = merged.positions_3d[:, 1] < 0.01
        self.assertTrue(np.allclose(merged.vertex_pin_weights[top_mask], 1.0, atol=1e-4))
        self.assertTrue(np.allclose(merged.vertex_pin_weights[bot_mask], 0.0, atol=1e-4))

    def test_keep_pattern_rebuilds_waypoint_seams(self):
        p1, _, t1, uv1 = _make_grid_panel(
            x0=0.0, x1=0.5, y0=0.0, y1=0.5, z=0.0, nx=4, ny=4,
            uv_x0=0.0, uv_x1=0.4, uv_y0=0.0, uv_y1=0.4,
        )
        p2, _, t2, uv2 = _make_grid_panel(
            x0=0.0, x1=0.5, y0=0.0, y1=0.5, z=0.4, nx=4, ny=4,
            uv_x0=0.5, uv_x1=0.9, uv_y0=0.0, uv_y1=0.4,
        )
        n1 = len(p1)
        n_mesh = n1 + len(p2)
        # BONE_WRAP 用の中継点 2個を追加
        waypoints = np.array([[0.55, 0.25, 0.13], [0.55, 0.25, 0.27]], dtype=np.float32)
        pos = np.vstack([p1, p2, waypoints])
        tris = np.vstack([t1, t2 + np.uint32(n1)])
        tri_uvs = np.concatenate([uv1, uv2], axis=0)

        # right_1 (row=2 -> v = 2*5 + 4 = 14) <-> wp0 -> wp1 <-> right_2 (n1 + 14)
        loose = [(14, n_mesh), (n_mesh, n_mesh + 1), (n_mesh + 1, n1 + 14)]

        scene = prepare_quad_remesh_islands(
            pos,
            tris,
            triangle_uvs=tri_uvs,
            loose_edges=loose,
        )
        self.assertEqual(len(scene.waypoint_seams), 1)

        outs = [
            core.remesh_cloth_to_quad_3d_ext(
                sim_positions_3d=isl.positions_3d,
                sim_uvs_2d=isl.uvs_2d,
                sim_triangles=isl.triangles.astype(np.uint32),
                boundary_loop_2d=isl.boundary_loop_2d,
                target_quad_size=0.125,
                target_size_in_3d=True,
            )
            for isl in scene.islands
        ]
        merged = merge_island_outputs(scene, outs, mode="KEEP_PATTERN")
        self.assertEqual(len(merged.loose_edges), 3)

        # 再構成された Loose Edge と面が再び WaypointSeam 1本として認識されること
        all_tris = merged.quads[:, :3] if len(merged.quads) > 0 else merged.triangles
        re_simple, re_wp = extract_sewing_topology(
            merged.loose_edges,
            faces_2d=all_tris,
            positions=merged.positions_3d,
        )
        self.assertEqual(len(re_simple), 0)
        self.assertEqual(len(re_wp), 1)
        self.assertEqual(len(re_wp[0].waypoint_indices), 2)

    def test_hybrid_robustness_concave_slit_and_invalid_inputs(self):
        # 1. 空配列・不正入力はパニックせず RuntimeError になること
        pos = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
        uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
        empty_tris = np.zeros((0, 3), dtype=np.uint32)
        bnd = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
        with self.assertRaises(RuntimeError):
            core.remesh_cloth_to_quad_3d(pos, uv, empty_tris, bnd, 0.1, 1, 5)

        # 2. 目標エッジ長相当でサンプルした8方向星型・U字・Tシャツ・円形穴付きで
        #    裏面ゼロ・NaNゼロ・角範囲・高いQuad率を維持すること
        pos, uv, tris, _ = _make_grid_panel(
            x0=0.0, x1=1.0, y0=0.0, y1=1.0, z=0.0, nx=4, ny=4,
            uv_x0=0.0, uv_x1=1.0, uv_y0=0.0, uv_y1=1.0,
        )

        def _resample_loop(raw_pts, step):
            out_pts = []
            m = len(raw_pts)
            for idx in range(m):
                a, b = raw_pts[idx], raw_pts[(idx + 1) % m]
                d = math.hypot(b[0] - a[0], b[1] - a[1])
                cnt = max(1, round(d / step))
                for k in range(cnt):
                    t = k / cnt
                    out_pts.append([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])])
            return np.array(out_pts, dtype=np.float32)

        star_raw = [
            [
                0.5 + (0.42 if k % 2 == 0 else 0.22) * math.cos(2.0 * math.pi * k / 16.0),
                0.5 + (0.42 if k % 2 == 0 else 0.22) * math.sin(2.0 * math.pi * k / 16.0),
            ]
            for k in range(16)
        ]
        star_arr = _resample_loop(star_raw, 0.06)

        u_arr = _resample_loop(
            [[0.1, 0.1], [0.38, 0.1], [0.38, 0.6], [0.62, 0.6], [0.62, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]],
            0.04,
        )

        outer_c = np.array(
            [[0.5 + 0.45 * math.cos(2.0 * math.pi * k / 48.0), 0.5 + 0.45 * math.sin(2.0 * math.pi * k / 48.0)] for k in range(48)],
            dtype=np.float32,
        )
        inner_c = np.array(
            [[0.5 + 0.18 * math.cos(2.0 * math.pi * k / 20.0), 0.5 + 0.18 * math.sin(2.0 * math.pi * k / 20.0)] for k in range(20)],
            dtype=np.float32,
        )

        tshirt_raw = [[0.2, 0.0], [0.8, 0.0], [0.8, 0.45]]
        for k in range(1, 6):
            ang = -math.pi / 2.0 + k * (math.pi / 2.0) / 6.0
            tshirt_raw.append([0.8 + 0.15 * (1.0 - math.cos(ang)), 0.45 + 0.35 * (k / 6.0)])
        tshirt_raw.extend([[0.75, 0.90], [0.65, 0.92]])
        for k in range(1, 7):
            t = k / 7.0
            tshirt_raw.append([0.65 - t * 0.30, 0.92 - 0.12 * math.sin(math.pi * t)])
        tshirt_raw.extend([[0.35, 0.92], [0.25, 0.90]])
        for k in range(1, 6):
            t = k / 6.0
            tshirt_raw.append([0.2 - 0.15 * math.sin(math.pi * t) + 0.05 * (1.0 - t), 0.80 - 0.35 * t])
        tshirt_raw.append([0.2, 0.45])
        tshirt_arr = _resample_loop(tshirt_raw, 0.04)

        cases = [
            ("star", star_arr, None, 0.06, 0.72),
            ("tshirt", tshirt_arr, None, 0.04, 0.90),
            ("u_shape", u_arr, None, 0.04, 0.90),
            ("circular_skirt", outer_c, [inner_c], 0.05, 0.80),
        ]
        for label, bnd_arr, holes, sz, min_ratio in cases:
            out = core.remesh_cloth_to_quad_3d_ext(
                pos,
                uv,
                tris,
                bnd_arr,
                holes,
                target_quad_size=sz,
                boundary_belt_loops=1,
                smoothing_iterations=10,
                keep_structured_when_possible=True,
                target_size_in_3d=False,
            )
            out_uvs = out["uvs_2d"]
            quads = out["quads"]
            out_tris = out["triangles"]

            self.assertTrue(np.all(np.isfinite(out["positions_3d"])), label)
            total_f = len(quads) + len(out_tris)
            self.assertGreater(total_f, 0, label)
            self.assertGreaterEqual(len(quads) / total_f, min_ratio, label)

            for q in quads:
                pts = out_uvs[q]
                self.assertGreater(_poly_signed_area_2d(pts), 0.0, label)
                for k in range(4):
                    v1 = pts[(k - 1) % 4] - pts[k]
                    v2 = pts[(k + 1) % 4] - pts[k]
                    c = np.clip(
                        float(np.dot(v1, v2)) / (float(np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-12),
                        -1.0,
                        1.0,
                    )
                    deg = math.degrees(math.acos(c))
                    self.assertGreaterEqual(deg, 20.0, f"{label} min_ang={deg}")
                    self.assertLessEqual(deg, 160.0, f"{label} max_ang={deg}")
            for t in out_tris:
                pts = out_uvs[t]
                self.assertGreater(_poly_signed_area_2d(pts), 0.0, label)

    def test_qr01_waypoint_simplification_partial_full_and_rotated_fallback(self):
        p1, _, t1, uv1 = _make_grid_panel(
            x0=0.0, x1=0.5, y0=0.0, y1=0.5, z=0.0, nx=4, ny=4,
            uv_x0=0.0, uv_x1=0.4, uv_y0=0.0, uv_y1=0.4,
        )
        p2, _, t2, uv2 = _make_grid_panel(
            x0=0.0, x1=0.5, y0=0.0, y1=0.5, z=0.4, nx=4, ny=4,
            uv_x0=0.5, uv_x1=0.9, uv_y0=0.0, uv_y1=0.4,
        )
        n1 = len(p1)
        n_mesh = n1 + len(p2)
        waypoints = np.array([[0.55, 0.25, 0.13], [0.55, 0.25, 0.27]], dtype=np.float32)
        pos = np.vstack([p1, p2, waypoints])
        tris = np.vstack([t1, t2 + np.uint32(n1)])
        tri_uvs = np.concatenate([uv1, uv2], axis=0)
        loose = [(14, n_mesh), (n_mesh, n_mesh + 1), (n_mesh + 1, n1 + 14)]

        # 1. 部分解放（1個だけ解放済み）-> 残余1個のみの WaypointSeam になること
        rt_partial = [
            (frozenset((n1 + 14, 14)), frozenset((n_mesh, n_mesh + 1)), False, {n_mesh}),
        ]
        scene_partial = prepare_quad_remesh_islands(
            pos, tris, triangle_uvs=tri_uvs, loose_edges=loose,
            waypoint_runtime_states=rt_partial, is_deformed=True,
        )
        self.assertEqual(len(scene_partial.waypoint_seams), 1)
        self.assertEqual(scene_partial.waypoint_seams[0].waypoint_indices, [n_mesh + 1])

        # 2. 全解放（is_fully_closed=True、端点順逆転）-> 直接端ペアへ簡約
        rt_closed = [
            (frozenset((n1 + 14, 14)), frozenset((n_mesh, n_mesh + 1)), True, set()),
        ]
        scene_closed = prepare_quad_remesh_islands(
            pos, tris, triangle_uvs=tri_uvs, loose_edges=loose,
            waypoint_runtime_states=rt_closed, is_deformed=True,
        )
        self.assertEqual(len(scene_closed.waypoint_seams), 0)
        self.assertIn((14, n1 + 14), [(min(a, b), max(a, b)) for a, b in scene_closed.simple_sewing_edges])

        # 3. ランタイム状態無し＋X軸90度回転・横方向へ大きく乖離した落下ウェイポイント -> 幾何フォールバックで簡約
        pos_rot = pos.copy()
        pos_rot[:, [1, 2]] = pos_rot[:, [2, 1]]  # 回転で座標軸入替
        pos_rot[n1 + 14] = pos_rot[14] + np.array([0.05, 0.0, 0.0], dtype=np.float32)
        pos_rot[n_mesh] = pos_rot[14] + np.array([0.5, 0.0, 0.0], dtype=np.float32)
        pos_rot[n_mesh + 1] = pos_rot[14] + np.array([0.6, 0.0, 0.0], dtype=np.float32)
        scene_fb = prepare_quad_remesh_islands(
            pos_rot, tris, triangle_uvs=tri_uvs, loose_edges=loose,
            waypoint_runtime_states=None, is_deformed=True,
        )
        self.assertEqual(len(scene_fb.waypoint_seams), 0)
        self.assertEqual(len(scene_fb.simple_sewing_edges), 1)

    def test_qr02_internal_seam_keep_pattern_and_static_merged_offset(self):
        # 身頃パネル (0..1 x 0..1, 8x8)
        body_p, _, body_t, body_uv = _make_grid_panel(
            x0=0.0, x1=1.0, y0=0.0, y1=1.0, z=0.0, nx=8, ny=8,
            uv_x0=0.02, uv_x1=0.48, uv_y0=0.02, uv_y1=0.98,
        )
        # ポケットパネル (身頃中央 x=0.25..0.75, y=0.50..1.00 の上辺=外周縫合、下辺 y=0.50=身頃内部線縫合)
        # z=+0.0012m 浮かせて配置
        pkt_p, _, pkt_t, pkt_uv = _make_grid_panel(
            x0=0.25, x1=0.75, y0=0.50, y1=1.00, z=0.0012, nx=4, ny=4,
            uv_x0=0.52, uv_x1=0.98, uv_y0=0.02, uv_y1=0.48,
        )
        n_body = len(body_p)
        pos = np.vstack([body_p, pkt_p])
        tris = np.vstack([body_t, pkt_t + np.uint32(n_body)])
        tri_uvs = np.concatenate([body_uv, pkt_uv], axis=0)
        tri_pieces = np.concatenate([np.zeros(len(body_t), dtype=np.int32), np.ones(len(pkt_t), dtype=np.int32)])

        # ポケット下辺 (j=0, i=0..4) <-> 身頃内部線 (j=4, i=2..6)
        # ポケット上辺 (j=4, i=0..4) <-> 身頃上辺外周 (j=8, i=2..6) 混在境界
        loose = []
        for i in range(5):
            loose.append((n_body + i, 4 * 9 + (2 + i)))
            loose.append((n_body + 4 * 5 + i, 8 * 9 + (2 + i)))

        scene = prepare_quad_remesh_islands(
            pos, tris, triangle_uvs=tri_uvs, loose_edges=loose, triangle_piece_ids=tri_pieces,
        )
        self.assertEqual(len(scene.islands), 2)
        body_isl = scene.islands[0]
        self.assertEqual(len(body_isl.internal_orig_vi), 5)
        self.assertEqual(len(body_isl.internal_segments_2d), 4)

        outs = []
        for isl in scene.islands:
            kwargs = {}
            if len(isl.internal_points_2d) > 0:
                kwargs["internal_points_2d"] = isl.internal_points_2d
                kwargs["internal_segments_2d"] = isl.internal_segments_2d
            outs.append(
                core.remesh_cloth_to_quad_3d_ext(
                    sim_positions_3d=isl.positions_3d,
                    sim_uvs_2d=isl.uvs_2d,
                    sim_triangles=isl.triangles.astype(np.uint32),
                    boundary_loop_2d=isl.boundary_loop_2d,
                    hole_loops_2d=isl.hole_loops_2d,
                    target_quad_size=0.125,
                    boundary_belt_loops=1,
                    smoothing_iterations=6,
                    keep_structured_when_possible=True,
                    target_size_in_3d=True,
                    **kwargs,
                )
            )
        self.assertEqual(len(outs[0]["internal_vertex_indices"]), 5)

        # KEEP_PATTERN: 全10本の縫合が1対1の Loose Edge として再構築されること（多対1縮退しない）
        merged_keep = merge_island_outputs(scene, outs, mode="KEEP_PATTERN")
        self.assertEqual(len(merged_keep.loose_edges), 10)
        body_targets = set()
        for a, b in merged_keep.loose_edges:
            if 0 in merged_keep.vertex_island_ids[a]:
                body_targets.add(a)
            if 0 in merged_keep.vertex_island_ids[b]:
                body_targets.add(b)
        self.assertEqual(len(body_targets), 10)

        # STATIC_MERGED: 非多様体エッジなし、ポケット下辺が身頃表面+1.2mm付近にオフセット配置されること
        merged_static = merge_island_outputs(scene, outs, mode="STATIC_MERGED")
        edge_use_count: dict[tuple[int, int], int] = {}
        for q in merged_static.quads:
            for k in range(4):
                a, b = int(q[k]), int(q[(k + 1) % 4])
                key = (min(a, b), max(a, b))
                edge_use_count[key] = edge_use_count.get(key, 0) + 1
        for t in merged_static.triangles:
            for k in range(3):
                a, b = int(t[k]), int(t[(k + 1) % 3])
                key = (min(a, b), max(a, b))
                edge_use_count[key] = edge_use_count.get(key, 0) + 1
        self.assertLessEqual(max(edge_use_count.values()), 2, "非多様体エッジが発生しました")

        # 下辺ポケット頂点（y=0.50, z は 0.0005..0.0015 の外向き法線オフセット）
        for i in range(5):
            c_pv = merged_static.orig_to_compact_bnd[n_body + i]
            z_val = float(merged_static.positions_3d[c_pv, 2])
            self.assertGreaterEqual(z_val, 0.0005 - 1e-5)
            self.assertLessEqual(z_val, 0.0015 + 1e-5)

    def test_qr03_elastic_remapping_and_residual_scale(self):
        # 1. 残余スケール算定ロジックの検証
        eff, adj, fb = compute_residual_elastic_scale(0.80, rest_total_len=1.0, curr_total_len=0.90, is_deformed=True)
        self.assertTrue(adj)
        self.assertFalse(fb)
        self.assertAlmostEqual(eff, 0.80 / 0.90, places=4)

        # 既に目標以上に縮んでいる場合は 1.0 上限へクランプ
        eff_clamp, adj_c, _ = compute_residual_elastic_scale(0.85, rest_total_len=1.0, curr_total_len=0.80, is_deformed=True)
        self.assertTrue(adj_c)
        self.assertAlmostEqual(eff_clamp, 1.0, places=5)

        # 未変形時は元スケール維持
        eff_undef, adj_u, fb_u = compute_residual_elastic_scale(0.85, rest_total_len=1.0, curr_total_len=1.0, is_deformed=False)
        self.assertFalse(adj_u)
        self.assertFalse(fb_u)
        self.assertAlmostEqual(eff_undef, 0.85, places=5)

        # レスト長欠損の変形済みは安全側 1.0
        eff_fb, adj_fb, fb_flag = compute_residual_elastic_scale(0.85, rest_total_len=None, curr_total_len=0.85, is_deformed=True)
        self.assertTrue(adj_fb)
        self.assertTrue(fb_flag)
        self.assertAlmostEqual(eff_fb, 1.0, places=5)

        # 2. 2段階再マッピング（境界厳密写像＋面内部UV照合）
        pos, uv, tris, tri_uvs = _make_grid_panel(
            x0=0.0, x1=1.0, y0=0.0, y1=1.0, z=0.0, nx=4, ny=4,
            uv_x0=0.0, uv_x1=1.0, uv_y0=0.0, uv_y1=1.0,
        )
        scene = prepare_quad_remesh_islands(pos, tris, triangle_uvs=tri_uvs)
        isl = scene.islands[0]
        out = core.remesh_cloth_to_quad_3d_ext(
            sim_positions_3d=isl.positions_3d,
            sim_uvs_2d=isl.uvs_2d,
            sim_triangles=isl.triangles.astype(np.uint32),
            boundary_loop_2d=isl.boundary_loop_2d,
            target_quad_size=0.25,
            target_size_in_3d=True,
        )
        merged = merge_island_outputs(scene, [out], mode="STATIC_MERGED")

        mesh_edge_pairs: dict[tuple[int, int], int] = {}
        e_counter = 0
        for q in merged.quads:
            for k in range(4):
                a, b = int(q[k]), int(q[(k + 1) % 4])
                key = (min(a, b), max(a, b))
                if key not in mesh_edge_pairs:
                    mesh_edge_pairs[key] = e_counter
                    e_counter += 1

        # 下辺境界エッジ (0..4) + 内部水平エッジ (row=2: 10..14)
        orig_pairs = [(0, 1), (1, 2), (2, 3), (3, 4), (10, 11), (11, 12)]
        orig_uvs = [(0, uv[u], uv[v]) for u, v in orig_pairs]
        spec = ElasticGroupTransferSpec(
            name="Band",
            scale=0.80,
            stiffness_multiplier=1.0,
            shrink_rate=0.1,
            wait_sewing_closure=0.85,
            pattern_source_id="elastic:test",
            enabled=True,
            color=(0.2, 0.7, 1.0, 1.0),
            orig_edge_pairs=orig_pairs,
            orig_edge_uvs=orig_uvs,
            orig_curr_total_len=1.35,
            orig_rest_total_len=1.50,
        )
        remapped = remap_elastic_groups_to_quad_mesh(
            merged, specs=[spec], mesh_edge_pairs=mesh_edge_pairs, is_deformed=True,
        )
        self.assertEqual(len(remapped), 1)
        self.assertEqual(len(remapped[0].edge_indices), 6)
        self.assertAlmostEqual(remapped[0].effective_scale, (1.50 * 0.80) / 1.35, places=4)

    def test_merge_drops_duplicate_sliver_pair_and_isolated_tip_vertex(self):
        from collections import Counter
        from taremin_cloth.utils.quad_remesh_prep import PreparedQuadIsland, PreparedQuadScene

        # ダーツV字縫合で2枚のスリバー三角形が同一頂点集合の表裏ペアへ潰れる最小ケース
        pos = np.array(
            [
                [-1.0, 0.0, 0.0],  # 0: 左外
                [-1.0, 1.0, 0.0],  # 1: 左奥
                [-0.01, 0.0, 0.0], # 2: ダーツ右縁 (orig=20)
                [0.01, 0.0, 0.0],  # 3: ダーツ左縁 (orig=30) -> (20, 30) 縫合で統合
                [0.0, 1.0, 0.0],   # 4: 共有中軸 (orig=40)
                [0.0, -0.02, 0.0], # 5: ダーツ先端 (orig=50, 孤立する)
                [1.0, 1.0, 0.0],   # 6: 右奥
                [1.0, 0.0, 0.0],   # 7: 右外
            ],
            dtype=np.float32,
        )
        uvs = pos[:, :2].copy()
        isl = PreparedQuadIsland(
            island_id=0,
            positions_3d=pos,
            uvs_2d=uvs,
            triangles=np.zeros((0, 3), dtype=np.uint32),
            boundary_loop_2d=uvs[[0, 1, 4, 2, 5, 3, 6, 7]],
            hole_loops_2d=[],
            outer_orig_vi=[0, 1, 40, 20, 50, 30, 6, 7],
            hole_orig_vis=[],
            local_to_orig_vi=np.array([0, 1, 20, 30, 40, 50, 6, 7], dtype=np.int32),
            local_to_global_uv_vi=np.arange(8, dtype=np.int32),
            dominant_material_index=0,
            dominant_piece_index=0,
            dominant_cloth_layer=0,
            orig_pin_weights=None,
        )
        scene = PreparedQuadScene(
            islands=[isl],
            simple_sewing_edges=[(20, 30)],
            waypoint_seams=[],
            orig_positions_3d=pos.copy(),
        )
        # Edge (v23, 4) を Quad0, Quad1, Tri0, Tri1 の4面が共有する非多様体構造
        out = {
            "positions_3d": pos,
            "uvs_2d": uvs,
            "quads": np.array([[0, 1, 4, 2], [4, 6, 7, 3]], dtype=np.uint32),
            "triangles": np.array([[2, 5, 4], [5, 3, 4]], dtype=np.uint32),
            "boundary_vertex_indices": np.array([0, 1, 4, 2, 5, 3, 6, 7], dtype=np.uint32),
        }
        merged = merge_island_outputs(scene, [out], mode="STATIC_MERGED")

        self.assertEqual(len(merged.quads), 2)
        self.assertEqual(len(merged.triangles), 0)
        # 先端頂点5（orig=50）は孤立頂点として除外されるため残存頂点は6個
        self.assertEqual(len(merged.positions_3d), 6)
        self.assertNotIn(50, merged.orig_to_compact_bnd)
        self.assertIn(40, merged.orig_to_compact_bnd)

        edge_counts = Counter()
        for q in merged.quads:
            for k in range(4):
                a, b = int(q[k]), int(q[(k + 1) % 4])
                edge_counts[(min(a, b), max(a, b))] += 1
        self.assertTrue(all(c <= 2 for c in edge_counts.values()))

    def test_clear_collider_cache_for_sim_isolates_target_sim(self):
        import tests  # noqa: F401 -- standalone環境向けbpyモック初期化
        from taremin_cloth.engine import collider

        sim_a = object()
        sim_b = object()
        id_a, id_b = id(sim_a), id(sim_b)
        try:
            collider._collider_cache[id_a] = ("col_a",)
            collider._collider_cache[id_b] = ("col_b",)
            collider._bone_sdf_cache[id_a] = ("sdf_a",)
            collider._bone_sdf_cache[id_b] = ("sdf_b",)
            collider._bone_sdf_signatures[id_a] = ("sig_a",)
            collider._bone_sdf_signatures[id_b] = ("sig_b",)
            collider._last_sync_info[id_a] = {"sdf_source": "baked"}
            collider._last_sync_info[id_b] = {"sdf_source": "none"}
            collider._bone_sdf_multi_warned.add((id_a, "Body", "BONE_SDF"))
            collider._bone_sdf_multi_warned.add((id_b, "Body", "BONE_SDF"))

            collider.clear_collider_cache_for_sim(sim_a)

            self.assertNotIn(id_a, collider._collider_cache)
            self.assertNotIn(id_a, collider._bone_sdf_cache)
            self.assertNotIn(id_a, collider._bone_sdf_signatures)
            self.assertNotIn(id_a, collider._last_sync_info)
            self.assertNotIn((id_a, "Body", "BONE_SDF"), collider._bone_sdf_multi_warned)

            self.assertIn(id_b, collider._collider_cache)
            self.assertIn(id_b, collider._bone_sdf_cache)
            self.assertIn(id_b, collider._bone_sdf_signatures)
            self.assertIn(id_b, collider._last_sync_info)
            self.assertIn((id_b, "Body", "BONE_SDF"), collider._bone_sdf_multi_warned)
        finally:
            collider.clear_collider_cache()

    def test_remap_elastic_groups_handles_none_uv_entries_without_index_shift(self):
        pos, uv, tris, tri_uvs = _make_grid_panel(
            x0=0.0, x1=1.0, y0=0.0, y1=1.0, z=0.0, nx=4, ny=4,
            uv_x0=0.0, uv_x1=1.0, uv_y0=0.0, uv_y1=1.0,
        )
        scene = prepare_quad_remesh_islands(pos, tris, triangle_uvs=tri_uvs)
        isl = scene.islands[0]
        out = core.remesh_cloth_to_quad_3d_ext(
            sim_positions_3d=isl.positions_3d,
            sim_uvs_2d=isl.uvs_2d,
            sim_triangles=isl.triangles.astype(np.uint32),
            boundary_loop_2d=isl.boundary_loop_2d,
            target_quad_size=0.25,
            target_size_in_3d=True,
        )
        merged = merge_island_outputs(scene, [out], mode="STATIC_MERGED")

        mesh_edge_pairs: dict[tuple[int, int], int] = {}
        e_counter = 0
        for q in merged.quads:
            for k in range(4):
                a, b = int(q[k]), int(q[(k + 1) % 4])
                key = (min(a, b), max(a, b))
                if key not in mesh_edge_pairs:
                    mesh_edge_pairs[key] = e_counter
                    e_counter += 1

        # 先頭(0,1)の後・末尾(10,11),(11,12)の前に None エントリを挟んでもインデックスがズレないこと
        orig_pairs = [(0, 1), (999, 998), (10, 11), (11, 12)]
        orig_uvs = [(0, uv[0], uv[1]), None, (0, uv[10], uv[11]), (0, uv[11], uv[12])]
        spec = ElasticGroupTransferSpec(
            name="BandWithGap",
            scale=0.80,
            stiffness_multiplier=1.0,
            shrink_rate=0.1,
            wait_sewing_closure=0.85,
            pattern_source_id="elastic:gap",
            enabled=True,
            color=(0.2, 0.7, 1.0, 1.0),
            orig_edge_pairs=orig_pairs,
            orig_edge_uvs=orig_uvs,
            orig_curr_total_len=1.0,
            orig_rest_total_len=1.0,
        )
        remapped = remap_elastic_groups_to_quad_mesh(
            merged, specs=[spec], mesh_edge_pairs=mesh_edge_pairs, is_deformed=False,
        )
        self.assertEqual(len(remapped), 1)
        self.assertEqual(len(remapped[0].edge_indices), 3)

    def test_merge_preserves_same_orientation_duplicate_and_drops_nonmanifold_sliver_pair(self):
        from taremin_cloth.utils.quad_remesh_prep import PreparedQuadIsland, PreparedQuadScene

        pos = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        )
        uvs = pos[:, :2].copy()
        isl = PreparedQuadIsland(
            island_id=0,
            positions_3d=pos,
            uvs_2d=uvs,
            triangles=np.zeros((0, 3), dtype=np.uint32),
            boundary_loop_2d=uvs,
            hole_loops_2d=[],
            outer_orig_vi=[0, 1, 2, 3],
            hole_orig_vis=[],
            local_to_orig_vi=np.array([0, 1, 2, 3], dtype=np.int32),
            local_to_global_uv_vi=np.arange(4, dtype=np.int32),
        )
        scene = PreparedQuadScene(
            islands=[isl],
            simple_sewing_edges=[],
            waypoint_seams=[],
            orig_positions_3d=pos.copy(),
        )
        # 同一向きの重複三角形 [0, 1, 2] は1枚残り、穴にならず2枚が出力されること
        out = {
            "positions_3d": pos,
            "uvs_2d": uvs,
            "quads": np.zeros((0, 4), dtype=np.uint32),
            "triangles": np.array([[0, 1, 2], [0, 1, 2], [0, 2, 3]], dtype=np.uint32),
            "boundary_vertex_indices": np.array([0, 1, 2, 3], dtype=np.uint32),
        }
        merged = merge_island_outputs(scene, [out], mode="STATIC_MERGED")
        self.assertEqual(len(merged.triangles), 2)

    def test_prepare_triangle_use_smooth_isolates_across_uv_seam(self):
        # 左(x=0..1, smooth=True) と 右(x=1..2, smooth=False) が 3D 共有辺 x=1 を持ちつつ UV シーム分離
        pos = np.array(
            [
                [0.0, 0.0, 0.0],  # 0
                [1.0, 0.0, 0.0],  # 1 (shared)
                [1.0, 1.0, 0.0],  # 2 (shared)
                [0.0, 1.0, 0.0],  # 3
                [2.0, 0.0, 0.0],  # 4
                [2.0, 1.0, 0.0],  # 5
            ],
            dtype=np.float32,
        )
        tris = np.array([[0, 1, 2], [0, 2, 3], [1, 4, 5], [1, 5, 2]], dtype=np.uint32)
        tri_uvs = np.array(
            [
                [[0.0, 0.0], [0.4, 0.0], [0.4, 1.0]],
                [[0.0, 0.0], [0.4, 1.0], [0.0, 1.0]],
                [[0.6, 0.0], [1.0, 0.0], [1.0, 1.0]],
                [[0.6, 0.0], [1.0, 1.0], [0.6, 1.0]],
            ],
            dtype=np.float32,
        )
        tri_smooth = np.array([True, True, False, False], dtype=bool)
        scene = prepare_quad_remesh_islands(
            pos, tris, triangle_uvs=tri_uvs, triangle_use_smooth=tri_smooth,
        )
        self.assertEqual(len(scene.islands), 2)
        by_x = sorted(scene.islands, key=lambda isl: float(np.mean(isl.positions_3d[:, 0])))
        self.assertTrue(by_x[0].dominant_use_smooth)
        self.assertFalse(by_x[1].dominant_use_smooth)


if __name__ == "__main__":
    unittest.main()
