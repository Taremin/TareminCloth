# -*- coding: utf-8 -*-
"""Phase 4 Step 4.1: 3D配置プリセットおよび計算の単体テスト."""

import math
import unittest

from taremin_cloth.pattern.document import Document, Node, Path, PathRole, Piece, Placement
from taremin_cloth.pattern.editor import EditorController, EditorEvent
from taremin_cloth.pattern.placement import (
    compute_bone_aligned_frame,
    compute_tubular_waypoints_for_pair,
    estimate_body_reference_pure,
    flip_bone_name_left_right,
    get_quick_placement_transform,
    project_2d_points_to_bone_plane,
)


class TestPatternPlacement(unittest.TestCase):
    """3D配置プリセットと素体参照推定のテストケース."""

    def test_estimate_body_reference_pure(self) -> None:
        """素体寸法の計算が標準身長に対して妥当な値を返す."""
        ref = estimate_body_reference_pure(body_height=1.7)
        self.assertAlmostEqual(ref["chest_z"], 1.7 * 0.70)
        self.assertAlmostEqual(ref["arm_z"], 1.7 * 0.72)
        self.assertAlmostEqual(ref["waist_z"], 1.7 * 0.50)
        self.assertGreater(ref["thickness_y"], 0.10)

    def test_quick_placement_presets(self) -> None:
        """各プリセットが幾何学的に正しい位置と回転角を返す."""
        ref = estimate_body_reference_pure(body_height=1.7)

        # 前身頃: Yがマイナス (手前), X=0, Z=胸の高さ, XZ直立基準のためX軸回転は0
        off_cf, rot_cf = get_quick_placement_transform("CHEST_FRONT", ref=ref)
        self.assertEqual(off_cf[0], 0.0)
        self.assertLess(off_cf[1], 0.0)
        self.assertAlmostEqual(off_cf[2], ref["chest_z"])
        self.assertAlmostEqual(rot_cf[0], 0.0)

        # 後身頃: Yがプラス (奥), X=0, Z=胸の高さ, Z軸180度反転
        off_bk, rot_bk = get_quick_placement_transform("BACK", ref=ref)
        self.assertEqual(off_bk[0], 0.0)
        self.assertGreater(off_bk[1], 0.0)
        self.assertAlmostEqual(off_bk[2], ref["chest_z"])
        self.assertAlmostEqual(rot_bk[2], math.pi)

        # 左袖: Xがマイナス, Z軸-90度
        off_la, rot_la = get_quick_placement_transform("ARM_LEFT", ref=ref)
        self.assertLess(off_la[0], 0.0)
        self.assertAlmostEqual(rot_la[2], -math.pi * 0.5)

        # 右袖: Xがプラス, Z軸+90度
        off_ra, rot_ra = get_quick_placement_transform("ARM_RIGHT", ref=ref)
        self.assertGreater(off_ra[0], 0.0)
        self.assertAlmostEqual(rot_ra[2], math.pi * 0.5)

    def test_flip_bone_name_left_right(self) -> None:
        """左右ボーン名の各種表記パターン反転テスト."""
        self.assertEqual(flip_bone_name_left_right("UpperArm.L"), "UpperArm.R")
        self.assertEqual(flip_bone_name_left_right("UpperArm.R"), "UpperArm.L")
        self.assertEqual(flip_bone_name_left_right("ForeArm_L"), "ForeArm_R")
        self.assertEqual(flip_bone_name_left_right("ForeArm_R"), "ForeArm_L")
        self.assertEqual(flip_bone_name_left_right("HandLeft"), "HandRight")
        self.assertEqual(flip_bone_name_left_right("HandRight"), "HandLeft")
        self.assertEqual(flip_bone_name_left_right("leg_left"), "leg_right")
        self.assertEqual(flip_bone_name_left_right("leg_right"), "leg_left")
        self.assertEqual(flip_bone_name_left_right("Spine"), "Spine")
        self.assertEqual(flip_bone_name_left_right(""), "")

    def test_compute_bone_aligned_frame_vertical(self) -> None:
        """垂直ボーン（胴体・背骨など）に対する正面配置フレーム計算テスト."""
        head = (0.0, 0.0, 1.0)
        tail = (0.0, 0.0, 1.6)

        plane_center, ex, normal, ez, axis_origin = compute_bone_aligned_frame(
            head,
            tail,
            bone_t=0.5,
            bone_angle_deg=0.0,
            surface_offset=0.10,
        )

        # 軸中心点: Z = 1.3
        self.assertAlmostEqual(axis_origin[2], 1.3, places=4)
        self.assertAlmostEqual(axis_origin[0], 0.0, places=4)
        self.assertAlmostEqual(axis_origin[1], 0.0, places=4)

        # 正面角度 (0度) の法線は Blender正面 (-Y方向)
        self.assertAlmostEqual(normal[0], 0.0, places=3)
        self.assertAlmostEqual(normal[1], -1.0, places=3)
        self.assertAlmostEqual(normal[2], 0.0, places=3)

        # 平面中心は Y = -0.10, Z = 1.3
        self.assertAlmostEqual(plane_center[1], -0.10, places=3)
        self.assertAlmostEqual(plane_center[2], 1.3, places=3)

        # ez はワールド +Z
        self.assertGreater(ez[2], 0.99)

        # ex はワールド +X (右方向)
        self.assertAlmostEqual(ex[0], 1.0, places=3)

    def test_compute_bone_aligned_frame_inverted_bone(self) -> None:
        """下向きボーン（腕・脚など、head Z > tail Z）でも縦軸 ez が上向きに補正されることの検証."""
        head = (0.3, 0.0, 1.4)
        tail = (0.3, 0.0, 1.0)  # 下向き

        plane_center, ex, normal, ez, axis_origin = compute_bone_aligned_frame(
            head,
            tail,
            bone_t=0.5,
            bone_angle_deg=0.0,
            surface_offset=0.08,
        )

        # ez は必ずワールド +Z 側を向く（型紙の上下逆転を防止）
        self.assertGreater(ez[2], 0.99)

    def test_compute_bone_aligned_frame_rotation(self) -> None:
        """ロール角度 (bone_angle_deg) による法線ベクトルの回転検証."""
        head = (0.0, 0.0, 0.0)
        tail = (0.0, 0.0, 1.0)

        # 90度回転 (右側面向き)
        _, _, normal_90, _, _ = compute_bone_aligned_frame(
            head,
            tail,
            bone_angle_deg=90.0,
            surface_offset=0.10,
        )
        self.assertAlmostEqual(normal_90[0], 1.0, places=3)
        self.assertAlmostEqual(normal_90[1], 0.0, places=3)

        # 180度回転 (背面向き: +Y方向)
        _, _, normal_180, _, _ = compute_bone_aligned_frame(
            head,
            tail,
            bone_angle_deg=180.0,
            surface_offset=0.10,
        )
        self.assertAlmostEqual(normal_180[0], 0.0, places=3)
        self.assertAlmostEqual(normal_180[1], 1.0, places=3)

    def test_symmetric_duplicate_bone_placement(self) -> None:
        """Shift+U（対称複製）実行時にボーン名が反転し、角度が符号反転されることの検証."""
        doc = Document.new()
        p_id = "piece_left"
        path_id = "path_outer"

        nodes = [
            Node(id="n0", position=(0.0, 0.0)),
            Node(id="n1", position=(0.2, 0.0)),
            Node(id="n2", position=(0.2, 0.3)),
            Node(id="n3", position=(0.0, 0.3)),
        ]
        piece = Piece(
            id=p_id,
            name="Sleeve_L",
            paths={path_id: Path(id=path_id, role=PathRole.OUTER, nodes=nodes, closed=True)},
            outer_path_id=path_id,
        )
        doc.pieces[p_id] = piece
        doc.placements[p_id] = Placement(
            piece_id=p_id,
            target_bone="UpperArm.L",
            bone_t=0.4,
            bone_angle_deg=45.0,
            surface_offset=0.06,
            pattern_up_angle_deg=30.0,
        )

        ctrl = EditorController(doc=doc)
        ctrl.selection.select_piece(p_id)

        # Shift+U のシミュレーション
        u_event = EditorEvent(
            screen_pos=(0, 0),
            is_press=True,
            is_release=False,
            is_move=False,
            button="",
            shift=True,
            ctrl=False,
            alt=False,
            key="U",
        )
        handled = ctrl.handle_event(u_event)
        self.assertTrue(handled)

        # 複製ピースの存在確認
        self.assertEqual(len(ctrl.doc.pieces), 2)
        sym_p = next((p for pid, p in ctrl.doc.pieces.items() if pid != p_id), None)
        self.assertIsNotNone(sym_p)
        self.assertEqual(sym_p.name, "Sleeve_R")

        # 複製ピースの Placement 検証
        sym_pl = ctrl.doc.placements.get(sym_p.id)
        self.assertIsNotNone(sym_pl)
        self.assertEqual(sym_pl.target_bone, "UpperArm.R")
        self.assertAlmostEqual(sym_pl.bone_t, 0.4)
        self.assertAlmostEqual(sym_pl.bone_angle_deg, -45.0)
        self.assertAlmostEqual(sym_pl.surface_offset, 0.06)
        self.assertAlmostEqual(sym_pl.pattern_up_angle_deg, -30.0)

    def test_project_2d_points_and_tubular_waypoints(self) -> None:
        """2D頂点列のボーン追従3D投影および筒モード裏側中継点算出の単体テスト."""
        head = (0.0, 0.0, 1.0)
        tail = (0.0, 0.0, 1.6)
        pts_2d = [(0.0, 0.0), (0.2, 0.0), (0.2, 0.4), (0.0, 0.4)]

        world_3d = project_2d_points_to_bone_plane(
            pts_2d,
            head_3d=head,
            tail_3d=tail,
            bone_t=0.5,
            bone_angle_deg=0.0,
            surface_offset=0.10,
        )
        self.assertEqual(world_3d.shape, (4, 3))
        # 全頂点が Y = -0.10 平面上に配置され、重心が Z = 1.3 になること
        for p in world_3d:
            self.assertAlmostEqual(float(p[1]), -0.10, places=4)
        self.assertAlmostEqual(float(world_3d[:, 2].mean()), 1.3, places=4)

        # 左右両端の頂点から裏側 (+Y側) の迂回中継点 (wp1, wp2) を算出
        wp1, wp2 = compute_tubular_waypoints_for_pair(
            world_3d[0],
            world_3d[1],
            head_3d=head,
            tail_3d=tail,
            bone_t=0.5,
            bone_angle_deg=0.0,
            surface_offset=0.10,
        )
        # ボーン裏側 (+Y > 0) に配置され、X符号が va -> wp1 -> wp2 -> vb で交差しないこと
        self.assertGreater(float(wp1[1]), 0.0)
        self.assertGreater(float(wp2[1]), 0.0)
        self.assertLess(float(wp1[0]), 0.0)
        self.assertGreater(float(wp2[0]), 0.0)

    def test_project_2d_points_pattern_up_rotation(self) -> None:
        """pattern_up_angle_deg による2D面内回転が法線裏返りなくボーン軸沿いに投影されること."""
        from taremin_cloth.pattern.placement import compute_bone_placement_transform
        import numpy as np

        head = (0.0, 0.0, 1.0)
        tail = (0.0, 0.0, 2.0)
        # 横長矩形 (幅 0.6 x 高さ 0.2)
        pts_2d = [(0.0, 0.0), (0.6, 0.0), (0.6, 0.2), (0.0, 0.2)]

        # +90°回転: 2Dの +X端 (インデックス1, 2) がボーン上方向 (+Z) に配置され、
        # 高さ方向 (Z幅=0.6) と周方向幅 (X幅=0.2) になること
        w90 = project_2d_points_to_bone_plane(
            pts_2d,
            head_3d=head,
            tail_3d=tail,
            bone_t=0.5,
            bone_angle_deg=0.0,
            surface_offset=0.10,
            pattern_up_angle_deg=90.0,
        )
        self.assertAlmostEqual(float(w90[1][2]), 1.5 + 0.3, places=4)
        self.assertAlmostEqual(float(w90[2][2]), 1.5 + 0.3, places=4)
        self.assertAlmostEqual(float(w90[0][2]), 1.5 - 0.3, places=4)
        self.assertAlmostEqual(float(w90[1][0] - w90[2][0]), 0.2, places=4)

        # 表裏法線 ((v1-v0) x (v3-v0)) が角度を変えても常に正面 (-Y) を向き裏返らないこと
        for ang in (0.0, 90.0, -90.0, 180.0, 45.0):
            w_ang = project_2d_points_to_bone_plane(
                pts_2d,
                head_3d=head,
                tail_3d=tail,
                bone_t=0.5,
                bone_angle_deg=0.0,
                surface_offset=0.10,
                pattern_up_angle_deg=ang,
            )
            normal_face = np.cross(w_ang[1] - w_ang[0], w_ang[3] - w_ang[0])
            self.assertLess(float(normal_face[1]), 0.0, f"angle={ang} で面が裏返りました")

            # compute_bone_placement_transform との一致確認
            off, eul = compute_bone_placement_transform(
                head,
                tail,
                bone_t=0.5,
                bone_angle_deg=0.0,
                surface_offset=0.10,
                pattern_up_angle_deg=ang,
            )
            from taremin_cloth.pattern.build_types import _euler_to_rotation_matrix
            R = _euler_to_rotation_matrix(eul)
            c2d = np.mean(pts_2d, axis=0)
            local_3d = np.array([[p[0] - c2d[0], 0.0, p[1] - c2d[1]] for p in pts_2d], dtype=np.float32)
            via_xform = (local_3d @ R.T) + np.array(off, dtype=np.float32)
            np.testing.assert_allclose(via_xform, w_ang, atol=1e-4)

        # 横長回転済み矩形の上辺/下辺ペア (w90[0], w90[3]) に迂回点がボーン裏側 (+Y) にできること
        wp1, wp2 = compute_tubular_waypoints_for_pair(
            w90[0],
            w90[3],
            head_3d=head,
            tail_3d=tail,
            bone_t=0.5,
            bone_angle_deg=0.0,
            surface_offset=0.10,
        )
        self.assertGreater(float(wp1[1]), 0.0)
        self.assertGreater(float(wp2[1]), 0.0)

    def test_serialization_and_legacy_is_tubular_ignored(self) -> None:
        """pattern_up_angle_deg と Seam.routing の往復シリアライズ、および旧 is_tubular 無視の検証."""
        from taremin_cloth.pattern.document import Seam, EdgeRange, SeamRouting

        doc = Document.new()
        p = doc.add_rectangle_piece((0.0, 0.0), (0.3, 0.2), name="Sleeve")
        doc.placements[p.id] = Placement(
            piece_id=p.id,
            target_bone="Arm",
            pattern_up_angle_deg=-90.0,
        )
        nodes = p.get_outer_path().nodes
        seam = Seam(
            id="s_wrap",
            a=EdgeRange(piece_id=p.id, path_id=p.outer_path_id, start_node_id=nodes[0].id, end_node_id=nodes[1].id),
            b=EdgeRange(piece_id=p.id, path_id=p.outer_path_id, start_node_id=nodes[2].id, end_node_id=nodes[3].id),
            routing=SeamRouting.BONE_WRAP,
        )
        doc.seams[seam.id] = seam

        raw = doc.to_dict()
        self.assertNotIn("is_tubular", raw["placements"][p.id])
        self.assertEqual(raw["seams"][seam.id]["routing"], "BONE_WRAP")
        self.assertAlmostEqual(raw["placements"][p.id]["pattern_up_angle_deg"], -90.0)

        restored = Document.from_dict(raw)
        self.assertAlmostEqual(restored.placements[p.id].pattern_up_angle_deg, -90.0)
        self.assertEqual(restored.seams[seam.id].routing, SeamRouting.BONE_WRAP)

        # 旧データ (is_tubular: True あり、routing なし) はマイグレーションせず安全に無視されること
        legacy = doc.to_dict()
        legacy["placements"][p.id]["is_tubular"] = True
        legacy["placements"][p.id].pop("pattern_up_angle_deg", None)
        legacy["seams"][seam.id].pop("routing", None)
        restored_legacy = Document.from_dict(legacy)
        self.assertAlmostEqual(restored_legacy.placements[p.id].pattern_up_angle_deg, 0.0)
        self.assertEqual(restored_legacy.seams[seam.id].routing, SeamRouting.DIRECT)

    def test_bone_tilt_deg_frame_serialization_and_build_sync(self) -> None:
        """Placement.bone_tilt_deg の基底回転・ミラー複製・後方互換シリアライズ・ビルド/HUD同期を検証."""
        import numpy as np
        from taremin_cloth.pattern.build_types import build_garment_mesh_geometry
        from taremin_cloth.pattern.editor import EditorController, EditorEvent
        from taremin_cloth.pattern.layout import compute_hud_layout
        from taremin_cloth.pattern.placement import (
            compute_bone_aligned_frame,
            compute_bone_placement_transform,
            project_2d_points_to_bone_plane,
            project_piece_world2d_to_3d,
        )
        from taremin_cloth.pattern.session import BoneInfo3D

        head = (0.0, 0.0, 1.0)
        tail = (0.0, 0.0, 1.4)
        _, ex0, n0, ez0, _ = compute_bone_aligned_frame(head, tail, bone_tilt_deg=0.0)
        _, ex_t, n_t, ez_t, _ = compute_bone_aligned_frame(head, tail, bone_tilt_deg=30.0)
        np.testing.assert_allclose(ex_t, ex0, atol=1e-6)
        self.assertAlmostEqual(float(np.dot(n_t, n0)), math.cos(math.radians(30.0)), places=5)
        self.assertAlmostEqual(float(np.dot(n_t, ez0)), math.sin(math.radians(30.0)), places=5)
        np.testing.assert_allclose(np.cross(ez_t, n_t), ex_t, atol=1e-6)

        doc = Document.new()
        p = doc.add_rectangle_piece((0.0, 0.0), (0.2, 0.2), name="Hood")
        pl = Placement(
            piece_id=p.id,
            target_bone="Neck",
            bone_t=0.5,
            bone_angle_deg=15.0,
            surface_offset=0.10,
            pattern_up_angle_deg=10.0,
            bone_tilt_deg=25.0,
        )
        doc.placements[p.id] = pl

        # 左右ミラー複製でも bone_tilt_deg の符号・値は保存される
        pl_mir = pl.copy_for_piece("p_r", mirror_horizontal=True)
        self.assertAlmostEqual(pl_mir.bone_tilt_deg, 25.0)

        # JSON往復＋旧JSON省略時は 0.0
        raw = doc.to_dict()
        self.assertAlmostEqual(raw["placements"][p.id]["bone_tilt_deg"], 25.0)
        restored = Document.from_dict(raw)
        self.assertAlmostEqual(restored.placements[p.id].bone_tilt_deg, 25.0)
        raw_legacy = doc.to_dict()
        raw_legacy["placements"][p.id].pop("bone_tilt_deg", None)
        self.assertAlmostEqual(Document.from_dict(raw_legacy).placements[p.id].bone_tilt_deg, 0.0)

        # project_2d_points_to_bone_plane / project_piece_world2d_to_3d / compute_bone_placement_transform の一致確認
        bones = {"Neck": BoneInfo3D(name="Neck", head_3d=head, tail_3d=tail)}
        pt_w2d = (0.15, 0.08)
        projected_single = project_piece_world2d_to_3d(doc, p.id, world_pt_2d=pt_w2d, bones=bones)
        off, eul = compute_bone_placement_transform(
            head, tail,
            bone_t=pl.bone_t,
            bone_angle_deg=pl.bone_angle_deg,
            surface_offset=pl.surface_offset,
            pattern_up_angle_deg=pl.pattern_up_angle_deg,
            bone_tilt_deg=pl.bone_tilt_deg,
        )
        from taremin_cloth.pattern.placement import compute_piece_outline_centroid_2d
        from taremin_cloth.pattern.build_types import _euler_to_rotation_matrix
        c2d = compute_piece_outline_centroid_2d(p)
        R = _euler_to_rotation_matrix(eul)
        via_xform = (R @ np.array([pt_w2d[0] - c2d[0], 0.0, pt_w2d[1] - c2d[1]], dtype=np.float32)) + np.array(off, dtype=np.float32)
        np.testing.assert_allclose(np.array(projected_single, dtype=np.float32), via_xform, atol=1e-4)

        geom = build_garment_mesh_geometry(doc, bones=bones)
        self.assertGreater(len(geom.vertices_3d), 0)

        # bone_tilt_deg=0.0 のときと 3D ビルド配置が明確に 25 度回転変化すること（面積加重面法線と重心で検証）
        doc_zero = Document.from_dict(doc.to_dict())
        doc_zero.placements[p.id].bone_tilt_deg = 0.0
        geom_zero = build_garment_mesh_geometry(doc_zero, bones=bones)
        v_tilt = np.asarray(geom.vertices_3d, dtype=np.float64)
        v_zero = np.asarray(geom_zero.vertices_3d, dtype=np.float64)
        f_tilt = np.asarray(geom.faces, dtype=np.int64)
        f_zero = np.asarray(geom_zero.faces, dtype=np.int64)

        def _mean_face_normal(v_arr: np.ndarray, f_arr: np.ndarray) -> np.ndarray:
            crosses = np.cross(
                v_arr[f_arr[:, 1]] - v_arr[f_arr[:, 0]],
                v_arr[f_arr[:, 2]] - v_arr[f_arr[:, 0]],
            )
            n_sum = crosses.sum(axis=0)
            return n_sum / np.linalg.norm(n_sum)

        n_tilt_geom = _mean_face_normal(v_tilt, f_tilt)
        n_zero_geom = _mean_face_normal(v_zero, f_zero)
        self.assertAlmostEqual(
            abs(float(np.dot(n_tilt_geom, n_zero_geom))),
            math.cos(math.radians(25.0)),
            places=3,
        )
        # 25度傾いた結果、端点の旧平面法線方向への最大離れ距離が大きく変化していること
        max_plane_dev = float(np.max(np.abs((v_tilt - v_zero.mean(axis=0)) @ n_zero_geom)))
        self.assertGreater(max_plane_dev, 0.03)

        # HUD bone_tilt_deg 編集＆Undo
        ctrl = EditorController(doc=doc)
        ctrl.selection.select_piece(p.id)
        layout = compute_hud_layout(*ctrl.screen_size)
        t_rect = layout.card_fields["bone_tilt_deg"]
        cx, cy = t_rect.x + t_rect.w * 0.5, t_rect.y + t_rect.h * 0.5
        ctrl.handle_event(EditorEvent(screen_pos=(cx, cy), is_press=True, button="LEFT"))
        ctrl.handle_event(EditorEvent(screen_pos=(cx, cy), is_release=True, button="LEFT"))
        self.assertEqual(ctrl.editing_field, "bone_tilt_deg")
        for _ in range(10):
            ctrl.handle_event(EditorEvent(is_press=True, key="BACK_SPACE"))
        for ch in "-20":
            ctrl.handle_event(EditorEvent(is_press=True, key=ch, unicode=ch))
        ctrl.handle_event(EditorEvent(is_press=True, key="ENTER"))
        self.assertAlmostEqual(ctrl.doc.placements[p.id].bone_tilt_deg, -20.0, places=4)
        ctrl.handle_event(EditorEvent(ctrl=True, key="Z"))
        self.assertAlmostEqual(ctrl.doc.placements[p.id].bone_tilt_deg, 25.0, places=4)


if __name__ == "__main__":
    unittest.main()

