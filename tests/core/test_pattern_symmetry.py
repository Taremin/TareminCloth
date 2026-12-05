# -*- coding: utf-8 -*-
"""パターンエディタのピース対称ライブリンク（MIRROR_LR / OPPOSITE_FB）の統合テスト."""

from __future__ import annotations

import math
import os
import sys
import unittest
from types import SimpleNamespace

from unittest.mock import patch

import numpy as np

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_PY_ROOT = os.path.join(_REPO_ROOT, "python")
if _PY_ROOT not in sys.path:
    sys.path.insert(0, _PY_ROOT)

from taremin_cloth.pattern.build_types import _euler_to_rotation_matrix
from taremin_cloth.pattern.cards import format_selection_card_lines
from taremin_cloth.pattern.document import (
    Document,
    EdgeRange,
    Node,
    NodeKind,
    Notch,
    NotchKind,
    Path,
    PathRole,
    Placement,
    Seam,
    SeamRouting,
    Waypoint,
)
from taremin_cloth.pattern.ids import new_id
from taremin_cloth.pattern.editor import EditorController, EditorEvent
from taremin_cloth.pattern.layout import compute_hud_layout
from taremin_cloth.pattern.placement import (
    project_2d_points_to_bone_plane,
    sync_proxy_objects_to_document,
)
from taremin_cloth.pattern.renderer import DrawCommandKind, build_render_commands
from taremin_cloth.pattern.session import BoneInfo3D
from taremin_cloth.pattern.symmetry import (
    PieceLink,
    SymmetryMode,
    _expand_split_edge_ranges,
    _find_subdivided_node_runs,
    create_linked_mirror_piece,
    find_link_for_piece,
    link_existing_pieces,
    prune_broken_links,
    sync_piece_from_source,
    sync_seam_created,
    unlink_piece,
)
from taremin_cloth.pattern.tools.select import SelectTool


def _rect_center(rect) -> tuple[float, float]:
    return (rect.x + rect.w * 0.5, rect.y + rect.h * 0.5)


class TestPatternSymmetry(unittest.TestCase):
    """2ピース対称ライブリンクの全同期経路とUI・履歴の検証."""

    def test_create_linked_mirror_lr_and_fb_and_json_roundtrip(self) -> None:
        """LR/FBリンク生成・重複リンク拒否・Unlink・JSON往復・旧JSON互換を検証."""
        doc = Document.new()
        sleeve_l = doc.add_rectangle_piece((0.0, 0.0), (0.2, 0.3), name="Sleeve_L")
        doc.placements[sleeve_l.id] = Placement(
            piece_id=sleeve_l.id,
            target_bone="UpperArm_L",
            bone_t=0.80,
            bone_angle_deg=-90.0,
            surface_offset=0.04,
            pattern_up_angle_deg=180.0,
        )

        res_lr = create_linked_mirror_piece(doc, sleeve_l.id, mode=SymmetryMode.MIRROR_LR)
        self.assertIsNotNone(res_lr)
        sleeve_r, link_lr = res_lr
        self.assertEqual(sleeve_r.name, "Sleeve_R")
        self.assertEqual(link_lr.mode, SymmetryMode.MIRROR_LR)
        self.assertEqual(doc.placements[sleeve_r.id].target_bone, "UpperArm_R")
        self.assertAlmostEqual(doc.placements[sleeve_r.id].bone_angle_deg, 90.0, places=4)
        self.assertAlmostEqual(abs(doc.placements[sleeve_r.id].pattern_up_angle_deg), 180.0, places=4)

        # 1ピース1リンク制約（重複リンク拒否）
        self.assertIsNone(create_linked_mirror_piece(doc, sleeve_l.id, mode=SymmetryMode.OPPOSITE_FB))
        other = doc.add_rectangle_piece((0.6, 0.0), (0.8, 0.3), name="Other")
        self.assertIsNone(link_existing_pieces(doc, piece_a_id=sleeve_l.id, piece_b_id=other.id))

        # JSON往復復元
        raw_json = doc.to_json()
        restored = Document.from_json(raw_json)
        self.assertEqual(len(restored.symmetry_links), 1)
        r_lk = find_link_for_piece(restored, sleeve_l.id)
        self.assertIsNotNone(r_lk)
        self.assertEqual(r_lk.other_piece_id(sleeve_l.id), sleeve_r.id)

        # 旧JSON（symmetry_links 欠落）互換
        legacy_dict = doc.to_dict()
        legacy_dict.pop("symmetry_links", None)
        legacy_doc = Document.from_dict(legacy_dict)
        self.assertEqual(len(legacy_doc.symmetry_links), 0)

        # Unlink と broken link 掃除
        self.assertTrue(unlink_piece(restored, sleeve_l.id))
        self.assertIsNone(find_link_for_piece(restored, sleeve_l.id))
        self.assertFalse(unlink_piece(restored, sleeve_l.id))

        # FB リンク + 存在しないピースの掃除
        front = doc.add_rectangle_piece((0.0, 0.5), (0.2, 0.8), name="Torso_Front")
        res_fb = create_linked_mirror_piece(doc, front.id, mode=SymmetryMode.OPPOSITE_FB)
        self.assertIsNotNone(res_fb)
        back, _ = res_fb
        self.assertEqual(back.name, "Torso_Back")
        del doc.pieces[back.id]
        self.assertEqual(prune_broken_links(doc), 1)

    def test_link_existing_pieces_matching_and_mismatched_topology(self) -> None:
        """既存2ピースの後付けリンクで一致時は全同期、不一致時は3D配置のみ同期になること."""
        doc = Document.new()
        p_a = doc.add_rectangle_piece((0.0, 0.0), (0.2, 0.2), name="Front")
        p_b = doc.add_rectangle_piece((0.4, 0.0), (0.6, 0.2), name="Back")
        doc.placements[p_a.id] = Placement(piece_id=p_a.id, preset="CHEST_FRONT", target_bone="Chest", bone_angle_deg=0.0)

        lk_match = link_existing_pieces(
            doc,
            piece_a_id=p_a.id,
            piece_b_id=p_b.id,
            mode=SymmetryMode.OPPOSITE_FB,
        )
        self.assertIsNotNone(lk_match)
        self.assertTrue(lk_match.sync_shape)
        self.assertTrue(lk_match.sync_placement)
        self.assertTrue(lk_match.sync_seams)
        self.assertAlmostEqual(doc.placements[p_b.id].bone_angle_deg, 180.0, places=4)

        # トポロジ不一致のケース
        p_tri = doc.add_polygon_piece([(1.0, 0.0), (1.2, 0.0), (1.1, 0.2)], name="Tri")
        p_quad = doc.add_rectangle_piece((1.4, 0.0), (1.6, 0.2), name="Quad")
        doc.placements[p_tri.id] = Placement(piece_id=p_tri.id, target_bone="UpperArm_L", bone_angle_deg=-90.0)
        lk_mis = link_existing_pieces(
            doc,
            piece_a_id=p_tri.id,
            piece_b_id=p_quad.id,
            mode=SymmetryMode.MIRROR_LR,
        )
        self.assertIsNotNone(lk_mis)
        self.assertFalse(lk_mis.sync_shape)
        self.assertTrue(lk_mis.sync_placement)
        self.assertFalse(lk_mis.sync_seams)
        self.assertEqual(doc.placements[p_quad.id].target_bone, "UpperArm_R")
        self.assertAlmostEqual(doc.placements[p_quad.id].bone_angle_deg, 90.0, places=4)

    def test_2d_shape_sync_all_operations_and_transform_independence(self) -> None:
        """頂点・ハンドル・NodeKind・分割・削除・ノッチ・内部線/穴・ダーツ・形状転写が同期し2D位置は独立なこと."""
        doc = Document.new()
        p_l = doc.add_rectangle_piece((0.0, 0.0), (0.2, 0.3), name="Panel_L")
        ctrl = EditorController(doc=doc)
        ctrl.selection.select_piece(p_l.id)
        self.assertTrue(ctrl.create_symmetric_linked_piece(mode=SymmetryMode.MIRROR_LR))
        lk = find_link_for_piece(ctrl.doc, p_l.id)
        self.assertIsNotNone(lk)
        p_r_id = lk.other_piece_id(p_l.id)
        p_r = ctrl.doc.pieces[p_r_id]

        # 2D ピース本体移動は独立
        orig_r_tx = p_r.transform.tx
        ctrl.selection.select_piece(p_l.id)
        ctrl.start_modal_transform(mode="MOVE", cursor_world=(0.1, 0.15))
        ctrl.handle_event(EditorEvent(world_pos=(0.2, 0.25), is_move=True))
        ctrl.handle_event(EditorEvent(key="ENTER", is_press=True))
        self.assertAlmostEqual(p_l.transform.tx, 0.1, places=4)
        self.assertAlmostEqual(p_r.transform.tx, orig_r_tx, places=4)

        # 1. 頂点移動 (左下ノードを -0.04 X移動 -> 相方は +0.04 X移動)
        outer_l = p_l.get_outer_path()
        n_bl_l = outer_l.nodes[0]
        ctrl.selection.select_node(p_l.id, n_bl_l.id)
        start_w = p_l.transform.apply(n_bl_l.position)
        ctrl.start_modal_transform(mode="MOVE", cursor_world=start_w)
        ctrl.handle_event(EditorEvent(world_pos=(start_w[0] - 0.04, start_w[1]), is_move=True))
        ctrl.handle_event(EditorEvent(key="ENTER", is_press=True))

        n_bl_r_id = lk.node_map[n_bl_l.id]
        n_bl_r = next(nd for nd in p_r.get_outer_path().nodes if nd.id == n_bl_r_id)
        # BBox中心 x=0.1 基準の鏡像なので 0.0 - 0.04 -> 0.2 + 0.04 = 0.24
        self.assertAlmostEqual(n_bl_r.position[0], 0.24, places=4)

        # 2. NodeKind 変更とハンドル編集
        ctrl.selection.select_node(p_l.id, n_bl_l.id)
        self.assertTrue(ctrl.set_selected_node_kind(NodeKind.SMOOTH))
        n_bl_r = next(nd for nd in p_r.get_outer_path().nodes if nd.id == n_bl_r_id)
        self.assertEqual(n_bl_r.kind, NodeKind.SMOOTH)
        self.assertIsNotNone(n_bl_r.in_handle)
        self.assertIsNotNone(n_bl_r.out_handle)

        # 3. 辺分割 (subdivide_selected_edge)
        er_top_l = EdgeRange(
            piece_id=p_l.id,
            path_id=outer_l.id,
            start_node_id=outer_l.nodes[2].id,
            end_node_id=outer_l.nodes[3].id,
        )
        ctrl.selection.select_edge(er_top_l)
        self.assertTrue(ctrl.subdivide_selected_edge())
        self.assertEqual(len(p_l.get_outer_path().nodes), 5)
        self.assertEqual(len(p_r.get_outer_path().nodes), 5)

        # 4. ノッチ追加・移動・削除
        ctrl.set_active_tool("NOTCH")
        edge_mid_w = p_l.transform.apply((0.2, 0.15))
        self.assertTrue(ctrl.handle_event(EditorEvent(
            screen_pos=ctrl.view.world_to_screen(edge_mid_w),
            world_pos=edge_mid_w,
            is_press=True,
            button="LEFT",
        )))
        notches_l = [n for n in ctrl.doc.notches.values() if n.piece_id == p_l.id]
        notches_r = [n for n in ctrl.doc.notches.values() if n.piece_id == p_r.id]
        self.assertEqual(len(notches_l), 1)
        self.assertEqual(len(notches_r), 1)
        ctrl.selection.select_notch(p_l.id, notches_l[0].id)
        self.assertTrue(ctrl.delete_selected())
        self.assertEqual(len([n for n in ctrl.doc.notches.values() if n.piece_id == p_r.id]), 0)

        # 5. 内部線追加と HOLE 切替
        ctrl.set_active_tool("INTERNAL_LINE")
        for pt in [(0.05, 0.1), (0.15, 0.1), (0.15, 0.2), (0.05, 0.2)]:
            w_pt = p_l.transform.apply(pt)
            ctrl.handle_event(EditorEvent(
                screen_pos=ctrl.view.world_to_screen(w_pt),
                world_pos=w_pt,
                is_press=True,
                button="LEFT",
            ))
        ctrl.handle_event(EditorEvent(key="ENTER", is_press=True))
        int_l = [p for p in p_l.paths.values() if p.role == PathRole.INTERNAL]
        int_r = [p for p in p_r.paths.values() if p.role == PathRole.INTERNAL]
        self.assertEqual(len(int_l), 1)
        self.assertEqual(len(int_r), 1)
        # 閉ループに変換して HOLE 化テスト（既存内部線の先頭2ノードを選択）
        int_l[0].closed = True
        ctrl.selection.select_edge(EdgeRange(
            piece_id=p_l.id,
            path_id=int_l[0].id,
            start_node_id=int_l[0].nodes[0].id,
            end_node_id=int_l[0].nodes[1].id,
        ))
        self.assertTrue(ctrl.toggle_selected_internal_hole())
        int_r_after = [p for p in p_r.paths.values() if p.role == PathRole.HOLE]
        self.assertEqual(len(int_r_after), 1)

        # 6. DartTool によるダーツ作成と自己完結縫合同期（右辺中点へ挿入）
        ctrl.set_active_tool("DART")
        right_mid_w = p_l.transform.apply((0.2, 0.15))
        apex_w = p_l.transform.apply((0.12, 0.15))
        self.assertTrue(ctrl.handle_event(EditorEvent(
            screen_pos=ctrl.view.world_to_screen(right_mid_w),
            world_pos=right_mid_w,
            is_press=True,
            button="LEFT",
        )))
        self.assertTrue(ctrl.handle_event(EditorEvent(
            screen_pos=ctrl.view.world_to_screen(apex_w),
            world_pos=apex_w,
            is_press=True,
            button="LEFT",
        )))
        self.assertEqual(len(p_l.get_outer_path().nodes), len(p_r.get_outer_path().nodes))
        self.assertEqual(len(ctrl.doc.seams), 2)

        # 7. ノード削除（分割で追加したノードを1点削除）
        ctrl.set_active_tool("SELECT")
        extra_nid_l = next(
            nd.id for nd in p_l.get_outer_path().nodes
            if abs(nd.position[1] - 0.3) < 1e-4 and 0.01 < nd.position[0] < 0.19
        )
        ctrl.selection.select_node(p_l.id, extra_nid_l)
        n_before = len(p_l.get_outer_path().nodes)
        self.assertTrue(ctrl.delete_selected())
        self.assertEqual(len(p_l.get_outer_path().nodes), n_before - 1)
        self.assertEqual(len(p_r.get_outer_path().nodes), n_before - 1)

    def test_mirror_duplicate_across_diagonal_edge_with_link(self) -> None:
        """Shift+U（斜め辺軸の鏡像複製リンク）後に頂点移動しても反射軸対称が保たれること."""
        doc = Document.new()
        tri = doc.add_polygon_piece([(0.0, 0.0), (0.3, 0.0), (0.0, 0.3)], name="Panel_L")
        ctrl = EditorController(doc=doc)
        outer = tri.get_outer_path()
        # 斜辺 (nodes[1]=(0.3,0) -> nodes[2]=(0,0.3)) を選択して Shift+U
        er_diag = EdgeRange(
            piece_id=tri.id,
            path_id=outer.id,
            start_node_id=outer.nodes[1].id,
            end_node_id=outer.nodes[2].id,
        )
        ctrl.selection.select_edge(er_diag)
        self.assertTrue(ctrl.mirror_duplicate_selected())
        lk = find_link_for_piece(ctrl.doc, tri.id)
        self.assertIsNotNone(lk)
        partner_id = lk.other_piece_id(tri.id)
        partner = ctrl.doc.pieces[partner_id]

        # 原点頂点 (0, 0) を (-0.05, 0.05) へ動かす -> x+y=0.3 軸反射で (0.25, 0.35) になるはず
        n0 = outer.nodes[0]
        ctrl.selection.select_node(tri.id, n0.id)
        ctrl.start_modal_transform(mode="MOVE", cursor_world=n0.position)
        ctrl.handle_event(EditorEvent(world_pos=(-0.05, 0.05), is_move=True))
        ctrl.handle_event(EditorEvent(key="ENTER", is_press=True))

        partner_n0_id = lk.node_map[n0.id]
        partner_n0 = next(nd for nd in partner.get_outer_path().nodes if nd.id == partner_n0_id)
        self.assertAlmostEqual(partner_n0.position[0], 0.25, places=4)
        self.assertAlmostEqual(partner_n0.position[1], 0.35, places=4)

    def test_3d_placement_sync_lr_fb_and_euler_determinant(self) -> None:
        """3D配置同期（LR/FB・任意3軸オイラー角・det=+1・sync_placement=False独立・picking_bone）を検証."""
        doc = Document.new()
        front = doc.add_rectangle_piece((0.0, 0.0), (0.2, 0.2), name="Front")
        doc.placements[front.id] = Placement(
            piece_id=front.id,
            preset="CHEST_FRONT",
            offset_3d=(0.05, -0.12, 0.90),
            euler_3d=(0.20, -0.30, 0.50),
            bone_angle_deg=20.0,
            surface_offset=0.10,
            bone_tilt_deg=5.0,
        )
        res = create_linked_mirror_piece(doc, front.id, mode=SymmetryMode.OPPOSITE_FB)
        self.assertIsNotNone(res)
        back, lk_fb = res
        pl_f = doc.placements[front.id]
        pl_b = doc.placements[back.id]
        self.assertEqual(pl_b.preset, "BACK")
        self.assertAlmostEqual(pl_b.bone_angle_deg, 160.0, places=4)
        self.assertAlmostEqual(pl_b.offset_3d[1], 0.12, places=4)

        # R' = diag(1, -1, 1) * R * diag(-1, 1, 1) かつ det(R') == +1 検証
        R_f = _euler_to_rotation_matrix(pl_f.euler_3d)
        R_b = _euler_to_rotation_matrix(pl_b.euler_3d)
        self.assertAlmostEqual(float(np.linalg.det(R_b)), 1.0, places=4)
        u, v = 0.07, -0.04
        expected_v = np.diag([1.0, -1.0, 1.0]) @ (R_f @ np.array([u, 0.0, v], dtype=np.float32))
        actual_v = R_b @ np.array([-u, 0.0, v], dtype=np.float32)
        np.testing.assert_allclose(actual_v, expected_v, atol=1e-4)

        # picking_bone と sync_placement=False
        ctrl = EditorController(doc=doc)
        ctrl.bones = {
            "Chest": BoneInfo3D(name="Chest", head_3d=(0.0, 0.0, 0.8), tail_3d=(0.0, 0.0, 1.0)),
        }
        ctrl.selection.select_piece(front.id)
        ctrl.picking_bone = True
        ctrl.hovered_bone = "Chest"
        self.assertTrue(ctrl.handle_event(EditorEvent(is_press=True, button="LEFT")))
        self.assertEqual(ctrl.doc.placements[back.id].target_bone, "Chest")

        lk_fb.sync_placement = False
        ctrl.selection.select_piece(front.id)
        ctrl.rotate_selected_pieces_pattern_up(delta_deg=90.0)
        self.assertAlmostEqual(ctrl.doc.placements[front.id].pattern_up_angle_deg, 90.0, places=4)
        self.assertAlmostEqual(ctrl.doc.placements[back.id].pattern_up_angle_deg, 0.0, places=4)

    def test_symmetric_sewing_center_seam_and_subdivision_propagation(self) -> None:
        """対称縫合の作成・更新・削除・中心シーム非複製・辺分割追従・ElasticBand同期を検証."""
        doc = Document.new()
        body_l = doc.add_rectangle_piece((0.0, 0.0), (0.2, 0.4), name="Body_L")
        sleeve_l = doc.add_rectangle_piece((0.3, 0.1), (0.5, 0.3), name="Sleeve_L")
        single = doc.add_rectangle_piece((0.0, 0.6), (0.2, 0.8), name="Pocket")
        ctrl = EditorController(doc=doc)

        ctrl.selection.select_piece(body_l.id)
        self.assertTrue(ctrl.create_symmetric_linked_piece(mode=SymmetryMode.MIRROR_LR))
        body_r_id = find_link_for_piece(ctrl.doc, body_l.id).other_piece_id(body_l.id)

        ctrl.selection.select_piece(sleeve_l.id)
        self.assertTrue(ctrl.create_symmetric_linked_piece(mode=SymmetryMode.MIRROR_LR))
        sleeve_r_id = find_link_for_piece(ctrl.doc, sleeve_l.id).other_piece_id(sleeve_l.id)

        # 1. ペア同士の縫合 (Body_L 右辺 <-> Sleeve_L 左辺) -> Body_R <-> Sleeve_R 自動生成
        ctrl.set_active_tool("SEW")
        p_bl = ctrl.doc.pieces[body_l.id].transform.apply((0.2, 0.2))
        p_sl = ctrl.doc.pieces[sleeve_l.id].transform.apply((0.3, 0.2))
        self.assertTrue(ctrl.handle_event(EditorEvent(
            screen_pos=ctrl.view.world_to_screen(p_bl), world_pos=p_bl, is_press=True, button="LEFT"
        )))
        self.assertTrue(ctrl.handle_event(EditorEvent(
            screen_pos=ctrl.view.world_to_screen(p_sl), world_pos=p_sl, is_press=True, button="LEFT"
        )))
        self.assertEqual(len(ctrl.doc.seams), 2)
        s_main = next(iter(ctrl.selection.seam_ids))
        s_mirror = find_link_for_piece(ctrl.doc, body_l.id).resolve_other_id("seam", s_main)
        self.assertIsNotNone(s_mirror)
        self.assertEqual(ctrl.doc.seams[s_mirror].a.piece_id, body_r_id)
        self.assertEqual(ctrl.doc.seams[s_mirror].b.piece_id, sleeve_r_id)

        # 反転・shrink・routing 同期＋両方選択しても二重反転しない
        orig_rev_main = ctrl.doc.seams[s_main].reverse
        orig_rev_mir = ctrl.doc.seams[s_mirror].reverse
        ctrl.selection.select_seam(s_main)
        ctrl.selection.select_seam(s_mirror, add=True)
        self.assertTrue(ctrl.flip_selected_seams())
        self.assertEqual(ctrl.doc.seams[s_main].reverse, not orig_rev_main)
        self.assertEqual(ctrl.doc.seams[s_mirror].reverse, not orig_rev_mir)

        ctrl.selection.select_seam(s_main)
        self.assertTrue(ctrl.set_selected_seams_shrink(0.75))
        self.assertAlmostEqual(ctrl.doc.seams[s_mirror].shrink, 0.75, places=4)
        self.assertTrue(ctrl.toggle_selected_seams_routing())
        self.assertEqual(ctrl.doc.seams[s_mirror].routing, SeamRouting.BONE_WRAP)

        # 2. ペア間中心縫合 (Body_L 左辺 <-> Body_R 対応右辺) -> 複製されず1本増のみ
        p_bl_center = ctrl.doc.pieces[body_l.id].transform.apply((0.0, 0.2))
        body_r_obj = ctrl.doc.pieces[body_r_id]
        # Body_R の左端（ミラー後の中心側辺はローカル x=0.2）
        p_br_center = body_r_obj.transform.apply((0.2, 0.2))
        self.assertTrue(ctrl.handle_event(EditorEvent(
            screen_pos=ctrl.view.world_to_screen(p_bl_center), world_pos=p_bl_center, is_press=True, button="LEFT"
        )))
        self.assertTrue(ctrl.handle_event(EditorEvent(
            screen_pos=ctrl.view.world_to_screen(p_br_center), world_pos=p_br_center, is_press=True, button="LEFT"
        )))
        self.assertEqual(len(ctrl.doc.seams), 3)
        center_sid = next(iter(ctrl.selection.seam_ids))

        # 3. 辺分割すると、対称シームも中心シームも両方2分割へ自動追従する
        ctrl.set_active_tool("SELECT")
        outer_bl = ctrl.doc.pieces[body_l.id].get_outer_path()
        # 中心辺 (3->0) と袖側辺 (1->2) の両方を分割
        ctrl.selection.select_edge(EdgeRange(
            piece_id=body_l.id,
            path_id=outer_bl.id,
            start_node_id=outer_bl.nodes[1].id,
            end_node_id=outer_bl.nodes[2].id,
        ))
        self.assertTrue(ctrl.subdivide_selected_edge())
        self.assertEqual(len(ctrl.doc.seams[s_mirror].effective_a()), 2)

        outer_bl = ctrl.doc.pieces[body_l.id].get_outer_path()
        # 中心辺は頂点4と0の区間 (あるいは x=0 上のセグメント)
        center_er = next(
            EdgeRange(
                piece_id=body_l.id,
                path_id=outer_bl.id,
                start_node_id=outer_bl.nodes[i].id,
                end_node_id=outer_bl.nodes[(i + 1) % len(outer_bl.nodes)].id,
            )
            for i in range(len(outer_bl.nodes))
            if abs(outer_bl.nodes[i].position[0]) < 1e-4
            and abs(outer_bl.nodes[(i + 1) % len(outer_bl.nodes)].position[0]) < 1e-4
        )
        ctrl.selection.select_edge(center_er)
        self.assertTrue(ctrl.subdivide_selected_edge())
        self.assertEqual(len(ctrl.doc.seams), 3)
        self.assertEqual(len(ctrl.doc.seams[center_sid].effective_a()), 2)
        self.assertEqual(len(ctrl.doc.seams[center_sid].effective_b()), 2)

        # 4. 未リンク単一ピースとの縫合は複製しない（header_bar 領域を避けるためズーム調整）
        ctrl.view.zoom = 500.0
        ctrl.view.pan_y = 200.0
        ctrl.set_active_tool("SEW")
        p_bl_top = ctrl.doc.pieces[body_l.id].transform.apply((0.1, 0.4))
        p_single_bot = ctrl.doc.pieces[single.id].transform.apply((0.1, 0.6))
        self.assertTrue(ctrl.handle_event(EditorEvent(
            screen_pos=ctrl.view.world_to_screen(p_bl_top), world_pos=p_bl_top, is_press=True, button="LEFT"
        )))
        self.assertTrue(ctrl.handle_event(EditorEvent(
            screen_pos=ctrl.view.world_to_screen(p_single_bot), world_pos=p_single_bot, is_press=True, button="LEFT"
        )))
        self.assertEqual(len(ctrl.doc.seams), 4)

        # 5. ElasticBand の追加・更新・削除同期
        ctrl.set_active_tool("SELECT")
        outer_sl = ctrl.doc.pieces[sleeve_l.id].get_outer_path()
        ctrl.selection.select_edge(EdgeRange(
            piece_id=sleeve_l.id,
            path_id=outer_sl.id,
            start_node_id=outer_sl.nodes[0].id,
            end_node_id=outer_sl.nodes[1].id,
        ))
        band = ctrl.add_elastic_band_from_selection(scale=0.8)
        self.assertIsNotNone(band)
        self.assertEqual(len(ctrl.doc.elastic_bands), 2)
        self.assertTrue(ctrl.update_elastic_band(band.id, scale=0.65))
        partner_bid = find_link_for_piece(ctrl.doc, sleeve_l.id).band_map[band.id]
        self.assertAlmostEqual(ctrl.doc.elastic_bands[partner_bid].scale, 0.65, places=4)
        self.assertTrue(ctrl.remove_elastic_band_from_selection())
        self.assertEqual(len(ctrl.doc.elastic_bands), 0)

        # 6. 縫合削除の同期
        ctrl.selection.select_seam(s_main)
        self.assertTrue(ctrl.delete_selected())
        self.assertNotIn(s_mirror, ctrl.doc.seams)

    def test_both_sides_selected_no_conflict_and_cut_auto_unlink_and_undo(self) -> None:
        """両ピース同時選択時の非競合、CutTool自動Unlink、Undo復元を検証."""
        doc = Document.new()
        p_l = doc.add_rectangle_piece((0.0, 0.0), (0.2, 0.2), name="Sleeve_L")
        doc.placements[p_l.id] = Placement(piece_id=p_l.id, target_bone="UpperArm_L", bone_angle_deg=-90.0)
        ctrl = EditorController(doc=doc)
        ctrl.selection.select_piece(p_l.id)
        ctrl.create_symmetric_linked_piece(mode=SymmetryMode.MIRROR_LR)
        p_r_id = find_link_for_piece(ctrl.doc, p_l.id).other_piece_id(p_l.id)
        p_r = ctrl.doc.pieces[p_r_id]

        # 両方同時選択でコンパス回転（アクティブな p_l 側が +45°、相方 p_r 側が -45° へ整合）
        ctrl.selection.select_piece(p_r_id)
        ctrl.selection.select_piece(p_l.id, add=True)
        layout = compute_hud_layout(*ctrl.screen_size)
        cx, cy = _rect_center(layout.compass_rect)
        # dx > 0, dy > 0 -> +45°
        ctrl.handle_event(EditorEvent(screen_pos=(cx + 20.0, cy + 20.0), is_press=True, button="LEFT"))
        ctrl.handle_event(EditorEvent(screen_pos=(cx + 20.0, cy + 20.0), is_release=True, button="LEFT"))
        self.assertAlmostEqual(ctrl.doc.placements[p_l.id].bone_angle_deg, 45.0, places=2)
        self.assertAlmostEqual(ctrl.doc.placements[p_r_id].bone_angle_deg, -45.0, places=2)

        # 両ピースのトップエッジ頂点を同時選択して上に+0.05移動 -> 両方同じ +0.05 上がり相互上書きしない
        n_tl_l = p_l.get_outer_path().nodes[2]
        n_tl_r = p_r.get_outer_path().nodes[3]
        orig_y_l = n_tl_l.position[1]
        orig_y_r = n_tl_r.position[1]
        ctrl.selection.select_node(p_l.id, n_tl_l.id)
        ctrl.selection.select_node(p_r_id, n_tl_r.id, add=True)
        ctrl.start_modal_transform(mode="MOVE", cursor_world=(0.0, 0.2))
        ctrl.handle_event(EditorEvent(world_pos=(0.0, 0.25), is_move=True))
        ctrl.handle_event(EditorEvent(key="ENTER", is_press=True))
        self.assertAlmostEqual(n_tl_l.position[1], orig_y_l + 0.05, places=4)
        self.assertAlmostEqual(n_tl_r.position[1], orig_y_r + 0.05, places=4)

        # CutTool で p_l を切断すると自動 Unlink され、Undo でリンクも復元される
        ctrl.set_active_tool("CUT")
        c0 = (-0.05, 0.1)
        c1 = (0.25, 0.1)
        ctrl.handle_event(EditorEvent(screen_pos=ctrl.view.world_to_screen(c0), world_pos=c0, is_press=True, button="LEFT"))
        ctrl.handle_event(EditorEvent(screen_pos=ctrl.view.world_to_screen(c1), world_pos=c1, is_release=True, button="LEFT"))
        self.assertEqual(len(ctrl.doc.symmetry_links), 0)
        self.assertIn("Unlinked", ctrl.status_message)

        self.assertTrue(ctrl.undo())
        self.assertEqual(len(ctrl.doc.symmetry_links), 1)
        self.assertIsNotNone(find_link_for_piece(ctrl.doc, p_l.id))

    def test_hud_card_buttons_render_badges_and_proxy_sync(self) -> None:
        """HUDカードボタン操作・描画コマンド([LR]/ハイライト)・3Dプロキシ書き戻し同期を検証."""
        doc = Document.new()
        p_a = doc.add_rectangle_piece((0.0, 0.0), (0.2, 0.2), name="Sleeve_L")
        ctrl = EditorController(doc=doc)
        ctrl.selection.select_piece(p_a.id)
        layout = compute_hud_layout(*ctrl.screen_size)

        # 未リンク単一カードボタン [Sym Dup LR] クリック
        lx, ly = _rect_center(layout.card_fields["piece_sym_action_left"])
        self.assertTrue(ctrl.handle_event(EditorEvent(screen_pos=(lx, ly), is_press=True, button="LEFT")))
        self.assertEqual(len(ctrl.doc.pieces), 2)
        lk = find_link_for_piece(ctrl.doc, p_a.id)
        self.assertIsNotNone(lk)
        p_b_id = lk.other_piece_id(p_a.id)

        # 選択カードテキスト・描画コマンドに [LR] バッジが出ること
        ctrl.selection.select_piece(p_a.id)
        lines = format_selection_card_lines(ctrl.doc, ctrl.selection)
        self.assertTrue(any("Sym(LR):" in ln for ln in lines))
        cmds = build_render_commands(ctrl.doc, ctrl, screen_size=ctrl.screen_size)
        texts = [c.text for c in cmds if c.kind == DrawCommandKind.TEXT]
        self.assertIn("[LR]", texts)
        self.assertIn("Shape", texts)
        self.assertIn("3D", texts)
        self.assertIn("Seam", texts)
        self.assertIn("Unlink", texts)

        # [Shape] トグルクリック
        sx, sy = _rect_center(layout.card_fields["piece_sym_sync_shape"])
        self.assertTrue(ctrl.handle_event(EditorEvent(screen_pos=(sx, sy), is_press=True, button="LEFT")))
        self.assertFalse(lk.sync_shape)

        # 3Dプロキシ書き戻し: 片側のみ移動で相方同期、両方移動で衝突回避
        ctrl.doc.placements[p_a.id] = Placement(piece_id=p_a.id, offset_3d=(0.1, 0.0, 0.9))
        ctrl.doc.placements[p_b_id] = Placement(piece_id=p_b_id, offset_3d=(-0.1, 0.0, 0.9))
        mock_obj_a = SimpleNamespace(
            get=lambda key: p_a.id if key == "taremin_piece_id" else None,
            location=SimpleNamespace(x=0.25, y=0.02, z=0.95),
            rotation_euler=SimpleNamespace(x=0.0, y=0.0, z=0.1),
        )
        mock_obj_b = SimpleNamespace(
            get=lambda key: p_b_id if key == "taremin_piece_id" else None,
            location=SimpleNamespace(x=-0.1, y=0.0, z=0.9),
            rotation_euler=SimpleNamespace(x=0.0, y=0.0, z=0.0),
        )
        mock_ctx = SimpleNamespace(scene=SimpleNamespace(objects=[mock_obj_a, mock_obj_b]))
        self.assertTrue(sync_proxy_objects_to_document(mock_ctx, ctrl.doc))
        self.assertAlmostEqual(ctrl.doc.placements[p_b_id].offset_3d[0], -0.25, places=4)
        self.assertAlmostEqual(ctrl.doc.placements[p_b_id].euler_3d[2], -0.1, places=4)
        # 相方プロキシオブジェクト自体も同期書き戻しされ、連続実行で元の位置へ巻き戻らないこと
        self.assertAlmostEqual(mock_obj_b.location.x, -0.25, places=4)
        self.assertAlmostEqual(mock_obj_b.rotation_euler.z, -0.1, places=4)
        self.assertFalse(sync_proxy_objects_to_document(mock_ctx, ctrl.doc))
        self.assertAlmostEqual(ctrl.doc.placements[p_a.id].offset_3d[0], 0.25, places=4)
        self.assertAlmostEqual(ctrl.doc.placements[p_b_id].offset_3d[0], -0.25, places=4)

        # 両側同時に別々の位置へ動かした場合は衝突回避で相互上書きしない
        mock_obj_a.location = SimpleNamespace(x=0.30, y=0.0, z=0.9)
        mock_obj_b.location = SimpleNamespace(x=-0.40, y=0.0, z=0.9)
        self.assertTrue(sync_proxy_objects_to_document(mock_ctx, ctrl.doc))
        self.assertAlmostEqual(ctrl.doc.placements[p_a.id].offset_3d[0], 0.30, places=4)
        self.assertAlmostEqual(ctrl.doc.placements[p_b_id].offset_3d[0], -0.40, places=4)

        # [Unlink] クリック
        ux, uy = _rect_center(layout.card_fields["piece_sym_unlink"])
        self.assertTrue(ctrl.handle_event(EditorEvent(screen_pos=(ux, uy), is_press=True, button="LEFT")))
        self.assertEqual(len(ctrl.doc.symmetry_links), 0)

    def test_mismatched_topology_blocks_shape_and_seams_toggle(self) -> None:
        """トポロジ不一致リンクで [Shape] / [Seam] トグルが拒否され相手ピースのノッチ・シームを破壊しないこと."""
        doc = Document.new()
        p_tri = doc.add_polygon_piece([(0.0, 0.0), (0.2, 0.0), (0.1, 0.2)], name="Tri")
        p_quad = doc.add_rectangle_piece((0.4, 0.0), (0.6, 0.2), name="Quad")
        q_outer = p_quad.get_outer_path()
        nid = new_id()
        doc.notches[nid] = Notch(
            id=nid,
            piece_id=p_quad.id,
            path_id=q_outer.id,
            segment_start_id=q_outer.nodes[0].id,
            t=0.5,
        )
        ctrl = EditorController(doc=doc)
        ctrl.selection.select_piece(p_tri.id)
        ctrl.selection.select_piece(p_quad.id, add=True)
        self.assertTrue(ctrl.link_selected_pieces(mode=SymmetryMode.MIRROR_LR))
        lk = find_link_for_piece(ctrl.doc, p_tri.id)
        self.assertIsNotNone(lk)
        self.assertFalse(lk.sync_shape)
        self.assertFalse(lk.sync_seams)

        ctrl.selection.select_piece(p_tri.id)
        self.assertFalse(ctrl.toggle_selected_link_flag("sync_shape"))
        self.assertFalse(lk.sync_shape)
        self.assertIn("topologies do not match", ctrl.status_message)
        self.assertFalse(ctrl.toggle_selected_link_flag("sync_seams"))
        self.assertFalse(lk.sync_seams)
        self.assertIn(nid, ctrl.doc.notches)
        self.assertEqual(len(p_quad.get_outer_path().nodes), 4)

    def test_sync_shape_true_seams_false_preserves_and_repairs_seams(self) -> None:
        """sync_shape=True, sync_seams=False 時に辺分割・ノード削除が相手シームを壊さず縫合削除は独立なこと."""
        doc = Document.new()
        p_l = doc.add_rectangle_piece((0.0, 0.0), (0.2, 0.3), name="Left")
        p_mid = doc.add_rectangle_piece((0.5, 0.0), (0.7, 0.3), name="Mid")
        ctrl = EditorController(doc=doc)
        ctrl.selection.select_piece(p_l.id)
        self.assertTrue(ctrl.create_symmetric_linked_piece(mode=SymmetryMode.MIRROR_LR))
        lk = find_link_for_piece(ctrl.doc, p_l.id)
        p_r_id = lk.other_piece_id(p_l.id)
        p_r = ctrl.doc.pieces[p_r_id]

        # ペア同士の独立縫合を2本作成した後、sync_seams を OFF にする
        outer_l = p_l.get_outer_path()
        outer_r = p_r.get_outer_path()
        outer_m = p_mid.get_outer_path()
        sid_l = new_id()
        ctrl.doc.seams[sid_l] = Seam(
            id=sid_l,
            a=EdgeRange(piece_id=p_l.id, path_id=outer_l.id, start_node_id=outer_l.nodes[0].id, end_node_id=outer_l.nodes[1].id),
            b=EdgeRange(piece_id=p_mid.id, path_id=outer_m.id, start_node_id=outer_m.nodes[0].id, end_node_id=outer_m.nodes[1].id),
        )
        sid_r = new_id()
        ctrl.doc.seams[sid_r] = Seam(
            id=sid_r,
            a=EdgeRange(
                piece_id=p_r_id,
                path_id=outer_r.id,
                start_node_id=lk.node_map[outer_l.nodes[1].id],
                end_node_id=lk.node_map[outer_l.nodes[0].id],
            ),
            b=EdgeRange(piece_id=p_mid.id, path_id=outer_m.id, start_node_id=outer_m.nodes[2].id, end_node_id=outer_m.nodes[3].id),
        )
        lk.set_mapping("seam", source_piece_id=p_l.id, src_id=sid_l, dst_id=sid_r)
        lk.sync_seams = False

        # p_l 側の辺 (0->1) を分割 -> sync_seams=False でも p_r の outer_r 側 sid_r が2分割へ追従する
        ctrl.selection.select_edge(EdgeRange(
            piece_id=p_l.id, path_id=outer_l.id, start_node_id=outer_l.nodes[0].id, end_node_id=outer_l.nodes[1].id
        ))
        self.assertTrue(ctrl.subdivide_selected_edge())
        self.assertEqual(len(ctrl.doc.seams[sid_r].effective_a()), 2)
        for er in ctrl.doc.seams[sid_r].effective_a():
            self.assertIsNotNone(p_r.get_outer_path().resolve_edge_range(er))

        # sync_seams=False で sid_l を削除しても sid_r は消えない
        ctrl.selection.select_seam(sid_l)
        self.assertTrue(ctrl.delete_selected())
        self.assertIn(sid_r, ctrl.doc.seams)

        # 分割で挿入された新ノードを削除 -> sid_r は消滅ノード参照を残さず掃除される
        extra_nid_l = next(
            nd.id for nd in p_l.get_outer_path().nodes
            if abs(nd.position[1]) < 1e-4 and 0.01 < nd.position[0] < 0.19
        )
        ctrl.selection.select_node(p_l.id, extra_nid_l)
        self.assertTrue(ctrl.delete_selected())
        self.assertNotIn(sid_r, ctrl.doc.seams)

    def test_deterministic_link_and_picking_bone_by_active_piece(self) -> None:
        """後付けリンクおよび picking_bone が選択ピース順（アクティブ優先）で決定的であること."""
        doc = Document.new()
        p_l = doc.add_rectangle_piece((0.0, 0.0), (0.2, 0.2), name="Arm_L")
        p_r = doc.add_rectangle_piece((0.4, 0.0), (0.6, 0.2), name="Arm_R")
        doc.placements[p_l.id] = Placement(piece_id=p_l.id, target_bone="UpperArm_L", bone_angle_deg=-90.0)
        doc.placements[p_r.id] = Placement(piece_id=p_r.id, target_bone="UpperArm_R", bone_angle_deg=90.0)
        ctrl = EditorController(doc=doc)

        # p_l をアクティブ（後に選択）にしてリンク -> p_l が基準 (piece_a_id)
        ctrl.selection.select_piece(p_r.id)
        ctrl.selection.select_piece(p_l.id, add=True)
        self.assertTrue(ctrl.link_selected_pieces(mode=SymmetryMode.MIRROR_LR))
        lk = find_link_for_piece(ctrl.doc, p_l.id)
        self.assertEqual(lk.piece_a_id, p_l.id)
        self.assertEqual(lk.piece_b_id, p_r.id)

        # 両方選択状態でアクティブな p_l に対し picking_bone で Forearm_L を設定 -> p_r は Forearm_R になる
        ctrl.bones = {
            "Forearm_L": BoneInfo3D(name="Forearm_L", head_3d=(0.2, 0.0, 1.0), tail_3d=(0.4, 0.0, 1.0)),
            "Forearm_R": BoneInfo3D(name="Forearm_R", head_3d=(-0.2, 0.0, 1.0), tail_3d=(-0.4, 0.0, 1.0)),
        }
        ctrl.selection.select_piece(p_r.id)
        ctrl.selection.select_piece(p_l.id, add=True)
        ctrl.picking_bone = True
        ctrl.hovered_bone = "Forearm_L"
        self.assertTrue(ctrl.handle_event(EditorEvent(is_press=True, button="LEFT")))
        self.assertEqual(ctrl.doc.placements[p_l.id].target_bone, "Forearm_L")
        self.assertEqual(ctrl.doc.placements[p_r.id].target_bone, "Forearm_R")

    def test_ui_consistency_for_mixed_two_and_three_piece_selection(self) -> None:
        """片側リンク済の2ピース選択および3ピース選択でゴーストボタンが発生しないこと."""
        doc = Document.new()
        p_a = doc.add_rectangle_piece((0.0, 0.0), (0.2, 0.2), name="PieceA")
        p_c = doc.add_rectangle_piece((0.6, 0.0), (0.8, 0.2), name="PieceC")
        ctrl = EditorController(doc=doc)
        ctrl.selection.select_piece(p_a.id)
        self.assertTrue(ctrl.create_symmetric_linked_piece(mode=SymmetryMode.MIRROR_LR))
        p_b_id = find_link_for_piece(ctrl.doc, p_a.id).other_piece_id(p_a.id)
        layout = compute_hud_layout(*ctrl.screen_size)

        for sel_list in ([p_a.id, p_c.id], [p_a.id, p_b_id, p_c.id]):
            ctrl.selection.clear()
            for pid in sel_list:
                ctrl.selection.select_piece(pid, add=True)
            lines = format_selection_card_lines(ctrl.doc, ctrl.selection)
            self.assertFalse(any("Sym(" in ln for ln in lines))
            cmds = build_render_commands(ctrl.doc, ctrl, screen_size=ctrl.screen_size)
            texts = [c.text for c in cmds if c.kind == DrawCommandKind.TEXT]
            for btn_lbl in ("Sym Dup LR", "Sym Dup FB", "Link LR", "Link FB", "Unlink", "Shape", "3D", "Seam"):
                self.assertNotIn(btn_lbl, texts)
            for field_key in ("piece_sym_action_left", "piece_sym_unlink", "piece_sym_sync_shape"):
                fx, fy = _rect_center(layout.card_fields[field_key])
                # クリックしてもリンク状態が変わらないこと（HUD誤操作防止ガードのみ反応し、トグルや解除は発火しない）
                ctrl.handle_event(EditorEvent(screen_pos=(fx, fy), is_press=True, button="LEFT"))
            self.assertEqual(len(ctrl.doc.symmetry_links), 1)
            self.assertTrue(find_link_for_piece(ctrl.doc, p_a.id).sync_shape)

    def test_partial_seam_split_ratio_preservation_on_center_seam(self) -> None:
        """部分縫合（t0=0.1, t1=0.4 等）がある辺を中点分割した際に相手側の部分範囲が正確維持されること."""
        doc = Document.new()
        p_l = doc.add_rectangle_piece((0.0, 0.0), (0.2, 0.4), name="Left")
        ctrl = EditorController(doc=doc)
        ctrl.selection.select_piece(p_l.id)
        self.assertTrue(ctrl.create_symmetric_linked_piece(mode=SymmetryMode.MIRROR_LR))
        lk = find_link_for_piece(ctrl.doc, p_l.id)
        p_r_id = lk.other_piece_id(p_l.id)
        p_r = ctrl.doc.pieces[p_r_id]
        outer_l = p_l.get_outer_path()
        outer_r = p_r.get_outer_path()

        # 左側上辺 (2->3: x 0.2->0.0) の t=0.1..0.4 と 右側上辺 (対応逆順辺) の t=0.6..0.9 を部分縫合
        er_a = EdgeRange(
            piece_id=p_l.id,
            path_id=outer_l.id,
            start_node_id=outer_l.nodes[2].id,
            end_node_id=outer_l.nodes[3].id,
            t0=0.1,
            t1=0.4,
        )
        # 右側上辺 (nodes[0]=(0.2,0.4) -> nodes[1]=(0,0.4) の逆側、すなわち outer_r の対応セグメント)
        dst_s = lk.node_map[outer_l.nodes[3].id]
        dst_e = lk.node_map[outer_l.nodes[2].id]
        er_b = EdgeRange(
            piece_id=p_r_id,
            path_id=lk.path_map[outer_l.id],
            start_node_id=dst_s,
            end_node_id=dst_e,
            t0=0.6,
            t1=0.9,
        )
        sid = new_id()
        ctrl.doc.seams[sid] = Seam(id=sid, a=er_a, b=er_b, reverse=True)

        # 上辺を中点 (t=0.5) で分割 -> どちらも前半/後半の片側1セグメントのみに絞られ t0..t1 が比率換算されること
        ctrl.selection.select_edge(EdgeRange(
            piece_id=p_l.id, path_id=outer_l.id, start_node_id=outer_l.nodes[2].id, end_node_id=outer_l.nodes[3].id
        ))
        self.assertTrue(ctrl.subdivide_selected_edge(ratio=0.5))
        seam_after = ctrl.doc.seams[sid]
        self.assertEqual(len(seam_after.effective_a()), 1)
        self.assertEqual(len(seam_after.effective_b()), 1)
        # 左側は [0.1, 0.4] / 0.5 -> [0.2, 0.8]、右側も対応後半セグメント [0.6..0.9] -> [0.2, 0.8]
        self.assertAlmostEqual(seam_after.effective_a()[0].t0, 0.2, places=3)
        self.assertAlmostEqual(seam_after.effective_a()[0].t1, 0.8, places=3)
        self.assertAlmostEqual(seam_after.effective_b()[0].t0, 0.2, places=3)
        self.assertAlmostEqual(seam_after.effective_b()[0].t1, 0.8, places=3)

    def test_closed_open_local_seam_and_mirror_duplicate_extras(self) -> None:
        """閉パス×開パスの自己完結シーム反転・waypoints変換と mirror_duplicate_across_edge 補完を検証."""
        doc = Document.new()
        p_l = doc.add_rectangle_piece((0.0, 0.0), (0.2, 0.4), name="Body_L")
        outer_l = p_l.get_outer_path()
        int_pid = new_id()
        n_i0 = Node(id=new_id(), position=(0.05, 0.1))
        n_i1 = Node(id=new_id(), position=(0.05, 0.3))
        p_l.paths[int_pid] = Path(id=int_pid, role=PathRole.INTERNAL, nodes=[n_i0, n_i1], closed=False)

        # 開パス上にノッチを配置
        open_notch_id = new_id()
        doc.notches[open_notch_id] = Notch(
            id=open_notch_id,
            piece_id=p_l.id,
            path_id=int_pid,
            segment_start_id=n_i0.id,
            t=0.25,
        )

        # 閉パス (outer) × 開パス (internal) の自己完結シーム + waypoints
        local_sid = new_id()
        doc.seams[local_sid] = Seam(
            id=local_sid,
            a=EdgeRange(piece_id=p_l.id, path_id=outer_l.id, start_node_id=outer_l.nodes[3].id, end_node_id=outer_l.nodes[0].id),
            b=EdgeRange(piece_id=p_l.id, path_id=int_pid, start_node_id=n_i0.id, end_node_id=n_i1.id),
            reverse=False,
            waypoints=[Waypoint(id=new_id(), position_3d=(0.12, -0.05, 0.9))],
        )

        # Shift+U 相当（link=True）で右辺軸の鏡像複製を実行
        er_right = EdgeRange(
            piece_id=p_l.id,
            path_id=outer_l.id,
            start_node_id=outer_l.nodes[1].id,
            end_node_id=outer_l.nodes[2].id,
        )
        p_r = doc.mirror_duplicate_across_edge(er_right, create_seam=True, link=True)
        self.assertIsNotNone(p_r)
        lk = find_link_for_piece(doc, p_l.id)
        self.assertIsNotNone(lk)

        # 開パスノッチが複製されていること
        mir_open_nid = lk.notch_map.get(open_notch_id)
        self.assertIsNotNone(mir_open_nid)
        self.assertAlmostEqual(doc.notches[mir_open_nid].t, 0.25, places=4)

        # 閉×開自己完結シームは a_flipped(True) != b_flipped(False) により reverse が反転し waypoints.x も反転する
        mir_local_sid = lk.seam_map.get(local_sid)
        self.assertIsNotNone(mir_local_sid)
        mir_seam = doc.seams[mir_local_sid]
        self.assertTrue(mir_seam.reverse)
        self.assertAlmostEqual(mir_seam.waypoints[0].position_3d[0], -0.12, places=4)

    def test_rev_key_edge_range_split_preserves_direction_and_partial_range(self) -> None:
        """逆向き EdgeRange (rev_key) の分割時に t0/t1 が反転せず開パス順序異常でもクラッシュしないこと."""
        doc = Document.new()
        p = doc.add_rectangle_piece((0.0, 0.0), (0.2, 0.2), name="Panel")
        outer = p.get_outer_path()
        u_id, v_id = outer.nodes[0].id, outer.nodes[1].id
        mid_id = new_id()
        splits = {
            (outer.id, u_id, v_id): ([u_id, mid_id, v_id], [0.0, 0.5, 1.0]),
        }

        # 1. rev_key 全体 (0.0 -> 1.0)
        er_full = EdgeRange(piece_id=p.id, path_id=outer.id, start_node_id=v_id, end_node_id=u_id, t0=0.0, t1=1.0)
        out_full, ch_full = _expand_split_edge_ranges([er_full], piece_id=p.id, splits=splits)
        self.assertTrue(ch_full)
        self.assertEqual([(e.start_node_id, e.end_node_id) for e in out_full], [(v_id, mid_id), (mid_id, u_id)])
        for e in out_full:
            self.assertAlmostEqual(e.t0, 0.0, places=5)
            self.assertAlmostEqual(e.t1, 1.0, places=5)

        # 2. rev_key 部分 (0.2 -> 0.8)
        er_part = EdgeRange(piece_id=p.id, path_id=outer.id, start_node_id=v_id, end_node_id=u_id, t0=0.2, t1=0.8)
        out_part, ch_part = _expand_split_edge_ranges([er_part], piece_id=p.id, splits=splits)
        self.assertTrue(ch_part)
        self.assertEqual([(e.start_node_id, e.end_node_id) for e in out_part], [(v_id, mid_id), (mid_id, u_id)])
        self.assertAlmostEqual(out_part[0].t0, 0.4, places=5)
        self.assertAlmostEqual(out_part[0].t1, 1.0, places=5)
        self.assertAlmostEqual(out_part[1].t0, 0.0, places=5)
        self.assertAlmostEqual(out_part[1].t1, 0.6, places=5)

        # 3. rev_key 逆行 (0.8 -> 0.2)
        er_back = EdgeRange(piece_id=p.id, path_id=outer.id, start_node_id=v_id, end_node_id=u_id, t0=0.8, t1=0.2)
        out_back, ch_back = _expand_split_edge_ranges([er_back], piece_id=p.id, splits=splits)
        self.assertTrue(ch_back)
        self.assertEqual([(e.start_node_id, e.end_node_id) for e in out_back], [(mid_id, u_id), (v_id, mid_id)])
        self.assertAlmostEqual(out_back[0].t0, 0.6, places=5)
        self.assertAlmostEqual(out_back[0].t1, 0.0, places=5)
        self.assertAlmostEqual(out_back[1].t0, 1.0, places=5)
        self.assertAlmostEqual(out_back[1].t1, 0.4, places=5)

        # 4. 実 EditorController 上で rev_key 未同期シーム分割
        doc2 = Document.new()
        p_l = doc2.add_rectangle_piece((0.0, 0.0), (0.2, 0.2), name="Left")
        p_m = doc2.add_rectangle_piece((0.5, 0.0), (0.7, 0.2), name="Mid")
        ctrl = EditorController(doc=doc2)
        ctrl.selection.select_piece(p_l.id)
        self.assertTrue(ctrl.create_symmetric_linked_piece(mode=SymmetryMode.MIRROR_LR))
        lk = find_link_for_piece(ctrl.doc, p_l.id)
        lk.sync_seams = False
        p_r_id = lk.other_piece_id(p_l.id)
        p_r = ctrl.doc.pieces[p_r_id]
        outer_l = p_l.get_outer_path()
        outer_r = p_r.get_outer_path()
        outer_m = p_m.get_outer_path()

        # outer_r 上で逆方向 (dst_1 -> dst_0) の未同期シーム (t0=0.2, t1=0.8)
        dst_0 = lk.node_map[outer_l.nodes[0].id]
        dst_1 = lk.node_map[outer_l.nodes[1].id]
        sid_r = new_id()
        ctrl.doc.seams[sid_r] = Seam(
            id=sid_r,
            a=EdgeRange(piece_id=p_r_id, path_id=outer_r.id, start_node_id=dst_0, end_node_id=dst_1, t0=0.2, t1=0.8),
            b=EdgeRange(piece_id=p_m.id, path_id=outer_m.id, start_node_id=outer_m.nodes[0].id, end_node_id=outer_m.nodes[1].id),
        )
        ctrl.selection.select_edge(EdgeRange(
            piece_id=p_l.id, path_id=outer_l.id, start_node_id=outer_l.nodes[0].id, end_node_id=outer_l.nodes[1].id,
        ))
        self.assertTrue(ctrl.subdivide_selected_edge(ratio=0.5))
        eff_r = ctrl.doc.seams[sid_r].effective_a()
        self.assertEqual(len(eff_r), 2)
        self.assertAlmostEqual(eff_r[0].t0, 0.4, places=3)
        self.assertAlmostEqual(eff_r[0].t1, 1.0, places=3)
        self.assertAlmostEqual(eff_r[1].t0, 0.0, places=3)
        self.assertAlmostEqual(eff_r[1].t1, 0.6, places=3)

        # 5. 開パスで idx_u >= idx_v となっても IndexError を出さないこと
        open_pid = new_id()
        na = Node(id=new_id(), position=(0.0, 0.0))
        nb = Node(id=new_id(), position=(0.1, 0.0))
        nc = Node(id=new_id(), position=(0.2, 0.0))
        p_open = doc.add_rectangle_piece((0.0, 0.0), (0.2, 0.2), name="OpenHost")
        p_open.paths[open_pid] = Path(id=open_pid, role=PathRole.INTERNAL, nodes=[na, nb, nc], closed=False)
        bad_runs = _find_subdivided_node_runs({open_pid: (False, [nc.id, na.id])}, p_open)
        self.assertEqual(bad_runs, {})

    def test_reenable_shape_or_seams_blocked_after_topology_divergence(self) -> None:
        """sync_shape=False 中に片側トポロジを変更した場合に Shape/Seam 再ONが拒否され再一致後に許可されること."""
        doc = Document.new()
        p_l = doc.add_rectangle_piece((0.0, 0.0), (0.2, 0.3), name="Panel_L")
        ctrl = EditorController(doc=doc)
        ctrl.selection.select_piece(p_l.id)
        self.assertTrue(ctrl.create_symmetric_linked_piece(mode=SymmetryMode.MIRROR_LR))
        lk = find_link_for_piece(ctrl.doc, p_l.id)
        p_r_id = lk.other_piece_id(p_l.id)
        p_r = ctrl.doc.pieces[p_r_id]

        # Shape を OFF にして左側だけ辺分割
        ctrl.selection.select_piece(p_l.id)
        self.assertTrue(ctrl.toggle_selected_link_flag("sync_shape"))
        self.assertFalse(lk.sync_shape)
        outer_l = p_l.get_outer_path()
        ctrl.selection.select_edge(EdgeRange(
            piece_id=p_l.id, path_id=outer_l.id, start_node_id=outer_l.nodes[0].id, end_node_id=outer_l.nodes[1].id,
        ))
        self.assertTrue(ctrl.subdivide_selected_edge(ratio=0.5))
        self.assertEqual(len(p_l.get_outer_path().nodes), 5)
        self.assertEqual(len(p_r.get_outer_path().nodes), 4)

        # トポロジ不一致のため Shape/Seam 再有効化が拒否され、相手側は壊れない
        ctrl.selection.select_piece(p_l.id)
        self.assertFalse(ctrl.toggle_selected_link_flag("sync_shape"))
        self.assertFalse(lk.sync_shape)
        self.assertIn("topologies do not match", ctrl.status_message)
        lk.sync_seams = False
        self.assertFalse(ctrl.toggle_selected_link_flag("sync_seams"))
        self.assertFalse(lk.sync_seams)
        self.assertEqual(len(p_r.get_outer_path().nodes), 4)

        # 右側の対応辺も分割してトポロジ再一致させると Shape 再有効化が通る
        outer_r = p_r.get_outer_path()
        r_s = lk.node_map[outer_l.nodes[2].id]
        r_e = lk.node_map[outer_l.nodes[0].id]
        ctrl.selection.select_edge(EdgeRange(
            piece_id=p_r_id, path_id=outer_r.id, start_node_id=r_s, end_node_id=r_e,
        ))
        self.assertTrue(ctrl.subdivide_selected_edge(ratio=0.5))
        self.assertEqual(len(p_r.get_outer_path().nodes), 5)
        ctrl.selection.select_piece(p_l.id)
        self.assertTrue(ctrl.toggle_selected_link_flag("sync_shape"))
        self.assertTrue(lk.sync_shape)

    def test_multi_link_mixed_sync_seams_split_and_delete(self) -> None:
        """複数リンク混在時 (片方 sync_seams=False) に辺分割修復が機能し、削除時は AND 条件で独立維持されること."""
        doc = Document.new()
        sl_l = doc.add_rectangle_piece((0.0, 0.0), (0.2, 0.2), name="Sleeve_L")
        bd_l = doc.add_rectangle_piece((0.4, 0.0), (0.6, 0.3), name="Body_L")
        ctrl = EditorController(doc=doc)

        ctrl.selection.select_piece(sl_l.id)
        self.assertTrue(ctrl.create_symmetric_linked_piece(mode=SymmetryMode.MIRROR_LR))
        sl_lk = find_link_for_piece(ctrl.doc, sl_l.id)
        sl_r_id = sl_lk.other_piece_id(sl_l.id)
        sl_r = ctrl.doc.pieces[sl_r_id]

        ctrl.selection.select_piece(bd_l.id)
        self.assertTrue(ctrl.create_symmetric_linked_piece(mode=SymmetryMode.MIRROR_LR))
        bd_lk = find_link_for_piece(ctrl.doc, bd_l.id)
        bd_r_id = bd_lk.other_piece_id(bd_l.id)
        bd_r = ctrl.doc.pieces[bd_r_id]

        # 2リンクを跨ぐシームペアを先に作成し、その後 bd_lk だけ sync_seams=False にする
        sl_l_out = sl_l.get_outer_path()
        sl_r_out = sl_r.get_outer_path()
        bd_l_out = bd_l.get_outer_path()
        bd_r_out = bd_r.get_outer_path()

        sid_l = new_id()
        ctrl.doc.seams[sid_l] = Seam(
            id=sid_l,
            a=EdgeRange(piece_id=sl_l.id, path_id=sl_l_out.id, start_node_id=sl_l_out.nodes[0].id, end_node_id=sl_l_out.nodes[1].id),
            b=EdgeRange(piece_id=bd_l.id, path_id=bd_l_out.id, start_node_id=bd_l_out.nodes[0].id, end_node_id=bd_l_out.nodes[1].id),
        )
        sid_r = new_id()
        ctrl.doc.seams[sid_r] = Seam(
            id=sid_r,
            a=EdgeRange(
                piece_id=sl_r_id,
                path_id=sl_r_out.id,
                start_node_id=sl_lk.node_map[sl_l_out.nodes[1].id],
                end_node_id=sl_lk.node_map[sl_l_out.nodes[0].id],
            ),
            b=EdgeRange(
                piece_id=bd_r_id,
                path_id=bd_r_out.id,
                start_node_id=bd_lk.node_map[bd_l_out.nodes[1].id],
                end_node_id=bd_lk.node_map[bd_l_out.nodes[0].id],
            ),
        )
        sl_lk.set_mapping("seam", source_piece_id=sl_l.id, src_id=sid_l, dst_id=sid_r)
        bd_lk.set_mapping("seam", source_piece_id=bd_l.id, src_id=sid_l, dst_id=sid_r)
        bd_lk.sync_seams = False

        # sl_l 側辺分割 -> sync_seam_updated は False でも、sid_r の sl_r 側が 2 分割修復されること
        ctrl.selection.select_edge(EdgeRange(
            piece_id=sl_l.id, path_id=sl_l_out.id, start_node_id=sl_l_out.nodes[0].id, end_node_id=sl_l_out.nodes[1].id,
        ))
        self.assertTrue(ctrl.subdivide_selected_edge(ratio=0.5))
        self.assertEqual(len(ctrl.doc.seams[sid_r].effective_a()), 2)
        for er in ctrl.doc.seams[sid_r].effective_a():
            self.assertIsNotNone(sl_r.get_outer_path().resolve_edge_range(er))

        # sid_l を削除 -> bd_lk.sync_seams=False のため sid_r は自動削除されず残ること
        ctrl.selection.select_seam(sid_l)
        self.assertTrue(ctrl.delete_selected())
        self.assertNotIn(sid_l, ctrl.doc.seams)
        self.assertIn(sid_r, ctrl.doc.seams)
        self.assertIsNone(sl_lk.resolve_other_id("seam", sid_l))
        self.assertIsNone(bd_lk.resolve_other_id("seam", sid_l))

    def test_horizontal_flip_syncs_placement_and_vertical_flip_keeps_placement(self) -> None:
        """片側の水平反転で相方3D配置も左右反転同期され、垂直反転では3D配置が変わらないこと."""
        doc = Document.new()
        p_l = doc.add_rectangle_piece((0.0, 0.0), (0.2, 0.3), name="Sleeve_L")
        doc.placements[p_l.id] = Placement(
            piece_id=p_l.id,
            offset_3d=(0.15, 0.0, 0.9),
            target_bone="UpperArm_L",
            bone_angle_deg=-90.0,
        )
        ctrl = EditorController(doc=doc)
        ctrl.selection.select_piece(p_l.id)
        self.assertTrue(ctrl.create_symmetric_linked_piece(mode=SymmetryMode.MIRROR_LR))
        lk = find_link_for_piece(ctrl.doc, p_l.id)
        p_r_id = lk.other_piece_id(p_l.id)

        ctrl.selection.select_piece(p_l.id)
        self.assertTrue(ctrl.flip_selected_pieces(direction="HORIZONTAL"))
        self.assertEqual(ctrl.doc.placements[p_l.id].target_bone, "UpperArm_R")
        self.assertAlmostEqual(ctrl.doc.placements[p_l.id].offset_3d[0], -0.15, places=4)
        self.assertAlmostEqual(ctrl.doc.placements[p_l.id].bone_angle_deg, 90.0, places=4)
        self.assertEqual(ctrl.doc.placements[p_r_id].target_bone, "UpperArm_L")
        self.assertAlmostEqual(ctrl.doc.placements[p_r_id].offset_3d[0], 0.15, places=4)
        self.assertAlmostEqual(ctrl.doc.placements[p_r_id].bone_angle_deg, -90.0, places=4)

        self.assertTrue(ctrl.flip_selected_pieces(direction="VERTICAL"))
        self.assertEqual(ctrl.doc.placements[p_l.id].target_bone, "UpperArm_R")
        self.assertEqual(ctrl.doc.placements[p_r_id].target_bone, "UpperArm_L")
        self.assertAlmostEqual(ctrl.doc.placements[p_l.id].offset_3d[0], -0.15, places=4)
        self.assertAlmostEqual(ctrl.doc.placements[p_r_id].offset_3d[0], 0.15, places=4)

    def test_multi_link_mixed_sync_seams_direct_delete_respects_and_condition(self) -> None:
        """複数リンク混在時に片側シームが直接削除されても他リンクが sync_seams=False なら残存側を削除しないこと."""
        doc = Document.new()
        sl_l = doc.add_rectangle_piece((0.0, 0.0), (0.2, 0.2), name="Sleeve_L")
        bd_l = doc.add_rectangle_piece((0.4, 0.0), (0.6, 0.3), name="Body_L")
        ctrl = EditorController(doc=doc)

        ctrl.selection.select_piece(sl_l.id)
        self.assertTrue(ctrl.create_symmetric_linked_piece(mode=SymmetryMode.MIRROR_LR))
        sl_lk = find_link_for_piece(ctrl.doc, sl_l.id)
        sl_r_id = sl_lk.other_piece_id(sl_l.id)

        ctrl.selection.select_piece(bd_l.id)
        self.assertTrue(ctrl.create_symmetric_linked_piece(mode=SymmetryMode.MIRROR_LR))
        bd_lk = find_link_for_piece(ctrl.doc, bd_l.id)
        bd_r_id = bd_lk.other_piece_id(bd_l.id)

        sl_l_out = sl_l.get_outer_path()
        sl_r_out = ctrl.doc.pieces[sl_r_id].get_outer_path()
        bd_l_out = bd_l.get_outer_path()
        bd_r_out = ctrl.doc.pieces[bd_r_id].get_outer_path()

        sid_l = new_id()
        ctrl.doc.seams[sid_l] = Seam(
            id=sid_l,
            a=EdgeRange(piece_id=sl_l.id, path_id=sl_l_out.id, start_node_id=sl_l_out.nodes[0].id, end_node_id=sl_l_out.nodes[1].id),
            b=EdgeRange(piece_id=bd_l.id, path_id=bd_l_out.id, start_node_id=bd_l_out.nodes[0].id, end_node_id=bd_l_out.nodes[1].id),
        )
        sid_r = new_id()
        ctrl.doc.seams[sid_r] = Seam(
            id=sid_r,
            a=EdgeRange(
                piece_id=sl_r_id,
                path_id=sl_r_out.id,
                start_node_id=sl_lk.node_map[sl_l_out.nodes[1].id],
                end_node_id=sl_lk.node_map[sl_l_out.nodes[0].id],
            ),
            b=EdgeRange(
                piece_id=bd_r_id,
                path_id=bd_r_out.id,
                start_node_id=bd_lk.node_map[bd_l_out.nodes[1].id],
                end_node_id=bd_lk.node_map[bd_l_out.nodes[0].id],
            ),
        )
        sl_lk.set_mapping("seam", source_piece_id=sl_l.id, src_id=sid_l, dst_id=sid_r)
        bd_lk.set_mapping("seam", source_piece_id=bd_l.id, src_id=sid_l, dst_id=sid_r)
        bd_lk.sync_seams = False

        # sync_seam_deleted を経由せず sid_l が直接消えた状態で sl_l 側のトポロジ同期を実行
        ctrl.doc.seams.pop(sid_l, None)
        sync_piece_from_source(ctrl.doc, sl_l.id, sync_geometry=True, sync_placement=False, sync_props=False, sync_bands=False)
        self.assertIn(sid_r, ctrl.doc.seams)
        self.assertIsNone(sl_lk.resolve_other_id("seam", sid_l))
        self.assertIsNone(bd_lk.resolve_other_id("seam", sid_l))

    def test_opposite_fb_bone_plane_projection_matches_y_mirror_with_pattern_up_and_tilt(self) -> None:
        """OPPOSITE_FB で pattern_up_angle_deg と bone_tilt_deg を併用しても3D投影が厳密にY鏡像一致すること."""
        head = (0.0, 0.0, 0.8)
        tail = (0.0, 0.0, 1.3)
        poly = [(0.0, 0.0), (0.24, 0.0), (0.20, 0.30), (0.05, 0.35), (0.0, 0.15)]
        for ang, up_deg, tilt_deg in ((35.0, 90.0, 20.0), (20.0, 35.0, -15.0)):
            doc = Document.new()
            front = doc.add_polygon_piece(poly, name="Torso_Front")
            doc.placements[front.id] = Placement(
                piece_id=front.id,
                target_bone="Spine",
                bone_t=0.5,
                bone_angle_deg=ang,
                surface_offset=0.10,
                pattern_up_angle_deg=up_deg,
                bone_tilt_deg=tilt_deg,
            )
            res = create_linked_mirror_piece(doc, front.id, mode=SymmetryMode.OPPOSITE_FB)
            self.assertIsNotNone(res)
            back, lk = res

            pl_f = doc.placements[front.id]
            pl_b = doc.placements[back.id]
            outer_f = front.get_outer_path()
            outer_b = back.get_outer_path()
            pts_f_2d = np.array([nd.position for nd in outer_f.nodes], dtype=np.float64)
            pts_b_2d = np.array([nd.position for nd in outer_b.nodes], dtype=np.float64)

            p3d_f = project_2d_points_to_bone_plane(
                pts_f_2d,
                head_3d=head,
                tail_3d=tail,
                bone_t=pl_f.bone_t,
                bone_angle_deg=pl_f.bone_angle_deg,
                surface_offset=pl_f.surface_offset,
                pattern_up_angle_deg=pl_f.pattern_up_angle_deg,
                bone_tilt_deg=pl_f.bone_tilt_deg,
            )
            p3d_b = project_2d_points_to_bone_plane(
                pts_b_2d,
                head_3d=head,
                tail_3d=tail,
                bone_t=pl_b.bone_t,
                bone_angle_deg=pl_b.bone_angle_deg,
                surface_offset=pl_b.surface_offset,
                pattern_up_angle_deg=pl_b.pattern_up_angle_deg,
                bone_tilt_deg=pl_b.bone_tilt_deg,
            )
            idx_b_by_id = {nd.id: idx for idx, nd in enumerate(outer_b.nodes)}
            for i_f, nd_f in enumerate(outer_f.nodes):
                i_b = idx_b_by_id[lk.node_map[nd_f.id]]
                pf = p3d_f[i_f]
                pb = p3d_b[i_b]
                self.assertAlmostEqual(float(pb[0]), float(pf[0]), places=4)
                self.assertAlmostEqual(float(pb[1]), float(-pf[1]), places=4)
                self.assertAlmostEqual(float(pb[2]), float(pf[2]), places=4)

    def test_same_link_cross_piece_non_center_seam_split_is_order_independent(self) -> None:
        """同一リンクの2ピース間に非中心対称シーム対があっても doc.seams 辞書順に依存せず両方が正しく分割されること."""
        for reverse_order in (False, True):
            doc = Document.new()
            p_a = doc.add_rectangle_piece((0.0, 0.0), (0.2, 0.3), name="Left")
            ctrl = EditorController(doc=doc)
            ctrl.selection.select_piece(p_a.id)
            self.assertTrue(ctrl.create_symmetric_linked_piece(mode=SymmetryMode.MIRROR_LR))
            lk = find_link_for_piece(ctrl.doc, p_a.id)
            p_b_id = lk.other_piece_id(p_a.id)
            p_b = ctrl.doc.pieces[p_b_id]

            out_a = p_a.get_outer_path()
            out_b = p_b.get_outer_path()
            # 非中心対称シーム s1: p_a 上辺 (2->3) <-> p_b 下辺 (map[1]->map[0])
            # 対称シーム   s2: p_b 上辺 (map[3]->map[2]) <-> p_a 下辺 (0->1)
            s1_id = new_id()
            ctrl.doc.seams[s1_id] = Seam(
                id=s1_id,
                a=EdgeRange(piece_id=p_a.id, path_id=out_a.id, start_node_id=out_a.nodes[2].id, end_node_id=out_a.nodes[3].id),
                b=EdgeRange(
                    piece_id=p_b_id,
                    path_id=out_b.id,
                    start_node_id=lk.node_map[out_a.nodes[1].id],
                    end_node_id=lk.node_map[out_a.nodes[0].id],
                ),
            )
            s2_id = sync_seam_created(ctrl.doc, s1_id)
            self.assertIsNotNone(s2_id)
            if reverse_order:
                s2_obj = ctrl.doc.seams[s2_id]
                s1_obj = ctrl.doc.seams[s1_id]
                ctrl.doc.seams = {s2_id: s2_obj, s1_id: s1_obj}

            # p_a の上辺を分割 -> s1 の上辺 (a側) と s2 の上辺 (a側) が両方 2 分割、下辺は各 1 セグメントのまま
            ctrl.selection.select_edge(EdgeRange(
                piece_id=p_a.id, path_id=out_a.id, start_node_id=out_a.nodes[2].id, end_node_id=out_a.nodes[3].id,
            ))
            self.assertTrue(ctrl.subdivide_selected_edge(ratio=0.5))

            s1_after = ctrl.doc.seams[s1_id]
            s2_after = ctrl.doc.seams[s2_id]
            self.assertEqual(len(s1_after.effective_a()), 2)
            self.assertEqual(len(s1_after.effective_b()), 1)
            self.assertEqual(len(s2_after.effective_a()), 2)
            self.assertEqual(len(s2_after.effective_b()), 1)
            for er in s1_after.effective_a() + s1_after.effective_b() + s2_after.effective_a() + s2_after.effective_b():
                target_piece = ctrl.doc.pieces[er.piece_id]
                self.assertIsNotNone(target_piece.paths[er.path_id].resolve_edge_range(er))

    def test_piece_only_move_skips_geometry_sync_while_rotate_and_scale_sync(self) -> None:
        """ピース全体ドラッグ/G移動では不要な幾何同期をスキップし、R/Sでは相方形状へ同期すること."""
        doc = Document.new()
        p_l = doc.add_rectangle_piece((0.0, 0.0), (0.2, 0.2), name="Sleeve_L")
        ctrl = EditorController(doc=doc)
        select_tool = SelectTool()
        ctrl.register_tool("SELECT", select_tool)
        ctrl.selection.select_piece(p_l.id)
        self.assertTrue(ctrl.create_symmetric_linked_piece(mode=SymmetryMode.MIRROR_LR))
        lk = find_link_for_piece(ctrl.doc, p_l.id)
        p_r_id = lk.other_piece_id(p_l.id)
        p_r = ctrl.doc.pieces[p_r_id]

        with patch("taremin_cloth.pattern.editor.sync_piece_from_source", wraps=sync_piece_from_source) as mock_sync:
            # 1. SelectTool によるピース本体ドラッグ移動
            ctrl.selection.select_piece(p_l.id)
            s_down = ctrl.view.world_to_screen((0.1, 0.1))
            s_move = ctrl.view.world_to_screen((0.25, 0.15))
            ctrl.handle_event(EditorEvent(screen_pos=s_down, world_pos=(0.1, 0.1), is_press=True, button="LEFT"))
            ctrl.handle_event(EditorEvent(screen_pos=s_move, world_pos=(0.25, 0.15), is_move=True))
            ctrl.handle_event(EditorEvent(screen_pos=s_move, world_pos=(0.25, 0.15), is_release=True, button="LEFT"))

            # 2. モーダル G 移動
            ctrl.selection.select_piece(p_l.id)
            ctrl.start_modal_transform(mode="MOVE", cursor_world=(0.25, 0.15))
            ctrl.handle_event(EditorEvent(world_pos=(0.35, 0.25), is_move=True))
            ctrl.handle_event(EditorEvent(key="ENTER", is_press=True))

            geom_calls_during_move = [c for c in mock_sync.call_args_list if c.kwargs.get("sync_geometry")]
            self.assertEqual(geom_calls_during_move, [])

            # 3. モーダル R 回転と S 拡大縮小では幾何同期が発火し、p_r のローカルサイズが2倍になる
            mock_sync.reset_mock()
            ctrl.start_modal_transform(mode="ROTATE", cursor_world=(0.35, 0.25))
            ctrl.handle_event(EditorEvent(key="4", unicode="4"))
            ctrl.handle_event(EditorEvent(key="5", unicode="5"))
            ctrl.handle_event(EditorEvent(key="ENTER"))

            ctrl.start_modal_transform(mode="SCALE", cursor_world=(0.35, 0.25))
            ctrl.handle_event(EditorEvent(key="2", unicode="2"))
            ctrl.handle_event(EditorEvent(key="ENTER"))

            geom_calls_during_rs = [c for c in mock_sync.call_args_list if c.kwargs.get("sync_geometry")]
            self.assertGreaterEqual(len(geom_calls_during_rs), 2)
            xs_r = [nd.position[0] for nd in p_r.get_outer_path().nodes]
            self.assertAlmostEqual(max(xs_r) - min(xs_r), 0.2 * math.sqrt(2.0) * 2.0, places=3)

    def test_piece_link_from_dict_handles_malformed_json_fields(self) -> None:
        """PieceLink.from_dict が破損フィールド入力でも例外なくフォールバック復元できること."""
        lk = PieceLink.from_dict({
            "id": "lk_bad",
            "piece_a_id": "pa",
            "piece_b_id": "pb",
            "mode": "UNKNOWN_MODE",
            "mirror_origin_a": ["not_a_float", None],
            "mirror_origin_b": [float("nan"), 1.0],
            "mirror_normal": [0.0, 0.0],
            "path_map": None,
            "node_map": "oops",
            "notch_map": [1, 2],
            "seam_map": {"s1": 123},
            "band_map": None,
        })
        self.assertEqual(lk.id, "lk_bad")
        self.assertEqual(lk.mode, SymmetryMode.MIRROR_LR)
        self.assertEqual(lk.mirror_origin_a, (0.0, 0.0))
        self.assertEqual(lk.mirror_origin_b, (0.0, 0.0))
        self.assertEqual(lk.mirror_normal, (1.0, 0.0))
        self.assertEqual(lk.path_map, {})
        self.assertEqual(lk.node_map, {})
        self.assertEqual(lk.notch_map, {})
        self.assertEqual(lk.seam_map, {"s1": "123"})
        self.assertEqual(lk.band_map, {})

    def test_modal_cursor_move_live_sync_and_cancel_restores_partner(self) -> None:
        """モーダル変形のカーソル移動中に相方へライブ同期され、ESCキャンセルで相方も元へ戻ること."""
        doc = Document.new()
        p_l = doc.add_rectangle_piece((0.0, 0.0), (0.2, 0.2), name="Left")
        ctrl = EditorController(doc=doc)
        ctrl.selection.select_piece(p_l.id)
        self.assertTrue(ctrl.create_symmetric_linked_piece(mode=SymmetryMode.MIRROR_LR))
        lk = find_link_for_piece(ctrl.doc, p_l.id)
        p_r_id = lk.other_piece_id(p_l.id)
        p_r = ctrl.doc.pieces[p_r_id]

        # 1. 頂点モーダル G 移動中のライブプレビュー同期と ESC キャンセル復元
        n_l = p_l.get_outer_path().nodes[0]
        n_r_id = lk.node_map[n_l.id]
        n_r = next(nd for nd in p_r.get_outer_path().nodes if nd.id == n_r_id)
        orig_l_pos = n_l.position
        orig_r_pos = n_r.position

        ctrl.selection.select_node(p_l.id, n_l.id)
        ctrl.start_modal_transform(mode="MOVE", cursor_world=orig_l_pos)
        ctrl.handle_event(EditorEvent(world_pos=(orig_l_pos[0] - 0.05, orig_l_pos[1] + 0.02), is_move=True))
        n_l_cur = next(nd for nd in ctrl.doc.pieces[p_l.id].get_outer_path().nodes if nd.id == n_l.id)
        n_r_cur = next(nd for nd in ctrl.doc.pieces[p_r_id].get_outer_path().nodes if nd.id == n_r_id)
        self.assertAlmostEqual(n_l_cur.position[0], orig_l_pos[0] - 0.05, places=4)
        self.assertAlmostEqual(n_r_cur.position[0], orig_r_pos[0] + 0.05, places=4)
        self.assertAlmostEqual(n_r_cur.position[1], orig_r_pos[1] + 0.02, places=4)

        ctrl.handle_event(EditorEvent(key="ESCAPE"))
        n_l_after = next(nd for nd in ctrl.doc.pieces[p_l.id].get_outer_path().nodes if nd.id == n_l.id)
        n_r_after = next(nd for nd in ctrl.doc.pieces[p_r_id].get_outer_path().nodes if nd.id == n_r_id)
        self.assertAlmostEqual(n_l_after.position[0], orig_l_pos[0], places=4)
        self.assertAlmostEqual(n_l_after.position[1], orig_l_pos[1], places=4)
        self.assertAlmostEqual(n_r_after.position[0], orig_r_pos[0], places=4)
        self.assertAlmostEqual(n_r_after.position[1], orig_r_pos[1], places=4)

        # 2. ピース全体モーダル SCALE のカーソル移動中ライブ同期と ESC キャンセル復元
        ctrl.selection.select_piece(p_l.id)
        ctrl.start_modal_transform(mode="SCALE", cursor_world=(0.2, 0.1))
        ctrl.handle_event(EditorEvent(world_pos=(0.3, 0.1), is_move=True))
        xs_r_live = [nd.position[0] for nd in ctrl.doc.pieces[p_r_id].get_outer_path().nodes]
        self.assertAlmostEqual(max(xs_r_live) - min(xs_r_live), 0.4, places=3)

        ctrl.handle_event(EditorEvent(key="ESCAPE"))
        xs_l_rest = [nd.position[0] for nd in ctrl.doc.pieces[p_l.id].get_outer_path().nodes]
        xs_r_rest = [nd.position[0] for nd in ctrl.doc.pieces[p_r_id].get_outer_path().nodes]
        self.assertAlmostEqual(max(xs_l_rest) - min(xs_l_rest), 0.2, places=4)
        self.assertAlmostEqual(max(xs_r_rest) - min(xs_r_rest), 0.2, places=4)


if __name__ == "__main__":
    unittest.main()
