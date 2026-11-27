# -*- coding: utf-8 -*-
"""Phase 3 Step 3.1: 裁断・ダーツ・対称展開・対称複製の単体テスト."""

import unittest

from taremin_cloth.pattern.document import Document
from taremin_cloth.pattern.editor import EditorController, EditorEvent
from taremin_cloth.pattern.tools.cut import CutTool
from taremin_cloth.pattern.tools.dart import DartTool
from taremin_cloth.pattern.tools.select import SelectTool


class TestPatternCutDartUnfold(unittest.TestCase):
    """裁断、ダーツ、対称展開・複製のテストケース."""

    def setUp(self) -> None:
        self.doc = Document.new()
        # 0.2m x 0.2m の矩形ピースを作成 (中心原点: -0.1 ~ 0.1)
        piece = self.doc.add_rectangle_piece(
            (-0.1, -0.1),
            (0.1, 0.1),
            name="Body",
        )
        self.piece_id = piece.id
        self.controller = EditorController(doc=self.doc)

    def test_cut_tool_splits_piece_and_creates_seam(self) -> None:
        """CutToolで矩形を横切ると2ピースに分割され自動縫合が生成される."""
        self.controller.set_active_tool("CUT")
        tool = self.controller.tools["CUT"]
        self.assertIsInstance(tool, CutTool)

        # ピースを左右に横切るカットライン (-0.2, 0.0) -> (0.2, 0.0)
        ev_down = EditorEvent(
            screen_pos=(0, 0),
            world_pos=(-0.2, 0.0),
            is_press=True,
            button="LEFT",
        )
        self.controller.handle_event(ev_down)

        ev_up = EditorEvent(
            screen_pos=(0, 0),
            world_pos=(0.2, 0.0),
            is_release=True,
            button="LEFT",
        )
        handled = self.controller.handle_event(ev_up)
        self.assertTrue(handled)

        # ピースが2つに分割されているはず
        self.assertEqual(len(self.doc.pieces), 2)
        piece_names = [p.name for p in self.doc.pieces.values()]
        self.assertIn("Body_A", piece_names)
        self.assertIn("Body_B", piece_names)

        # 分割線上に自動縫合が1つ生成されているはず
        self.assertEqual(len(self.doc.seams), 1)
        seam = next(iter(self.doc.seams.values()))
        self.assertNotEqual(seam.a.piece_id, seam.b.piece_id)

        # Undoで1つのピースに戻る
        self.assertTrue(self.controller.history.can_undo)
        self.controller.undo()
        self.assertEqual(len(self.controller.doc.pieces), 1)
        self.assertIn("Body", [p.name for p in self.controller.doc.pieces.values()])
        self.assertEqual(len(self.controller.doc.seams), 0)

    def test_dart_tool_creates_slit_and_seam(self) -> None:
        """DartToolで外周辺と内部Apexをクリックするとダーツと自動縫合が生成される."""
        self.controller.set_active_tool("DART")
        tool = self.controller.tools["DART"]
        self.assertIsInstance(tool, DartTool)

        # 1点目: 上辺 (-0.1, 0.1) ~ (0.1, 0.1) の中央 (0.0, 0.1) をクリック
        ev1 = EditorEvent(
            screen_pos=(0, 0),
            world_pos=(0.0, 0.1),
            is_press=True,
            button="LEFT",
        )
        self.assertTrue(self.controller.handle_event(ev1))
        self.assertEqual(tool.step, 1)

        # 2点目: 内部先端 (Apex) (0.0, 0.04) をクリック
        ev2 = EditorEvent(
            screen_pos=(0, 0),
            world_pos=(0.0, 0.04),
            is_press=True,
            button="LEFT",
        )
        self.assertTrue(self.controller.handle_event(ev2))
        self.assertEqual(tool.step, 0)

        # 外周パスのノード数が 4 から 7 (left, apex, right 追加) に増えているはず
        piece = self.doc.pieces[self.piece_id]
        outer = piece.paths[piece.outer_path_id]
        self.assertEqual(len(outer.nodes), 7)

        # ダーツ自動縫合が生成されているはず
        self.assertEqual(len(self.doc.seams), 1)
        seam = next(iter(self.doc.seams.values()))
        self.assertEqual(seam.a.piece_id, self.piece_id)
        self.assertEqual(seam.b.piece_id, self.piece_id)
        self.assertTrue(seam.reverse)

    def test_select_tool_symmetric_duplicate_with_shift_u(self) -> None:
        """SelectToolでShift+Uを押すと対称ピースが複製され、中心辺が自動縫合される."""
        self.controller.set_active_tool("SELECT")
        self.controller.selection.select_piece(self.piece_id)

        # Shift+U キーイベント
        ev = EditorEvent(
            is_press=True,
            key="U",
            shift=True,
        )
        self.assertTrue(self.controller.handle_event(ev))

        # 2つのピースが存在するはず
        self.assertEqual(len(self.doc.pieces), 2)
        piece_names = [p.name for p in self.doc.pieces.values()]
        self.assertIn("Body", piece_names)
        self.assertIn("Body_Sym", piece_names)

        # 中心辺同士を結ぶ自動縫合が1件生成されているはず
        self.assertEqual(len(self.doc.seams), 1)
        seam = next(iter(self.doc.seams.values()))
        self.assertNotEqual(seam.a.piece_id, seam.b.piece_id)

    def test_select_tool_unfold_with_u(self) -> None:
        """SelectToolでUを押すと左右対称に展開されて1つのピースになる."""
        self.controller.set_active_tool("SELECT")
        self.controller.selection.select_piece(self.piece_id)

        # U キーイベント (Shiftなし)
        ev = EditorEvent(
            is_press=True,
            key="U",
            shift=False,
        )
        self.assertTrue(self.controller.handle_event(ev))

        # ピース数は1つのまま
        self.assertEqual(len(self.doc.pieces), 1)
        piece = next(iter(self.doc.pieces.values()))
        outer = piece.paths[piece.outer_path_id]
        # 元の4ノードから展開されてノード数が増加しているはず
        self.assertGreater(len(outer.nodes), 4)

    def test_cut_curved_piece_and_remap_references(self) -> None:
        """ベジェ曲線の楕円ピースをカットした際、ベジェハンドルが保持され既存縫合・ノッチが新ピースへ引き継がれる."""
        doc = Document.new()
        ellipse = doc.add_ellipse_piece((0.0, 0.0), (0.2, 0.1), name="Sleeve")

        # ノッチを追加
        from taremin_cloth.pattern.document import Notch, NotchKind
        from taremin_cloth.pattern.ids import new_id
        notch_id = new_id()
        outer = ellipse.paths[ellipse.outer_path_id]
        doc.notches[notch_id] = Notch(
            id=notch_id,
            piece_id=ellipse.id,
            path_id=outer.id,
            segment_start_id=outer.nodes[0].id,
            t=0.2,
            kind=NotchKind.V,
        )

        controller = EditorController(doc=doc)
        controller.set_active_tool("CUT")

        # Y軸に沿って中央寄りで縦にカット (X=-0.05)
        ev_down = EditorEvent(world_pos=(-0.05, -0.3), is_press=True, button="LEFT")
        controller.handle_event(ev_down)
        ev_up = EditorEvent(world_pos=(-0.05, 0.3), is_release=True, button="LEFT")
        self.assertTrue(controller.handle_event(ev_up))

        # 2ピースに分割されていること
        self.assertEqual(len(doc.pieces), 2)
        p_a = next(p for p in doc.pieces.values() if p.name.endswith("_A"))
        p_b = next(p for p in doc.pieces.values() if p.name.endswith("_B"))

        # 新規ピースのノードにベジェハンドルが残っていること（CORNER強制変換されていないこと）
        nodes_a = p_a.paths[p_a.outer_path_id].nodes
        has_handles_a = any(n.in_handle is not None or n.out_handle is not None for n in nodes_a)
        self.assertTrue(has_handles_a, "分割後ピースAにベジェハンドルが保持されていること")

        # 既存ノッチが削除されず、新ピースへ引き継がれていること
        self.assertEqual(len(doc.notches), 1)
        remapped_notch = doc.notches[notch_id]
        self.assertIn(remapped_notch.piece_id, (p_a.id, p_b.id))
        self.assertNotEqual(remapped_notch.piece_id, ellipse.id)

    def test_dart_width_hud_and_hotkey(self) -> None:
        """DartTool の開口幅を HUD 入力および [-/+] キーで変更できること."""
        from taremin_cloth.pattern.layout import compute_hud_layout

        ctrl = self.controller
        ctrl.selection.clear()
        ctrl.set_active_tool("DART")
        tool = ctrl.tools["DART"]
        self.assertIsInstance(tool, DartTool)

        layout = compute_hud_layout(*ctrl.screen_size)
        dw_rect = layout.card_fields["dart_width"]
        ctrl.handle_event(EditorEvent(
            screen_pos=(dw_rect.x + dw_rect.w * 0.5, dw_rect.y + dw_rect.h * 0.5),
            is_press=True,
            button="LEFT",
        ))
        self.assertEqual(ctrl.editing_field, "dart_width")
        for _ in range(10):
            ctrl.handle_event(EditorEvent(is_press=True, key="BACK_SPACE"))
        for ch in "4.0":
            ctrl.handle_event(EditorEvent(is_press=True, key=ch, unicode=ch))
        ctrl.handle_event(EditorEvent(is_press=True, key="ENTER"))
        self.assertAlmostEqual(ctrl.dart_width, 0.04, places=5)
        self.assertAlmostEqual(tool.default_width, 0.04, places=5)

        ctrl.handle_event(EditorEvent(is_press=True, key="EQUAL"))
        self.assertAlmostEqual(ctrl.dart_width, 0.045, places=5)
        ctrl.handle_event(EditorEvent(is_press=True, key="MINUS"))
        self.assertAlmostEqual(ctrl.dart_width, 0.04, places=5)

    def test_dart_on_curved_edge_preserves_bezier_shape_and_auto_neighbors(self) -> None:
        """ベジェ曲線および AUTO 端点を含む辺に任意幅ダーツを挿入しても左右曲線と隣接形状が維持されること."""
        import math
        from taremin_cloth.pattern.document import NodeKind
        from taremin_cloth.pattern.geometry import (
            arc_length_at_t,
            build_arc_table,
            evaluate_cubic,
            point_at_arc_length,
        )

        piece = self.doc.pieces[self.piece_id]
        outer = piece.paths[piece.outer_path_id]
        # 上辺: nodes[2]=(0.1, 0.1) -> nodes[3]=(-0.1, 0.1) を大きく上へ膨らませたベジェ＋AUTO端点にする
        n2 = outer.nodes[2]
        n3 = outer.nodes[3]
        n2.kind = NodeKind.CORNER
        n2.out_handle = (-0.04, 0.05)
        n3.kind = NodeKind.AUTO
        orig_ctrls = outer.get_segment_controls(2)
        orig_right_ctrls = outer.get_segment_controls(3)
        table = build_arc_table(*orig_ctrls, steps=64)
        mid_pt = evaluate_cubic(*orig_ctrls, 0.5)
        s_mid = arc_length_at_t(table, 0.5)
        _, t_left_exp = point_at_arc_length(table, s_mid - 0.015)
        _, t_right_exp = point_at_arc_length(table, s_mid + 0.015)

        self.controller.set_active_tool("DART")
        self.controller.set_dart_width(0.03)
        self.assertTrue(self.controller.handle_event(EditorEvent(
            screen_pos=(0, 0), world_pos=mid_pt, is_press=True, button="LEFT",
        )))
        self.assertTrue(self.controller.handle_event(EditorEvent(
            screen_pos=(0, 0), world_pos=(0.0, 0.03), is_press=True, button="LEFT",
        )))

        self.assertEqual(len(outer.nodes), 7)
        # AUTO 端点が CORNER 化されて隣接辺の形状が保たれること
        self.assertEqual(n3.kind, NodeKind.CORNER)
        new_right_ctrls = outer.get_segment_controls(6)
        for u in (0.25, 0.5, 0.75):
            p_old = evaluate_cubic(*orig_right_ctrls, u)
            p_new = evaluate_cubic(*new_right_ctrls, u)
            self.assertLess(math.hypot(p_old[0] - p_new[0], p_old[1] - p_new[1]), 1e-4)

        # 左分割区間 (seg 2) と右分割区間 (seg 5) が元のベジェ曲線上に一致すること
        seg_left_ctrls = outer.get_segment_controls(2)
        seg_right_ctrls = outer.get_segment_controls(5)
        for alpha in (0.25, 0.5, 0.75):
            p_new_l = evaluate_cubic(*seg_left_ctrls, alpha)
            p_old_l = evaluate_cubic(*orig_ctrls, alpha * t_left_exp)
            self.assertLess(math.hypot(p_new_l[0] - p_old_l[0], p_new_l[1] - p_old_l[1]), 1e-4)

            p_new_r = evaluate_cubic(*seg_right_ctrls, alpha)
            p_old_r = evaluate_cubic(*orig_ctrls, t_right_exp + alpha * (1.0 - t_right_exp))
            self.assertLess(math.hypot(p_new_r[0] - p_old_r[0], p_new_r[1] - p_old_r[1]), 1e-4)

        # ダーツ両辺は直線、縫合は reverse=True
        n_left, n_apex, n_right = outer.nodes[3], outer.nodes[4], outer.nodes[5]
        self.assertIsNone(n_left.out_handle)
        self.assertIsNone(n_apex.in_handle)
        self.assertIsNone(n_apex.out_handle)
        self.assertIsNone(n_right.in_handle)
        self.assertEqual(len(self.doc.seams), 1)
        seam = next(iter(self.doc.seams.values()))
        self.assertTrue(seam.reverse)


if __name__ == "__main__":
    unittest.main()
