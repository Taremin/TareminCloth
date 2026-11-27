# -*- coding: utf-8 -*-
"""Phase 3 Step 3.2: 部分縫合（t0, t1）および鎖縫合（chain_a, chain_b）の単体テスト."""

import math
import unittest

from taremin_cloth.pattern.build_types import build_garment_mesh_geometry
from taremin_cloth.pattern.document import Document, EdgeRange, Placement, Seam, SeamMode
from taremin_cloth.pattern.editor import EditorController, EditorEvent
from taremin_cloth.pattern.ids import new_id
from taremin_cloth.pattern.tools.sew import SewTool


class TestPatternSeamChains(unittest.TestCase):
    """部分縫合と鎖縫合のテストケース."""

    def setUp(self) -> None:
        self.doc = Document.new()
        # ピースA: 0.1m x 0.1m
        p_a = self.doc.add_rectangle_piece((0.0, 0.0), (0.1, 0.1), name="PieceA")
        # ピースB: 0.1m x 0.1m (隣接)
        p_b = self.doc.add_rectangle_piece((0.15, 0.0), (0.25, 0.1), name="PieceB")

        self.piece_a = p_a
        self.piece_b = p_b
        self.controller = EditorController(doc=self.doc)

    def test_partial_seam_build(self) -> None:
        """EdgeRangeのt0, t1による部分縫合がメッシュ上に正しく構築される."""
        path_a = self.piece_a.paths[self.piece_a.outer_path_id]
        path_b = self.piece_b.paths[self.piece_b.outer_path_id]

        # ピースAの右辺 (node 1 -> node 2)
        node_a0 = path_a.nodes[1].id
        node_a1 = path_a.nodes[2].id

        # ピースBの左辺 (node 3 -> node 0)
        node_b0 = path_b.nodes[3].id
        node_b1 = path_b.nodes[0].id

        # A側は全体 (0.0 ~ 1.0)、B側は中央部分 (0.3 ~ 0.7)
        seam_id = new_id()
        seam = Seam(
            id=seam_id,
            a=EdgeRange(piece_id=self.piece_a.id, path_id=path_a.id, start_node_id=node_a0, end_node_id=node_a1, t0=0.0, t1=1.0),
            b=EdgeRange(piece_id=self.piece_b.id, path_id=path_b.id, start_node_id=node_b0, end_node_id=node_b1, t0=0.3, t1=0.7),
        )
        self.doc.seams[seam_id] = seam

        geom = build_garment_mesh_geometry(self.doc)
        self.assertGreater(len(geom.vertices_3d), 0)
        self.assertGreater(len(geom.sewing_edges), 0)

        # 縫合エッジが存在することを確認
        edge_pairs = geom.sewing_edges
        for u, v in edge_pairs:
            self.assertNotEqual(u, v)

    def test_chain_seam_build(self) -> None:
        """chain_bに複数EdgeRangeを持つ鎖縫合が正しく構築される."""
        path_a = self.piece_a.paths[self.piece_a.outer_path_id]
        path_b = self.piece_b.paths[self.piece_b.outer_path_id]

        # ピースAの右辺
        node_a0 = path_a.nodes[1].id
        node_a1 = path_a.nodes[2].id

        # ピースBの左辺と上辺をチェーン
        range_b1 = EdgeRange(piece_id=self.piece_b.id, path_id=path_b.id, start_node_id=path_b.nodes[3].id, end_node_id=path_b.nodes[0].id)
        range_b2 = EdgeRange(piece_id=self.piece_b.id, path_id=path_b.id, start_node_id=path_b.nodes[0].id, end_node_id=path_b.nodes[1].id)

        seam_id = new_id()
        seam = Seam(
            id=seam_id,
            a=EdgeRange(piece_id=self.piece_a.id, path_id=path_a.id, start_node_id=node_a0, end_node_id=node_a1),
            b=range_b1,
            chain_b=[range_b1, range_b2],
            mode=SeamMode.CHAIN,
        )
        self.doc.seams[seam_id] = seam

        geom = build_garment_mesh_geometry(self.doc)
        self.assertGreater(len(geom.vertices_3d), 0)
        self.assertGreater(len(geom.sewing_edges), 0)

    def test_sew_tool_shift_chain(self) -> None:
        """SewToolでShift+クリックとEnterキーによる鎖縫合の定義が行える."""
        self.controller.set_active_tool("SEW")
        tool = self.controller.tools["SEW"]
        self.assertIsInstance(tool, SewTool)

        # ピースAの下辺 (0.05, 0.0) を通常クリック
        ev1 = EditorEvent(
            screen_pos=(0, 0),
            world_pos=(0.05, 0.0),
            is_press=True,
            button="LEFT",
            shift=False,
        )
        self.assertTrue(self.controller.handle_event(ev1))
        self.assertEqual(tool.step, 1)  # B側へ

        # ピースBの下辺 (0.20, 0.0) をShift+クリック
        ev2 = EditorEvent(
            screen_pos=(0, 0),
            world_pos=(0.20, 0.0),
            is_press=True,
            button="LEFT",
            shift=True,
        )
        self.assertTrue(self.controller.handle_event(ev2))
        self.assertEqual(len(tool.chain_b), 1)

        # ピースBの右辺 (0.25, 0.05) をShift+クリック
        ev3 = EditorEvent(
            screen_pos=(0, 0),
            world_pos=(0.25, 0.05),
            is_press=True,
            button="LEFT",
            shift=True,
        )
        self.assertTrue(self.controller.handle_event(ev3))
        self.assertEqual(len(tool.chain_b), 2)

        # Enterキーで確定
        ev_enter = EditorEvent(
            is_press=True,
            key="RET",
        )
        self.assertTrue(self.controller.handle_event(ev_enter))

        # 縫合が生成されているはず
        self.assertEqual(len(self.doc.seams), 1)
        seam = next(iter(self.doc.seams.values()))
        self.assertEqual(seam.mode, SeamMode.CHAIN)
        self.assertEqual(len(seam.chain_b), 2)

    def test_sew_tool_default_reverse_true_unplaced(self) -> None:
        """3D未配置ピース間の SewTool 新規縫合は既定 reverse=True で作成される."""
        self.controller.set_active_tool("SEW")
        self.assertTrue(self.controller.handle_event(EditorEvent(
            screen_pos=(0, 0), world_pos=(0.10, 0.05), is_press=True, button="LEFT", shift=False,
        )))
        self.assertTrue(self.controller.handle_event(EditorEvent(
            screen_pos=(0, 0), world_pos=(0.15, 0.05), is_press=True, button="LEFT", shift=False,
        )))
        self.assertEqual(len(self.doc.seams), 1)
        seam = next(iter(self.doc.seams.values()))
        self.assertTrue(seam.reverse)

    def test_sew_tool_3d_placement_auto_reverse(self) -> None:
        """3D配置済みの非直交ピース間は端点距離により reverse を自動判定し、直交時は True にフォールバックする."""
        # 平行同一向き配置 (PieceA下辺とPieceB下辺が平行で同方向 -> reverse=False が自然)
        self.doc.placements[self.piece_a.id] = Placement(
            piece_id=self.piece_a.id, offset_3d=(0.0, -0.02, 0.0), euler_3d=(0.0, 0.0, 0.0),
        )
        self.doc.placements[self.piece_b.id] = Placement(
            piece_id=self.piece_b.id, offset_3d=(0.0, 0.02, 0.0), euler_3d=(0.0, 0.0, 0.0),
        )
        self.controller.set_active_tool("SEW")
        self.controller.handle_event(EditorEvent(screen_pos=(0, 0), world_pos=(0.05, 0.0), is_press=True, button="LEFT"))
        self.controller.handle_event(EditorEvent(screen_pos=(0, 0), world_pos=(0.20, 0.0), is_press=True, button="LEFT"))
        seam_parallel = list(self.doc.seams.values())[-1]
        self.assertFalse(seam_parallel.reverse)

        # Y軸180°反対向き配置 -> reverse=True
        self.doc.placements[self.piece_b.id] = Placement(
            piece_id=self.piece_b.id, offset_3d=(0.0, 0.01, 0.0), euler_3d=(0.0, math.pi, 0.0),
        )
        self.controller.handle_event(EditorEvent(screen_pos=(0, 0), world_pos=(0.05, 0.0), is_press=True, button="LEFT"))
        self.controller.handle_event(EditorEvent(screen_pos=(0, 0), world_pos=(0.20, 0.0), is_press=True, button="LEFT"))
        seam_opp = list(self.doc.seams.values())[-1]
        self.assertTrue(seam_opp.reverse)

        # 直交90°配置 -> 誤判定回避のためデフォルト reverse=True
        self.doc.placements[self.piece_b.id] = Placement(
            piece_id=self.piece_b.id, offset_3d=(0.0, 0.01, 0.0), euler_3d=(0.0, math.pi * 0.5, 0.0),
        )
        self.controller.handle_event(EditorEvent(screen_pos=(0, 0), world_pos=(0.05, 0.0), is_press=True, button="LEFT"))
        self.controller.handle_event(EditorEvent(screen_pos=(0, 0), world_pos=(0.20, 0.0), is_press=True, button="LEFT"))
        seam_ortho = list(self.doc.seams.values())[-1]
        self.assertTrue(seam_ortho.reverse)

    def test_document_from_json_keeps_default_reverse_false(self) -> None:
        """既存JSON（reverseキー未記載）のデシリアライズ既定値は False のまま維持される."""
        path_a = self.piece_a.paths[self.piece_a.outer_path_id]
        path_b = self.piece_b.paths[self.piece_b.outer_path_id]
        raw = self.doc.to_dict()
        raw["seams"] = {
            "s_legacy": {
                "id": "s_legacy",
                "a": {
                    "piece_id": self.piece_a.id,
                    "path_id": path_a.id,
                    "start_node_id": path_a.nodes[0].id,
                    "end_node_id": path_a.nodes[1].id,
                },
                "b": {
                    "piece_id": self.piece_b.id,
                    "path_id": path_b.id,
                    "start_node_id": path_b.nodes[0].id,
                    "end_node_id": path_b.nodes[1].id,
                },
            }
        }
        loaded = Document.from_dict(raw)
        self.assertFalse(loaded.seams["s_legacy"].reverse)

    def test_sew_tool_first_click_then_shift_chain_same_piece(self) -> None:
        """1辺目を通常クリックした直後に同一ピース上でShift+クリックするとA側鎖延長に復帰する."""
        self.controller.set_active_tool("SEW")
        tool = self.controller.active_tool
        assert isinstance(tool, SewTool)

        # PieceA 1辺目（下辺）を通常クリック -> 仮で step=1
        self.assertTrue(self.controller.handle_event(EditorEvent(
            screen_pos=(0, 0), world_pos=(0.05, 0.0), is_press=True, button="LEFT", shift=False,
        )))
        self.assertEqual(tool.step, 1)
        self.assertEqual(len(tool.chain_a), 1)

        # PieceA 2辺目（右辺）をShift+クリック -> 同一ピースなので step=0 に戻って chain_a 延長
        self.assertTrue(self.controller.handle_event(EditorEvent(
            screen_pos=(0, 0), world_pos=(0.10, 0.05), is_press=True, button="LEFT", shift=True,
        )))
        self.assertEqual(tool.step, 0)
        self.assertEqual(len(tool.chain_a), 2)
        self.assertEqual(len(tool.chain_b), 0)

        # Enter で step=1 へ進み、PieceB 左辺を通常クリックして確定
        self.assertTrue(self.controller.handle_event(EditorEvent(is_press=True, key="RET")))
        self.assertEqual(tool.step, 1)
        self.assertTrue(self.controller.handle_event(EditorEvent(
            screen_pos=(0, 0), world_pos=(0.15, 0.05), is_press=True, button="LEFT", shift=False,
        )))

        self.assertEqual(len(self.doc.seams), 1)
        seam = next(iter(self.doc.seams.values()))
        self.assertEqual(seam.mode, SeamMode.CHAIN)
        self.assertEqual(len(seam.chain_a), 2)
        self.assertEqual(len(seam.chain_b), 1)
        self.assertTrue(seam.reverse)

    def test_sew_tool_b_side_shift_then_normal_click_finalizes(self) -> None:
        """B側で1辺目Shift+クリック後、2辺目を通常クリックすると即確定して2辺チェーンになる."""
        self.controller.set_active_tool("SEW")
        self.controller.handle_event(EditorEvent(
            screen_pos=(0, 0), world_pos=(0.10, 0.05), is_press=True, button="LEFT", shift=False,
        ))
        self.controller.handle_event(EditorEvent(
            screen_pos=(0, 0), world_pos=(0.20, 0.0), is_press=True, button="LEFT", shift=True,
        ))
        self.controller.handle_event(EditorEvent(
            screen_pos=(0, 0), world_pos=(0.25, 0.05), is_press=True, button="LEFT", shift=False,
        ))
        self.assertEqual(len(self.doc.seams), 1)
        seam = next(iter(self.doc.seams.values()))
        self.assertEqual(seam.mode, SeamMode.CHAIN)
        self.assertEqual(len(seam.chain_b), 2)


if __name__ == "__main__":
    unittest.main()

