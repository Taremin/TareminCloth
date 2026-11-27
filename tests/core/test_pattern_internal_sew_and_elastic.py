# -*- coding: utf-8 -*-
"""GAP-08 (内部線縫合) および GAP-09 (型紙連動 ElasticBand & Seam.shrink) の統合テスト."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PYTHON_DIR = _REPO_ROOT / "python"
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

import taremin_cloth_core as core  # noqa: E402
from taremin_cloth import analysis  # noqa: E402
from taremin_cloth.pattern.build_types import build_garment_mesh_geometry  # noqa: E402
from taremin_cloth.pattern.cards import format_selection_card_lines  # noqa: E402
from taremin_cloth.pattern.document import Document, EdgeRange, PathRole, Placement  # noqa: E402
from taremin_cloth.pattern.editor import EditorController, EditorEvent  # noqa: E402
from taremin_cloth.pattern.layout import compute_hud_layout  # noqa: E402
from taremin_cloth.utils.mesh_extract import compute_combined_inv_masses, extract_sewing_topology  # noqa: E402
from taremin_cloth.utils.quad_remesh_prep import merge_island_outputs, prepare_quad_remesh_islands  # noqa: E402
from taremin_cloth.utils.validation import validate_sewing_topology  # noqa: E402


def _send_world_click(ctrl: EditorController, pt: tuple[float, float], *, shift: bool = False) -> None:
    sp = ctrl.view.world_to_screen(pt)
    ctrl.handle_event(EditorEvent(screen_pos=sp, is_move=True, shift=shift))
    ctrl.handle_event(EditorEvent(screen_pos=sp, is_press=True, button="LEFT", shift=shift))
    ctrl.handle_event(EditorEvent(screen_pos=sp, is_release=True, button="LEFT", shift=shift))


def _send_screen_click(ctrl: EditorController, sp: tuple[float, float]) -> None:
    ctrl.handle_event(EditorEvent(screen_pos=sp, is_press=True, button="LEFT"))
    ctrl.handle_event(EditorEvent(screen_pos=sp, is_release=True, button="LEFT"))


def _type_and_commit(ctrl: EditorController, text: str) -> None:
    for _ in range(max(len(ctrl.editing_buffer) + 2, 16)):
        ctrl.handle_event(EditorEvent(is_press=True, key="BACKSPACE"))
    for ch in text:
        ctrl.handle_event(EditorEvent(is_press=True, key=ch, unicode=ch))
    ctrl.handle_event(EditorEvent(is_press=True, key="ENTER"))


class TestGap08InternalPathSewing(unittest.TestCase):
    """SewTool による内部線 (INTERNAL_PATH) 縫合と 3D ビルド・シミュレーション検証."""

    def test_sew_tool_internal_path_single_chain_and_self_overlap_guard(self) -> None:
        doc = Document.new()
        p_body = doc.add_rectangle_piece((-0.10, -0.10), (0.10, 0.10), name="Body")
        p_pocket = doc.add_rectangle_piece((0.20, -0.04), (0.28, 0.04), name="Pocket")

        ctrl = EditorController(doc=doc)
        ctrl.screen_size = (1280, 720)
        ctrl.view.pan_x = 640.0
        ctrl.view.pan_y = 360.0
        ctrl.view.zoom = 1000.0

        # Body 内に 3 点折れ線（2 セグメント）の内部線を作成
        ctrl.selection.select_piece(p_body.id)
        ctrl.set_active_tool("INTERNAL_LINE")
        for pt in ((-0.04, 0.0), (0.0, 0.0), (0.04, 0.0)):
            _send_world_click(ctrl, pt)
        ctrl.handle_event(EditorEvent(is_press=True, key="ENTER"))

        int_path = next(p for p in p_body.paths.values() if p.role == PathRole.INTERNAL)
        self.assertEqual(len(int_path.nodes), 3)

        # SewTool で 内部線第1辺 <-> Pocket 下辺 を単一クリック縫合
        ctrl.set_active_tool("SEW")
        _send_world_click(ctrl, (-0.02, 0.0))
        _send_world_click(ctrl, (0.24, -0.04))
        self.assertEqual(len(doc.seams), 1)
        seam1 = next(iter(doc.seams.values()))
        self.assertEqual(seam1.a.path_id, int_path.id)

        # 同一内部線区間の自己縫合は禁止されて作成されない
        _send_world_click(ctrl, (-0.02, 0.0))
        _send_world_click(ctrl, (-0.02, 0.0))
        self.assertEqual(len(doc.seams), 1)

        # 内部線 2 セグメントを Shift 鎖縫合 <-> Pocket 左・底辺
        ctrl.handle_event(EditorEvent(is_press=True, key="ESCAPE"))
        _send_world_click(ctrl, (-0.02, 0.0), shift=True)
        _send_world_click(ctrl, (0.02, 0.0), shift=True)
        ctrl.handle_event(EditorEvent(is_press=True, key="ENTER"))
        _send_world_click(ctrl, (0.20, 0.0), shift=True)
        _send_world_click(ctrl, (0.24, -0.04), shift=True)
        ctrl.handle_event(EditorEvent(is_press=True, key="ENTER"))
        self.assertEqual(len(doc.seams), 2)
        seam2 = list(doc.seams.values())[1]
        self.assertEqual(len(seam2.effective_a()), 2)
        self.assertEqual(len(seam2.effective_b()), 2)

    def test_internal_path_mesh_build_and_two_layer_sim_and_quad_remesh(self) -> None:
        doc = Document.new()
        p_body = doc.add_rectangle_piece((-0.10, -0.10), (0.10, 0.10), name="Body")
        p_body.target_edge_length = 0.025
        p_body.layer_id = 0
        p_pocket = doc.add_rectangle_piece((0.20, -0.04), (0.28, 0.04), name="Pocket")
        p_pocket.target_edge_length = 0.020
        p_pocket.layer_id = 1

        ctrl = EditorController(doc=doc)
        ctrl.screen_size = (1280, 720)
        ctrl.view.pan_x = 640.0
        ctrl.view.pan_y = 360.0
        ctrl.view.zoom = 1000.0

        # Body に U字の内部線を描き、Pocket の左・底・右と 3辺チェーン縫合
        ctrl.selection.select_piece(p_body.id)
        ctrl.set_active_tool("INTERNAL_LINE")
        for pt in ((-0.04, 0.04), (-0.04, -0.04), (0.04, -0.04), (0.04, 0.04)):
            _send_world_click(ctrl, pt)
        ctrl.handle_event(EditorEvent(is_press=True, key="ENTER"))

        int_path = next(p for p in p_body.paths.values() if p.role == PathRole.INTERNAL)

        ctrl.set_active_tool("SEW")
        for pt in ((-0.04, 0.0), (0.0, -0.04), (0.04, 0.0)):
            _send_world_click(ctrl, pt, shift=True)
        ctrl.handle_event(EditorEvent(is_press=True, key="ENTER"))
        for pt in ((0.20, 0.0), (0.24, -0.04), (0.28, 0.0)):
            _send_world_click(ctrl, pt, shift=True)
        ctrl.handle_event(EditorEvent(is_press=True, key="ENTER"))
        self.assertEqual(len(doc.seams), 1)
        seam = next(iter(doc.seams.values()))
        seam.reverse = False

        # Body の背面・Pocket を前面 (+2cm) に 3D 配置
        doc.placements[p_body.id] = Placement(piece_id=p_body.id, offset_3d=(0.0, 0.0, 0.0))
        doc.placements[p_pocket.id] = Placement(piece_id=p_pocket.id, offset_3d=(0.0, -0.02, 0.0))

        geom = build_garment_mesh_geometry(doc)
        positions = np.asarray(geom.vertices_3d, dtype=np.float32)
        faces = np.asarray(geom.faces, dtype=np.uint32)
        sewing_edges = [(int(a), int(b)) for a, b in geom.sewing_edges]
        self.assertGreater(len(sewing_edges), 6)

        face_vert_set = {int(v) for tri in faces for v in tri}
        sew_report = validate_sewing_topology(sewing_edges, face_vert_set)
        self.assertFalse(sew_report.has_issues)

        simple_sew, _ = extract_sewing_topology(sewing_edges, faces_2d=faces, positions=positions)
        sew_arr = np.asarray(simple_sew, dtype=np.uint32)
        edge_set: set[tuple[int, int]] = set()
        for t in faces:
            v0, v1, v2 = int(t[0]), int(t[1]), int(t[2])
            for a, b in ((v0, v1), (v1, v2), (v2, v0)):
                edge_set.add((min(a, b), max(a, b)))
        edges_arr = np.asarray(sorted(edge_set), dtype=np.uint32)

        # Body 上端を固定してポケット引寄せ物理シミュレーション
        pin_weights = np.zeros(len(positions), dtype=np.float32)
        for vi in geom.piece_vertex_map["Body"]:
            if positions[vi, 2] > 0.085:
                pin_weights[vi] = 1.0
        inv_masses = compute_combined_inv_masses(positions, faces, pin_weights=pin_weights, areal_density=0.15)
        vert_layers = np.zeros(len(positions), dtype=np.uint32)
        for fi, tri in enumerate(faces):
            lid = max(0, int(geom.face_layer_ids[fi]))
            for v in tri:
                vert_layers[int(v)] = max(int(vert_layers[int(v)]), lid)

        sim = core.ClothSimulator(
            positions=positions,
            edges=edges_arr,
            faces=faces,
            inv_masses=inv_masses,
            sewing_springs=sew_arr,
            layer_ids=vert_layers,
            thickness=0.005,
            stiffness=1500.0,
            compression_stiffness=150.0,
            shear_stiffness=100.0,
            bending_stiffness=15.0,
            sewing_shrink_speed=1.0,
            sewing_stiffness=10000.0,
            enable_sewing_lock=True,
            sewing_lock_distance=0.02,
            areal_density=0.15,
        )
        sim.set_gravity(0.0, 0.0, 0.0)
        sim.set_enable_self_collision(True)
        for _ in range(25):
            sim.step(1.0 / 60.0, 20)

        out_flat = np.empty(len(positions) * 3, dtype=np.float32)
        sim.get_positions(out_flat)
        out_pos = out_flat.reshape((-1, 3))
        self.assertTrue(np.all(np.isfinite(out_pos)))
        self.assertGreater(float(sim.measure_sewing_closure_ratio(out_pos)), 0.95)
        self.assertGreater(float(sim.get_sewing_closure_ratio()), 0.95)

        self_pairs, _ = analysis.find_triangle_intersection_segments(
            out_pos, faces, ignore_adjacent=True, sewing_springs=sew_arr
        )
        self.assertEqual(len(self_pairs), 0)

        # Quad リメッシュ (KEEP_PATTERN & STATIC_MERGED) が完走すること
        raw_uvs = np.asarray(geom.face_uvs, dtype=np.float32).reshape((len(faces), 3, 2))
        scene = prepare_quad_remesh_islands(
            out_pos,
            faces,
            triangle_uvs=raw_uvs,
            loose_edges=simple_sew,
            triangle_piece_ids=np.asarray(geom.face_piece_indices, dtype=np.int32),
            vertex_cloth_layers=vert_layers,
            vertex_pin_weights=pin_weights,
        )
        outs = [
            core.remesh_cloth_to_quad_3d_ext(
                sim_positions_3d=np.ascontiguousarray(isl.positions_3d, dtype=np.float32),
                sim_uvs_2d=np.ascontiguousarray(isl.uvs_2d, dtype=np.float32),
                sim_triangles=np.ascontiguousarray(isl.triangles, dtype=np.uint32),
                boundary_loop_2d=np.ascontiguousarray(isl.boundary_loop_2d, dtype=np.float32),
                hole_loops_2d=[np.ascontiguousarray(h, dtype=np.float32) for h in isl.hole_loops_2d],
                target_quad_size=0.02,
                boundary_belt_loops=1,
                smoothing_iterations=8,
                keep_structured_when_possible=True,
                target_size_in_3d=True,
            )
            for isl in scene.islands
        ]
        for mode in ("KEEP_PATTERN", "STATIC_MERGED"):
            merged = merge_island_outputs(scene, outs, mode=mode)
            self.assertGreater(len(merged.quads) + len(merged.triangles), 0)


class TestGap09ElasticAndSeamShrink(unittest.TestCase):
    """型紙連動 ElasticBand と Seam.shrink のデータモデル・HUD・ビルド出力検証."""

    def test_elastic_band_serialization_split_and_cleanup(self) -> None:
        doc = Document.new()
        p = doc.add_rectangle_piece((0.0, 0.0), (0.20, 0.20), name="Cuff")
        outer = p.get_outer_path()
        er = EdgeRange(
            piece_id=p.id,
            path_id=outer.id,
            start_node_id=outer.nodes[0].id,
            end_node_id=outer.nodes[1].id,
        )
        band = doc.add_elastic_band(
            [er],
            name="CuffRib",
            scale=0.80,
            stiffness_multiplier=0.05,
            shrink_rate=0.08,
            wait_sewing_closure=0.85,
        )

        restored = Document.from_json(doc.to_json())
        self.assertIn(band.id, restored.elastic_bands)
        rb = restored.elastic_bands[band.id]
        self.assertEqual(rb.name, "CuffRib")
        self.assertAlmostEqual(rb.scale, 0.80, places=5)
        self.assertAlmostEqual(rb.stiffness_multiplier, 0.05, places=5)
        self.assertAlmostEqual(rb.shrink_rate, 0.08, places=5)
        self.assertAlmostEqual(rb.wait_sewing_closure, 0.85, places=5)

        # 旧 JSON（elastic_bands キー省略）でも空辞書として安全に読み込めること
        raw_dict = doc.to_dict()
        raw_dict.pop("elastic_bands", None)
        legacy = Document.from_dict(raw_dict)
        self.assertEqual(legacy.elastic_bands, {})

        # 中点分割時にバンド EdgeRange も 2 本へ分割追従すること
        doc.insert_node_on_segment(p.id, outer.id, seg_idx=0, t=0.5)
        self.assertEqual(len(band.edge_ranges), 2)

        # ピース削除クリーンアップ
        doc.remove_piece_references_from_elastic_bands(p.id)
        self.assertEqual(doc.elastic_bands, {})

    def test_hud_edit_elastic_band_and_seam_shrink_with_undo(self) -> None:
        doc = Document.new()
        p_a = doc.add_rectangle_piece((0.0, 0.0), (0.12, 0.20), name="PanelA")
        p_b = doc.add_rectangle_piece((0.20, 0.0), (0.32, 0.20), name="PanelB")
        ctrl = EditorController(doc=doc)
        ctrl.screen_size = (1280, 720)
        ctrl.view.pan_x = 640.0
        ctrl.view.pan_y = 360.0
        ctrl.view.zoom = 1000.0

        # 1. 下辺を選択し HUD から伸縮バンドを追加・各値編集
        _send_world_click(ctrl, (0.06, 0.0))
        self.assertEqual(len(ctrl.selection.edge_ranges), 1)

        layout = compute_hud_layout(*ctrl.screen_size)
        toggle_r = layout.card_fields["edge_elastic_toggle"]
        _send_screen_click(ctrl, (toggle_r.x + toggle_r.w * 0.5, toggle_r.y + toggle_r.h * 0.5))
        self.assertEqual(len(doc.elastic_bands), 1)
        band = next(iter(doc.elastic_bands.values()))

        for f_key, txt in (
            ("elastic_name", "HemBand"),
            ("elastic_scale", "75%"),
            ("elastic_stiffness", "0.025"),
            ("elastic_shrink_rate", "12%"),
            ("elastic_wait_closure", "90%"),
        ):
            fr = layout.card_fields[f_key]
            _send_screen_click(ctrl, (fr.x + fr.w * 0.5, fr.y + fr.h * 0.5))
            self.assertEqual(ctrl.editing_field, f_key)
            _type_and_commit(ctrl, txt)

        self.assertEqual(band.name, "HemBand")
        self.assertAlmostEqual(band.scale, 0.75, places=5)
        self.assertAlmostEqual(band.stiffness_multiplier, 0.025, places=5)
        self.assertAlmostEqual(band.shrink_rate, 0.12, places=5)
        self.assertAlmostEqual(band.wait_sewing_closure, 0.90, places=5)

        lines = format_selection_card_lines(ctrl.doc, ctrl.selection)
        self.assertTrue(any("HemBand" in ln for ln in lines))
        self.assertTrue(any("75%" in ln for ln in lines))

        self.assertTrue(ctrl.undo())
        self.assertAlmostEqual(ctrl.doc.elastic_bands[band.id].wait_sewing_closure, 0.85, places=5)
        self.assertTrue(ctrl.redo())
        self.assertAlmostEqual(ctrl.doc.elastic_bands[band.id].wait_sewing_closure, 0.90, places=5)

        # HUD トグル再クリックで削除
        _send_screen_click(ctrl, (toggle_r.x + toggle_r.w * 0.5, toggle_r.y + toggle_r.h * 0.5))
        self.assertEqual(len(ctrl.doc.elastic_bands), 0)

        # 2. SewTool で縫合を作成し HUD seam_shrink で 82% を入力
        ctrl.set_active_tool("SEW")
        _send_world_click(ctrl, (0.12, 0.10))
        _send_world_click(ctrl, (0.20, 0.10))
        self.assertEqual(len(ctrl.doc.seams), 1)
        seam = next(iter(ctrl.doc.seams.values()))
        ctrl.selection.select_seam(seam.id)

        sr = layout.card_fields["seam_shrink"]
        _send_screen_click(ctrl, (sr.x + sr.w * 0.5, sr.y + sr.h * 0.5))
        self.assertEqual(ctrl.editing_field, "seam_shrink")
        _type_and_commit(ctrl, "82%")
        self.assertAlmostEqual(ctrl.doc.seams[seam.id].shrink, 0.82, places=5)
        self.assertTrue(ctrl.undo())
        self.assertAlmostEqual(ctrl.doc.seams[seam.id].shrink, 1.0, places=5)

    def test_build_garment_mesh_geometry_outputs_elastic_and_seam_shrink(self) -> None:
        doc = Document.new()
        p_a = doc.add_rectangle_piece((0.0, 0.0), (0.12, 0.16), name="Left")
        p_b = doc.add_rectangle_piece((0.18, 0.0), (0.30, 0.16), name="Right")

        ctrl = EditorController(doc=doc)
        ctrl.screen_size = (1280, 720)
        ctrl.view.pan_x = 640.0
        ctrl.view.pan_y = 360.0
        ctrl.view.zoom = 1000.0

        # Left 下辺に伸縮バンド
        _send_world_click(ctrl, (0.06, 0.0))
        ctrl.add_elastic_band_from_selection(name="WaistBand", scale=0.80, stiffness_multiplier=0.04)

        # Left 右辺 <-> Right 左辺を縫合し shrink=0.85
        ctrl.set_active_tool("SEW")
        _send_world_click(ctrl, (0.12, 0.08))
        _send_world_click(ctrl, (0.18, 0.08))
        seam = next(iter(doc.seams.values()))
        ctrl.selection.select_seam(seam.id)
        ctrl.set_selected_seams_shrink(0.85)

        geom = build_garment_mesh_geometry(doc)
        sources = {eb.source for eb in geom.elastic_bands}
        self.assertEqual(sources, {"pattern_elastic", "seam_shrink"})

        face_edges = set()
        for t0, t1, t2 in geom.faces:
            face_edges.add((min(t0, t1), max(t0, t1)))
            face_edges.add((min(t1, t2), max(t1, t2)))
            face_edges.add((min(t2, t0), max(t2, t0)))

        for eb in geom.elastic_bands:
            self.assertGreater(len(eb.edge_vertex_pairs), 0)
            for pair in eb.edge_vertex_pairs:
                self.assertIn(pair, face_edges)

    def test_internal_chain_seam_distributes_subdivisions_evenly(self) -> None:
        """多セグメント内部線鎖と単一辺を縫合した際、ステップ配分が偏らず対称均等になること."""
        from taremin_cloth.pattern.build_types import (
            _synchronize_document_seams,
            document_to_contours_and_seams,
        )
        from taremin_cloth.pattern.document import Node as PatternNode, Path as PatternPath, Seam

        doc = Document.new()
        p_body = doc.add_rectangle_piece((-0.15, 0.0), (0.15, 0.30), name="Body")
        p_body.target_edge_length = 0.025
        p_pocket = doc.add_rectangle_piece((0.25, 0.0), (0.43, 0.15), name="Pocket")
        p_pocket.target_edge_length = 0.022

        # 3cm x 6 = 18cm の 6 セグメント内部線
        int_nodes = [
            PatternNode(id=f"int_n{i}", position=(-0.09 + 0.03 * i, 0.15))
            for i in range(7)
        ]
        int_path = PatternPath(id="int_p1", role=PathRole.INTERNAL, nodes=int_nodes, closed=False)
        p_body.paths[int_path.id] = int_path
        chain_a = [
            EdgeRange(p_body.id, int_path.id, int_nodes[i].id, int_nodes[i + 1].id)
            for i in range(6)
        ]

        # Pocket 上辺 (18cm 単一辺)
        pk_outer = p_pocket.get_outer_path()
        self.assertIsNotNone(pk_outer)
        edge_b = EdgeRange(p_pocket.id, pk_outer.id, pk_outer.nodes[2].id, pk_outer.nodes[3].id)
        doc.seams["s_chain"] = Seam(
            id="s_chain",
            a=chain_a[0],
            b=edge_b,
            chain_a=chain_a,
            chain_b=[edge_b],
            reverse=True,
        )

        contours, _ = document_to_contours_and_seams(doc)
        _synchronize_document_seams(doc, contours)

        body_contour = next(c for c in contours if c.uid == p_body.id)
        pocket_contour = next(c for c in contours if c.uid == p_pocket.id)
        int_segs = body_contour.internal_paths[0][2]
        counts_a = [s.target_subdivisions for s in int_segs]
        self.assertEqual(counts_a, [1, 2, 1, 1, 2, 1])
        top_seg_b = pocket_contour.outer_segments[2]
        self.assertEqual(top_seg_b.target_subdivisions, sum(counts_a))


class TestReviewRegressionChecklist(unittest.TestCase):
    """コードレビュー指摘事項 (H1〜H5, M2〜M4, M6〜M10) の回帰テスト."""

    @staticmethod
    def _make_ctrl(doc: Document) -> EditorController:
        ctrl = EditorController(doc=doc)
        ctrl.screen_size = (1280, 720)
        ctrl.view.pan_x = 640.0
        ctrl.view.pan_y = 360.0
        ctrl.view.zoom = 1000.0
        return ctrl

    def test_h1_gui_client_maps_mesh_edge_to_sim_edge(self) -> None:
        from taremin_cloth.engine.gui_client import ClothGuiClient

        class _MockGrp:
            enabled = True
            scale = 0.80

            def get_edge_indices(self) -> list[int]:
                return [0, 1]

        class _MockSettings:
            elastic_groups = [_MockGrp()]

        class _MockObj:
            name = "MockGarment"
            taremin_cloth = _MockSettings()

        sent: list[tuple[str, dict]] = []
        client = ClothGuiClient()
        client._mesh_edge_to_sim_edge["MockGarment"] = {0: 10, 1: 11}
        client.send_command = lambda cmd, params=None: sent.append((cmd, params or {})) or True  # type: ignore[method-assign]

        ok = client.send_update_elastic_scales(_MockObj())
        self.assertTrue(ok)
        self.assertEqual(len(sent), 1)
        cmd, payload = sent[0]
        self.assertEqual(cmd, "UpdateElasticScales")
        self.assertEqual(payload["edge_indices"], [10, 11])
        self.assertEqual(payload["scales"], [0.80, 0.80])

    def test_h2_elastic_bands_follow_all_six_pattern_operations(self) -> None:
        from taremin_cloth.pattern.document import extract_edge_chain_data
        from taremin_cloth.pattern.tools.dart import DartTool

        # 1) duplicate_piece: 複製先にも新バンドが作られ独立していること
        doc_dup = Document.new()
        p_src = doc_dup.add_rectangle_piece((0.0, 0.0), (0.12, 0.16), name="Front")
        o_src = p_src.get_outer_path()
        assert o_src is not None
        band_src = doc_dup.add_elastic_band(
            [EdgeRange(p_src.id, o_src.id, o_src.nodes[0].id, o_src.nodes[1].id)],
            name="Hem",
            scale=0.75,
        )
        p_dup = doc_dup.duplicate_piece(p_src.id, offset=(0.20, 0.0))
        assert p_dup is not None
        self.assertEqual(len(doc_dup.elastic_bands), 2)
        band_dup = next(b for b in doc_dup.elastic_bands.values() if b.id != band_src.id)
        self.assertEqual(band_dup.edge_ranges[0].piece_id, p_dup.id)
        band_src.scale = 0.60
        self.assertAlmostEqual(band_dup.scale, 0.75, places=5)

        # 2) unfold_piece_along_edge: 軸辺上のバンド除去・残存対称辺への追従
        doc_unfold = Document.new()
        p_u = doc_unfold.add_rectangle_piece((0.0, 0.0), (0.10, 0.20), name="Half")
        o_u = p_u.get_outer_path()
        assert o_u is not None
        # 軸辺(左辺: n3->n0)に付けたバンドは展開後に除去、底辺(n0->n1)は展開後の対称辺含め2本へ追従
        axis_er = EdgeRange(p_u.id, o_u.id, o_u.nodes[3].id, o_u.nodes[0].id)
        hem_er = EdgeRange(p_u.id, o_u.id, o_u.nodes[0].id, o_u.nodes[1].id)
        b_axis = doc_unfold.add_elastic_band([axis_er], name="CenterAxis")
        b_hem = doc_unfold.add_elastic_band([hem_er], name="BottomHem")
        self.assertTrue(doc_unfold.unfold_piece_along_edge(axis_er))
        self.assertNotIn(b_axis.id, doc_unfold.elastic_bands)
        self.assertIn(b_hem.id, doc_unfold.elastic_bands)
        self.assertEqual(len(b_hem.edge_ranges), 2)
        for er in b_hem.edge_ranges:
            self.assertIsNotNone(o_u.resolve_edge_range(er))

        # 3) mirror_duplicate_across_edge: 鏡面複製先への複製追従
        doc_mir = Document.new()
        p_m = doc_mir.add_rectangle_piece((0.0, 0.0), (0.12, 0.18), name="Half_L")
        o_m = p_m.get_outer_path()
        assert o_m is not None
        doc_mir.add_elastic_band(
            [EdgeRange(p_m.id, o_m.id, o_m.nodes[0].id, o_m.nodes[1].id)],
            name="Waist",
        )
        mir_axis = EdgeRange(p_m.id, o_m.id, o_m.nodes[1].id, o_m.nodes[2].id)
        p_m_copy = doc_mir.mirror_duplicate_across_edge(mir_axis, create_seam=False)
        assert p_m_copy is not None
        self.assertEqual(len(doc_mir.elastic_bands), 2)
        self.assertTrue(any(b.edge_ranges[0].piece_id == p_m_copy.id for b in doc_mir.elastic_bands.values()))

        # 4) DartTool: ダーツ挿入辺の ElasticBand が 2 区間へ追従
        doc_dart = Document.new()
        p_d = doc_dart.add_rectangle_piece((0.0, 0.0), (0.20, 0.20), name="Skirt")
        o_d = p_d.get_outer_path()
        assert o_d is not None
        b_d = doc_dart.add_elastic_band(
            [EdgeRange(p_d.id, o_d.id, o_d.nodes[0].id, o_d.nodes[1].id)],
            name="DartEdge",
        )
        ctrl_d = self._make_ctrl(doc_dart)
        ctrl_d.tools["DART"] = DartTool(default_width=0.04)
        ctrl_d.set_active_tool("DART")
        _send_world_click(ctrl_d, (0.10, 0.0))
        _send_world_click(ctrl_d, (0.10, 0.08))
        self.assertEqual(len(b_d.edge_ranges), 2)
        for er in b_d.edge_ranges:
            self.assertIsNotNone(o_d.resolve_edge_range(er))

        # 5) CutTool: 横断カットで両側ピースへバンド追従
        doc_cut = Document.new()
        p_c = doc_cut.add_rectangle_piece((0.0, 0.0), (0.20, 0.20), name="CutPanel")
        o_c = p_c.get_outer_path()
        assert o_c is not None
        b_c = doc_cut.add_elastic_band(
            [EdgeRange(p_c.id, o_c.id, o_c.nodes[0].id, o_c.nodes[1].id)],
            name="CutHem",
        )
        ctrl_c = self._make_ctrl(doc_cut)
        ctrl_c.set_active_tool("CUT")
        p_start = ctrl_c.view.world_to_screen((0.10, -0.05))
        p_end = ctrl_c.view.world_to_screen((0.10, 0.25))
        ctrl_c.handle_event(EditorEvent(screen_pos=p_start, is_press=True, button="LEFT"))
        ctrl_c.handle_event(EditorEvent(screen_pos=p_end, is_release=True, button="LEFT"))
        self.assertEqual(len(doc_cut.pieces), 2)
        all_band_pids = {er.piece_id for b in doc_cut.elastic_bands.values() for er in b.edge_ranges}
        self.assertEqual(all_band_pids, set(doc_cut.pieces.keys()))
        for b in doc_cut.elastic_bands.values():
            for er in b.edge_ranges:
                pc = doc_cut.pieces[er.piece_id]
                op = pc.get_outer_path()
                assert op is not None
                self.assertIsNotNone(op.resolve_edge_range(er))

        # 6) match_edge_chain_shape: 形状合わせ後もバンドの EdgeRange が有効なノード参照を保つ
        doc_match = Document.new()
        p_a = doc_match.add_rectangle_piece((0.0, 0.0), (0.14, 0.16), name="Src")
        p_b = doc_match.add_rectangle_piece((0.20, 0.0), (0.30, 0.16), name="Dst")
        o_a = p_a.get_outer_path()
        o_b = p_b.get_outer_path()
        assert o_a is not None and o_b is not None
        doc_match.insert_node_on_segment(p_a.id, o_a.id, seg_idx=0, t=0.5)
        src_ranges = [
            EdgeRange(p_a.id, o_a.id, o_a.nodes[0].id, o_a.nodes[1].id),
            EdgeRange(p_a.id, o_a.id, o_a.nodes[1].id, o_a.nodes[2].id),
        ]
        src_data = extract_edge_chain_data(p_a, o_a, chain_ranges=src_ranges)
        assert src_data is not None
        dst_er = EdgeRange(p_b.id, o_b.id, o_b.nodes[0].id, o_b.nodes[1].id)
        b_m = doc_match.add_elastic_band([dst_er], name="Matched")
        new_ranges = doc_match.match_edge_chain_shape([dst_er], src_data)
        self.assertIsNotNone(new_ranges)
        self.assertGreaterEqual(len(b_m.edge_ranges), 1)
        for er in b_m.edge_ranges:
            self.assertIsNotNone(o_b.resolve_edge_range(er))

    def test_h3_copy_paste_preserves_bone_tilt_deg(self) -> None:
        doc = Document.new()
        p = doc.add_rectangle_piece((0.0, 0.0), (0.12, 0.16), name="Sleeve")
        doc.placements[p.id] = Placement(piece_id=p.id, target_bone="upper_arm.L", bone_tilt_deg=25.0)

        ctrl = self._make_ctrl(doc)
        ctrl.selection.select_piece(p.id)
        self.assertTrue(ctrl.copy_selected_pieces())
        self.assertTrue(ctrl.paste_copied_pieces())
        self.assertEqual(len(doc.pieces), 2)
        pasted_pid = next(pid for pid in doc.pieces if pid != p.id)
        self.assertAlmostEqual(doc.placements[pasted_pid].bone_tilt_deg, 25.0, places=5)

    def test_h4_delete_internal_edge_handles_reverse_split_and_preserves_adjacent_notch(self) -> None:
        from taremin_cloth.pattern.document import Node as PatternNode, Notch, Path as PatternPath, Seam

        doc = Document.new()
        p_body = doc.add_rectangle_piece((-0.20, -0.10), (0.20, 0.10), name="Body")
        p_other = doc.add_rectangle_piece((0.30, -0.10), (0.50, 0.10), name="Other")
        o_other = p_other.get_outer_path()
        assert o_other is not None

        nodes = [
            PatternNode(id="in0", position=(-0.12, 0.0)),
            PatternNode(id="in1", position=(-0.04, 0.0)),
            PatternNode(id="in2", position=(0.04, 0.0)),
            PatternNode(id="in3", position=(0.12, 0.0)),
        ]
        int_path = PatternPath(id="int_split", role=PathRole.INTERNAL, nodes=nodes, closed=False)
        p_body.paths[int_path.id] = int_path

        # 中央辺 (in1, in2) に逆向き EdgeRange(in2 -> in1) の Seam & ElasticBand
        rev_mid = EdgeRange(p_body.id, int_path.id, "in2", "in1")
        doc.seams["s_mid"] = Seam(
            id="s_mid",
            a=rev_mid,
            b=EdgeRange(p_other.id, o_other.id, o_other.nodes[0].id, o_other.nodes[1].id),
        )
        doc.add_elastic_band([rev_mid], name="MidRevBand")

        # 右辺 (in2, in3) にノッチ + 生存 Seam + 生存 ElasticBand
        right_er = EdgeRange(p_body.id, int_path.id, "in2", "in3")
        notch_right = Notch(
            id="notch_right",
            piece_id=p_body.id,
            path_id=int_path.id,
            segment_start_id="in2",
            t=0.5,
        )
        doc.notches[notch_right.id] = notch_right
        doc.seams["s_right"] = Seam(
            id="s_right",
            a=right_er,
            b=EdgeRange(p_other.id, o_other.id, o_other.nodes[2].id, o_other.nodes[3].id),
        )
        b_right = doc.add_elastic_band([right_er], name="RightBand")

        ctrl = self._make_ctrl(doc)
        ctrl.selection.edge_ranges = [EdgeRange(p_body.id, int_path.id, "in1", "in2")]
        self.assertTrue(ctrl.delete_selected())

        self.assertNotIn("s_mid", doc.seams)
        self.assertTrue(all(b.name != "MidRevBand" for b in doc.elastic_bands.values()))
        # 右辺のノッチ・縫合・伸縮バンドが誤削除されず分裂後の新 path_id へ更新されること
        self.assertIn(notch_right.id, doc.notches)
        self.assertIn("s_right", doc.seams)
        self.assertIn(b_right.id, doc.elastic_bands)
        expected_pid = notch_right.path_id
        self.assertNotEqual(expected_pid, int_path.id)
        self.assertEqual(doc.seams["s_right"].a.path_id, expected_pid)
        self.assertEqual(b_right.edge_ranges[0].path_id, expected_pid)

    def test_h5_match_seam_multi_piece_dst_rollback_is_atomic(self) -> None:
        from unittest import mock
        from taremin_cloth.pattern.document import Seam

        doc = Document.new()
        p_src = doc.add_rectangle_piece((0.0, 0.0), (0.30, 0.12), name="SrcWide")
        p_dst1 = doc.add_rectangle_piece((0.0, 0.25), (0.10, 0.35), name="Dst1")
        p_dst2 = doc.add_rectangle_piece((0.20, 0.25), (0.30, 0.35), name="Dst2")
        o_s = p_src.get_outer_path()
        o_1 = p_dst1.get_outer_path()
        o_2 = p_dst2.get_outer_path()
        assert o_s is not None and o_1 is not None and o_2 is not None

        doc.seams["s_multi"] = Seam(
            id="s_multi",
            a=EdgeRange(p_src.id, o_s.id, o_s.nodes[0].id, o_s.nodes[1].id),
            b=EdgeRange(p_dst1.id, o_1.id, o_1.nodes[0].id, o_1.nodes[1].id),
            chain_a=[EdgeRange(p_src.id, o_s.id, o_s.nodes[0].id, o_s.nodes[1].id)],
            chain_b=[
                EdgeRange(p_dst1.id, o_1.id, o_1.nodes[0].id, o_1.nodes[1].id),
                EdgeRange(p_dst2.id, o_2.id, o_2.nodes[0].id, o_2.nodes[1].id),
            ],
        )
        orig_dst1_coords = [nd.position for nd in o_1.nodes]
        orig_method = Document.match_edge_chain_shape
        call_count = 0

        def _fail_on_second(self_doc, *args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 2:
                return None
            return orig_method(self_doc, *args, **kwargs)

        with mock.patch.object(Document, "match_edge_chain_shape", _fail_on_second):
            ok = doc.match_seam_shape_and_length("s_multi", source_side="A", mode="LENGTH_MOVE_END")
        self.assertFalse(ok)
        self.assertEqual([nd.position for nd in doc.pieces[p_dst1.id].get_outer_path().nodes], orig_dst1_coords)

    def test_m2_sew_tool_duplicate_shift_and_same_piece_nonadjacent_start_b(self) -> None:
        doc = Document.new()
        p = doc.add_rectangle_piece((0.0, 0.0), (0.16, 0.20), name="Tube")
        ctrl = self._make_ctrl(doc)
        ctrl.set_active_tool("SEW")
        sew_tool = ctrl.active_tool

        # 1辺目クリック -> chain_a=[bottom], step=1
        _send_world_click(ctrl, (0.08, 0.0))
        self.assertEqual(len(sew_tool.chain_a), 1)
        # 同じ辺を Shift+クリックしても重複・巻き戻りしないこと
        _send_world_click(ctrl, (0.08, 0.0), shift=True)
        self.assertEqual(len(sew_tool.chain_a), 1)
        self.assertEqual(len(sew_tool.chain_b), 0)

        # 同一ピース非隣接対辺（上辺）を Shift+クリックすると B 側として開始すること
        _send_world_click(ctrl, (0.08, 0.20), shift=True)
        self.assertEqual(len(sew_tool.chain_a), 1)
        self.assertEqual(len(sew_tool.chain_b), 1)
        ctrl.handle_event(EditorEvent(is_press=True, key="ENTER"))
        self.assertEqual(len(doc.seams), 1)

    def test_m3_match_seam_preserves_target_silhouette_even_when_flip_curvature_true(self) -> None:
        from taremin_cloth.pattern.document import NodeKind, Seam

        doc = Document.new()
        p_s1 = doc.add_rectangle_piece((0.0, 0.0), (0.10, 0.12), name="Src1")
        p_s2 = doc.add_rectangle_piece((0.15, 0.0), (0.25, 0.12), name="Src2")
        p_dst = doc.add_rectangle_piece((0.0, 0.20), (0.20, 0.36), name="DstCurved")
        o_s1 = p_s1.get_outer_path()
        o_s2 = p_s2.get_outer_path()
        o_d = p_dst.get_outer_path()
        assert o_s1 is not None and o_s2 is not None and o_d is not None

        # Dst 下辺を中点で分割して上に凸(+Y方向)の2セグメントカーブにする
        doc.insert_node_on_segment(p_dst.id, o_d.id, seg_idx=0, t=0.5)
        o_d.nodes[1].kind = NodeKind.CORNER
        o_d.nodes[1].position = (0.10, 0.24)  # +Y方向への明確な山
        o_d.nodes[0].out_handle = (0.04, 0.03)
        o_d.nodes[2].in_handle = (-0.04, 0.03)

        chain_a = [
            EdgeRange(p_s1.id, o_s1.id, o_s1.nodes[0].id, o_s1.nodes[1].id),
            EdgeRange(p_s2.id, o_s2.id, o_s2.nodes[0].id, o_s2.nodes[1].id),
        ]
        chain_b = [
            EdgeRange(p_dst.id, o_d.id, o_d.nodes[0].id, o_d.nodes[1].id),
            EdgeRange(p_dst.id, o_d.id, o_d.nodes[1].id, o_d.nodes[2].id),
        ]
        doc.seams["s_cap"] = Seam(
            id="s_cap", a=chain_a[0], b=chain_b[0], chain_a=chain_a, chain_b=chain_b
        )

        # flip_curvature=True でもターゲット自己シルエット保持分岐が反転させず +Y 山を保つこと
        ok = doc.match_seam_shape_and_length(
            "s_cap", source_side="A", mode="LENGTH_ADJUST_BULGE", flip_curvature=True
        )
        self.assertTrue(ok)
        self.assertGreater(o_d.nodes[1].position[1], 0.20)

    def test_m4_dart_tool_card_priority_and_no_ref_sliders(self) -> None:
        from taremin_cloth.pattern.document import ReferenceImage
        from taremin_cloth.pattern.renderer import DrawCommandKind, build_render_commands

        doc = Document.new()
        doc.reference_image = ReferenceImage(image_path="dummy.png", opacity=0.45, width=1.2)
        p = doc.add_rectangle_piece((0.0, 0.0), (0.20, 0.20), name="Front")
        ctrl = self._make_ctrl(doc)
        ctrl.selection.select_piece(p.id)
        ctrl.set_active_tool("DART")

        lines = format_selection_card_lines(
            doc, ctrl.selection, active_tool_name=ctrl.active_tool_name, dart_width=ctrl.dart_width
        )
        self.assertEqual(len(lines), 1)
        self.assertIn("2.0", lines[0])

        # 未選択時でも DART 選択中は下絵スライダーが誤描画されないこと
        ctrl.selection.clear()
        cmds = build_render_commands(doc, ctrl, screen_size=ctrl.screen_size)
        text_cmds = [c.text for c in cmds if c.kind == DrawCommandKind.TEXT and c.text]
        self.assertEqual(len([t for t in text_cmds if "2.0" in t]), 1)
        slider_rects = [
            c for c in cmds
            if c.kind == DrawCommandKind.RECT and c.filled and c.color[:3] in ((0.16, 0.28, 0.35), (0.22, 0.45, 0.55))
        ]
        self.assertEqual(len(slider_rects), 0)

    def test_m6_extract_text_event_char_controls_and_comma(self) -> None:
        from taremin_cloth.pattern.editor import _extract_text_event_char

        self.assertIsNone(_extract_text_event_char(EditorEvent(is_press=True, key="DEL")))
        self.assertIsNone(_extract_text_event_char(EditorEvent(is_press=True, key="\x7f", unicode="\x7f")))
        self.assertIsNone(_extract_text_event_char(EditorEvent(is_press=True, key="A", ctrl=True, unicode="a")))
        self.assertEqual(_extract_text_event_char(EditorEvent(is_press=True, key="COMMA", unicode="")), ",")

    def test_m7_has_explicit_3d_placement_false_when_bone_unresolved(self) -> None:
        from taremin_cloth.pattern.placement import has_explicit_3d_placement
        from taremin_cloth.pattern.session import BoneInfo3D

        doc = Document.new()
        p = doc.add_rectangle_piece((0.0, 0.0), (0.12, 0.16), name="Panel")
        doc.placements[p.id] = Placement(piece_id=p.id, target_bone="MissingBone", bone_t=0.5)
        bones = {
            "spine": BoneInfo3D(
                name="spine",
                head_3d=(0.0, 0.0, 1.0),
                tail_3d=(0.0, 0.0, 1.3),
            )
        }
        self.assertFalse(has_explicit_3d_placement(doc, p.id, bones=bones))

    def test_m8_partial_band_breakpoints_hole_two_node_and_override_order(self) -> None:
        from taremin_cloth.pattern.document import Node as PatternNode, NodeKind, Path as PatternPath, Seam

        doc = Document.new()
        p = doc.add_rectangle_piece((-0.15, -0.15), (0.15, 0.15), name="Body")
        p.target_edge_length = 0.03
        o = p.get_outer_path()
        assert o is not None

        # 2ノード閉曲線 HOLE がクラッシュせず穴内部の三角形をくり抜くこと
        h_n0 = PatternNode(
            id="hn0",
            position=(-0.05, 0.0),
            kind=NodeKind.CORNER,
            in_handle=(0.0, -0.06),
            out_handle=(0.0, 0.06),
        )
        h_n1 = PatternNode(
            id="hn1",
            position=(0.05, 0.0),
            kind=NodeKind.CORNER,
            in_handle=(0.0, 0.06),
            out_handle=(0.0, -0.06),
        )
        doc.pieces[p.id].paths["hole2"] = PatternPath(
            id="hole2", role=PathRole.HOLE, nodes=[h_n0, h_n1], closed=True
        )

        # 下辺に Seam(shrink=0.85) と部分範囲 ElasticBand(t0=0.2, t1=0.8, scale=0.75) の両方を付与
        p_other = doc.add_rectangle_piece((0.25, -0.15), (0.55, 0.15), name="Other")
        p_other.target_edge_length = 0.03
        oo = p_other.get_outer_path()
        assert oo is not None
        doc.seams["s_sh"] = Seam(
            id="s_sh",
            a=EdgeRange(p.id, o.id, o.nodes[0].id, o.nodes[1].id),
            b=EdgeRange(p_other.id, oo.id, oo.nodes[0].id, oo.nodes[1].id),
            shrink=0.85,
        )
        partial_er = EdgeRange(p.id, o.id, o.nodes[0].id, o.nodes[1].id, t0=0.2, t1=0.8)
        doc.add_elastic_band([partial_er], name="PartialRib", scale=0.75)

        geom = build_garment_mesh_geometry(doc)
        # 優先順: seam_shrink が先、pattern_elastic が後
        self.assertEqual([eb.source for eb in geom.elastic_bands], ["seam_shrink", "pattern_elastic"])

        # 部分範囲 t=[0.2, 0.8] (X in [-0.09, +0.09]) のエッジのみ抽出されていること
        partial_eb = geom.elastic_bands[1]
        verts_3d = np.asarray(geom.vertices_3d, dtype=np.float32)
        for v0, v1 in partial_eb.edge_vertex_pairs:
            x_mid = 0.5 * (float(verts_3d[v0, 0]) + float(verts_3d[v1, 0]))
            self.assertGreaterEqual(x_mid, -0.10)
            self.assertLessEqual(x_mid, 0.10)

        # 2ノード閉曲線 HOLE 中心付近に三角形が残っていないこと
        body_tri_count = 0
        for fi, tri in enumerate(geom.faces):
            if geom.face_piece_indices[fi] != 0:
                continue
            body_tri_count += 1
            cx = float(np.mean(verts_3d[list(tri), 0]))
            cy = float(np.mean(verts_3d[list(tri), 2]))
            # buildデフォルトXY->XZ投影で原点(0, 0)近傍の穴中心に三角形中心がないこと
            self.assertFalse(abs(cx) < 0.015 and abs(cy) < 0.015)
        self.assertGreater(body_tri_count, 4)

    def test_m9_elastic_band_multi_edge_dedup_and_non_finite_guards(self) -> None:
        doc = Document.new()
        p = doc.add_rectangle_piece((0.0, 0.0), (0.12, 0.16), name="Panel")
        o = p.get_outer_path()
        assert o is not None
        er0 = EdgeRange(p.id, o.id, o.nodes[0].id, o.nodes[1].id)
        er1 = EdgeRange(p.id, o.id, o.nodes[1].id, o.nodes[2].id)

        ctrl = self._make_ctrl(doc)
        ctrl.selection.edge_ranges = [er0, EdgeRange(p.id, o.id, o.nodes[0].id, o.nodes[1].id)]
        b1 = ctrl.add_elastic_band_from_selection(name="DupCheck")
        assert b1 is not None
        self.assertEqual(len(b1.edge_ranges), 1)

        # 既存バンドを含む複数辺選択時は新バンドを作らず既存を拡張
        ctrl.selection.edge_ranges = [er0, er1]
        b2 = ctrl.add_elastic_band_from_selection(name="ShouldExtend")
        self.assertIs(b2, b1)
        self.assertEqual(len(doc.elastic_bands), 1)
        self.assertEqual(len(b1.edge_ranges), 2)

        # NaN / Inf 入力のサニタイズ＆JSONパーサー拒否
        b_nan = doc.add_elastic_band(
            [EdgeRange(p.id, o.id, o.nodes[2].id, o.nodes[3].id)],
            scale=float("nan"),
            stiffness_multiplier=float("inf"),
            shrink_rate=float("-inf"),
            wait_sewing_closure=float("nan"),
        )
        self.assertAlmostEqual(b_nan.scale, 0.85, places=5)
        self.assertAlmostEqual(b_nan.stiffness_multiplier, 0.05, places=5)
        self.assertAlmostEqual(b_nan.shrink_rate, 0.08, places=5)
        self.assertAlmostEqual(b_nan.wait_sewing_closure, 0.85, places=5)

        raw = doc.to_dict()
        raw["elastic_bands"][b1.id]["scale"] = float("inf")
        restored = Document.from_dict(raw)
        self.assertAlmostEqual(restored.elastic_bands[b1.id].scale, 0.85, places=5)
        with self.assertRaises(ValueError):
            Document.from_json('{"elastic_bands": {"x": {"scale": NaN}}}')

    def test_m10_dart_tool_respects_default_width_and_guards_short_edge(self) -> None:
        from taremin_cloth.pattern.tools.dart import DartTool

        doc = Document.new()
        p = doc.add_rectangle_piece((0.0, 0.0), (0.20, 0.20), name="Bodice")
        o = p.get_outer_path()
        assert o is not None
        ctrl = self._make_ctrl(doc)
        ctrl.tools["DART"] = DartTool(default_width=0.05)
        ctrl.set_active_tool("DART")
        _send_world_click(ctrl, (0.10, 0.0))
        _send_world_click(ctrl, (0.10, 0.08))
        # n0 -> left -> apex -> right -> ... で開口幅が 0.05m であること
        self.assertEqual(len(o.nodes), 7)
        w_left = o.nodes[1].position[0]
        w_right = o.nodes[3].position[0]
        self.assertAlmostEqual(abs(w_right - w_left), 0.05, delta=0.002)

        # 極短辺 (< 4mm) へのダーツ挿入は安全に拒否されること
        doc_tiny = Document.new()
        doc_tiny.add_rectangle_piece((0.0, 0.0), (0.003, 0.02), name="Tiny")
        ctrl_t = self._make_ctrl(doc_tiny)
        ctrl_t.set_active_tool("DART")
        _send_world_click(ctrl_t, (0.0015, 0.0))
        _send_world_click(ctrl_t, (0.0015, 0.01))
        self.assertEqual(len(doc_tiny.seams), 0)


if __name__ == "__main__":
    unittest.main()
