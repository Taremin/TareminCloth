# -*- coding: utf-8 -*-
"""Blender 5.2 上で動作する型紙ワークフロー再生ツールの E2E 実機テスト."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import bpy

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PYTHON_DIR = _REPO_ROOT / "python"
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

from taremin_cloth.pattern.document import Document  # noqa: E402
from tools import blender_workflow_player  # noqa: E402
from tools.pattern_workflow import blender_player  # noqa: E402


class TestPatternWorkflowBlenderE2E(unittest.TestCase):
    """Blender シーン上での工程再生・メッシュ切替・クリーンアップ検証."""

    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        blender_workflow_player.register()

    def tearDown(self) -> None:
        blender_player.clear_workflow_session(bpy.context)
        blender_workflow_player.unregister()

    def test_live_workflow_playback_and_cleanup(self) -> None:
        scene = bpy.context.scene
        self.assertTrue(hasattr(scene, "taremin_workflow_player"))

        ok = blender_player.run_live_garment_into_session(
            bpy.context,
            garment_id="tshirt",
            sim_frames=4,
        )
        self.assertTrue(ok)

        props = scene.taremin_workflow_player
        self.assertGreaterEqual(len(props.steps), 8)
        self.assertEqual(len(props.gaps), 0)

        # 各主要フェーズに対応する最初のステップを探して切替検証
        phase_to_idx: dict[str, int] = {}
        for i, item in enumerate(props.steps):
            if item.phase not in phase_to_idx:
                phase_to_idx[item.phase] = i

        for req_phase in ("DRAFTING", "PLACEMENT", "BUILD", "SIMULATION", "AUDIT", "QUAD_REMESH"):
            self.assertIn(req_phase, phase_to_idx)
            step_idx = phase_to_idx[req_phase]
            self.assertTrue(blender_player.apply_workflow_step(bpy.context, step_idx=step_idx))

            # taremin_pattern_document 同期確認
            raw_doc = getattr(scene, "taremin_pattern_document", "")
            self.assertTrue(bool(raw_doc))
            parsed = Document.from_json(raw_doc)
            self.assertGreaterEqual(len(parsed.pieces), 1)

            if req_phase in ("DRAFTING", "PLACEMENT"):
                prev_obj = bpy.data.objects.get("Workflow_Preview_3D")
                if req_phase == "PLACEMENT":
                    self.assertIsNotNone(prev_obj)
                    self.assertFalse(prev_obj.hide_viewport)
            elif req_phase in ("BUILD", "SIMULATION", "AUDIT"):
                g_obj = bpy.data.objects.get("Workflow_Garment")
                self.assertIsNotNone(g_obj)
                self.assertFalse(g_obj.hide_viewport)
                self.assertGreater(len(g_obj.data.polygons), 0)
                if req_phase == "AUDIT":
                    self.assertEqual(len(g_obj.data.materials), 4)
            elif req_phase == "QUAD_REMESH":
                q_obj = bpy.data.objects.get("Workflow_Garment_Quad")
                self.assertIsNotNone(q_obj)
                self.assertFalse(q_obj.hide_viewport)
                self.assertTrue(q_obj.show_wire)
                self.assertTrue(q_obj.show_all_edges)
                quad_count = sum(1 for p in q_obj.data.polygons if len(p.vertices) == 4)
                self.assertGreater(quad_count, 0)

        # クリーンアップ後にオブジェクトやステップが残っていないことを確認
        blender_player.clear_workflow_session(bpy.context)
        self.assertEqual(len(props.steps), 0)
        self.assertIsNone(bpy.data.objects.get("Workflow_Garment"))
        self.assertIsNone(bpy.data.objects.get("Workflow_Garment_Quad"))
        self.assertIsNone(bpy.data.objects.get("Workflow_Preview_3D"))
        self.assertIsNone(bpy.data.objects.get("Workflow_Collider"))
        self.assertEqual([m.name for m in bpy.data.materials if m.name.startswith("WF_")], [])

    def test_preview_3d_shifted_rotated_piece_matches_official_projection_and_unregister_cleanup(self) -> None:
        """2D移動・回転済みピースの Workflow_Preview_3D が公式投影と一致し、unregister 後処理も完了すること."""
        from dataclasses import replace
        import numpy as np
        from taremin_cloth.pattern.document import Placement
        from taremin_cloth.pattern.placement import project_piece_world2d_to_3d

        doc = Document.new()
        piece = doc.add_rectangle_piece((0.0, 0.0), (0.16, 0.24), name="MovedPanel")
        piece.transform = replace(
            piece.transform,
            tx=0.25,
            ty=-0.15,
            rotation_rad=0.45,
        )
        doc.placements[piece.id] = Placement(
            piece_id=piece.id,
            target_bone="Chest",
            bone_t=0.5,
            bone_angle_deg=15.0,
            surface_offset=0.11,
            bone_tilt_deg=20.0,
        )

        col = bpy.data.collections.new(blender_player._WORKFLOW_COLLECTION_NAME)
        bpy.context.scene.collection.children.link(col)
        bones = blender_player.get_siroino_bones()
        obj = blender_player._update_preview_3d_object(col, doc, bones=bones)
        self.assertIsNotNone(obj)

        outer = piece.paths[piece.outer_path_id]
        expected_pts = np.asarray(
            [
                project_piece_world2d_to_3d(
                    doc,
                    piece.id,
                    world_pt_2d=piece.transform.apply(pt),
                    bones=bones,
                )
                for pt in outer.sample_outline_points(steps_per_segment=8)
            ],
            dtype=np.float32,
        )
        actual_pts = np.asarray([tuple(v.co) for v in obj.data.vertices], dtype=np.float32)
        self.assertEqual(actual_pts.shape, expected_pts.shape)
        np.testing.assert_allclose(actual_pts, expected_pts, atol=1e-4)

        blender_workflow_player.unregister()
        self.assertFalse(bpy.app.timers.is_registered(blender_player._playback_timer))
        self.assertIsNone(blender_player._SESSION.temp_live_dir)

    def test_showcase_export_blend_isolated_with_elastic_groups(self) -> None:
        """--export-blend で前着が混入せず elastic_groups 保持＆一時ヘルパースクリプト削除を検証."""
        import json
        import tempfile
        from taremin_cloth.pattern.document import EdgeRange, Placement
        from tools import pattern_workflow_showcase as showcase

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            doc1 = Document.new()
            p1 = doc1.add_rectangle_piece((0.0, 0.0), (0.12, 0.12), name="Panel1")
            p1.target_edge_length = 0.06
            doc1.placements[p1.id] = Placement(piece_id=p1.id, offset_3d=(0.0, 0.0, 0.8))

            doc2 = Document.new()
            p2 = doc2.add_rectangle_piece((0.0, 0.0), (0.14, 0.14), name="Panel2")
            p2.target_edge_length = 0.06
            o2 = p2.get_outer_path()
            doc2.placements[p2.id] = Placement(piece_id=p2.id, offset_3d=(0.0, 0.0, 0.8))
            doc2.add_elastic_band(
                [EdgeRange(piece_id=p2.id, path_id=o2.id, start_node_id=o2.nodes[0].id, end_node_id=o2.nodes[1].id)],
                name="HemElastic",
                scale=0.80,
            )

            d1_dir = root / "g_first"
            d2_dir = root / "g_second"
            d1_dir.mkdir(parents=True)
            d2_dir.mkdir(parents=True)
            (d1_dir / "g_first_document.json").write_text(doc1.to_json(), encoding="utf-8")
            (d2_dir / "g_second_document.json").write_text(doc2.to_json(), encoding="utf-8")

            manifest = {
                "garments": [
                    {
                        "garment_id": "g_first",
                        "rel_dir": "g_first",
                        "output_dir": str(d1_dir),
                        "doc_json_path": "g_first_document.json",
                    },
                    {
                        "garment_id": "g_second",
                        "rel_dir": "g_second",
                        "output_dir": str(d2_dir),
                        "doc_json_path": "g_second_document.json",
                    },
                ]
            }
            (root / "workflow_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            res1 = showcase.GarmentWorkflowResult(
                garment_id="g_first", garment_name="First", output_dir=str(d1_dir),
                document=doc1, steps=[], gaps=[], summary={}, doc_json_path="g_first_document.json",
            )
            res2 = showcase.GarmentWorkflowResult(
                garment_id="g_second", garment_name="Second", output_dir=str(d2_dir),
                document=doc2, steps=[], gaps=[], summary={}, doc_json_path="g_second_document.json",
            )
            showcase._export_to_blend([res1, res2], output_dir=root)
            self.assertFalse((root / "_export_blend_helper.py").exists())
            self.assertTrue(Path(res2.blend_path).exists())

            import numpy as np
            import taremin_cloth
            from taremin_cloth.engine.cache import clear_simulators
            from taremin_cloth.pattern.bridge import load_document_from_scene

            already_registered = hasattr(bpy.types.Object, "taremin_cloth")
            if not already_registered:
                taremin_cloth.register()
            try:
                bpy.ops.wm.open_mainfile(filepath=res2.blend_path)

                # 素体は PC 素体 (SiroinoSotai_PC + Armature) のみ残存すること
                pc_obj = bpy.data.objects.get("SiroinoSotai_PC")
                self.assertIsNotNone(pc_obj)
                self.assertIsNone(bpy.data.objects.get("SiroinoSotai_Mobile"))
                self.assertIsNone(bpy.data.objects.get("SiroinoSotai_Mobile_mirror"))
                self.assertIsNone(bpy.data.objects.get("SiroinoSotai_PC_mirror"))
                self.assertTrue(pc_obj.taremin_cloth_collider.is_collider)
                self.assertTrue(pc_obj.taremin_cloth_collider.enabled)
                self.assertEqual(pc_obj.taremin_cloth_collider.collider_purpose, "CUSTOM")
                self.assertEqual(pc_obj.taremin_cloth_collider.collider_type, "MESH")

                # 衣装は公式名 Garment_Cloth のみ存在し、前着混入なしで elastic_groups 保持
                self.assertIsNone(bpy.data.objects.get("Garment_g_first"))
                self.assertIsNone(bpy.data.objects.get("Garment_g_second"))
                g_obj = bpy.data.objects.get("Garment_Cloth")
                self.assertIsNotNone(g_obj)
                self.assertNotIn("Piece_Panel1", g_obj.vertex_groups)
                self.assertIn("Piece_Panel2", g_obj.vertex_groups)
                self.assertTrue(g_obj.taremin_cloth.is_cloth)
                self.assertEqual(g_obj.taremin_cloth.self_collision_purpose, "CUSTOM")
                self.assertTrue(g_obj.taremin_cloth.enable_self_collision)
                self.assertEqual(len(g_obj.taremin_cloth.elastic_groups), 1)
                self.assertEqual(g_obj.taremin_cloth.elastic_groups[0].name, "HemElastic")

                # シーンに埋め込まれた型紙ドキュメントが復元できること
                restored_doc = load_document_from_scene(bpy.context.scene)
                self.assertFalse(getattr(restored_doc, "_load_failed", False))
                self.assertEqual([p.name for p in restored_doc.pieces.values()], ["Panel2"])

                # 開いた直後にそのまま 2 ステップシミュレーションを実行できること
                for _ in range(2):
                    sim_res = taremin_cloth.step_cloth_scene(bpy.context.scene, dt=1.0 / 60.0, update_mesh=True)
                self.assertIn("Garment_Cloth", sim_res)
                _, sim_coords = sim_res["Garment_Cloth"]
                self.assertTrue(np.all(np.isfinite(sim_coords)))
            finally:
                clear_simulators()
                if not already_registered:
                    taremin_cloth.unregister()


if __name__ == "__main__":
    unittest.main()
