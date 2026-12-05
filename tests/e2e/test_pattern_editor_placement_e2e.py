# -*- coding: utf-8 -*-
"""型紙エディタのボーン追従配置・Pick Bone・3Dプレビュー・E2Eテスト."""

import unittest
import bpy
import numpy as np


class TestPatternEditorPlacementE2E(unittest.TestCase):
    """Blender環境下での型紙ボーン配置および3Dプレビュー生成の結合検証."""

    def setUp(self):
        import taremin_cloth
        taremin_cloth.register()
        for obj in list(bpy.context.scene.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        for mesh in list(bpy.data.meshes):
            bpy.data.meshes.remove(mesh, do_unlink=True)
        for arm in list(bpy.data.armatures):
            bpy.data.armatures.remove(arm, do_unlink=True)

    def tearDown(self):
        import taremin_cloth
        if hasattr(bpy.context.scene, "taremin_pattern_armature"):
            bpy.context.scene.taremin_pattern_armature = None
        for obj in list(bpy.context.scene.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        for mesh in list(bpy.data.meshes):
            bpy.data.meshes.remove(mesh, do_unlink=True)
        for arm in list(bpy.data.armatures):
            bpy.data.armatures.remove(arm, do_unlink=True)
        taremin_cloth.unregister()

    def test_bone_placement_and_tubular_build_e2e(self):
        """アーマチュアが存在するシーンでボーン追従型紙と筒迂回縫合メッシュが正しくビルドされること."""
        scene = bpy.context.scene

        # 1. アーマチュアおよびボーンの作成 (Spine: Z=0.0 -> Z=1.0)
        arm_data = bpy.data.armatures.new("TestArmatureData")
        arm_obj = bpy.data.objects.new("TestArmature", arm_data)
        scene.collection.objects.link(arm_obj)
        bpy.context.view_layer.objects.active = arm_obj

        bpy.ops.object.mode_set(mode='EDIT')
        bone = arm_data.edit_bones.new("Spine")
        bone.head = (0.0, 0.0, 0.0)
        bone.tail = (0.0, 0.0, 1.0)
        bpy.ops.object.mode_set(mode='OBJECT')

        # 2. ボーン抽出ユーティリティの検証
        from taremin_cloth.ops.wrinkle import _find_target_armature, _extract_all_armature_bones
        found_arm = _find_target_armature(bpy.context)
        self.assertIsNotNone(found_arm)
        self.assertEqual(found_arm.name, "TestArmature")

        all_bones = _extract_all_armature_bones(found_arm)
        self.assertEqual(len(all_bones), 1)
        self.assertEqual(all_bones[0][0], "Spine")

        # 3. 型紙ドキュメントおよび配置設定の作成
        from taremin_cloth.pattern.document import Document, EdgeRange, Placement, Seam, SeamRouting
        from taremin_cloth.pattern.build import build_garment_mesh_in_place
        from taremin_cloth.pattern.bridge import save_document_to_scene

        doc = Document.new()
        p = doc.add_rectangle_piece((0.0, 0.0), (0.3, 0.2), name="Sleeve")
        pl = Placement(
            piece_id=p.id,
            target_bone="Spine",
            bone_t=0.6,
            bone_angle_deg=90.0,
            surface_offset=0.03,
            pattern_up_angle_deg=90.0,
        )
        doc.placements[p.id] = pl
        nodes = p.get_outer_path().nodes
        doc.seams["wrap_seam"] = Seam(
            id="wrap_seam",
            a=EdgeRange(piece_id=p.id, path_id=p.outer_path_id, start_node_id=nodes[0].id, end_node_id=nodes[1].id),
            b=EdgeRange(piece_id=p.id, path_id=p.outer_path_id, start_node_id=nodes[3].id, end_node_id=nodes[2].id),
            routing=SeamRouting.BONE_WRAP,
        )
        save_document_to_scene(doc, scene=scene)

        # 4. 非破壊3D衣服メッシュのビルド実行
        cloth_obj = build_garment_mesh_in_place(doc, scene=scene)
        self.assertIsNotNone(cloth_obj)
        self.assertEqual(cloth_obj.name, "Garment_Cloth")

        # 頂点が存在し、筒モード迂回中継点 (Waypoints) および Loose Edge が追加されていること
        verts = cloth_obj.data.vertices
        self.assertGreater(len(verts), 4)

        # 面を構成しない縫合 Loose Edge が生成されていること (各ステップ3本ずつ)
        cloth_obj.data.calc_loop_triangles()
        face_edges = set()
        for tri in cloth_obj.data.loop_triangles:
            v0, v1, v2 = tri.vertices
            face_edges.add((min(v0, v1), max(v0, v1)))
            face_edges.add((min(v1, v2), max(v1, v2)))
            face_edges.add((min(v2, v0), max(v2, v0)))
        loose_edges = [
            e for e in cloth_obj.data.edges
            if (min(e.vertices[0], e.vertices[1]), max(e.vertices[0], e.vertices[1])) not in face_edges
        ]
        self.assertGreaterEqual(len(loose_edges), 6)
        self.assertTrue(cloth_obj.taremin_cloth.enable_sewing)

        # 頂点座標がワールド原点ではなくボーン位置 (Z=0.6 付近) に配置されていること
        zs = [v.co.z for v in verts]
        mean_z = float(np.mean(zs))
        self.assertAlmostEqual(mean_z, 0.6, delta=0.25)

    def test_draw_callback_3d_preview_execution(self):
        """PatternCanvasRenderer.draw_callback_3d が例外なく3Dプレビューおよび筒迂回ルートを描画すること."""
        from unittest.mock import MagicMock, patch
        from taremin_cloth.pattern.document import Document, EdgeRange, Placement, Seam, SeamRouting
        from taremin_cloth.pattern.editor import EditorController
        from taremin_cloth.pattern.canvas import PatternCanvasRenderer

        doc = Document.new()
        p = doc.add_rectangle_piece((0.5, 0.5), (0.8, 0.7), name="Sleeve")
        pl = Placement(
            piece_id=p.id,
            target_bone="Spine",
            bone_t=0.5,
            bone_angle_deg=45.0,
            surface_offset=0.05,
            pattern_up_angle_deg=90.0,
        )
        doc.placements[p.id] = pl
        nodes = p.get_outer_path().nodes
        doc.seams["wrap_seam"] = Seam(
            id="wrap_seam",
            a=EdgeRange(piece_id=p.id, path_id=p.outer_path_id, start_node_id=nodes[0].id, end_node_id=nodes[1].id),
            b=EdgeRange(piece_id=p.id, path_id=p.outer_path_id, start_node_id=nodes[3].id, end_node_id=nodes[2].id),
            routing=SeamRouting.BONE_WRAP,
        )

        ctrl = EditorController(doc=doc)
        ctrl.selection.select_piece(p.id)

        canvas = PatternCanvasRenderer(ctrl)
        canvas.all_bones_data = [
            ("Spine", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.05),
        ]

        mock_shader = MagicMock()
        mock_batch = MagicMock()

        with patch("taremin_cloth.utils.drawing.get_3d_uniform_color_shader", return_value=mock_shader), \
             patch("taremin_cloth.utils.drawing.get_point_shader", return_value=mock_shader), \
             patch("taremin_cloth.utils.drawing.batch_for_shader", return_value=mock_batch), \
             patch("taremin_cloth.pattern.canvas.batch_for_shader", return_value=mock_batch), \
             patch("gpu.state.depth_test_set", create=True), \
             patch("gpu.state.depth_test_get", return_value='LESS_EQUAL', create=True), \
             patch("gpu.state.line_width_set", create=True), \
             patch("gpu.state.line_width_get", return_value=1.0, create=True), \
             patch("gpu.state.blend_set", create=True), \
             patch("gpu.state.blend_get", return_value='NONE', create=True), \
             patch("gpu.state.point_size_set", create=True), \
             patch("gpu.state.point_size_get", return_value=1.0, create=True):
            canvas.draw_callback_3d(bpy.context)
            # ボーン八面体 + ボーン軸 + オフセット線 + 3D平面TRIS + 外枠線 + 筒迂回ルートがすべて描画されたこと
            self.assertGreaterEqual(mock_batch.draw.call_count, 5)

    def test_multiple_armatures_explicit_selection_and_missing_bone_fallback_e2e(self):
        """複数アーマチュア時は未指定でAMBIGUOUS、明示指定で切替ビルドされ、Missingボーンはフォールバックすること."""
        scene = bpy.context.scene

        def _create_armature(name: str, z_base: float):
            arm_data = bpy.data.armatures.new(f"{name}_Data")
            arm_obj = bpy.data.objects.new(name, arm_data)
            scene.collection.objects.link(arm_obj)
            bpy.context.view_layer.objects.active = arm_obj
            bpy.ops.object.mode_set(mode='EDIT')
            bone = arm_data.edit_bones.new("Spine")
            bone.head = (0.0, 0.0, z_base)
            bone.tail = (0.0, 0.0, z_base + 1.0)
            bpy.ops.object.mode_set(mode='OBJECT')
            return arm_obj

        arm_a = _create_armature("ArmA", 0.0)
        arm_b = _create_armature("ArmB", 2.0)

        from taremin_cloth.pattern.build import build_garment_mesh_in_place, collect_missing_target_bones
        from taremin_cloth.pattern.document import Document, Placement
        from taremin_cloth.utils.view3d import extract_armature_bones_for_canvas, resolve_pattern_armature

        doc = Document.new()
        p = doc.add_rectangle_piece((0.0, 0.0), (0.2, 0.2), name="Front")
        doc.placements[p.id] = Placement(
            piece_id=p.id,
            target_bone="Spine",
            bone_t=0.5,
            surface_offset=0.05,
        )

        # 1. 未指定では複数アーマチュアのため AMBIGUOUS となりボーン抽出が空になること
        scene.taremin_pattern_armature = None
        res_amb = resolve_pattern_armature(scene)
        self.assertEqual(res_amb.status, "AMBIGUOUS")
        self.assertEqual(extract_armature_bones_for_canvas(scene), {})
        cloth_amb = build_garment_mesh_in_place(doc, scene=scene)
        self.assertIsNotNone(cloth_amb)
        mean_z_amb = float(np.mean([v.co.z for v in cloth_amb.data.vertices]))
        self.assertAlmostEqual(mean_z_amb, 0.0, delta=0.15)

        # 2. ArmA を明示指定してビルドすると Z=0.5 付近へ配置されること
        scene.taremin_pattern_armature = arm_a
        res_a = resolve_pattern_armature(scene)
        self.assertEqual(res_a.status, "EXPLICIT")
        self.assertEqual(res_a.armature_name, "ArmA")
        cloth_a = build_garment_mesh_in_place(doc, scene=scene)
        mean_z_a = float(np.mean([v.co.z for v in cloth_a.data.vertices]))
        self.assertAlmostEqual(mean_z_a, 0.5, delta=0.25)

        # 3. ArmB へ切り替えてビルドすると Z=2.5 付近へ移動すること
        scene.taremin_pattern_armature = arm_b
        res_b = resolve_pattern_armature(scene)
        self.assertEqual(res_b.status, "EXPLICIT")
        self.assertEqual(res_b.armature_name, "ArmB")
        cloth_b = build_garment_mesh_in_place(doc, scene=scene)
        mean_z_b = float(np.mean([v.co.z for v in cloth_b.data.vertices]))
        self.assertAlmostEqual(mean_z_b, 2.5, delta=0.25)

        # 4. 存在しないボーン指定でもビルドは成功し、未解決ボーンが検出されること
        doc.placements[p.id].target_bone = "NonExistentBone"
        bones_b = extract_armature_bones_for_canvas(scene)
        missing = collect_missing_target_bones(doc, bones_b)
        self.assertEqual(missing, [("Front", "NonExistentBone")])
        cloth_missing = build_garment_mesh_in_place(doc, scene=scene)
        self.assertIsNotNone(cloth_missing)
        mean_z_missing = float(np.mean([v.co.z for v in cloth_missing.data.vertices]))
        self.assertAlmostEqual(mean_z_missing, 0.0, delta=0.15)

    def test_pattern_select_bone_operator_registered_and_executes_e2e(self):
        """Blender上で pattern_select_bone オペレーターが正式登録され、割当・解除が動作すること."""
        scene = bpy.context.scene
        arm_data = bpy.data.armatures.new("SelectBoneArmData")
        arm_obj = bpy.data.objects.new("SelectBoneArm", arm_data)
        scene.collection.objects.link(arm_obj)
        bpy.context.view_layer.objects.active = arm_obj
        bpy.ops.object.mode_set(mode='EDIT')
        bone = arm_data.edit_bones.new("Spine")
        bone.head = (0.0, 0.0, 0.0)
        bone.tail = (0.0, 0.0, 1.0)
        bpy.ops.object.mode_set(mode='OBJECT')

        self.assertTrue(hasattr(bpy.ops.taremin_cloth, "pattern_select_bone"))

        from taremin_cloth.ops import pattern as pattern_ops
        from taremin_cloth.pattern.document import Document
        from taremin_cloth.pattern.editor import EditorController
        from taremin_cloth.utils.view3d import extract_armature_bones_for_canvas, resolve_pattern_armature

        doc = Document.new()
        p = doc.add_rectangle_piece((0.0, 0.0), (0.2, 0.2), name="Front")
        ctrl = EditorController(doc=doc)
        ctrl.selection.select_piece(p.id)
        arm_res = resolve_pattern_armature(scene)
        bones = extract_armature_bones_for_canvas(scene, armature_obj=arm_res.armature)
        ctrl.set_armature_state(
            bones=bones,
            status=arm_res.status,
            armature_name=arm_res.armature_name,
            candidate_count=len(arm_res.candidate_names),
        )

        prev_op = pattern_ops._active_pattern_editor_op
        prev_canvas = pattern_ops._active_pattern_editor_canvas
        try:
            pattern_ops.set_active_pattern_editor_op(
                type("_FakeOp", (), {"_session_closed": False, "controller": ctrl, "canvas": None})()
            )
            self.assertTrue(bpy.ops.taremin_cloth.pattern_select_bone.poll())

            res_set = bpy.ops.taremin_cloth.pattern_select_bone(bone_name="Spine")
            self.assertEqual(res_set, {'FINISHED'})
            self.assertEqual(ctrl.doc.placements[p.id].target_bone, "Spine")

            res_clear = bpy.ops.taremin_cloth.pattern_select_bone(bone_name=pattern_ops._BONE_SEARCH_CLEAR_ID)
            self.assertEqual(res_clear, {'FINISHED'})
            self.assertEqual(ctrl.doc.placements[p.id].target_bone, "")
        finally:
            pattern_ops._active_pattern_editor_op = prev_op
            pattern_ops._active_pattern_editor_canvas = prev_canvas


if __name__ == "__main__":
    unittest.main()
