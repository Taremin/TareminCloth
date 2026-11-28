# -*- coding: utf-8 -*-
"""Blender E2Eテスト: Quad リメッシュ (Static Merged / Keep Pattern / 属性引き継ぎ / シミュレーション連携)"""

import sys
import unittest
from pathlib import Path

import bpy
import numpy as np

root_dir = Path(__file__).resolve().parents[2]
python_dir = root_dir / "python"
if str(python_dir) not in sys.path:
    sys.path.insert(0, str(python_dir))
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import taremin_cloth
from taremin_cloth import step_cloth_scene
from taremin_cloth.utils.mesh_extract import extract_cloth_mesh_data


class TestQuadRemeshE2E(unittest.TestCase):
    """Blender 上での Remesh to Quad E2E テスト"""

    def setUp(self):
        taremin_cloth.register()
        for obj in list(bpy.context.scene.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        for mesh in list(bpy.data.meshes):
            bpy.data.meshes.remove(mesh, do_unlink=True)
        for mat in list(bpy.data.materials):
            bpy.data.materials.remove(mat, do_unlink=True)
        from taremin_cloth.engine.cache import _timeline_frame_cache, clear_simulators

        clear_simulators()
        _timeline_frame_cache.clear()

    def tearDown(self):
        for obj in list(bpy.context.scene.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        for mesh in list(bpy.data.meshes):
            bpy.data.meshes.remove(mesh, do_unlink=True)
        for mat in list(bpy.data.materials):
            bpy.data.materials.remove(mat, do_unlink=True)
        from taremin_cloth.engine.cache import _timeline_frame_cache, clear_simulators

        clear_simulators()
        _timeline_frame_cache.clear()
        taremin_cloth.unregister()

    def _build_two_piece_garment(self):
        """2枚のアイランドと縫合Loose Edge・Pin・マテリアル・レイヤー属性を持つ布オブジェクトを構築"""
        mesh = bpy.data.meshes.new("PatternCloth_Mesh")
        # Front (y=0, nx=4, ny=4 -> 25 verts) + Back (y=0.25, 25 verts)
        verts = []
        uvs_front = []
        uvs_back = []
        nx, ny = 4, 4
        for y_3d, uv_offset_u in ((0.0, 0.02), (0.25, 0.52)):
            for j in range(ny + 1):
                for i in range(nx + 1):
                    x = (i / nx) * 0.40
                    z = 1.0 + (j / ny) * 0.40
                    verts.append((x, y_3d, z))
                    u = uv_offset_u + (i / nx) * 0.46
                    v = 0.02 + (j / ny) * 0.96
                    if uv_offset_u < 0.5:
                        uvs_front.append((u, v))
                    else:
                        uvs_back.append((u, v))

        faces = []
        face_pieces = []
        face_mats = []
        face_uvs = []
        stride = nx + 1
        for piece_id, (v_base, uv_arr) in enumerate(((0, uvs_front), (25, uvs_back))):
            for j in range(ny):
                for i in range(nx):
                    a = v_base + j * stride + i
                    b = a + 1
                    c = a + stride + 1
                    d = a + stride
                    faces.append((a, b, c))
                    faces.append((a, c, d))
                    face_pieces.extend([piece_id, piece_id])
                    face_mats.extend([piece_id, piece_id])
                    face_uvs.append([uv_arr[a - v_base], uv_arr[b - v_base], uv_arr[c - v_base]])
                    face_uvs.append([uv_arr[a - v_base], uv_arr[c - v_base], uv_arr[d - v_base]])

        # 左右辺に縫合 Loose Edge を設定
        loose_edges = []
        for j in range(ny + 1):
            loose_edges.append((j * stride, 25 + j * stride))
            loose_edges.append((j * stride + nx, 25 + j * stride + nx))

        mesh.from_pydata(verts, loose_edges, faces)
        mesh.update()

        mat0 = bpy.data.materials.new("Mat_Front")
        mat1 = bpy.data.materials.new("Mat_Back")
        mesh.materials.append(mat0)
        mesh.materials.append(mat1)
        mesh.polygons.foreach_set("material_index", face_mats)

        uv_layer = mesh.uv_layers.new(name="UVMap")
        for poly, corners in zip(mesh.polygons, face_uvs):
            for li, uv in zip(poly.loop_indices, corners):
                uv_layer.data[li].uv = uv

        attr_p = mesh.attributes.new(name="pattern_piece_index", type='INT', domain='FACE')
        attr_p.data.foreach_set("value", face_pieces)
        attr_l = mesh.attributes.new(name="cloth_layer", type='INT', domain='FACE')
        attr_l.data.foreach_set("value", [1 if p == 1 else 0 for p in face_pieces])

        obj = bpy.data.objects.new("PatternCloth", mesh)
        bpy.context.collection.objects.link(obj)
        obj.taremin_cloth.is_cloth = True
        obj.taremin_cloth.enable_sewing = True
        obj.taremin_cloth.pin_vertex_group = "Cloth_Pin"

        vg_f = obj.vertex_groups.new(name="Piece_Front")
        vg_f.add(list(range(0, 25)), 1.0, 'REPLACE')
        vg_b = obj.vertex_groups.new(name="Piece_Back")
        vg_b.add(list(range(25, 50)), 1.0, 'REPLACE')
        vg_pin = obj.vertex_groups.new(name="Cloth_Pin")
        top_verts = [4 * stride + i for i in range(nx + 1)] + [25 + 4 * stride + i for i in range(nx + 1)]
        vg_pin.add(top_verts, 1.0, 'REPLACE')

        bpy.context.view_layer.objects.active = obj
        return obj

    def test_remesh_poll_enabled_for_cloth_object(self):
        obj = self._build_two_piece_garment()
        self.assertTrue(bpy.ops.taremin_cloth.remesh_to_quad.poll())
        obj.taremin_cloth.is_cloth = False
        self.assertFalse(bpy.ops.taremin_cloth.remesh_to_quad.poll())
        obj.taremin_cloth.is_cloth = True
        self.assertTrue(bpy.ops.taremin_cloth.remesh_to_quad.poll())

    def test_static_merged_keep_pattern_and_replace_original(self):
        src_obj = self._build_two_piece_garment()

        # 1. STATIC_MERGED
        res = bpy.ops.taremin_cloth.remesh_to_quad(
            target_quad_size=0.10,
            remesh_mode='STATIC_MERGED',
            keep_structured_grid=True,
            replace_original=False,
        )
        self.assertEqual(res, {'FINISHED'})
        static_obj = bpy.context.active_object
        self.assertNotEqual(static_obj, src_obj)

        static_mesh = static_obj.data
        self.assertEqual(len(static_mesh.materials), 2)
        self.assertIn("UVMap", static_mesh.uv_layers)
        self.assertIn("pattern_piece_index", static_mesh.attributes)
        self.assertIn("cloth_layer", static_mesh.attributes)
        self.assertIn("Piece_Front", static_obj.vertex_groups)
        self.assertIn("Piece_Back", static_obj.vertex_groups)
        self.assertIn("Cloth_Pin", static_obj.vertex_groups)
        # STATIC_MERGED は静止仕上げメッシュのため is_cloth / enable_sewing を自動無効化
        self.assertFalse(static_obj.taremin_cloth.is_cloth)
        self.assertFalse(static_obj.taremin_cloth.enable_sewing)

        # Loose Edge がゼロかつ全面 Quad
        face_edges = {e.key for p in static_mesh.polygons for e in static_mesh.edges if set(e.vertices).issubset(set(p.vertices))}
        self.assertGreater(len(static_mesh.polygons), 0)
        quad_count = sum(1 for p in static_mesh.polygons if len(p.vertices) == 4)
        self.assertEqual(quad_count, len(static_mesh.polygons))
        # STATIC_MERGED では loose edge ゼロ (Blender のエッジは全て面に属する)
        for p in static_mesh.polygons:
            self.assertEqual(len(p.vertices), 4)
        poly_edge_keys = set()
        for p in static_mesh.polygons:
            vs = p.vertices
            for k in range(len(vs)):
                a, b = vs[k], vs[(k + 1) % len(vs)]
                poly_edge_keys.add((a, b) if a < b else (b, a))
        loose_cnt = sum(1 for e in static_mesh.edges if (min(e.vertices), max(e.vertices)) not in poly_edge_keys)
        self.assertEqual(loose_cnt, 0)
        self.assertGreater(len(face_edges), 0)

        # 2. KEEP_PATTERN + step_cloth_scene シミュレーション疎通
        bpy.data.objects.remove(static_obj, do_unlink=True)
        bpy.context.view_layer.objects.active = src_obj
        res2 = bpy.ops.taremin_cloth.remesh_to_quad(
            target_quad_size=0.10,
            remesh_mode='KEEP_PATTERN',
            keep_structured_grid=True,
            replace_original=False,
        )
        self.assertEqual(res2, {'FINISHED'})
        keep_obj = bpy.context.active_object
        keep_mesh = keep_obj.data

        # 縫合 Loose Edge が再構築されていること
        keep_data = extract_cloth_mesh_data(keep_obj, settings=keep_obj.taremin_cloth)
        self.assertIsNotNone(keep_data.sewing_edges)
        self.assertGreater(len(keep_data.sewing_edges), 0)

        # KEEP_PATTERN (replace_original=False) では出力側が is_cloth=True、元オブジェクト側が自動無効化される
        self.assertTrue(keep_obj.taremin_cloth.is_cloth)
        self.assertFalse(keep_obj.taremin_cloth.auto_triangulate_on_stop)
        self.assertFalse(src_obj.taremin_cloth.is_cloth)
        for _ in range(5):
            step_cloth_scene(bpy.context.scene, dt=1.0 / 60.0)

        co = np.empty(len(keep_mesh.vertices) * 3, dtype=np.float32)
        keep_mesh.vertices.foreach_get("co", co)
        self.assertTrue(np.all(np.isfinite(co)))

        # 3. replace_original=True で元オブジェクト上書き
        bpy.context.view_layer.objects.active = src_obj
        src_obj.taremin_cloth.is_cloth = True
        res3 = bpy.ops.taremin_cloth.remesh_to_quad(
            target_quad_size=0.10,
            remesh_mode='STATIC_MERGED',
            replace_original=True,
        )
        self.assertEqual(res3, {'FINISHED'})
        self.assertGreater(len(src_obj.data.polygons), 0)
        self.assertEqual(len(src_obj.data.materials), 2)
        self.assertFalse(src_obj.taremin_cloth.is_cloth)

    def test_qr04_replace_original_clears_caches_and_rest_positions(self):
        from taremin_cloth.engine.cache import _simulators, restore_rest_positions
        from taremin_cloth.utils import topology

        src_obj = self._build_two_piece_garment()
        for _ in range(3):
            step_cloth_scene(bpy.context.scene, dt=1.0 / 60.0)

        self.assertTrue(src_obj.get("_taremin_cloth_is_deformed", False))
        topology.backup_pre_subdivision_mesh(src_obj)
        self.assertIn("_taremin_cloth_backup_mesh", src_obj)

        res = bpy.ops.taremin_cloth.remesh_to_quad(
            target_quad_size=0.10,
            remesh_mode='KEEP_PATTERN',
            replace_original=True,
        )
        self.assertEqual(res, {'FINISHED'})
        self.assertNotIn(src_obj.name, _simulators)
        self.assertNotIn("_taremin_cloth_backup_mesh", src_obj)
        self.assertFalse(src_obj.get("_taremin_cloth_is_deformed", False))
        expected_bytes = len(src_obj.data.vertices) * 3 * 4
        self.assertEqual(len(src_obj["_taremin_cloth_rest_positions"]), expected_bytes)

        # restore_rest_positions で新 Quad メッシュの形状を崩さず維持できること
        before_co = np.empty(len(src_obj.data.vertices) * 3, dtype=np.float32)
        src_obj.data.vertices.foreach_get("co", before_co)
        restore_rest_positions(src_obj)
        after_co = np.empty(len(src_obj.data.vertices) * 3, dtype=np.float32)
        src_obj.data.vertices.foreach_get("co", after_co)
        np.testing.assert_allclose(after_co, before_co, atol=1e-5)

    def test_qr05_ux_smooth_parent_custom_pin_user_vg_scale_and_edit_mode(self):
        src_obj = self._build_two_piece_garment()
        # カスタム Pin 名、ユーザー定義ウェイトグループ、スムーズ、親、モディファイア、非1.0スケールを設定
        src_obj.vertex_groups["Cloth_Pin"].name = "MyCustomPin"
        src_obj.taremin_cloth.pin_vertex_group = "MyCustomPin"

        vg_user = src_obj.vertex_groups.new(name="CustomWeight")
        for vi in range(len(src_obj.data.vertices)):
            w = float(src_obj.data.vertices[vi].co.x) / 0.40
            if w > 0.0:
                vg_user.add([vi], w, 'REPLACE')

        src_obj.data.polygons.foreach_set("use_smooth", [True] * len(src_obj.data.polygons))

        parent_empty = bpy.data.objects.new("GarmentRoot", None)
        bpy.context.collection.objects.link(parent_empty)
        src_obj.parent = parent_empty
        src_obj.scale = (2.0, 2.0, 2.0)

        mod = src_obj.modifiers.new(name="Solidify", type='SOLIDIFY')
        mod.thickness = 0.004

        bpy.context.view_layer.objects.active = src_obj
        src_obj.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        self.assertEqual(bpy.context.mode, 'EDIT_MESH')

        # ワールド辺長 0.80m に対し target_quad_size=0.20 -> 約4分割規模
        res = bpy.ops.taremin_cloth.remesh_to_quad(
            target_quad_size=0.20,
            remesh_mode='KEEP_PATTERN',
            replace_original=False,
        )
        self.assertEqual(res, {'FINISHED'})
        self.assertEqual(bpy.context.mode, 'OBJECT')

        quad_obj = bpy.context.active_object
        self.assertNotEqual(quad_obj, src_obj)
        self.assertEqual(quad_obj.parent, parent_empty)
        self.assertEqual(len(quad_obj.modifiers), 1)
        self.assertEqual(quad_obj.modifiers[0].type, 'SOLIDIFY')
        self.assertAlmostEqual(quad_obj.modifiers[0].thickness, 0.004, places=5)
        self.assertTrue(all(p.use_smooth for p in quad_obj.data.polygons))
        self.assertIn("MyCustomPin", quad_obj.vertex_groups)
        self.assertIn("CustomWeight", quad_obj.vertex_groups)

        # CustomWeight の左端(x≈0)->0, 右端(x≈0.4)->1 の転写整合
        vg_cw = quad_obj.vertex_groups["CustomWeight"]
        max_cw = max((vg_cw.weight(v.index) for v in quad_obj.data.vertices if any(g.group == vg_cw.index for g in v.groups)), default=0.0)
        self.assertGreater(max_cw, 0.85)

    def test_qr03_elastic_residual_scale_and_string_parts_clear(self):
        src_obj = self._build_two_piece_garment()
        mesh = src_obj.data
        # 下辺 (z ≈ 1.0) に elastic_group (scale=0.80) を設定
        bot_edges = [
            e.index for e in mesh.edges
            if mesh.vertices[e.vertices[0]].co.z < 1.01 and mesh.vertices[e.vertices[1]].co.z < 1.01
            and abs(mesh.vertices[e.vertices[0]].co.y - mesh.vertices[e.vertices[1]].co.y) < 0.05
        ]
        self.assertGreater(len(bot_edges), 0)
        eg = src_obj.taremin_cloth.elastic_groups.add()
        eg.name = "HemElastic"
        eg.scale = 0.80
        eg.shrink_rate = 0.5
        eg.set_edge_indices(bot_edges)

        # ダミー Curve を使った string_parts を設定
        curve_data = bpy.data.curves.new("DrawstringCurve", type='CURVE')
        curve_data.dimensions = '3D'
        sp_line = curve_data.splines.new('POLY')
        sp_line.points.add(2)
        sp_line.points[0].co = (0.0, 0.0, 1.0, 1.0)
        sp_line.points[1].co = (0.2, 0.0, 1.0, 1.0)
        sp_line.points[2].co = (0.4, 0.0, 1.0, 1.0)
        curve_obj = bpy.data.objects.new("DrawstringObj", curve_data)
        bpy.context.collection.objects.link(curve_obj)
        sp = src_obj.taremin_cloth.string_parts.add()
        sp.name = "HemString"
        sp.curve_object = curve_obj
        sp.guide_vert_indices_str = "0,1,2,3,4"

        for _ in range(5):
            step_cloth_scene(bpy.context.scene, dt=1.0 / 60.0)

        res = bpy.ops.taremin_cloth.remesh_to_quad(
            target_quad_size=0.10,
            remesh_mode='KEEP_PATTERN',
            replace_original=True,
        )
        self.assertEqual(res, {'FINISHED'})
        self.assertEqual(len(src_obj.taremin_cloth.string_parts), 0)
        self.assertEqual(len(src_obj.taremin_cloth.elastic_groups), 1)
        new_eg = src_obj.taremin_cloth.elastic_groups[0]
        self.assertGreater(len(new_eg.get_edge_indices()), 0)
        self.assertGreaterEqual(new_eg.scale, 0.79)
        self.assertLessEqual(new_eg.scale, 1.0)

        for _ in range(5):
            step_cloth_scene(bpy.context.scene, dt=1.0 / 60.0)
        co = np.empty(len(src_obj.data.vertices) * 3, dtype=np.float32)
        src_obj.data.vertices.foreach_get("co", co)
        self.assertTrue(np.all(np.isfinite(co)))

    def test_hole_pattern_remesh_and_resim_e2e(self):
        from taremin_cloth.pattern.build import build_garment_mesh_in_place
        from taremin_cloth.pattern.document import Document, Node, NodeKind, Path, PathRole
        from taremin_cloth.pattern.ids import new_id

        doc = Document.new()
        piece = doc.add_rectangle_piece((-0.25, -0.25), (0.25, 0.25), name="HolePanel")
        hole_id = new_id()
        hole_nodes = [
            Node(id=new_id(), position=pt, kind=NodeKind.CORNER)
            for pt in ((-0.10, -0.10), (0.10, -0.10), (0.10, 0.10), (-0.10, 0.10))
        ]
        piece.paths[hole_id] = Path(id=hole_id, role=PathRole.HOLE, nodes=hole_nodes, closed=True)
        doc.placements[piece.id].offset_3d = (0.0, 0.0, 1.2)
        doc.placements[piece.id].target_edge_length_cm = 5.0

        obj = build_garment_mesh_in_place(doc, target_object_name="HoleGarment", scene=bpy.context.scene)
        self.assertIsNotNone(obj)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)

        res = bpy.ops.taremin_cloth.remesh_to_quad(
            target_quad_size=0.05,
            remesh_mode='KEEP_PATTERN',
            replace_original=True,
        )
        self.assertEqual(res, {'FINISHED'})
        self.assertGreater(len(obj.data.polygons), 0)

        for _ in range(5):
            step_cloth_scene(bpy.context.scene, dt=1.0 / 60.0)
        co = np.empty(len(obj.data.vertices) * 3, dtype=np.float32)
        obj.data.vertices.foreach_get("co", co)
        self.assertTrue(np.all(np.isfinite(co)))

    def test_qr05_static_merged_welded_user_vg_keeps_piece_uv_alignment(self):
        src_obj = self._build_two_piece_garment()
        vg_grad = src_obj.vertex_groups.new(name="CustomGrad")
        # Front(0..24) と Back(25..49) の両方に x/0.40 勾配を設定
        for vi in range(len(src_obj.data.vertices)):
            w = max(0.0, min(1.0, float(src_obj.data.vertices[vi].co.x) / 0.40))
            if w > 0.0:
                vg_grad.add([vi], w, 'REPLACE')

        res = bpy.ops.taremin_cloth.remesh_to_quad(
            target_quad_size=0.10,
            remesh_mode='STATIC_MERGED',
            replace_original=False,
        )
        self.assertEqual(res, {'FINISHED'})
        quad_obj = bpy.context.active_object
        vg_new = quad_obj.vertex_groups["CustomGrad"]

        # Front 側中央 (y < 0.05, x ≈ 0.20) の頂点ウェイトが溶接後 UV 上書きでズレず ~0.50 を維持すること
        center_weights = []
        for v in quad_obj.data.vertices:
            if v.co.y < 0.05 and abs(v.co.x - 0.20) < 0.03:
                w = next((g.weight for g in v.groups if g.group == vg_new.index), 0.0)
                center_weights.append(w)
        self.assertGreater(len(center_weights), 0)
        mean_w = float(np.mean(center_weights))
        self.assertGreater(mean_w, 0.42)
        self.assertLess(mean_w, 0.58)

    def test_qr05_non_origin_rotated_parent_world_transform_preserved(self):
        src_obj = self._build_two_piece_garment()
        parent_empty = bpy.data.objects.new("RotatedParent", None)
        bpy.context.collection.objects.link(parent_empty)
        parent_empty.location = (1.2, -0.7, 0.4)
        parent_empty.rotation_euler = (0.3, -0.2, 0.8)

        src_obj.parent = parent_empty
        src_obj.location = (0.1, 0.2, -0.1)
        src_obj.rotation_euler = (0.1, 0.4, -0.3)
        src_obj.scale = (1.2, 0.8, 1.5)
        bpy.context.view_layer.update()

        expected_mat = np.array(src_obj.matrix_world, dtype=np.float32)
        src_co = np.empty(len(src_obj.data.vertices) * 3, dtype=np.float32)
        src_obj.data.vertices.foreach_get("co", src_co)
        src_world = (src_co.reshape(-1, 3) @ expected_mat[:3, :3].T) + expected_mat[:3, 3]
        src_center = np.mean(src_world, axis=0)

        res = bpy.ops.taremin_cloth.remesh_to_quad(
            target_quad_size=0.15,
            remesh_mode='KEEP_PATTERN',
            replace_original=False,
        )
        self.assertEqual(res, {'FINISHED'})
        quad_obj = bpy.context.active_object
        bpy.context.view_layer.update()

        actual_mat = np.array(quad_obj.matrix_world, dtype=np.float32)
        np.testing.assert_allclose(actual_mat, expected_mat, atol=1e-5)

        q_co = np.empty(len(quad_obj.data.vertices) * 3, dtype=np.float32)
        quad_obj.data.vertices.foreach_get("co", q_co)
        q_world = (q_co.reshape(-1, 3) @ actual_mat[:3, :3].T) + actual_mat[:3, 3]
        q_center = np.mean(q_world, axis=0)
        np.testing.assert_allclose(q_center, src_center, atol=0.05)

    def test_qr05_copy_preserves_enum_and_bool_self_collision_settings(self):
        src_obj = self._build_two_piece_garment()
        s_src = src_obj.taremin_cloth
        s_src.enable_self_collision = True
        s_src.self_collision_purpose = 'STANDARD'
        s_src.coupled_self_collision_mode = 'FULL_COUPLED'
        s_src.self_collision_max_iterations = '128'
        s_src.enable_normal_untangling = False
        s_src.thickness = 0.007

        res = bpy.ops.taremin_cloth.remesh_to_quad(
            target_quad_size=0.10,
            remesh_mode='KEEP_PATTERN',
            replace_original=False,
        )
        self.assertEqual(res, {'FINISHED'})
        quad_obj = bpy.context.active_object
        s_dst = quad_obj.taremin_cloth
        self.assertEqual(s_dst.coupled_self_collision_mode, 'FULL_COUPLED')
        self.assertEqual(s_dst.self_collision_max_iterations, '128')
        self.assertFalse(s_dst.enable_normal_untangling)
        self.assertAlmostEqual(float(s_dst.thickness), 0.007, places=5)


if __name__ == "__main__":
    unittest.main()
