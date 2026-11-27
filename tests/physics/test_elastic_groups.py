import unittest
import bpy
import numpy as np
import sys
from pathlib import Path

# pythonディレクトリおよびプロジェクトルートをsys.pathに追加
root_dir = Path(__file__).resolve().parents[2]
python_dir = root_dir / "python"
if str(python_dir) not in sys.path:
    sys.path.insert(0, str(python_dir))
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import tests
import taremin_cloth_core
import taremin_cloth
from tests.fixtures.panel_test_utils import render_panel


@unittest.skipUnless(getattr(tests, "_IS_REAL_BLENDER", False), "Blender実行環境が必要です")
class TestElasticGroups(unittest.TestCase):
    def setUp(self):
        taremin_cloth.register()
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def tearDown(self):
        taremin_cloth.unregister()
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_elastic_group_lifecycle(self):
        """伸縮グループの作成・エッジ割り当て・選択・削除のライフサイクル検証"""
        # 1. 2x2 平面グリッドを作成
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=3, y_subdivisions=3, size=1.0)
        obj = bpy.context.active_object
        self.assertIsNotNone(obj)

        settings = obj.taremin_cloth
        settings.is_cloth = True

        # 2. Editモードで最初のエッジを選択
        bpy.ops.object.mode_set(mode='EDIT')
        import bmesh
        bm = bmesh.from_edit_mesh(obj.data)
        bm.edges.ensure_lookup_table()
        for e in bm.edges:
            e.select = False
        # エッジ0と1を選択
        bm.edges[0].select = True
        bm.edges[1].select = True
        bmesh.update_edit_mesh(obj.data)

        # 3. 新規伸縮グループ作成オペレーターの実行
        res = bpy.ops.taremin_cloth.add_elastic_group()
        self.assertEqual(res, {'FINISHED'})
        self.assertEqual(len(settings.elastic_groups), 1)

        group = settings.elastic_groups[0]
        self.assertEqual(group.name, "Elastic 1")
        self.assertEqual(group.scale, 1.0)
        edge_indices = group.get_edge_indices()
        self.assertEqual(set(edge_indices), {0, 1})

        # 4. エッジ再選択のテスト
        for e in bm.edges:
            e.select = False
        bmesh.update_edit_mesh(obj.data)

        res_sel = bpy.ops.taremin_cloth.select_elastic_edges()
        self.assertEqual(res_sel, {'FINISHED'})
        selected = [e.index for e in bm.edges if e.select]
        self.assertEqual(set(selected), {0, 1})

        # Objectモードに戻す
        bpy.ops.object.mode_set(mode='OBJECT')

        # 5. グループ削除
        res_del = bpy.ops.taremin_cloth.remove_elastic_group()
        self.assertEqual(res_del, {'FINISHED'})
        self.assertEqual(len(settings.elastic_groups), 0)

    def test_elastic_simulation_shrink(self):
        """伸縮グループによるエッジ自然長収縮シミュレーションの検証"""
        # 2頂点を結ぶ単純な線分メッシュを作成
        mesh = bpy.data.meshes.new("LineMesh")
        mesh.from_pydata([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], [[0, 1]], [])
        mesh.update()

        obj = bpy.data.objects.new("LineObj", mesh)
        bpy.context.scene.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)

        settings = obj.taremin_cloth
        settings.is_cloth = True
        settings.gravity = 0.0  # 無重力
        settings.tension_stiffness = 10000.0
        settings.substeps = 20

        # 頂点0をPin固定
        vg = obj.vertex_groups.new(name="Pin")
        vg.add([0], 1.0, 'REPLACE')
        settings.pin_vertex_group = "Pin"

        # 伸縮グループを作成してエッジ0を登録、倍率 0.5 に設定
        grp = settings.elastic_groups.add()
        grp.name = "TestShrink"
        grp.set_edge_indices([0])
        grp.scale = 0.5

        # step_cloth_scene 経由で 40 ステップシミュレーション
        scene = bpy.context.scene
        res = {}
        for _ in range(40):
            res = taremin_cloth.step_cloth_scene(scene, dt=1.0 / 60.0, update_mesh=True)

        _, coords = res[obj.name]
        p0 = coords[0:3]
        p1 = coords[3:6]
        dist = float(np.linalg.norm(p1 - p0))

        print(f"\n[Test Elastic Simulation Shrink] Initial: 1.0, Target: 0.5, Final: {dist:.4f}")
        self.assertLess(abs(dist - 0.5), 0.05, f"シミュレーション結果が目標長 0.5 に収縮していること (実測: {dist:.4f})")

    def test_panel_draw(self):
        """伸縮グループが存在する状態でのパネルUI描画がエラーなく実行されることを検証"""
        bpy.context.scene.taremin_cloth_ui_mode = 'ADVANCED'
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=2, y_subdivisions=2)
        obj = bpy.context.active_object
        obj.taremin_cloth.is_cloth = True
        grp = obj.taremin_cloth.elastic_groups.add()
        grp.name = "Test"
        grp.set_edge_indices([0])

        # render_panel ユーティリティを用いて描画を実行し、UI要素を検証
        layout = render_panel(bpy.types.TAREMIN_CLOTH_PT_pattern)
        operators = layout.get_operators()

        # 伸縮グループ関連のオペレーターが描画されていることを確認
        self.assertIn("taremin_cloth.add_elastic_group", operators)
        self.assertIn("taremin_cloth.remove_elastic_group", operators)
        self.assertIn("taremin_cloth.assign_elastic_edges", operators)

    def test_pattern_elastic_bands_and_seam_shrink_blender_sync(self):
        """型紙 ElasticBand と Seam.shrink が build_garment_mesh_in_place へ非破壊同期され、手動グループも保護されること"""
        from taremin_cloth.pattern.build import build_garment_mesh_in_place
        from taremin_cloth.pattern.document import Document, EdgeRange, Placement

        doc = Document.new()
        p_a = doc.add_rectangle_piece((0.0, 0.0), (0.10, 0.16), name="PanelA")
        p_b = doc.add_rectangle_piece((0.15, 0.0), (0.25, 0.16), name="PanelB")
        p_a.target_edge_length = 0.04
        p_b.target_edge_length = 0.04
        doc.placements[p_a.id] = Placement(piece_id=p_a.id, offset_3d=(-0.05, 0.0, 0.5))
        doc.placements[p_b.id] = Placement(piece_id=p_b.id, offset_3d=(0.05, 0.0, 0.5))

        outer_a = p_a.get_outer_path()
        outer_b = p_b.get_outer_path()
        band = doc.add_elastic_band(
            [EdgeRange(piece_id=p_a.id, path_id=outer_a.id, start_node_id=outer_a.nodes[0].id, end_node_id=outer_a.nodes[1].id)],
            name="BottomRib",
            scale=0.80,
            stiffness_multiplier=0.05,
            shrink_rate=0.10,
            wait_sewing_closure=0.85,
        )

        # 右辺 <-> 左辺 縫合＋shrink=0.88
        from taremin_cloth.pattern.document import Seam
        from taremin_cloth.pattern.ids import new_id
        sid = new_id()
        doc.seams[sid] = Seam(
            id=sid,
            a=EdgeRange(piece_id=p_a.id, path_id=outer_a.id, start_node_id=outer_a.nodes[1].id, end_node_id=outer_a.nodes[2].id),
            b=EdgeRange(piece_id=p_b.id, path_id=outer_b.id, start_node_id=outer_b.nodes[3].id, end_node_id=outer_b.nodes[0].id),
            reverse=True,
            shrink=0.88,
        )

        scene = bpy.context.scene
        obj = build_garment_mesh_in_place(doc, target_object_name="ElasticSyncGarment", scene=scene)
        self.assertIsNotNone(obj)
        groups = obj.taremin_cloth.elastic_groups
        src_ids = {g.pattern_source_id for g in groups}
        self.assertIn(f"elastic:{band.id}", src_ids)
        self.assertIn(f"seam_shrink:{sid}", src_ids)

        # 手動グループを追加してから型紙バンドを削除し再ビルド -> 手動グループ保護＆自動削除確認
        manual = groups.add()
        manual.name = "ManualUserBand"
        manual.pattern_source_id = ""
        manual.set_edge_indices([0])

        doc.delete_elastic_band(band.id)
        build_garment_mesh_in_place(doc, target_object_name="ElasticSyncGarment", scene=scene)
        src_ids_after = {g.pattern_source_id for g in obj.taremin_cloth.elastic_groups}
        names_after = {g.name for g in obj.taremin_cloth.elastic_groups}
        self.assertNotIn(f"elastic:{band.id}", src_ids_after)
        self.assertIn(f"seam_shrink:{sid}", src_ids_after)
        self.assertIn("ManualUserBand", names_after)

        # ルーズ縫合エッジ混在メッシュでの step_cloth_scene が安全に実行できること
        obj.taremin_cloth.gravity = 0.0
        for _ in range(5):
            taremin_cloth.step_cloth_scene(scene, dt=1.0 / 60.0, update_mesh=True)

    def test_wait_sewing_closure_default_and_latch(self):
        """enable_sewing_priority=False（既定）でも wait_sewing_closure 待機と解除ラッチが効くこと"""
        from taremin_cloth.engine.cache import clear_simulators
        from taremin_cloth.engine.runner import get_or_create_simulator

        clear_simulators()
        # 左固定三角形パネル + 右四角形パネル + 対向頂点間のルーズ縫合エッジ2本 (v1-v2, v0-v3)
        # 伸縮バンドは縫合辺 (v2-v3) から独立した反対側の自由裾辺 (v5-v6) に割り当てる
        mesh = bpy.data.meshes.new("WaitClosureMesh")
        verts = [
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.6, 1.0, 0.0],
            [0.6, 0.0, 0.0],
            [-0.4, 0.5, 0.0],
            [1.2, 1.0, 0.0],
            [1.2, 0.0, 0.0],
        ]
        # ルーズ縫合エッジのみ明示し、各パネルの辺は面のトポロジーから構造エッジとして分離させる
        edges = [[1, 2], [0, 3]]
        faces = [[0, 1, 4], [3, 2, 5], [3, 5, 6]]
        mesh.from_pydata(verts, edges, faces)
        mesh.update()

        obj = bpy.data.objects.new("WaitClosureObj", mesh)
        bpy.context.scene.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)

        settings = obj.taremin_cloth
        settings.is_cloth = True
        settings.gravity = 0.0
        settings.enable_sewing = True
        settings.enable_sewing_priority = False
        settings.tension_stiffness = 5000.0
        settings.compression_stiffness = 10.0
        settings.shear_stiffness = 0.0
        settings.bending_stiffness = 0.0
        settings.sewing_stiffness = 10000.0
        settings.sewing_shrink_speed = 0.25
        settings.sewing_lock_distance = 0.05
        settings.substeps = 10

        vg = obj.vertex_groups.new(name="PinLeft")
        vg.add([0, 1, 4], 1.0, 'REPLACE')
        settings.pin_vertex_group = "PinLeft"

        elastic_edge_idx = next(e.index for e in mesh.edges if set(e.vertices) == {5, 6})
        grp = settings.elastic_groups.add()
        grp.name = "WaitHem"
        grp.set_edge_indices([elastic_edge_idx])  # v5-v6 側（自由移動可能）
        grp.scale = 0.5
        grp.shrink_rate = 1.0
        grp.stiffness_multiplier = 1.0
        grp.wait_sewing_closure = 0.85

        scene = bpy.context.scene
        # Frame 1〜2: 縫合は 0.6m から緩やかに縮むためまだ未閉合 (closure_ratio < 0.85) -> v5-v6 は縮まない
        for _ in range(2):
            res = taremin_cloth.step_cloth_scene(scene, dt=1.0 / 60.0, update_mesh=True)
        sim, coords = res[obj.name]
        self.assertLess(float(sim.get_sewing_closure_ratio()), 0.85)
        len_before = float(np.linalg.norm(coords[15:18] - coords[18:21]))
        self.assertGreater(len_before, 0.85, f"縫合未完了中に収縮してはならない: {len_before:.4f}")

        # 十分なステップ後は縫合閉合 -> 待機解除 -> v5-v6 が 0.5m 付近へ収縮する
        for _ in range(240):
            res = taremin_cloth.step_cloth_scene(scene, dt=1.0 / 60.0, update_mesh=True)
        sim, coords = res[obj.name]
        self.assertGreaterEqual(float(sim.get_sewing_closure_ratio()), 0.85)
        len_after = float(np.linalg.norm(coords[15:18] - coords[18:21]))
        self.assertLess(abs(len_after - 0.5), 0.12, f"縫合完了後に目標 0.5m 付近へ収縮すること: {len_after:.4f}")

        # ラッチ検証: 右パネル頂点が一時的に離れて closure_ratio < 0.85 に落ちても再待機へ戻らない
        sim_ref, sim_coords = get_or_create_simulator(obj)
        disturbed = sim_coords.reshape((-1, 3)).copy()
        disturbed[[2, 3, 5, 6], 0] += 0.5
        sim_ref.set_positions_and_velocities(disturbed)
        np.copyto(sim_coords, disturbed.reshape(-1))
        res = taremin_cloth.step_cloth_scene(scene, dt=1.0 / 60.0, update_mesh=True)
        _, coords_latched = res[obj.name]
        self.assertLess(float(sim_ref.get_sewing_closure_ratio()), 0.85)
        len_latched = float(np.linalg.norm(coords_latched[15:18] - coords_latched[18:21]))
        self.assertLess(len_latched, 0.70, f"ラッチ後は一時距離増大でも scale=1.0 へ巻き戻らないこと: {len_latched:.4f}")


if __name__ == "__main__":
    unittest.main()
