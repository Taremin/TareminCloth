"""全物理機能・全ミューテータ網羅の v4 Command Log Round-Trip 統合テスト."""

import os
import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PYTHON_DIR = _REPO_ROOT / "python"
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import tests  # noqa: F401
import taremin_cloth_core as core
from taremin_cloth.replayer import ClothReplayer, count_full_frames, iter_frames


def _make_sphere_sdf(w: int, h: int, d: int, center=(0.5, 0.5, 0.5), radius=0.15) -> bytes:
    """Rg16Float 密パックのテスト用球 SDF テクスチャを生成する."""
    buf = bytearray()
    for z in range(d):
        for y in range(h):
            for x in range(w):
                px = (x + 0.5) / w - center[0]
                py = (y + 0.5) / h - center[1]
                pz = (z + 0.5) / d - center[2]
                dist = float(np.sqrt(px * px + py * py + pz * pz) - radius)
                buf += struct.pack("<e", dist)
                buf += struct.pack("<e", 1.0)
    return bytes(buf)


def _make_bone_info() -> np.ndarray:
    row = np.zeros(20, dtype=np.float32)
    row[0:3] = [0.0, 0.0, 0.0]
    row[4:7] = [1.0, 1.0, 1.0]
    row[8:11] = [1.0, 1.0, 1.0]
    row[12:15] = [0.0, 0.0, 0.0]
    row[16:20] = [0.25, 0.005, 0.0, 0.0]
    return row.reshape(1, 20)


def _translate_mat(dx: float, dy: float = 0.0, dz: float = 0.0):
    w = np.eye(4, dtype=np.float32)
    w[0, 3] = dx
    w[1, 3] = dy
    w[2, 3] = dz
    w_batch = w.reshape(1, 4, 4)
    iw_batch = np.linalg.inv(w.astype(np.float64)).astype(np.float32).reshape(1, 4, 4)
    return w_batch, iw_batch


def _make_two_sheets():
    """縫い合わせ可能な 2 枚の 3x3 パッチメッシュを作成する (穏やかな配置・非スナップ構成)."""
    dx = 0.1
    pos = []
    # Patch A: z = 1.0, x in [0.0, 0.2]
    for y in range(3):
        for x in range(3):
            pos.append([x * dx, y * dx, 1.0])
    # Patch B: z = 1.0, x in [0.25, 0.45]
    for y in range(3):
        for x in range(3):
            pos.append([0.25 + x * dx, y * dx, 1.0])

    edges = []
    faces = []
    for offset in (0, 9):
        for y in range(3):
            for x in range(3):
                i = offset + y * 3 + x
                if x + 1 < 3:
                    edges.append([i, i + 1])
                if y + 1 < 3:
                    edges.append([i, i + 3])
                if x + 1 < 3 and y + 1 < 3:
                    faces.append([i, i + 1, i + 4])
                    faces.append([i, i + 4, i + 3])

    sewing = np.array([[2, 9], [5, 12], [8, 15]], dtype=np.uint32)
    inv_masses = np.ones(len(pos), dtype=np.float32)
    layer_ids = np.array([0] * 9 + [1] * 9, dtype=np.uint32)
    thicknesses = np.full(len(pos), 0.006, dtype=np.float32)
    return (
        np.array(pos, dtype=np.float32),
        np.array(edges, dtype=np.uint32),
        np.array(faces, dtype=np.uint32),
        inv_masses,
        sewing,
        layer_ids,
        thicknesses,
    )


class TestReplayRoundTripAllFeatures(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="taremin_v4_roundtrip_")

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_all_features_combined_roundtrip_full_mid_and_slice(self):
        """異方性・コライダーオプション・混在属性メッシュ・ピン・弾性・質量・縫合・シワ・動的SDF・スパース・非同期フォールバックの一括往復一致."""
        pos, edges, faces, inv_masses, sewing, layer_ids, thicknesses = _make_two_sheets()
        sim = core.ClothSimulator(
            positions=pos,
            edges=edges,
            faces=faces,
            inv_masses=inv_masses,
            sewing_springs=sewing,
            layer_ids=layer_ids,
            thicknesses=thicknesses,
            thickness=0.006,
            stiffness=1200.0,
            compression_stiffness=800.0,
            shear_stiffness=500.0,
            bending_stiffness=15.0,
            sewing_shrink_speed=0.5,
            sewing_stiffness=900.0,
            enable_coarse_constraints=True,
            enable_pair_cache=True,
        )

        # 全般物理設定・オプション設定
        sim.set_stiffness_all(1200.0, 900.0, 550.0, 12.0)
        sim.set_damping_all(0.96, 0.94, 0.92, 0.90)
        sim.set_gravity(0.0, 0.0, -9.81)
        sim.set_collider_options(True, False, 0.02)
        sim.set_adaptive_substep_options(True, 2, 6)
        sim.set_sewing_priority_options(True, 0.0, 0.01, 2, 30)

        # プリミティブコライダー (球・カプセル・平面)
        sim.add_sphere_collider([0.22, 0.10, 0.55], 0.12, 0.25, 0.05)
        sim.add_capsule_collider([0.0, 0.10, 0.45], [0.45, 0.10, 0.45], 0.06, 0.30, 0.0)
        sim.add_plane_collider([0.0, 0.0, 0.20], [0.0, 0.0, 1.0], 0.35, 0.0)

        # 混在属性メッシュコライダー (三角形毎に friction/thickness/restitution/single_sided が異なる)
        mesh_tris = np.array(
            [
                [[-0.2, -0.2, 0.35], [0.8, -0.2, 0.35], [-0.2, 0.6, 0.35]],
                [[0.8, -0.2, 0.35], [0.8, 0.6, 0.35], [-0.2, 0.6, 0.35]],
            ],
            dtype=np.float32,
        )
        mesh_attrs = np.array(
            [
                [0.15, 0.005, 0.0, 1.0],
                [0.45, 0.012, 0.2, 0.0],
            ],
            dtype=np.float32,
        )
        sim.set_mesh_collider_triangles(mesh_tris, attributes=mesh_attrs)

        # 動的ピン (バッチ設定)
        sim.set_pins_batch(
            [0, 6],
            np.array([pos[0], pos[6]], dtype=np.float32),
            [1.0, 0.8],
        )

        # ドレープガイド (2D-SDF テクスチャ + パラメータ)
        rgba = bytes([128, 64, 192, 255] * (8 * 8))
        sim.set_enable_wrinkle_field(True)
        sim.set_wrinkle_field_texture_2d(8, 8, rgba, -0.5, 0.5, 0.0, 0.6)
        sim.set_wrinkle_field_params(
            origin=[0.2, 0.1, 0.9],
            axis=[0.0, 0.0, 1.0],
            normal=[1.0, 0.0, 0.0],
            binormal=[0.0, 1.0, 0.0],
            influence_radius=0.25,
            bone_radius=0.05,
            stiffness=0.4,
            blend_weight=0.6,
        )

        # 動的ボーン SDF セットアップ
        bone_infos = _make_bone_info()
        rest_verts = np.array(
            [
                [0.15, 0.05, 0.60],
                [0.35, 0.05, 0.60],
                [0.25, 0.20, 0.60],
                [0.25, 0.10, 0.72],
            ],
            dtype=np.float32,
        )
        bone_indices = np.zeros((4, 4), dtype=np.uint32)
        bone_weights = np.array([[1.0, 0.0, 0.0, 0.0]] * 4, dtype=np.float32)
        tri_sources = np.array(
            [[0, 1, 2, 0], [0, 1, 3, 0], [1, 2, 3, 0], [2, 0, 3, 0]],
            dtype=np.uint32,
        )
        tri_weights = np.ones((4, 3), dtype=np.float32) / 3.0
        bind_inv = np.eye(4, dtype=np.float32).reshape(1, 4, 4)
        sim.setup_dynamic_bone_sdf(
            16, 16, 16, 16,
            bone_infos,
            rest_verts,
            bone_indices,
            bone_weights,
            tri_sources,
            tri_weights,
            bind_inv,
            update_interval=1,
        )

        # スパース録画開始 (F0, F3, F6, F9 がフル; 間はスタブ)
        sim.set_debug_recording_options(
            full_stride=3,
            ring_size=1,
            lookahead=0,
            enable_triggers=False,
        )
        sim.start_debug_recording("AllFeaturesRoundTrip", max_frames=30)

        out_buf = np.zeros(len(pos) * 3, dtype=np.float32)
        w0, iw0 = _translate_mat(0.0)
        sim.update_bone_transforms(w0, iw0, np.array([0], dtype=np.uint32))

        for fi in range(10):
            sim.get_positions(out_buf)
            coords = out_buf.reshape((-1, 3)).copy()
            if fi in (0, 6):
                sim.update_sewing_priority(np.ascontiguousarray(coords))
            if fi == 1:
                # ピン移動 + step_async (録画時同期フォールバック + fetch_positions 契約確認)
                sim.set_pin(0, [0.01, 0.0, 1.02], 1.0)
                sim.step_async(1.0 / 60.0, 2)
                self.assertTrue(sim.fetch_positions(out_buf))
                sync_buf = np.zeros_like(out_buf)
                sim.get_positions(sync_buf)
                np.testing.assert_allclose(out_buf, sync_buf, rtol=0.0, atol=1e-6)
                self.assertFalse(sim.fetch_positions(out_buf))
                continue
            if fi == 2:
                # 辺スケール & 辺別剛性倍率変更
                sim.set_edge_rest_length_scales(
                    np.array([0, 1], dtype=np.uint32),
                    np.array([0.97, 0.97], dtype=np.float32),
                )
                sim.set_edge_stiffness_multipliers(
                    np.array([0, 2], dtype=np.uint32),
                    np.array([2.5, 0.5], dtype=np.float32),
                )
            if fi == 3:
                # ピン解除 + 頂点別動的 inv_mass + ボーン移動
                sim.release_pin(0)
                sim.set_vertex_inv_masses(
                    np.array([2], dtype=np.uint32),
                    np.array([0.5], dtype=np.float32),
                )
                w3, iw3 = _translate_mat(0.02)
                sim.update_bone_transforms(w3, iw3, np.array([0], dtype=np.uint32))
            if fi == 4:
                # 途中パラメータ変更 + コライダーオプション変更
                sim.set_gravity(0.0, 0.3, -6.5)
                sim.set_stiffness_all(1400.0, 950.0, 600.0, 18.0)
                sim.set_collider_options(False, True, 0.03)
            if fi == 5:
                # 外部変位通知 + シワパラメータ更新 + step_buffered (録画時同期フォールバック)
                sim.note_external_displacement(0.012)
                sim.set_wrinkle_field_params(
                    origin=[0.22, 0.12, 0.88],
                    axis=[0.0, 0.0, 1.0],
                    normal=[1.0, 0.0, 0.0],
                    binormal=[0.0, 1.0, 0.0],
                    influence_radius=0.30,
                    bone_radius=0.06,
                    stiffness=0.55,
                    blend_weight=0.7,
                )
                buf_cnt = sim.step_buffered(1.0 / 60.0, 2)
                self.assertEqual(buf_cnt, 1)
                self.assertEqual(sim.fetch_buffered_positions(out_buf), 1)
                sync_buf = np.zeros_like(out_buf)
                sim.get_positions(sync_buf)
                np.testing.assert_allclose(out_buf, sync_buf, rtol=0.0, atol=1e-6)
                continue
            if fi == 6:
                w6, iw6 = _translate_mat(0.04)
                sim.update_bone_transforms(w6, iw6, np.array([0], dtype=np.uint32))
            if fi == 7:
                sim.set_pin(6, [0.0, 0.2, 0.98], 1.0)
            if fi == 9:
                w9, iw9 = _translate_mat(0.06)
                sim.update_bone_transforms(w9, iw9, np.array([0], dtype=np.uint32))

            sim.note_external_displacement(0.004)
            sim.step(1.0 / 60.0, 2)

        sim.get_positions(out_buf)
        orig_final_pos = out_buf.reshape((-1, 3)).copy()
        orig_edge0_len = sim.get_edge_rest_length(0)
        orig_config_hash = sim.config_hash() if hasattr(sim, "config_hash") else sim.get_config_hash()

        log_path = os.path.join(self.temp_dir, "all_features_v4.jsonl.gz")
        sim.save_debug_recording(log_path)
        sim.stop_debug_recording()

        total, full = count_full_frames(log_path)
        self.assertEqual(total, 10)
        self.assertEqual(full, 4)  # F0, F3, F6, F9

        # (a) 動的 BONE_SDF ログに 3D テクスチャが毎フレーム出力されていないこと
        rp_full = ClothReplayer(log_path)
        self.assertIsNone(rp_full.header["initial_checkpoint"].get("bone_sdf_asset"))
        for f in rp_full.get_ordered_frames():
            cp = f.get("checkpoint")
            if cp is not None:
                self.assertIsNone(cp.get("bone_sdf_asset"))
        self.assertFalse(
            any(p.get("kind") == "bone_sdf_texture" for p in rp_full.assets.values()),
            "動的ボーンSDFログに bone_sdf_texture アセットが出力されてはいけません",
        )

        # (b) initial_checkpoint からの全区間再生一致 (max_diff <= 1e-5)
        res_full = rp_full.replay_range(None, 9, compare=True)
        self.assertEqual(len(res_full), 10)
        for r in res_full:
            if r["compared"]:
                self.assertLessEqual(
                    r["max_diff"], 1e-5, f"Full replay diff at F{r['frame_index']}: {r['max_diff']}"
                )
        replay_final_pos = np.asarray(rp_full.session.get_positions(), dtype=np.float32).reshape((-1, 3))
        np.testing.assert_allclose(replay_final_pos, orig_final_pos, rtol=0.0, atol=1e-5)
        self.assertAlmostEqual(rp_full.sim.get_edge_rest_length(0), orig_edge0_len, places=5)
        self.assertEqual(rp_full.session.get_config_hash(), orig_config_hash)

        # (b) 途中フルチェックポイント F3 からの途中再生一致 (max_diff <= 1e-5)
        rp_mid = ClothReplayer(log_path)
        res_mid = rp_mid.replay_range(3, 9, compare=True)
        self.assertEqual(len(res_mid), 6)  # F4..F9
        for r in res_mid:
            if r["compared"]:
                self.assertLessEqual(
                    r["max_diff"], 1e-5, f"Mid replay diff at F{r['frame_index']}: {r['max_diff']}"
                )

        # (c) スパース区間 (スタブ F4) を起点に slice_debug_log したログの再生一致 (max_diff <= 1e-5)
        sliced_path = os.path.join(self.temp_dir, "sliced_from_stub.jsonl.gz")
        sliced_count = core.slice_debug_log(log_path, 4, 9, sliced_path)
        self.assertEqual(sliced_count, 6)  # F4..F9
        sliced_frames = list(iter_frames(sliced_path))
        self.assertEqual([f["frame_index"] for f in sliced_frames], [4, 5, 6, 7, 8, 9])

        rp_slice = ClothReplayer(sliced_path)
        res_slice = rp_slice.replay_range(None, 9, compare=True)
        self.assertEqual(len(res_slice), 6)
        compared_slice = [r for r in res_slice if r["compared"]]
        self.assertTrue(len(compared_slice) >= 2)  # F6, F9
        for r in compared_slice:
            self.assertLessEqual(
                r["max_diff"], 1e-5, f"Slice replay diff at F{r['frame_index']}: {r['max_diff']}"
            )

    def test_static_bone_sdf_collider_options_and_pin_lifecycle_roundtrip(self):
        """静的 Bone SDF + コライダー属性切替 + ピン全操作 + スパース記録の往復一致."""
        pos, edges, faces, inv_masses, sewing, layer_ids, thicknesses = _make_two_sheets()
        sim = core.ClothSimulator(
            positions=pos,
            edges=edges,
            faces=faces,
            inv_masses=inv_masses,
            sewing_springs=sewing,
            layer_ids=layer_ids,
            thicknesses=thicknesses,
        )
        sim.set_gravity(0.0, 0.0, -9.81)
        sim.set_collider_options(True, True, 0.015)

        tex = _make_sphere_sdf(10, 12, 14)
        infos = _make_bone_info()
        sim.set_bone_sdf_colliders(10, 12, 14, tex, infos)
        w0, iw0 = _translate_mat(0.0)
        sim.update_bone_transforms(w0, iw0)
        sim.set_pin(0, pos[0].tolist(), 1.0)
        sim.set_pin(8, pos[8].tolist(), 1.0)

        sim.set_debug_recording_options(full_stride=2, ring_size=0, lookahead=0, enable_triggers=False)
        sim.start_debug_recording("StaticBoneRoundTrip", max_frames=20)
        for fi in range(5):
            if fi == 1:
                sim.release_pins_batch([8])
                w1, iw1 = _translate_mat(0.03)
                sim.update_bone_transforms(w1, iw1)
            elif fi == 3:
                sim.clear_pins()
                sim.set_collider_options(False, False, 0.0)
            sim.step(1.0 / 60.0, 2)

        log_path = os.path.join(self.temp_dir, "static_bone_v4.jsonl.gz")
        sim.save_debug_recording(log_path)
        sim.stop_debug_recording()

        rp = ClothReplayer(log_path)
        res_full = rp.replay_range(None, 4, compare=True)
        for r in res_full:
            if r["compared"]:
                self.assertLessEqual(r["max_diff"], 1e-5, f"F{r['frame_index']}")

        sliced_path = os.path.join(self.temp_dir, "static_slice.jsonl.gz")
        core.slice_debug_log(log_path, 1, 4, sliced_path)
        rp_slice = ClothReplayer(sliced_path)
        for r in rp_slice.replay_range(None, 4, compare=True):
            if r["compared"]:
                self.assertLessEqual(r["max_diff"], 1e-5, f"Slice F{r['frame_index']}")

    def test_apply_frame_inputs_preserves_mixed_mesh_collider_groups(self):
        """apply_frame_inputs が混在属性2グループ以上のメッシュコライダーを上書き消去しないこと."""
        pos = np.array(
            [[0.0, 0.0, 0.5], [1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [1.0, 1.0, 0.5]],
            dtype=np.float32,
        )
        edges = np.array([[0, 1], [1, 3], [3, 2], [2, 0], [0, 3]], dtype=np.uint32)
        faces = np.array([[0, 1, 3], [0, 3, 2]], dtype=np.uint32)
        inv = np.ones(4, dtype=np.float32)

        sim = core.ClothSimulator(pos, edges, faces, inv)
        sim.set_gravity(0.0, 0.0, -9.81)
        # 左側三角形(摩擦0.1, 厚み0.02, single_sided=1) と 右側三角形(摩擦0.8, 厚み0.04, single_sided=0)
        mesh_tris = np.array(
            [
                [[-0.5, -0.5, 0.45], [0.5, -0.5, 0.45], [-0.5, 1.5, 0.45]],
                [[0.5, -0.5, 0.45], [1.5, -0.5, 0.45], [0.5, 1.5, 0.45]],
            ],
            dtype=np.float32,
        )
        mesh_attrs = np.array(
            [
                [0.1, 0.02, 0.0, 1.0],
                [0.8, 0.04, 0.1, 0.0],
            ],
            dtype=np.float32,
        )
        sim.set_mesh_collider_triangles(mesh_tris, attributes=mesh_attrs)
        sim.start_debug_recording("MixedMeshApply", max_frames=5)
        sim.step(1.0 / 60.0, 4)
        log_path = os.path.join(self.temp_dir, "mixed_mesh.jsonl.gz")
        sim.save_debug_recording(log_path)
        sim.stop_debug_recording()

        orig_pos = np.zeros(4 * 3, dtype=np.float32)
        sim.get_positions(orig_pos)

        rp = ClothReplayer(log_path)
        f0 = rp.get_ordered_frames()[0]
        custom_sim = rp.create_simulator(pos)
        rp.apply_frame_inputs(f0)
        custom_sim.step(1.0 / 60.0, 4)
        custom_pos = np.zeros(4 * 3, dtype=np.float32)
        custom_sim.get_positions(custom_pos)
        np.testing.assert_allclose(custom_pos, orig_pos, rtol=0.0, atol=1e-5)

    def test_reset_restores_dynamic_state_inv_masses(self):
        """reset() 後に set_vertex_inv_masses で変更した質量が dynamic_state.inv_masses でも初期値に戻ること."""
        pos = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0]], dtype=np.float32)
        edges = np.array([[0, 1]], dtype=np.uint32)
        inv = np.array([0.0, 1.0], dtype=np.float32)
        sim = core.ClothSimulator(pos, edges, inv_masses=inv)
        sim.start_debug_recording("ResetInvMass", max_frames=10)
        sim.set_vertex_inv_masses(np.array([1], dtype=np.uint32), np.array([3.5], dtype=np.float32))
        sim.step(1.0 / 60.0, 2)
        sim.reset()
        sim.step(1.0 / 60.0, 2)

        log_path = os.path.join(self.temp_dir, "reset_inv.jsonl.gz")
        sim.save_debug_recording(log_path)
        sim.stop_debug_recording()

        frames = list(iter_frames(log_path))
        self.assertAlmostEqual(frames[0]["checkpoint"]["dynamic_state"]["inv_masses"][1], 3.5, places=5)
        self.assertAlmostEqual(frames[1]["checkpoint"]["dynamic_state"]["inv_masses"][1], 1.0, places=5)

        rp = ClothReplayer(log_path)
        for r in rp.replay_range(None, 1, compare=True):
            self.assertLessEqual(r["max_diff"], 1e-5)


if __name__ == "__main__":
    unittest.main()
