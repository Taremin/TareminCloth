# -*- coding: utf-8 -*-
"""BONE_SDF記録・復元 (テクスチャ+姿勢) のテスト"""

import base64
import gzip
import json
import os
import struct
import sys
import tempfile
import unittest

import numpy as np

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
python_pkg = os.path.join(project_root, "python")
if python_pkg not in sys.path:
    sys.path.insert(0, python_pkg)

import tests  # noqa: F401


def make_sphere_sdf(w, h, d, center=(0.5, 0.5, 0.5), radius=0.2):
    """Rg16Float密パック (Z->Y->X, [dist, 1.0]) の球SDFを合成する。"""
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


def make_bone_info():
    row = np.zeros(20, dtype=np.float32)
    row[0:3] = [0.0, 0.0, 0.0]      # aabb_min
    row[4:7] = [1.0, 1.0, 1.0]      # aabb_max
    row[8:11] = [1.0, 1.0, 1.0]     # uvw_scale
    row[12:15] = [0.0, 0.0, 0.0]    # uvw_offset
    row[16:20] = [0.3, 0.01, 0.0, 0.0]  # friction, thickness, restitution, blend
    return row.reshape(1, 20)


def translate_x(dx):
    m = np.eye(4, dtype=np.float32)
    m[0, 3] = dx
    return m.reshape(1, 4, 4)


class TestBoneSdfRecording(unittest.TestCase):
    # わざと256非アライン (row=40B) かつ非立方体でパディング剥離を検証
    W, H, D = 10, 12, 14

    def setUp(self):
        try:
            import taremin_cloth_core as core
            self.core = core
        except ImportError:
            try:
                from taremin_cloth import taremin_cloth_core as core
                self.core = core
            except ImportError:
                self.skipTest("taremin_cloth_core が利用できないためスキップします")
        from taremin_cloth import replayer as rp
        self.rp = rp
        self.temp_dir = tempfile.mkdtemp()
        self.tex = make_sphere_sdf(self.W, self.H, self.D)
        self.infos = make_bone_info()

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _cloth_inside(self):
        # 球中心からずらしたパッチ (SDF内部だが勾配特異点を回避)。
        # 中心ちょうどでは押し出し方向が不定となり再現比較できない。
        pos = np.array([[0.48, 0.48, 0.62], [0.52, 0.48, 0.62],
                        [0.52, 0.52, 0.62], [0.48, 0.52, 0.62]], dtype=np.float32)
        edges = np.array([[0, 1], [1, 2], [2, 3], [3, 0], [0, 2]], dtype=np.uint32)
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
        return pos, edges, faces, np.ones(4, dtype=np.float32)

    def test_metadata_roundtrip_exact(self):
        """テクスチャバイトの完全一致 (パディング剥離の検証)。"""
        pos, edges, faces, inv = self._cloth_inside()
        sim = self.core.ClothSimulator(pos, edges, faces, inv)
        sim.set_bone_sdf_colliders(self.W, self.H, self.D, self.tex, self.infos)
        eye = np.eye(4, dtype=np.float32).reshape(1, 4, 4)
        sim.update_bone_transforms(eye, eye)
        sim.start_debug_recording("Bone", max_frames=10)
        sim.step(1.0 / 60.0, 2)
        lp = os.path.join(self.temp_dir, "bone.jsonl.gz")
        sim.save_debug_recording(lp)
        sim.stop_debug_recording()

        header = self.rp.read_header(lp)
        assets = self.rp.read_assets(lp)
        asset_id = header["initial_checkpoint"].get("bone_sdf_asset")
        self.assertIsNotNone(asset_id)
        self.assertIsNone(header["initial_checkpoint"].get("dynamic_bone_sdf_asset"))
        rec = assets[asset_id]
        self.assertEqual(rec["kind"], "bone_sdf_texture")
        self.assertEqual((rec["width"], rec["height"], rec["depth"]),
                         (self.W, self.H, self.D))
        self.assertEqual(base64.b64decode(rec["rg16f_base64"]), self.tex)
        got_infos = np.array(rec["bone_infos"], dtype=np.float32)
        np.testing.assert_array_equal(got_infos, self.infos)

    def test_frame_transforms_and_replay(self):
        """毎フレーム姿勢の記録と完全再現。"""
        pos, edges, faces, inv = self._cloth_inside()
        sim = self.core.ClothSimulator(pos, edges, faces, inv)
        sim.set_gravity(0.0, 0.0, -9.81)
        sim.set_bone_sdf_colliders(self.W, self.H, self.D, self.tex, self.infos)
        sim.start_debug_recording("BoneAnim", max_frames=10)
        mirs = []
        for i in range(3):
            w = translate_x(0.05 * i)
            iw = np.linalg.inv(w.astype(np.float64)).astype(np.float32)
            mirs.append((w, iw))
            sim.update_bone_transforms(w, iw)
            sim.step(1.0 / 60.0, 2)
        lp = os.path.join(self.temp_dir, "bone_anim.jsonl.gz")
        sim.save_debug_recording(lp)
        sim.stop_debug_recording()

        frames = {f["frame_index"]: f for f in self.rp.iter_frames(lp)}
        for i in range(3):
            cp = frames[i].get("checkpoint") or {}
            bt = cp.get("bone_transforms")
            self.assertIsInstance(bt, dict, f"F{i}")
            np.testing.assert_allclose(
                np.array(bt["world"], dtype=np.float32), mirs[i][0],
                rtol=1e-6, atol=1e-7)
            np.testing.assert_allclose(
                np.array(bt["inv_world"], dtype=np.float32), mirs[i][1],
                rtol=1e-6, atol=1e-7)

        rp = self.rp.ClothReplayer(lp)
        results = rp.replay_range(start_frame_idx=0, end_frame_idx=2, compare=True)
        self.assertEqual(len(results), 2)
        for r in results:
            self.assertTrue(r["compared"])
            self.assertLess(r["max_diff"], 1e-4, f"F{r['frame_index']}")

    def test_log_without_bone(self):
        """bone_sdfなしログでは関連アセットがNoneであり、通常再生できること。"""
        pos = np.array([[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=np.float32)
        edges = np.array([[0, 1], [1, 2], [2, 3], [3, 0], [0, 2]], dtype=np.uint32)
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
        sim = self.core.ClothSimulator(pos, edges, faces)
        sim.start_debug_recording("NoBone", max_frames=5)
        sim.step(1.0 / 60.0, 2)
        lp = os.path.join(self.temp_dir, "nobone.jsonl.gz")
        sim.save_debug_recording(lp)
        sim.stop_debug_recording()

        rp = self.rp.ClothReplayer(lp)
        init_cp = rp.header["initial_checkpoint"]
        self.assertIsNone(init_cp.get("bone_sdf_asset"))
        self.assertIsNone(init_cp.get("dynamic_bone_sdf_asset"))
        results = rp.replay_range(None, 0, compare=True)
        self.assertEqual(len(results), 1)
        self.assertLess(results[0]["max_diff"], 1e-5)

    def test_dynamic_bone_sdf_recording_and_replay(self):
        """動的ボーンSDFセットアップとdirty付き更新の記録・完全再現。"""
        pos, edges, faces, inv = self._cloth_inside()
        sim = self.core.ClothSimulator(pos, edges, faces, inv)
        sim.set_gravity(0.0, 0.0, -9.81)

        # ボーンローカル座標で中心(0.5, 0.5, 0.5)付近の微小四面体コライダー
        rest_verts = np.array([
            [0.35, 0.35, 0.35],
            [0.65, 0.35, 0.35],
            [0.50, 0.65, 0.35],
            [0.50, 0.50, 0.65],
        ], dtype=np.float32)
        bone_indices = np.zeros((4, 4), dtype=np.uint32)
        bone_weights = np.array([[1.0, 0.0, 0.0, 0.0]] * 4, dtype=np.float32)
        tri_sources = np.array([
            [0, 1, 2, 0],
            [0, 1, 3, 0],
            [1, 2, 3, 0],
            [2, 0, 3, 0],
        ], dtype=np.uint32)
        tri_weights = np.ones((4, 3), dtype=np.float32) / 3.0
        bind_inv = np.eye(4, dtype=np.float32).reshape(1, 4, 4)

        sim.setup_dynamic_bone_sdf(
            16, 16, 16, 16,
            self.infos,
            rest_verts,
            bone_indices,
            bone_weights,
            tri_sources,
            tri_weights,
            bind_inv,
            update_interval=1,
        )
        sim.start_debug_recording("DynBone", max_frames=10)
        for i in range(3):
            w = translate_x(0.04 * i)
            iw = np.linalg.inv(w.astype(np.float64)).astype(np.float32)
            sim.update_bone_transforms(w, iw, np.array([0], dtype=np.uint32))
            sim.step(1.0 / 60.0, 2)
        lp = os.path.join(self.temp_dir, "dyn_bone.jsonl.gz")
        sim.save_debug_recording(lp)
        sim.stop_debug_recording()

        header = self.rp.read_header(lp)
        assets = self.rp.read_assets(lp)
        dyn_id = header["initial_checkpoint"].get("dynamic_bone_sdf_asset")
        self.assertIsNotNone(dyn_id)
        self.assertEqual(assets[dyn_id]["kind"], "dynamic_bone_sdf_setup")

        rp = self.rp.ClothReplayer(lp)
        full_results = rp.replay_range(None, 2, compare=True)
        self.assertEqual(len(full_results), 3)
        for r in full_results:
            self.assertLess(r["max_diff"], 1e-5, f"Full F{r['frame_index']}")

        mid_results = rp.replay_range(1, 2, compare=True)
        self.assertEqual(len(mid_results), 1)
        self.assertLess(mid_results[0]["max_diff"], 1e-5)


if __name__ == "__main__":
    unittest.main()
