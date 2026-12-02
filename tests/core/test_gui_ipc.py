# parallel: gpu
"""
Taremin Cloth GUI IPC通信プロトコル自動テスト
ヘッドレスサーバーを起動し、Python クライアントから接続して
初期化、ステップ進行、ノンブロッキングフレーム取得、ポーズ適用の通信シーケンスを自動検証する。
"""

import os
import socket
import subprocess
import time
import unittest
import numpy as np

# プロジェクトルートをインポートパスに追加
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
addon_root = os.path.dirname(os.path.dirname(current_dir))
python_pkg_dir = os.path.join(addon_root, "python")
if python_pkg_dir not in sys.path:
    sys.path.insert(0, python_pkg_dir)
if addon_root not in sys.path:
    sys.path.insert(0, addon_root)

from tests import is_slow_gpu_env
from taremin_cloth.engine.gui_client import ClothGuiClient


class TestGuiIpc(unittest.TestCase):
    SERVER_PORT = 0
    server_process = None
    _SLOW_GPU = False
    _TIMEOUT_SCALE = 1.0
    _CONNECT_TIMEOUT = 2.0
    _COORDS_TIMEOUT = 3.0
    _RECV_TIMEOUT = 60.0
    _STEP_TIMEOUT = 10.0

    def _make_client(self) -> ClothGuiClient:
        return ClothGuiClient("127.0.0.1", self.SERVER_PORT, timeout_scale=self._TIMEOUT_SCALE)

    @staticmethod
    def _find_free_port() -> int:
        """ループバック上で利用可能な空きTCPポートを動的取得する"""
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])

    @classmethod
    def setUpClass(cls):
        slow_gpu = is_slow_gpu_env()
        cls._SLOW_GPU = slow_gpu
        cls._TIMEOUT_SCALE = 6.0 if slow_gpu else 1.0
        cls._CONNECT_TIMEOUT = 5.0 if slow_gpu else 2.0
        cls._RECV_TIMEOUT = 180.0 if slow_gpu else 60.0
        cls._STEP_TIMEOUT = 15.0 if slow_gpu else 10.0
        # Standalone GUI バイナリのパスを解決 (配布レイアウト bin/ → 開発レイアウト target/)
        import sys
        exe_suffix = ".exe" if sys.platform == "win32" else ""
        exe_names = [f"taremin_cloth_gui{exe_suffix}", "taremin_cloth_gui.exe", "taremin_cloth_gui"]
        search_dirs = [
            os.path.join(addon_root, "bin"),
            os.path.join(addon_root, "target", "release"),
            os.path.join(addon_root, "target", "debug"),
        ]
        target_dir = os.path.join(addon_root, "target")
        if os.path.isdir(target_dir):
            for child in sorted(os.listdir(target_dir)):
                search_dirs.append(os.path.join(target_dir, child, "release"))
        exe_path = None
        for d in search_dirs:
            for name in exe_names:
                candidate = os.path.join(d, name)
                if os.path.isfile(candidate):
                    exe_path = candidate
                    break
            if exe_path:
                break

        if not exe_path:
            raise unittest.SkipTest(
                "taremin_cloth_gui binary not found (cargo build --release -p cloth_gui)"
            )

        cls.SERVER_PORT = cls._find_free_port()

        # ヘッドレスモードでサーバーを起動（InitScene 後の意図しない背景ステップ暴走を防ぐため --paused を付与）
        cls.server_process = subprocess.Popen(
            [exe_path, "--port", str(cls.SERVER_PORT), "--headless", "--paused"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        # ソケット接続可能になるまでポーリング待機（ソフトウェアGPU時は余裕を持たせる）
        startup_timeout = 15.0 if slow_gpu else 3.0
        deadline = time.monotonic() + startup_timeout
        while time.monotonic() < deadline:
            if cls.server_process.poll() is not None:
                raise RuntimeError(
                    f"taremin_cloth_gui が起動途中で終了しました (exit={cls.server_process.returncode})"
                )
            try:
                with socket.create_connection(("127.0.0.1", cls.SERVER_PORT), timeout=0.1):
                    break
            except OSError:
                time.sleep(0.05)

    @classmethod
    def tearDownClass(cls):
        if cls.server_process and cls.server_process.poll() is None:
            cls.server_process.terminate()
            try:
                cls.server_process.wait(timeout=2.0)
            except Exception:
                cls.server_process.kill()

    def test_01_connect_and_disconnect(self):
        """接続と切断の基本テスト"""
        client = self._make_client()
        self.assertTrue(client.connect(timeout=self._CONNECT_TIMEOUT))
        self.assertTrue(client.is_connected)
        client.disconnect()
        self.assertFalse(client.is_connected)

    def test_02_init_scene_and_step(self):
        """メッシュ送信、ステップ実行、座標取得の統合テスト"""
        client = self._make_client()
        self.assertTrue(client.connect(timeout=self._CONNECT_TIMEOUT))
        try:
            # 4頂点・2三角形の正方形メッシュ
            positions = [
                [-0.5, -0.5, 1.0],
                [ 0.5, -0.5, 1.0],
                [ 0.5,  0.5, 1.0],
                [-0.5,  0.5, 1.0],
            ]
            faces = [
                [0, 1, 2],
                [0, 2, 3],
            ]
            edges = [
                [0, 1], [1, 2], [2, 3], [3, 0], [0, 2],
            ]
            inv_masses = [0.0, 1.0, 1.0, 1.0] # 頂点0を固定ピン

            data = {
                "type": "InitScene",
                "data": {
                    "object_name": "TestCloth",
                    "positions": positions,
                    "faces": faces,
                    "edges": edges,
                    "sewing_springs": None,
                    "inv_masses": inv_masses,
                    "layer_id": 0,
                    "thickness": 0.01,
                    "stiffness": 100.0,
                    "compression_stiffness": 100.0,
                    "shear_stiffness": 50.0,
                    "bending_stiffness": 1.0,
                    "sewing_shrink_speed": 0.5,
                    "workgroup_size": 32,
                    "solver_mode": 0,
                }
            }

            self.assertTrue(client._send_packet(data))
            resp = client._recv_packet(timeout=self._RECV_TIMEOUT)
            self.assertIsNotNone(resp)
            self.assertEqual(resp.get("type"), "Ack", msg=f"unexpected resp={resp}")

            # 1ステップ実行要求
            ok = client.step(dt=1.0 / 60.0, substeps=10, solver_iterations=2, timeout=self._STEP_TIMEOUT)
            print("step ok:", ok)
            self.assertTrue(ok)
            time.sleep(0.05)

            # 最新座標の取得
            client._send_packet({"type": "GetLatestCoords"})
            raw_resp = client._recv_packet(timeout=self._COORDS_TIMEOUT * self._TIMEOUT_SCALE)
            print("RAW RESP:", raw_resp)
            if raw_resp and raw_resp.get("type") == "Coords":
                data = raw_resp.get("data", {})
                print("COORDS DATA positions len:", len(data.get("positions", [])))

            res = client.get_latest_coords(timeout=self._COORDS_TIMEOUT)
            print("get_latest_coords res:", res is not None)
            if res is None:
                time.sleep(0.1)
                self.server_process.terminate()
                out, err = self.server_process.communicate(timeout=2.0)
                print("SERVER STDOUT:\n", out.decode('utf-8', errors='ignore'))
                print("SERVER STDERR:\n", err.decode('utf-8', errors='ignore'))
            self.assertIsNotNone(res)
            seq, coords, fps, ms = res
            self.assertGreater(seq, 0)
            self.assertEqual(len(coords), 12) # 4頂点 * 3

            # 頂点0は固定ピンなので初期位置 (-0.5, -0.5, 1.0) のままであること
            np.testing.assert_allclose(coords[0:3], [-0.5, -0.5, 1.0], atol=1e-3)

            # 頂点1〜3は重力(-Z)で落下していること (z < 1.0)
            self.assertLess(coords[5], 1.0) # 頂点1のZ
            self.assertLess(coords[8], 1.0) # 頂点2のZ

            # ポーズ適用要求
            applied = client.apply_pose()
            self.assertIsNotNone(applied)
            self.assertEqual(len(applied), 12)
        finally:
            client.disconnect()

    def test_03_collider_transfer_and_collision(self):
        """コライダー（球コライダー）を転送し、布が球の上で衝突停止することの検証"""
        client = self._make_client()
        self.assertTrue(client.connect(timeout=self._CONNECT_TIMEOUT))
        try:
            # (0, 0, 0.8) に自由落下頂点を配置
            positions = [[0.0, 0.0, 0.8]]
            faces = []
            edges = []
            inv_masses = [1.0]

            # (0, 0, 0) に半径 0.5 の球コライダーを配置
            colliders = [
                {
                    "collider_type": 0,
                    "friction": 0.5,
                    "restitution": 0.0,
                    "point_a": [0.0, 0.0, 0.0],
                    "radius": 0.5,
                    "point_b": [0.0, 0.0, 0.0],
                }
            ]

            data = {
                "type": "InitScene",
                "data": {
                    "object_name": "ColliderTestCloth",
                    "positions": positions,
                    "faces": faces,
                    "edges": edges,
                    "sewing_springs": None,
                    "inv_masses": inv_masses,
                    "layer_id": 0,
                    "thickness": 0.01,
                    "stiffness": 100.0,
                    "compression_stiffness": 100.0,
                    "shear_stiffness": 50.0,
                    "bending_stiffness": 1.0,
                    "sewing_shrink_speed": 0.5,
                    "workgroup_size": 32,
                    "solver_mode": 0,
                    "colliders": colliders,
                    "mesh_triangles": [],
                }
            }

            self.assertTrue(client._send_packet(data))
            resp = client._recv_packet(timeout=self._RECV_TIMEOUT)
            self.assertIsNotNone(resp)
            self.assertEqual(resp.get("type"), "Ack", msg=f"unexpected resp={resp}")

            # 30ステップ（約0.5秒分）シミュレーションを進める
            for _ in range(30):
                self.assertTrue(client.step(dt=1.0 / 60.0, substeps=10, solver_iterations=2, timeout=self._STEP_TIMEOUT))

            res = client.get_latest_coords(timeout=self._COORDS_TIMEOUT)
            self.assertIsNotNone(res)
            seq, coords, fps, ms = res
            self.assertEqual(len(coords), 3)

            # 球の半径は 0.5、布の厚みは 0.01 なので、衝突によって z >= 0.49 で留まっていること！
            # もしコライダーが無視されていれば、0.5秒の自由落下で z < 0.0 またはマイナスになっている。
            z_pos = coords[2]
            print(f"Collider collision final z position: {z_pos:.4f} (expected >= 0.49)")
            self.assertGreaterEqual(z_pos, 0.49)
            self.assertLessEqual(z_pos, 0.60)
        finally:
            client.disconnect()

    def test_04_full_parameters_and_self_collision(self):
        """全物理パラメータ（剛性4種・減衰4種・重力）およびCoupled XPBD自己衝突・伸縮グループの初期化テスト"""
        client = self._make_client()
        self.assertTrue(client.connect(timeout=self._CONNECT_TIMEOUT))
        try:
            positions = [
                [-0.2, -0.2, 1.0],
                [ 0.2, -0.2, 1.0],
                [ 0.2,  0.2, 1.0],
                [-0.2,  0.2, 1.0],
            ]
            faces = [[0, 1, 2], [0, 2, 3]]
            edges = [[0, 1], [1, 2], [2, 3], [3, 0], [0, 2]]
            inv_masses = [0.0, 1.0, 1.0, 1.0]

            data = {
                "type": "InitScene",
                "data": {
                    "object_name": "FullParamsCloth",
                    "positions": positions,
                    "faces": faces,
                    "edges": edges,
                    "sewing_springs": None,
                    "inv_masses": inv_masses,
                    "layer_id": 1,
                    "thickness": 0.02,
                    "stiffness": 150.0,
                    "compression_stiffness": 80.0,
                    "shear_stiffness": 40.0,
                    "bending_stiffness": 5.0,
                    "air_damping": 0.05,
                    "tension_damping": 0.1,
                    "compression_damping": 0.1,
                    "shear_damping": 0.05,
                    "bending_damping": 0.02,
                    "gravity": [0.0, 0.0, -9.81],
                    "sewing_shrink_speed": 0.5,
                    "workgroup_size": 32,
                    "solver_mode": 0,
                    "solver_iterations": 15,
                    "substeps": 20,
                    "self_collision": {
                        "enabled": True,
                        "coupled_mode": 3, # FULL_COUPLED
                        "post_relaxation_iters": 3,
                        "relief_factor": 0.3,
                        "max_displacement_ratio": 0.2,
                        "exclude_neighbors": True,
                        "enable_normal_untangling": True,
                        "enable_edge_collision": True,
                        "edge_margin_scale": 1.2,
                        "edge_margin_offset": 0.001,
                    },
                    "elastic_bands": {
                        "edge_indices": [0, 1],
                        "scales": [0.8, 0.8],
                    },
                    "colliders": [],
                    "mesh_triangles": [],
                    "voxels": [[0.0, 0.0, 0.5, 0.05, 1.0, 0.0, 0.0]],
                    "extra_lines": [[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0]],
                }
            }

            self.assertTrue(client._send_packet(data))
            resp = client._recv_packet(timeout=self._RECV_TIMEOUT)
            self.assertIsNotNone(resp)
            self.assertEqual(resp.get("type"), "Ack", msg=f"unexpected resp={resp}")

            # ステップ進行テスト（低速ソフトウェアGPUでは反復を抑えつつ全パスを検証）
            step_count, step_substeps, step_iters = (3, 4, 4) if self._SLOW_GPU else (10, 10, 10)
            for _ in range(step_count):
                self.assertTrue(
                    client.step(
                        dt=1.0 / 60.0,
                        substeps=step_substeps,
                        solver_iterations=step_iters,
                        timeout=self._STEP_TIMEOUT,
                    )
                )

            res = client.get_latest_coords(timeout=self._COORDS_TIMEOUT)
            self.assertIsNotNone(res)
            seq, coords, fps, ms = res
            self.assertEqual(len(coords), 12)
            # 固定ピン（頂点0）が固定されていること
            np.testing.assert_allclose(coords[0:3], [-0.2, -0.2, 1.0], atol=1e-3)
        finally:
            client.disconnect()

    def test_05_bone_sdf_transfer_and_collision(self):
        """BONE_SDF（3Dテクスチャ・Base64転送）と布の衝突判定テスト"""
        import base64
        client = self._make_client()
        self.assertTrue(client.connect(timeout=self._CONNECT_TIMEOUT))
        try:
            # 16x16x16 の球状SDFボリューム（半径0.4、中心[0, 0, 0]、Rg16Float形式）
            res = 16
            xs = np.linspace(-0.5, 0.5, res, dtype=np.float32)
            ys = np.linspace(-0.5, 0.5, res, dtype=np.float32)
            zs = np.linspace(-0.5, 0.5, res, dtype=np.float32)
            grid_x, grid_y, grid_z = np.meshgrid(xs, ys, zs, indexing='ij')
            dist = np.sqrt(grid_x**2 + grid_y**2 + grid_z**2) - 0.4

            rg_f16 = np.zeros((res, res, res, 2), dtype=np.float16)
            rg_f16[..., 0] = dist.astype(np.float16)
            rg_f16[..., 1] = np.float16(1.0) # alpha
            sdf_b64 = base64.b64encode(rg_f16.tobytes()).decode('ascii')

            # 頂点 (0, 0, 0.7) から自由落下
            positions = [[0.0, 0.0, 0.7]]
            inv_masses = [1.0]

            # GpuBoneInfo: 20要素
            # aabb_min(4), aabb_max(4), uvw_scale(4), uvw_offset(4), params(4)
            bone_info = [
                -0.5, -0.5, -0.5, 0.0,  # aabb_min
                 0.5,  0.5,  0.5, 0.0,  # aabb_max
                 1.0,  1.0,  1.0, 0.05, # uvw_scale, blend_k
                 0.5,  0.5,  0.5, 0.0,  # uvw_offset
                 0.3,  0.02, 0.0, 0.0,  # friction=0.3, thickness=0.02, restitution=0.0, threshold=0.0
            ]

            data = {
                "type": "InitScene",
                "data": {
                    "object_name": "BoneSdfCloth",
                    "positions": positions,
                    "faces": [],
                    "edges": [],
                    "sewing_springs": None,
                    "inv_masses": inv_masses,
                    "layer_id": 0,
                    "thickness": 0.01,
                    "stiffness": 100.0,
                    "compression_stiffness": 100.0,
                    "shear_stiffness": 50.0,
                    "bending_stiffness": 1.0,
                    "gravity": [0.0, 0.0, -9.81],
                    "sewing_shrink_speed": 0.5,
                    "workgroup_size": 32,
                    "solver_mode": 0,
                    "solver_iterations": 5,
                    "substeps": 10,
                    "bone_sdf": {
                        "width": res,
                        "height": res,
                        "depth": res,
                        "texture_base64": sdf_b64,
                        "bone_infos": [bone_info],
                    },
                    "colliders": [],
                    "mesh_triangles": [],
                }
            }

            self.assertTrue(client._send_packet(data))
            resp = client._recv_packet(timeout=self._RECV_TIMEOUT)
            self.assertIsNotNone(resp)
            self.assertEqual(resp.get("type"), "Ack", msg=f"unexpected resp={resp}")

            # 30ステップ（約0.5秒）実行
            for _ in range(30):
                self.assertTrue(client.step(dt=1.0 / 60.0, substeps=10, solver_iterations=5, timeout=self._STEP_TIMEOUT))

            res = client.get_latest_coords(timeout=self._COORDS_TIMEOUT)
            self.assertIsNotNone(res)
            seq, coords, fps, ms = res
            self.assertEqual(len(coords), 3)

            # SDFの球半径は 0.40、布厚みは 0.01 なので、衝突により z >= 0.38 付近で停止すること！
            z_pos = coords[2]
            print(f"Bone SDF collision final z position: {z_pos:.4f} (expected >= 0.38)")
            self.assertGreaterEqual(z_pos, 0.38)
            self.assertLessEqual(z_pos, 0.55)
        finally:
            client.disconnect()

    def test_06_dynamic_updates(self):
        """ボーン変換行列・伸縮グループ・動的ピン・パラメータ更新のリアルタイム送信テスト"""
        client = self._make_client()
        self.assertTrue(client.connect(timeout=self._CONNECT_TIMEOUT))
        try:
            positions = [[0.0, 0.0, 1.0], [0.1, 0.0, 1.0]]
            edges = [[0, 1]]
            inv_masses = [1.0, 1.0]

            data = {
                "type": "InitScene",
                "data": {
                    "object_name": "DynamicUpdateCloth",
                    "positions": positions,
                    "faces": [],
                    "edges": edges,
                    "sewing_springs": None,
                    "inv_masses": inv_masses,
                    "layer_id": 0,
                    "thickness": 0.01,
                    "stiffness": 100.0,
                    "compression_stiffness": 100.0,
                    "shear_stiffness": 50.0,
                    "bending_stiffness": 1.0,
                    "gravity": [0.0, 0.0, -9.81],
                    "sewing_shrink_speed": 0.5,
                    "workgroup_size": 32,
                    "solver_mode": 0,
                    "colliders": [],
                    "mesh_triangles": [],
                }
            }
            self.assertTrue(client._send_packet(data))
            resp = client._recv_packet(timeout=self._RECV_TIMEOUT)
            self.assertIsNotNone(resp)
            self.assertEqual(resp.get("type"), "Ack", msg=f"unexpected resp={resp}")

            # 1. ボーン姿勢行列の動的更新
            bone_mats = [np.eye(4, dtype=np.float32).tolist()]
            self.assertTrue(client.send_update_bone_transforms(bone_mats))

            # 2. 伸縮グループスケールの動的更新
            self.assertTrue(client.send_update_elastic_scales([0], [0.75]))

            # 3. 動的ピンの更新
            self.assertTrue(client.send_update_pins([0], [[0.0, 0.0, 1.2]], [1.0]))

            # 4. パラメータのリアルタイム更新 (重力反転 +Z および自己衝突・適応サブステップ等の全項目送信)
            self.assertTrue(client.send_params(
                gravity=[0.0, 0.0, 9.81],
                air_damping=0.1,
                tension_damping=1.0,
                stiffness=200.0,
                solver_iterations=8,
                enable_self_collision=True,
                self_collision_algorithm=2,
                coupled_mode=2,
                enable_adaptive_substep=True,
                min_substeps=6,
                max_substeps=32,
            ))

            # ステップ進行後、上向き重力 (+Z) が実際にシミュレータへ反映されて自由頂点1が上昇(z > 1.0)していることを検証
            for _ in range(10):
                self.assertTrue(client.step(dt=1.0 / 60.0, substeps=10, solver_iterations=8, timeout=self._STEP_TIMEOUT))
            res = client.get_latest_coords(timeout=self._COORDS_TIMEOUT)
            self.assertIsNotNone(res)
            _, coords, _, _ = res
            self.assertGreater(
                coords[5], 1.0,
                f"SetParamsで更新した上向き重力がシミュレータに反映されていること (z={coords[5]})"
            )
        finally:
            client.disconnect()

    def test_07_numpy_types_serialization(self):
        """NumPyスカラー型（np.float32, np.int64等）やndarrayがJSONシリアライズ可能であることの検証"""
        client = self._make_client()
        self.assertTrue(client.connect(timeout=self._CONNECT_TIMEOUT))
        try:
            # numpy.float32 や numpy.int64、numpy.ndarray をそのままパケットデータに含める
            data = {
                "type": "InitScene",
                "data": {
                    "object_name": "NumpyTypeCloth",
                    "positions": np.array([[0.0, 0.0, 1.0]], dtype=np.float32),
                    "faces": [],
                    "edges": [],
                    "sewing_springs": None,
                    "inv_masses": [np.float32(1.0)],
                    "layer_id": np.int32(0),
                    "thickness": np.float32(0.01),
                    "stiffness": np.float64(100.0),
                    "compression_stiffness": np.float32(100.0),
                    "shear_stiffness": np.float32(50.0),
                    "bending_stiffness": np.float32(1.0),
                    "gravity": [np.float32(0.0), np.float32(0.0), np.float32(-9.81)],
                    "sewing_shrink_speed": np.float32(0.5),
                    "workgroup_size": np.int32(32),
                    "solver_mode": np.int32(0),
                    "colliders": [],
                    "mesh_triangles": [],
                }
            }
            # エラーなく送信され、Ackが返ってくること
            self.assertTrue(client._send_packet(data))
            resp = client._recv_packet(timeout=self._RECV_TIMEOUT)
            self.assertIsNotNone(resp)
            self.assertEqual(resp.get("type"), "Ack", msg=f"unexpected resp={resp}")
        finally:
            client.disconnect()

    def test_08_apply_pose_reads_back_latest_gpu_coords(self):
        """GetLatestCoordsを事前に呼ばなくてもApplyPoseが最新GPU座標を同期リードバックして返すこと"""
        client = self._make_client()
        self.assertTrue(client.connect(timeout=self._CONNECT_TIMEOUT))
        try:
            data = {
                "type": "InitScene",
                "data": {
                    "object_name": "ApplyPoseCloth",
                    "positions": [[0.0, 0.0, 1.0], [0.2, 0.0, 1.0]],
                    "faces": [],
                    "edges": [[0, 1]],
                    "sewing_springs": None,
                    "inv_masses": [0.0, 1.0],
                    "layer_id": 0,
                    "thickness": 0.01,
                    "stiffness": 100.0,
                    "compression_stiffness": 100.0,
                    "shear_stiffness": 50.0,
                    "bending_stiffness": 1.0,
                    "gravity": [0.0, 0.0, -9.81],
                    "sewing_shrink_speed": 0.5,
                    "workgroup_size": 32,
                    "solver_mode": 0,
                },
            }
            self.assertTrue(client._send_packet(data))
            resp = client._recv_packet(timeout=self._RECV_TIMEOUT)
            self.assertIsNotNone(resp)
            self.assertEqual(resp.get("type"), "Ack", msg=f"unexpected resp={resp}")

            # 一時停止してから手動ステップを進め、GetLatestCoords を呼ばずに即 ApplyPose
            self.assertTrue(client.pause())
            for _ in range(10):
                self.assertTrue(client.step(dt=1.0 / 60.0, substeps=10, solver_iterations=2, timeout=self._STEP_TIMEOUT))

            pose = client.apply_pose()
            self.assertIsNotNone(pose)
            self.assertEqual(len(pose), 6)
            # 頂点0 (固定) は z=1.0 付近、頂点1 (自由) は重力落下し z < 0.99 になっていること
            np.testing.assert_allclose(pose[0:3], [0.0, 0.0, 1.0], atol=1e-3)
            self.assertLess(float(pose[5]), 0.99)
        finally:
            client.disconnect()


if __name__ == "__main__":
    unittest.main()


