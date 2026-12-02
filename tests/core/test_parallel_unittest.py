"""tools/parallel_unittest.py の単体・統合テスト (Blender不要)"""

import sys
import tempfile
import unittest
from pathlib import Path

from tools.parallel_unittest import (
    REPO_ROOT,
    TestUnit,
    _is_blender_required_file,
    _run_targets_via_temp_file,
    discover_test_units,
    resolve_worker_count,
    run_parallel_python_tests,
)


class TestParallelUnittestDiscovery(unittest.TestCase):
    def test_keeps_setup_class_and_ordered_classes_grouped(self):
        """setUpClass や連番テストを持つクラスはメソッド分割されずクラス単位維持になること"""
        units = discover_test_units(
            REPO_ROOT,
            pattern="test_gui_ipc.py",
            granularity="auto",
            scope="all",
        )
        targets = [u.target for u in units]
        self.assertEqual(targets, ["tests.core.test_gui_ipc.TestGuiIpc"])

    def test_splits_independent_heavy_classes_into_methods_and_sorts_gpu_reset_last(self):
        """独立クラスはメソッド分割され、set_gpu_device を呼ぶテストが末尾優先度になること"""
        demo_units = discover_test_units(
            REPO_ROOT,
            pattern="test_demo_scenes.py",
            granularity="auto",
            scope="all",
        )
        self.assertEqual(len(demo_units), 8)
        self.assertTrue(
            all(u.target.startswith("tests.physics.test_demo_scenes.TestDemoScenes.test_") for u in demo_units)
        )

        core_units = discover_test_units(
            REPO_ROOT,
            pattern="test_cloth_core.py",
            granularity="auto",
            scope="all",
        )
        self.assertEqual(len(core_units), 17)
        self.assertEqual(
            core_units[-1].target,
            "tests.core.test_cloth_core.TestClothCoreBasic.test_gpu_devices_and_backend_selection",
        )
        self.assertEqual(core_units[-1].priority, 3)

    def test_standalone_discovery_matches_unittest_discover_count(self):
        """standalone スコープが Blender 必須テストを除外し、blender スコープと合わせて unittest discover 総数と一致すること"""
        standalone_units = discover_test_units(REPO_ROOT, granularity="auto", scope="standalone")
        blender_units = discover_test_units(REPO_ROOT, granularity="auto", scope="blender")

        # standalone に Blender 必須テストが混入していないこと
        for u in standalone_units:
            self.assertFalse(u.requires_blender, f"Blender必須テストが standalone に混入: {u.file_path}")

        # standalone と blender でターゲットが重複しないこと（混在ファイルはクラス/メソッド単位で排他分離）
        standalone_targets = {u.target for u in standalone_units}
        blender_targets = {u.target for u in blender_units}
        self.assertFalse(standalone_targets & blender_targets)

        # test_i18n.py は非Blender 3クラスが standalone、Blender 3クラスが blender に振り分けられること
        standalone_i18n_classes = {
            u.target.split(".")[3]
            for u in standalone_units
            if u.target.startswith("tests.core.test_i18n.")
        }
        blender_i18n_classes = {
            u.target.split(".")[3]
            for u in blender_units
            if u.target.startswith("tests.core.test_i18n.")
        }
        self.assertEqual(
            standalone_i18n_classes,
            {
                "TestI18nDictionary",
                "TestI18nRNACoverage",
                "TestI18nDeadKeys",
            },
        )
        self.assertEqual(
            blender_i18n_classes,
            {
                "TestI18nStrictBlenderUsage",
                "TestI18nDynamicUIDraw",
                "TestI18nBlenderIntegration",
            },
        )

        loader = unittest.TestLoader()
        standalone_total = sum(loader.loadTestsFromName(u.target).countTestCases() for u in standalone_units)
        blender_non_e2e_total = sum(
            loader.loadTestsFromName(u.target).countTestCases()
            for u in blender_units
            if "e2e" not in u.file_path.parts
        )

        traditional_total = 0
        for d in ("tests/core", "tests/physics", "tests/collider", "tests/interactive", "tests/regression"):
            traditional_total += loader.discover(d, pattern="test_*.py", top_level_dir=".").countTestCases()

        self.assertEqual(standalone_total + blender_non_e2e_total, traditional_total)

    def test_blender_scope_excludes_non_blender_tests(self):
        """blender スコープは e2e と _?IS_REAL_BLENDER 依存ユニットのみを正確に抽出すること"""
        units = discover_test_units(REPO_ROOT, granularity="file", scope="blender")
        rel_paths = {u.file_path.relative_to(REPO_ROOT).as_posix() for u in units}
        targets = {u.target for u in units}

        all_units = discover_test_units(REPO_ROOT, granularity="file", scope="all")
        expected_blender_paths = {
            u.file_path.relative_to(REPO_ROOT).as_posix()
            for u in all_units
            if _is_blender_required_file(
                u.file_path, u.file_path.read_text(encoding="utf-8", errors="ignore")
            )
        }
        self.assertEqual(rel_paths, expected_blender_paths)
        self.assertIn("tests/e2e/test_simulation_e2e.py", rel_paths)
        self.assertIn("tests/interactive/test_panels.py", rel_paths)
        self.assertIn("tests/physics/test_adaptive_substep.py", rel_paths)
        self.assertIn("tests/core/test_i18n.py", rel_paths)
        self.assertIn("tests.core.test_i18n.TestI18nStrictBlenderUsage", targets)
        self.assertIn("tests.core.test_i18n.TestI18nDynamicUIDraw", targets)
        self.assertIn("tests.core.test_i18n.TestI18nBlenderIntegration", targets)
        self.assertNotIn("tests.core.test_i18n.TestI18nDictionary", targets)
        self.assertNotIn("tests/core/test_cloth_core.py", rel_paths)
        self.assertNotIn("tests/core/test_mesh_analysis.py", rel_paths)

    def test_mixed_blender_file_splits_by_class_and_method(self):
        """IS_REAL_BLENDER / _IS_REAL_BLENDER 混在ファイルが class / method 単位で分離されること"""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            pkg = tmp_root / "tests" / "mixed"
            pkg.mkdir(parents=True)
            (tmp_root / "tests" / "__init__.py").write_text("", encoding="utf-8")
            (pkg / "__init__.py").write_text("", encoding="utf-8")
            mixed_file = pkg / "test_mixed_sample.py"
            mixed_file.write_text(
                "import unittest\n"
                "IS_REAL_BLENDER = False\n"
                "_IS_REAL_BLENDER = False\n"
                "\n"
                "class TestStandaloneOnly(unittest.TestCase):\n"
                "    def test_alpha(self): pass\n"
                "\n"
                "@unittest.skipUnless(_IS_REAL_BLENDER, 'needs blender')\n"
                "class TestBlenderClass(unittest.TestCase):\n"
                "    def test_beta(self): pass\n"
                "\n"
                "class TestMixedMethods(unittest.TestCase):\n"
                "    def test_plain(self): pass\n"
                "    @unittest.skipUnless(IS_REAL_BLENDER, 'needs blender')\n"
                "    def test_blender_only(self): pass\n",
                encoding="utf-8",
            )

            for gran in ("file", "auto"):
                sa = discover_test_units(
                    tmp_root,
                    test_roots=[pkg],
                    granularity=gran,
                    scope="standalone",
                )
                bl = discover_test_units(
                    tmp_root,
                    test_roots=[pkg],
                    granularity=gran,
                    scope="blender",
                )
                sa_targets = {u.target for u in sa}
                bl_targets = {u.target for u in bl}
                self.assertFalse(sa_targets & bl_targets)
                self.assertTrue(all(not u.requires_blender for u in sa))
                self.assertTrue(all(u.requires_blender for u in bl))

                if gran == "file":
                    self.assertEqual(
                        sa_targets,
                        {
                            "tests.mixed.test_mixed_sample.TestStandaloneOnly",
                            "tests.mixed.test_mixed_sample.TestMixedMethods.test_plain",
                        },
                    )
                    self.assertEqual(
                        bl_targets,
                        {
                            "tests.mixed.test_mixed_sample.TestBlenderClass",
                            "tests.mixed.test_mixed_sample.TestMixedMethods.test_blender_only",
                        },
                    )
                else:
                    self.assertEqual(
                        sa_targets,
                        {
                            "tests.mixed.test_mixed_sample.TestStandaloneOnly.test_alpha",
                            "tests.mixed.test_mixed_sample.TestMixedMethods.test_plain",
                        },
                    )
                    self.assertEqual(
                        bl_targets,
                        {
                            "tests.mixed.test_mixed_sample.TestBlenderClass.test_beta",
                            "tests.mixed.test_mixed_sample.TestMixedMethods.test_blender_only",
                        },
                    )

    def test_keep_class_directive_does_not_leak_to_following_class(self):
        """# parallel: keep-class は対象クラス直上連続コメント/本体のみに効き、直前クラスから漏れないこと"""
        with tempfile.TemporaryDirectory() as tmp_dir:
            pkg_dir = Path(tmp_dir) / "keep_tests"
            pkg_dir.mkdir()
            (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
            (pkg_dir / "test_keep_boundary.py").write_text(
                (
                    "import unittest\n"
                    "class TestFirst(unittest.TestCase):\n"
                    "    def test_a(self):\n"
                    "        pass\n"
                    "    # parallel: keep-class\n"
                    "    def test_b(self):\n"
                    "        pass\n"
                    "\n"
                    "class TestSecond(unittest.TestCase):\n"
                    "    def test_c(self):\n"
                    "        pass\n"
                    "    def test_d(self):\n"
                    "        pass\n"
                    "\n"
                    "# parallel: keep-class\n"
                    "class TestThird(unittest.TestCase):\n"
                    "    def test_e(self):\n"
                    "        pass\n"
                    "    def test_f(self):\n"
                    "        pass\n"
                ),
                encoding="utf-8",
            )
            units = discover_test_units(
                Path(tmp_dir),
                test_roots=[pkg_dir],
                granularity="auto",
                scope="all",
            )
            targets = [u.target for u in units]
            self.assertIn("keep_tests.test_keep_boundary.TestFirst", targets)
            self.assertIn("keep_tests.test_keep_boundary.TestSecond.test_c", targets)
            self.assertIn("keep_tests.test_keep_boundary.TestSecond.test_d", targets)
            self.assertIn("keep_tests.test_keep_boundary.TestThird", targets)
            self.assertNotIn("keep_tests.test_keep_boundary.TestSecond", targets)

    def test_pattern_matching_supports_glob_and_module_names(self):
        """glob パターンやドット区切りモジュール名で正しくフィルタできること"""
        e2e_units = discover_test_units(REPO_ROOT, pattern="*_e2e.py", granularity="file", scope="all")
        e2e_names = {u.file_path.name for u in e2e_units}
        self.assertIn("test_simulation_e2e.py", e2e_names)
        self.assertIn("test_bone_sdf_e2e.py", e2e_names)

        dot_units = discover_test_units(
            REPO_ROOT,
            pattern="tests.core.test_quick_pinning",
            granularity="file",
            scope="all",
        )
        self.assertEqual([u.target for u in dot_units], ["tests.core.test_quick_pinning"])

    def test_resolve_worker_count_bounds(self):
        """ワーカー数解決がユニット数および要求値に従って適切に丸められること"""
        self.assertEqual(resolve_worker_count(requested=None, unit_count=1), 1)
        self.assertEqual(resolve_worker_count(requested=8, unit_count=3), 3)
        self.assertEqual(resolve_worker_count(requested=1, unit_count=10), 1)


class TestParallelUnittestExecution(unittest.TestCase):
    def test_parallel_pool_pass_and_temp_isolation(self):
        """2ワーカー並列実行で全件成功し、各ワーカーのTEMPディレクトリが隔離されていること"""
        with tempfile.TemporaryDirectory() as tmp_dir:
            pkg_dir = Path(tmp_dir) / "sample_tests"
            pkg_dir.mkdir()
            (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
            (pkg_dir / "test_alpha.py").write_text(
                (
                    "import os, tempfile, unittest\n"
                    "class TestAlpha(unittest.TestCase):\n"
                    "    def test_one(self):\n"
                    "        self.assertTrue(os.path.isdir(tempfile.gettempdir()))\n"
                    "    def test_two(self):\n"
                    "        self.assertEqual(os.environ['TEMP'], tempfile.gettempdir())\n"
                ),
                encoding="utf-8",
            )
            (pkg_dir / "test_beta.py").write_text(
                (
                    "import unittest\n"
                    "class TestBeta(unittest.TestCase):\n"
                    "    @unittest.skip('expected skip')\n"
                    "    def test_skip(self):\n"
                    "        pass\n"
                    "    def test_pass(self):\n"
                    "        self.assertEqual(1 + 1, 2)\n"
                ),
                encoding="utf-8",
            )

            rc = run_parallel_python_tests(
                Path(tmp_dir),
                test_roots=[pkg_dir],
                workers=2,
                granularity="method",
                scope="all",
                verbosity=0,
            )
            self.assertEqual(rc, 0)

    def test_parallel_pool_reports_failure_exit_code(self):
        """失敗テストが含まれる場合に非0の終了コードを返すこと"""
        with tempfile.TemporaryDirectory() as tmp_dir:
            pkg_dir = Path(tmp_dir) / "failing_tests"
            pkg_dir.mkdir()
            (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
            (pkg_dir / "test_fail_case.py").write_text(
                (
                    "import unittest\n"
                    "class TestFailCase(unittest.TestCase):\n"
                    "    def test_ok(self):\n"
                    "        self.assertTrue(True)\n"
                    "    def test_ng(self):\n"
                    "        self.fail('intentional failure')\n"
                ),
                encoding="utf-8",
            )

            rc = run_parallel_python_tests(
                Path(tmp_dir),
                test_roots=[pkg_dir],
                workers=2,
                granularity="method",
                scope="all",
                verbosity=0,
            )
            self.assertEqual(rc, 1)

    def test_sequential_subprocess_handles_many_targets_without_cli_overflow(self):
        """多数のターゲット(Windows CLI長上限32KB超)でも一時targets.json経由で正常実行できること"""
        with tempfile.TemporaryDirectory() as tmp_dir:
            pkg_dir = Path(tmp_dir) / "many_tests"
            pkg_dir.mkdir()
            (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
            test_file = pkg_dir / "test_many.py"
            test_file.write_text(
                (
                    "import unittest\n"
                    "class TestManyTargetCase(unittest.TestCase):\n"
                    "    def test_ok(self):\n"
                    "        self.assertTrue(True)\n"
                ),
                encoding="utf-8",
            )
            units = [
                TestUnit(
                    target="many_tests.test_many.TestManyTargetCase.test_ok",
                    file_path=test_file,
                    priority=0,
                    weight=1,
                    requires_blender=False,
                )
                for _ in range(1200)
            ]
            # 1200 件 * ~48 文字 ≒ 57KB (> Windows 32KB コマンドライン制限) でも成功すること
            rc = _run_targets_via_temp_file(
                units,
                cmd_prefix=[sys.executable],
                cwd=Path(tmp_dir),
                verbosity=0,
                pass_separator=False,
                isolate_blender_config=False,
                prefix="taremin_test_many_",
            )
            self.assertEqual(rc, 0)

    def test_bone_sdf_baker_classified_as_gpu_unit(self):
        """bake_bone_sdf 呼び出しテストが GPU ユニットとして正しく分類されること"""
        units = discover_test_units(
            REPO_ROOT,
            pattern="test_bone_sdf_baker.py",
            granularity="file",
            scope="standalone",
        )
        self.assertEqual(len(units), 1)
        self.assertTrue(units[0].uses_gpu)
        self.assertEqual(units[0].priority, 1)

    def test_uses_gpu_ignores_mock_docstring_and_cpu_core_calls(self):
        """モック文字列・docstring・純CPU関数のtaremin_cloth_core呼出はCPUレーンに分類されること"""
        with tempfile.TemporaryDirectory() as tmp_dir:
            pkg_dir = Path(tmp_dir) / "cpu_cls_tests"
            pkg_dir.mkdir()
            (pkg_dir / "__init__.py").write_text("", encoding="utf-8")

            # 1. @patch モック文字列テスト
            (pkg_dir / "test_mock_only.py").write_text(
                (
                    "import unittest\n"
                    "from unittest.mock import patch\n"
                    "class TestMock(unittest.TestCase):\n"
                    "    @patch('taremin_cloth_core.ClothSimulator')\n"
                    "    def test_m(self, mock_sim):\n"
                    "        self.assertTrue(True)\n"
                ),
                encoding="utf-8",
            )
            # 2. docstring・文字列リテラルのみのテスト
            (pkg_dir / "test_docstring_only.py").write_text(
                (
                    '"""ClothSimulator / bake_bone_sdf / replayer の表記テスト"""\n'
                    "import unittest\n"
                    "class TestDoc(unittest.TestCase):\n"
                    "    def test_d(self):\n"
                    "        s = 'ClothSimulator'\n"
                    "        self.assertEqual(s, 'ClothSimulator')\n"
                ),
                encoding="utf-8",
            )
            # 3. 純 CPU 関数のみを taremin_cloth_core から呼ぶテスト
            (pkg_dir / "test_cpu_core_only.py").write_text(
                (
                    "import unittest\n"
                    "import taremin_cloth_core\n"
                    "class TestCpuCore(unittest.TestCase):\n"
                    "    def test_c(self):\n"
                    "        self.assertTrue(hasattr(taremin_cloth_core, 'remesh_pattern'))\n"
                ),
                encoding="utf-8",
            )

            units = discover_test_units(tmp_path := Path(tmp_dir), test_roots=[pkg_dir], scope="all")
            by_name = {u.file_path.name: u for u in units}
            self.assertFalse(by_name["test_mock_only.py"].uses_gpu)
            self.assertFalse(by_name["test_docstring_only.py"].uses_gpu)
            self.assertFalse(by_name["test_cpu_core_only.py"].uses_gpu)

        # リポジトリ内の代表ファイルが意図通り分類されること
        cpu_expected = (
            "test_face_layers.py",
            "test_geometry_public_api.py",
            "test_overlay_coords.py",
            "test_parallel_unittest.py",
        )
        for fname in cpu_expected:
            u = discover_test_units(REPO_ROOT, pattern=fname, scope="all")
            self.assertTrue(len(u) >= 1)
            self.assertFalse(any(x.uses_gpu for x in u), f"{fname} が誤って GPU 判定された")

        gpu_expected = ("test_cloth_core.py", "test_bone_sdf_baker.py")
        for fname in gpu_expected:
            u = discover_test_units(REPO_ROOT, pattern=fname, scope="all")
            self.assertTrue(len(u) >= 1)
            self.assertTrue(all(x.uses_gpu for x in u), f"{fname} が GPU 判定されなかった")

    def test_software_gpu_lane_runs_gpu_units_on_single_worker_and_retires_on_device_lost(self):
        """Software GPU モードでは GPU ユニットを専任ワーカーで順次実行し、Device Lost 後は別プロセスへ交代すること"""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            pkg_dir = tmp_path / "lane_tests"
            pkg_dir.mkdir()
            (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
            log_file = tmp_path / "pids.log"

            # GPU ユニット群 (1・2件目は同一ワーカー PID で実行され、Device Lost 後は別 PID へ交代)
            (pkg_dir / "test_gpu_sim.py").write_text(
                (
                    "import os, unittest\n"
                    "if False:\n"
                    "    from taremin_cloth_core import ClothSimulator  # noqa: F401\n"
                    f"LOG_PATH = {str(log_file)!r}\n"
                    "class TestGpuFirst(unittest.TestCase):\n"
                    "    def test_first(self):\n"
                    "        with open(LOG_PATH, 'a', encoding='utf-8') as f:\n"
                    "            f.write(f'gpu_1:{os.getpid()}\\n')\n"
                    "        self.assertTrue(True)\n"
                    "class TestGpuLost(unittest.TestCase):\n"
                    "    def test_lost(self):\n"
                    "        with open(LOG_PATH, 'a', encoding='utf-8') as f:\n"
                    "            f.write(f'gpu_lost:{os.getpid()}\\n')\n"
                    "        self.fail('Parent device is lost')\n"
                    "class TestGpuRecover(unittest.TestCase):\n"
                    "    def test_ok(self):\n"
                    "        with open(LOG_PATH, 'a', encoding='utf-8') as f:\n"
                    "            f.write(f'gpu_ok:{os.getpid()}\\n')\n"
                    "        self.assertTrue(True)\n"
                ),
                encoding="utf-8",
            )
            (pkg_dir / "test_cpu_work.py").write_text(
                (
                    "import os, unittest\n"
                    f"LOG_PATH = {str(log_file)!r}\n"
                    "class TestCpuLane(unittest.TestCase):\n"
                    "    def test_cpu(self):\n"
                    "        with open(LOG_PATH, 'a', encoding='utf-8') as f:\n"
                    "            f.write(f'cpu:{os.getpid()}\\n')\n"
                    "        self.assertTrue(True)\n"
                ),
                encoding="utf-8",
            )

            rc = run_parallel_python_tests(
                tmp_path,
                test_roots=[pkg_dir],
                workers=2,
                granularity="method",
                scope="all",
                verbosity=0,
                serialize_gpu=True,
            )
            self.assertEqual(rc, 1)
            records = dict(
                line.split(":", 1)
                for line in log_file.read_text(encoding="utf-8").splitlines()
                if ":" in line
            )
            self.assertIn("gpu_1", records)
            self.assertIn("gpu_lost", records)
            self.assertIn("gpu_ok", records)
            self.assertIn("cpu", records)
            # 同一専任 GPU ワーカーが連続処理すること
            self.assertEqual(records["gpu_1"], records["gpu_lost"])
            # Device Lost 発生後、後続の GPU ユニットは交代した別プロセス (PID) で実行されること
            self.assertNotEqual(records["gpu_lost"], records["gpu_ok"])
            self.assertNotEqual(records["gpu_1"], records["cpu"])

    def test_gui_ipc_and_pattern_workflow_showcase_classified_as_gpu(self):
        """GUI IPC および衣服ワークフローテストが GPU レーンに分類されること"""
        for fname in ("test_gui_ipc.py", "test_pattern_workflow_showcase.py"):
            units = discover_test_units(REPO_ROOT, pattern=fname, scope="standalone")
            self.assertTrue(len(units) >= 1, f"{fname} のユニットが見つかりません")
            self.assertTrue(
                all(u.uses_gpu for u in units),
                f"{fname} が GPU レーンに分類されていません",
            )

    def test_parallel_gpu_directive_and_cpu_worker_forbid_gpu_env(self):
        """# parallel: gpu 認識と software-gpu-lane での CPU レーン GPU 禁止環境変数注入を検証"""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            pkg_dir = tmp_path / "env_lane_tests"
            pkg_dir.mkdir()
            (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
            env_log = tmp_path / "envs.log"
            cpu_done_flag = tmp_path / "cpu_done.flag"

            # 識別子を含まないが `# parallel: gpu` ディレクティブで GPU レーンに割り当てるテスト
            # CPUワーカー(w2)がCPUテストを確実に処理するよう、cpu_done.flag 作成まで待機する
            (pkg_dir / "test_directive_gpu.py").write_text(
                (
                    "# parallel: gpu\n"
                    "import os, time, unittest\n"
                    "from pathlib import Path\n"
                    f"LOG_PATH = {str(env_log)!r}\n"
                    f"FLAG_PATH = Path({str(cpu_done_flag)!r})\n"
                    "class TestDirectiveGpu(unittest.TestCase):\n"
                    "    def test_gpu_env(self):\n"
                    "        deadline = time.monotonic() + 10.0\n"
                    "        while not FLAG_PATH.exists() and time.monotonic() < deadline:\n"
                    "            time.sleep(0.02)\n"
                    "        val = os.environ.get('TAREMIN_CLOTH_FORBID_GPU', '')\n"
                    "        with open(LOG_PATH, 'a', encoding='utf-8') as f:\n"
                    "            f.write(f'gpu={val}\\n')\n"
                    "        self.assertEqual(val, '')\n"
                ),
                encoding="utf-8",
            )
            (pkg_dir / "test_plain_cpu.py").write_text(
                (
                    "import os, unittest\n"
                    "from pathlib import Path\n"
                    f"LOG_PATH = {str(env_log)!r}\n"
                    f"FLAG_PATH = Path({str(cpu_done_flag)!r})\n"
                    "class TestPlainCpu(unittest.TestCase):\n"
                    "    def test_cpu_env(self):\n"
                    "        val = os.environ.get('TAREMIN_CLOTH_FORBID_GPU', '')\n"
                    "        with open(LOG_PATH, 'a', encoding='utf-8') as f:\n"
                    "            f.write(f'cpu={val}\\n')\n"
                    "        FLAG_PATH.write_text('done', encoding='utf-8')\n"
                    "        self.assertEqual(val, '1')\n"
                ),
                encoding="utf-8",
            )

            units = discover_test_units(tmp_path, test_roots=[pkg_dir], scope="all")
            by_name = {u.file_path.name: u for u in units}
            self.assertTrue(by_name["test_directive_gpu.py"].uses_gpu)
            self.assertFalse(by_name["test_plain_cpu.py"].uses_gpu)

            rc = run_parallel_python_tests(
                tmp_path,
                test_roots=[pkg_dir],
                workers=2,
                granularity="method",
                scope="all",
                verbosity=0,
                serialize_gpu=True,
            )
            self.assertEqual(rc, 0)
            lines = env_log.read_text(encoding="utf-8").splitlines()
            self.assertIn("gpu=", lines)
            self.assertIn("cpu=1", lines)

    def test_audit_test_lanes_detects_indirect_and_cyclic_gpu_leaks(self):
        """audit_test_lanes が 2 ホップ先サブモジュール経由や循環インポート下の GPU 漏れを検出し、純 CPU は通過させること"""
        from tools.audit_test_lanes import audit_test_lanes

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            pkg = tmp_path / "sample_pkg"
            sub = pkg / "submod"
            tests_dir = tmp_path / "sample_tests"
            pkg.mkdir()
            sub.mkdir()
            tests_dir.mkdir()
            (pkg / "__init__.py").write_text("", encoding="utf-8")
            (sub / "__init__.py").write_text("", encoding="utf-8")
            (tests_dir / "__init__.py").write_text("", encoding="utf-8")

            # 1. 2ホップ先サブモジュール属性 (sample_pkg.submod.gpu_entry) 経由の漏れ
            (sub / "gpu_entry.py").write_text(
                (
                    "from taremin_cloth_core import ClothSimulator\n"
                    "def run_gpu():\n"
                    "    return ClothSimulator\n"
                ),
                encoding="utf-8",
            )
            (pkg / "helper.py").write_text(
                (
                    "from sample_pkg import submod\n"
                    "from sample_pkg.submod import gpu_entry\n"
                    "def indirect_call():\n"
                    "    return gpu_entry.run_gpu()\n"
                    "def cpu_only():\n"
                    "    return 42\n"
                ),
                encoding="utf-8",
            )

            # 2. 循環参照 mod_a.p <-> mod_b.b (p が b の後に q(GPU) を呼ぶケース)
            #    p から辿ると b は cycle で一旦 None になるがキャッシュされず、
            #    後続の test_cycle_b (b のみ呼出) でも偽陰性にならないこと
            (pkg / "mod_a.py").write_text(
                (
                    "from taremin_cloth_core import ClothSimulator\n"
                    "def q_gpu():\n"
                    "    return ClothSimulator\n"
                    "def p():\n"
                    "    from sample_pkg.mod_b import b\n"
                    "    b()\n"
                    "    return q_gpu()\n"
                ),
                encoding="utf-8",
            )
            (pkg / "mod_b.py").write_text(
                (
                    "def b():\n"
                    "    from sample_pkg.mod_a import p\n"
                    "    return p()\n"
                ),
                encoding="utf-8",
            )

            # テスト A: 2ホップ漏れ（未分類）
            (tests_dir / "test_two_hop_leak.py").write_text(
                (
                    "import unittest\n"
                    "from sample_pkg.helper import indirect_call\n"
                    "class TestTwoHop(unittest.TestCase):\n"
                    "    def test_x(self):\n"
                    "        indirect_call()\n"
                ),
                encoding="utf-8",
            )
            # テスト B1: p() から入る循環参照
            (tests_dir / "test_cycle_a_leak.py").write_text(
                (
                    "import unittest\n"
                    "from sample_pkg.mod_a import p\n"
                    "class TestCycleA(unittest.TestCase):\n"
                    "    def test_a(self):\n"
                    "        p()\n"
                ),
                encoding="utf-8",
            )
            # テスト B2: b() から入る循環参照（キャッシュ汚染の検証）
            (tests_dir / "test_cycle_b_leak.py").write_text(
                (
                    "import unittest\n"
                    "from sample_pkg.mod_b import b\n"
                    "class TestCycleB(unittest.TestCase):\n"
                    "    def test_b(self):\n"
                    "        b()\n"
                ),
                encoding="utf-8",
            )
            # テスト C: 純 CPU テスト
            (tests_dir / "test_pure_cpu.py").write_text(
                (
                    "import unittest\n"
                    "from sample_pkg.helper import cpu_only\n"
                    "class TestCpu(unittest.TestCase):\n"
                    "    def test_z(self):\n"
                    "        self.assertEqual(cpu_only(), 42)\n"
                ),
                encoding="utf-8",
            )

            report = audit_test_lanes(repo_root=tmp_path, test_roots=[tests_dir], scope="all")
            self.assertEqual(report["status"], "FAIL")
            violated_files = {v["file"] for v in report["violations"]}
            self.assertEqual(
                violated_files,
                {
                    "sample_tests/test_two_hop_leak.py",
                    "sample_tests/test_cycle_a_leak.py",
                    "sample_tests/test_cycle_b_leak.py",
                },
            )


if __name__ == "__main__":
    unittest.main()
