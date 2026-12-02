#!/usr/bin/env python3
"""
Taremin Cloth CI再現テストランナー
GitHub Actions CI（test-python）と全く同一の最小クリーン環境をローカルに自動構築し、
Blender非依存のテスト（tests/core）をスタンドアロンで実行・検証するツール。
"""

import os
import sys
import shutil
import subprocess
from pathlib import Path
from typing import List, Optional, Sequence, Tuple


def get_ci_venv_dir(repo_root: Path) -> Path:
    """CI再現用仮想環境のディレクトリパスを取得"""
    return repo_root / ".venv_ci"


def get_venv_python(venv_dir: Path) -> Path:
    """仮想環境内の Python 実行可能ファイルパスを取得"""
    if sys.platform == "win32":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def clean_ci_venv(repo_root: Path) -> None:
    """CI再現用仮想環境を削除してクリーンアップ"""
    venv_dir = get_ci_venv_dir(repo_root)
    if venv_dir.exists():
        print(f"[CI Runner] CI仮想環境を削除中: {venv_dir}")
        shutil.rmtree(venv_dir, ignore_errors=True)
        print("[CI Runner] 削除完了")
    else:
        print("[CI Runner] 削除対象のCI仮想環境は存在しません")


def ensure_ci_venv(repo_root: Path) -> Path:
    """CI再現用仮想環境を作成・整備し、Python実行可能ファイルのパスを返す"""
    venv_dir = get_ci_venv_dir(repo_root)
    py_exe = get_venv_python(venv_dir)

    # 仮想環境の新規作成
    if not py_exe.exists():
        print(f"[CI Runner] CI再現用仮想環境を作成中: {venv_dir}")
        subprocess.run(
            [sys.executable, "-m", "venv", str(venv_dir)],
            check=True,
            cwd=repo_root,
        )
        print("[CI Runner] 仮想環境の作成完了")

    # 必須依存関係（ci.yml と完全に同一の最小構成）のチェック
    required_packages = ["numpy", "Pillow"]
    check_code = (
        "import sys\n"
        "try:\n"
        "    import numpy\n"
        "    import PIL\n"
        "    sys.exit(0)\n"
        "except ImportError:\n"
        "    sys.exit(1)\n"
    )
    res = subprocess.run(
        [str(py_exe), "-c", check_code],
        capture_output=True,
    )

    if res.returncode != 0:
        print(f"[CI Runner] 必須パッケージ（{', '.join(required_packages)}）をインストール中...")
        subprocess.run(
            [str(py_exe), "-m", "pip", "install", "--quiet", "--upgrade", "pip"],
            check=True,
            cwd=repo_root,
        )
        subprocess.run(
            [str(py_exe), "-m", "pip", "install", "--quiet"] + required_packages,
            check=True,
            cwd=repo_root,
        )
        print("[CI Runner] 依存パッケージのセットアップ完了")

    return py_exe


def run_ci_tests(
    repo_root: Optional[Path] = None,
    *,
    test_pattern: Optional[str] = None,
    clean: bool = False,
    workers: Optional[int] = None,
    granularity: str = "auto",
) -> int:
    """CI再現環境上でテストを実行する"""
    if repo_root is None:
        repo_root = Path(__file__).resolve().parent.parent

    if clean:
        clean_ci_venv(repo_root)
        return 0

    py_exe = ensure_ci_venv(repo_root)

    try:
        from .parallel_unittest import run_parallel_python_tests
    except ImportError:
        from tools.parallel_unittest import run_parallel_python_tests

    return run_parallel_python_tests(
        repo_root,
        python_exe=py_exe,
        pattern=test_pattern,
        workers=workers,
        granularity=granularity,
        scope="standalone" if not test_pattern else "all",
        verbosity=1 if not test_pattern else 2,
    )


def _latest_rust_source_mtime(repo_root: Path) -> float:
    """crates/ 配下および Cargo 設定ファイルの最新更新時刻を返す"""
    latest = 0.0
    for root_file in (repo_root / "Cargo.toml", repo_root / "Cargo.lock"):
        if root_file.is_file():
            latest = max(latest, root_file.stat().st_mtime)
    crates_dir = repo_root / "crates"
    if crates_dir.is_dir():
        for ext in ("*.rs", "*.wgsl", "Cargo.toml"):
            for p in crates_dir.rglob(ext):
                if p.is_file():
                    latest = max(latest, p.stat().st_mtime)
    return latest


def check_rust_binaries_fresh(repo_root: Path) -> List[Tuple[Path, str]]:
    """Rust ソースに対する PyO3 / GUI バイナリの鮮度を確認し、不足または古い項目を返す"""
    latest_src = _latest_rust_source_mtime(repo_root)
    pyd_name = "taremin_cloth_core.pyd" if sys.platform == "win32" else "taremin_cloth_core.so"
    gui_name = "taremin_cloth_gui.exe" if sys.platform == "win32" else "taremin_cloth_gui"
    targets = [
        repo_root / pyd_name,
        repo_root / "python" / "taremin_cloth" / pyd_name,
        repo_root / "target" / "release" / gui_name,
    ]
    stale: List[Tuple[Path, str]] = []
    for bin_path in targets:
        if not bin_path.is_file():
            stale.append((bin_path, "未ビルド/未配置"))
        elif bin_path.stat().st_mtime < latest_src:
            stale.append((bin_path, "Rustソースより古い"))
    return stale


def build_rust_binaries(repo_root: Path) -> int:
    """PyO3 拡張モジュールとスタンドアロン GUI バイナリをリリースビルドし配置する"""
    print("[PrePushCI] Rust リリースバイナリをビルド中 (taremin_cloth_core / cloth_gui)...")
    res_py = subprocess.run(
        ["cargo", "build", "--release", "-p", "taremin_cloth_core"],
        cwd=repo_root,
    )
    if res_py.returncode != 0:
        return res_py.returncode

    if sys.platform == "win32":
        src_lib = repo_root / "target" / "release" / "taremin_cloth_core.dll"
        dst_names = ("taremin_cloth_core.pyd",)
    elif sys.platform == "darwin":
        src_lib = repo_root / "target" / "release" / "libtaremin_cloth_core.dylib"
        dst_names = ("taremin_cloth_core.so",)
    else:
        src_lib = repo_root / "target" / "release" / "libtaremin_cloth_core.so"
        dst_names = ("taremin_cloth_core.so",)

    if not src_lib.is_file():
        print(f"[PrePushCI] ビルド成果物が見つかりません: {src_lib}", file=sys.stderr)
        return 1

    pkg_dir = repo_root / "python" / "taremin_cloth"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    for name in dst_names:
        shutil.copy2(src_lib, repo_root / name)
        shutil.copy2(src_lib, pkg_dir / name)

    res_gui = subprocess.run(
        ["cargo", "build", "--release", "-p", "cloth_gui"],
        cwd=repo_root,
    )
    return res_gui.returncode


def _has_vulkan_adapter(py_exe: Path, *, repo_root: Path) -> bool:
    """ローカル環境に Vulkan 対応 GPU アダプタが存在するか確認する"""
    probe = "import taremin_cloth_core as c; print(len(c.get_available_gpu_devices('vulkan')))"
    try:
        res = subprocess.run(
            [str(py_exe), "-c", probe],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        if res.returncode == 0 and res.stdout.strip():
            return int(res.stdout.strip().splitlines()[-1]) > 0
    except Exception:
        pass
    return False


def _run_step(label: str, cmd: Sequence[str], *, cwd: Path, env: Optional[dict] = None) -> int:
    print(f"\n=== [PrePushCI] {label} ===")
    print(f"$ {' '.join(cmd)}", flush=True)
    res = subprocess.run(list(cmd), cwd=cwd, env=env)
    if res.returncode != 0:
        print(f"[PrePushCI] FAIL: {label} (exit={res.returncode})", file=sys.stderr)
    return res.returncode


def run_pre_push_ci(
    repo_root: Optional[Path] = None,
    *,
    build: bool = False,
    workers: Optional[int] = None,
    granularity: str = "auto",
) -> int:
    """GitHub Actions CI と同等以上の検証を push 前にローカルで一括実行する"""
    if repo_root is None:
        repo_root = Path(__file__).resolve().parent.parent

    # 1. バイナリ鮮度チェック（--build 時は自動ビルド）
    stale = check_rust_binaries_fresh(repo_root)
    if stale:
        if build:
            rc = build_rust_binaries(repo_root)
            if rc != 0:
                return rc
        else:
            print("[PrePushCI] 以下のビルド済みバイナリが不足または古い状態です:", file=sys.stderr)
            for p, reason in stale:
                print(f"  - {p.relative_to(repo_root)} ({reason})", file=sys.stderr)
            print(
                "\n`python run_tests.py --pre-push --build` を実行するか、"
                "手動で `cargo build --release -p taremin_cloth_core` / `cloth_gui` を実行してください。",
                file=sys.stderr,
            )
            return 1

    py_exe = ensure_ci_venv(repo_root)
    has_vulkan = _has_vulkan_adapter(py_exe, repo_root=repo_root)

    # 2. Rust 単体・シェーダテスト（既定バックエンド）
    rc = _run_step("Rust Cargo Tests (既定バックエンド)", ["cargo", "test"], cwd=repo_root)
    if rc != 0:
        return rc

    # 3. Rust テスト（Vulkan クロスバックエンド検証）
    if has_vulkan:
        vk_env = os.environ.copy()
        vk_env["TAREMIN_CLOTH_BACKEND"] = "vulkan"
        rc = _run_step(
            "Rust Cargo Tests (TAREMIN_CLOTH_BACKEND=vulkan)",
            ["cargo", "test"],
            cwd=repo_root,
            env=vk_env,
        )
        if rc != 0:
            return rc
    else:
        print("\n[PrePushCI] Vulkan アダプタ未検出のため Vulkan クロスバックエンド検証はスキップします。")

    # 4. Python スタンドアロンテスト（Software GPU レーン分離 + CPUレーン GPU禁止強制）
    print("\n=== [PrePushCI] Python Standalone Tests (software-gpu-lane + TAREMIN_CLOTH_FORBID_GPU=1) ===")
    try:
        from .parallel_unittest import run_parallel_python_tests
    except ImportError:
        from tools.parallel_unittest import run_parallel_python_tests

    rc = run_parallel_python_tests(
        repo_root,
        python_exe=py_exe,
        workers=workers,
        granularity=granularity,
        scope="standalone",
        verbosity=1,
        serialize_gpu=True,
    )
    if rc != 0:
        print(f"[PrePushCI] FAIL: Python Standalone Tests (exit={rc})", file=sys.stderr)
        return rc

    # 5. Python ゴールデン回帰テスト（Vulkan バックエンド）
    if has_vulkan:
        vk_env = os.environ.copy()
        vk_env["TAREMIN_CLOTH_BACKEND"] = "vulkan"
        rc = _run_step(
            "Golden Regression (TAREMIN_CLOTH_BACKEND=vulkan)",
            [str(py_exe), "-m", "unittest", "-v", "tests/regression/test_golden_regression.py"],
            cwd=repo_root,
            env=vk_env,
        )
        if rc != 0:
            return rc

    # 6. CI 静的監査一式
    doc_files = [
        str(p)
        for p in [
            repo_root / "README.md",
            repo_root / "AGENTS.md",
            *sorted((repo_root / "docs").glob("*.md")),
        ]
        if p.is_file()
    ]
    audits: List[Tuple[str, List[str]]] = [
        ("プロトコル整合性監査", [str(py_exe), "tools/audit_protocol.py", "--check"]),
        ("i18n 完全性監査", [str(py_exe), "tools/audit_i18n.py", "--check"]),
        ("関数引数安全規約監査", [str(py_exe), "tools/audit_function_args.py", "--check"]),
        ("リプレイ網羅性監査", [str(py_exe), "tools/audit_replay_coverage.py", "--check"]),
        ("テストレーン GPU 分類監査", [str(py_exe), "tools/audit_test_lanes.py", "--check"]),
        ("Markdown リンク・構文監査", [str(py_exe), "tools/check_markdown_links.py", *doc_files]),
    ]
    for label, cmd in audits:
        rc = _run_step(label, cmd, cwd=repo_root)
        if rc != 0:
            return rc

    print("\n🎉 [PrePushCI] すべての CI 再現チェックが正常にパスしました！\n")
    return 0


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Taremin Cloth CI再現テストランナー")
    parser.add_argument(
        "--test",
        "-t",
        type=str,
        default=None,
        help="実行するテストファイル名またはパス（例: test_quick_pinning.py）",
    )
    parser.add_argument(
        "--pre-push",
        action="store_true",
        help="push 前に Rust(DX12/Vulkan)・Python(GPUレーン分離/FORBID_GPU)・全CI静的監査を一括検証します。",
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="--pre-push 時にビルド済みバイナリが古い場合は自動で cargo build --release を実行します。",
    )
    parser.add_argument(
        "--workers",
        "-j",
        type=int,
        default=None,
        help="並列ワーカー数（1 で直列実行）",
    )
    parser.add_argument(
        "--granularity",
        choices=["auto", "file", "method"],
        default="auto",
        help="並列タスクの分割粒度",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="CI再現仮想環境（.venv_ci）を削除します",
    )
    args = parser.parse_args()

    if args.pre_push:
        exit_code = run_pre_push_ci(
            build=args.build,
            workers=args.workers,
            granularity=args.granularity,
        )
    else:
        exit_code = run_ci_tests(
            test_pattern=args.test,
            clean=args.clean,
            workers=args.workers,
            granularity=args.granularity,
        )
    sys.exit(exit_code)
