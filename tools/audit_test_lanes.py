#!/usr/bin/env python3
"""
Taremin Cloth テストレーン分類（GPU / CPU 仕分け漏れ）静的監査ツール

tools/parallel_unittest.py の AST 分類で `uses_gpu=False` (CPUレーン) と判定された
スタンドアロンテストが、プロジェクト内ラッパーやテストヘルパーを経由して
GPU 実行 API (ClothSimulator / GpuSdfBaker / ClothGuiClient / taremin_cloth_gui 等)
に到達していないかをシンボル単位の推移的 AST 解析で監査する。

使用例:
    python tools/audit_test_lanes.py              # 詳細レポート表示
    python tools/audit_test_lanes.py --check      # 漏れがあれば終了コード1（CI向け）
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_PKG_ROOT = REPO_ROOT / "python"
for _p in (str(REPO_ROOT), str(PYTHON_PKG_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tools.parallel_unittest import _node_requires_blender, discover_test_units  # noqa: E402

# GPU 実デバイス初期化・計算・プロセス起動を伴う実行 API 識別子
GPU_EXEC_SYMBOLS: Set[str] = {
    "ClothSimulator",
    "ClothSimulatorCore",
    "ClothReplayer",
    "GpuSdfBaker",
    "MeshSdfBaker",
    "bake_bone_sdf",
    "bake_mesh_sdf",
    "bake_bone_sdf_from_data",
    "bake_mesh_sdf_from_data",
    "bake_bone_sdf_gpu",
    "bake_mesh_sdf_gpu",
    "step_cloth_scene",
    "create_replayer",
    "is_gpu_available",
    "get_gpu_device_name",
    "get_current_gpu_device",
    "get_available_gpu_devices",
    "get_device_buffer_limits",
    "set_gpu_device",
    "shared_pipeline_cache_info",
    "clear_shared_pipeline_cache",
    "ClothGuiClient",
    "get_gui_client",
}

# 文字列としてサブプロセス起動やバイナリ探索に使われると GPU プロセス起動となる識別子
GPU_SUBPROCESS_TOKENS: Tuple[str, ...] = (
    "taremin_cloth_gui",
)

# テストランナー自身の単体テスト（ダミーコード文字列を含むため対象外）
SELF_TEST_FILES: Set[str] = {
    "tests/core/test_parallel_unittest.py",
}


class _ModuleIndex:
    """単一 Python ファイルのトップレベル定義・インポート解決表を保持する。"""

    def __init__(self, path: Path, mod_name: str, tree: ast.Module, source: str):
        self.path = path
        self.mod_name = mod_name
        self.tree = tree
        self.source = source
        self.defs: Dict[str, ast.AST] = {}
        # local_name -> (target_module_name, target_attr_or_None)
        self.imports: Dict[str, Tuple[str, Optional[str]]] = {}
        self.star_imports: List[str] = []
        self._index_top_level()

    def _resolve_relative(self, level: int, module: Optional[str]) -> str:
        if level == 0:
            return module or ""
        parts = self.mod_name.split(".")
        is_pkg = self.path.name == "__init__.py"
        pkg_parts = parts if is_pkg else parts[:-1]
        up = level - 1
        base_parts = pkg_parts[: len(pkg_parts) - up] if up > 0 else pkg_parts
        if module:
            return ".".join([*base_parts, module]) if base_parts else module
        return ".".join(base_parts)

    def _index_top_level(self) -> None:
        def _walk_top(stmts: Sequence[ast.stmt]) -> None:
            for node in stmts:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    self.defs[node.name] = node
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        local = alias.asname or alias.name.split(".")[0]
                        self.imports[local] = (alias.name, None)
                elif isinstance(node, ast.ImportFrom):
                    base = self._resolve_relative(node.level, node.module)
                    for alias in node.names:
                        if alias.name == "*":
                            if base:
                                self.star_imports.append(base)
                            continue
                        local = alias.asname or alias.name
                        self.imports[local] = (base, alias.name)
                elif isinstance(node, ast.Try):
                    _walk_top(node.body)
                    _walk_top(node.orelse)
                    _walk_top(node.finalbody)
                elif isinstance(node, ast.If):
                    test = node.test
                    is_false = isinstance(test, ast.Constant) and test.value is False
                    is_tc = (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
                        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
                    )
                    if not is_false and not is_tc:
                        _walk_top(node.body)
                    _walk_top(node.orelse)

        _walk_top(self.tree.body)


class _RepoAstResolver:
    """リポジトリ内の Python モジュール解決とシンボル単位 GPU 到達性解析。"""

    def __init__(self, repo_root: Path):
        self.repo_root = repo_root.resolve()
        self.search_roots = [self.repo_root, self.repo_root / "python"]
        self._mod_cache: Dict[str, Optional[_ModuleIndex]] = {}
        self._path_to_mod: Dict[Path, str] = {}
        self._sym_cache: Dict[Tuple[str, str, bool, frozenset], Optional[str]] = {}

    def _module_to_path(self, mod_name: str) -> Optional[Path]:
        if not mod_name:
            return None
        parts = mod_name.split(".")
        for root in self.search_roots:
            cand = root.joinpath(*parts)
            py_file = cand.with_suffix(".py")
            if py_file.is_file():
                return py_file.resolve()
            init_file = cand / "__init__.py"
            if init_file.is_file():
                return init_file.resolve()
        return None

    def path_to_module(self, path: Path) -> str:
        resolved = path.resolve()
        if resolved in self._path_to_mod:
            return self._path_to_mod[resolved]
        for root in self.search_roots:
            try:
                rel = resolved.relative_to(root)
                parts = list(rel.with_suffix("").parts)
                if parts and parts[-1] == "__init__":
                    parts = parts[:-1]
                mod = ".".join(parts)
                self._path_to_mod[resolved] = mod
                return mod
            except ValueError:
                continue
        return resolved.stem

    def load_module(self, mod_name: str) -> Optional[_ModuleIndex]:
        if mod_name in self._mod_cache:
            return self._mod_cache[mod_name]
        path = self._module_to_path(mod_name)
        if path is None:
            self._mod_cache[mod_name] = None
            return None
        try:
            src = path.read_text(encoding="utf-8", errors="ignore")
            tree = ast.parse(src, filename=str(path))
        except SyntaxError:
            self._mod_cache[mod_name] = None
            return None
        idx = _ModuleIndex(path, mod_name, tree, src)
        self._mod_cache[mod_name] = idx
        return idx

    @staticmethod
    def _extract_patch_targets(node: ast.AST) -> Set[str]:
        """@patch(...) / patch.object(...) のターゲット文字列からモック対象シンボル名を抽出する。"""
        targets: Set[str] = set()
        for sub in ast.walk(node):
            if not isinstance(sub, ast.Call):
                continue
            func = sub.func
            is_patch = (
                (isinstance(func, ast.Name) and func.id == "patch")
                or (isinstance(func, ast.Attribute) and func.attr in ("patch", "object"))
            )
            if not is_patch:
                continue
            for arg in sub.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    tail = arg.value.split(".")[-1]
                    if tail:
                        targets.add(tail)
                    targets.add(arg.value)
        return targets

    @staticmethod
    def _is_patch_call(node: ast.AST) -> bool:
        if not isinstance(node, ast.Call):
            return False
        func = node.func
        if isinstance(func, ast.Name) and func.id == "patch":
            return True
        if isinstance(func, ast.Attribute) and func.attr in ("patch", "object"):
            return True
        return False

    @staticmethod
    def _is_skipped_if(node: ast.If) -> bool:
        test = node.test
        if isinstance(test, ast.Constant) and test.value is False:
            return True
        if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
            return True
        if isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING":
            return True
        return False

    def _collect_refs_in_ast(
        self,
        node: ast.AST,
        *,
        mod_idx: _ModuleIndex,
        top_level_only: bool = False,
        skip_blender_only: bool = False,
    ) -> Tuple[
        Set[str],
        Set[str],
        Dict[str, Set[str]],
        List[Tuple[str, Optional[str]]],
        Optional[str],
    ]:
        """AST 部分木から直接参照・呼び出し名・モジュール経由属性・ローカルインポートを収集する。"""
        direct_names: Set[str] = set()
        called_names: Set[str] = set()
        attr_calls: Dict[str, Set[str]] = {}
        local_imports: List[Tuple[str, Optional[str]]] = []
        subprocess_hit: Optional[str] = None

        def visit(cur: ast.AST) -> None:
            nonlocal subprocess_hit
            if isinstance(cur, ast.If) and self._is_skipped_if(cur):
                for stmt in cur.orelse:
                    visit(stmt)
                return
            if self._is_patch_call(cur):
                return
            if skip_blender_only and isinstance(cur, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if _node_requires_blender(cur):
                    return
            if top_level_only and isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                return
            if isinstance(cur, ast.Expr) and isinstance(cur.value, ast.Constant) and isinstance(cur.value.value, str):
                # docstring はスキップ
                return
            if isinstance(cur, ast.Constant) and isinstance(cur.value, str):
                for tok in GPU_SUBPROCESS_TOKENS:
                    if tok in cur.value:
                        subprocess_hit = tok
                return
            if isinstance(cur, ast.Call):
                if isinstance(cur.func, ast.Name):
                    called_names.add(cur.func.id)
                elif isinstance(cur.func, ast.Attribute):
                    called_names.add(cur.func.attr)
            if isinstance(cur, ast.Name):
                direct_names.add(cur.id)
            elif isinstance(cur, ast.Attribute):
                if cur.attr in GPU_EXEC_SYMBOLS:
                    direct_names.add(cur.attr)
                if isinstance(cur.value, ast.Name):
                    attr_calls.setdefault(cur.value.id, set()).add(cur.attr)
            elif isinstance(cur, ast.Import):
                for alias in cur.names:
                    local_imports.append((alias.name, None))
            elif isinstance(cur, ast.ImportFrom):
                base = mod_idx._resolve_relative(cur.level, cur.module)
                for alias in cur.names:
                    if alias.name == "*":
                        if base:
                            local_imports.append((base, None))
                    else:
                        local_imports.append((base, alias.name))
            for child in ast.iter_child_nodes(cur):
                visit(child)

        if top_level_only and isinstance(node, ast.Module):
            for stmt in node.body:
                visit(stmt)
        else:
            visit(node)
        return direct_names, called_names, attr_calls, local_imports, subprocess_hit

    def trace_symbol(
        self,
        mod_name: str,
        symbol: Optional[str],
        *,
        is_entry: bool = False,
        mocked_symbols: Optional[frozenset] = None,
        visiting: Optional[Set[Tuple[str, Optional[str]]]] = None,
    ) -> Optional[str]:
        """指定モジュール（および任意でシンボル）が GPU 実行 API に到達する経路を返す。"""
        hit, _ = self._trace_symbol_inner(
            mod_name,
            symbol,
            is_entry=is_entry,
            mocked_symbols=mocked_symbols,
            visiting=visiting,
        )
        return hit

    def _trace_symbol_inner(
        self,
        mod_name: str,
        symbol: Optional[str],
        *,
        is_entry: bool = False,
        mocked_symbols: Optional[frozenset] = None,
        visiting: Optional[Set[Tuple[str, Optional[str]]]] = None,
    ) -> Tuple[Optional[str], bool]:
        """循環参照時の偽陰性メモ化を回避しつつ GPU 実行 API 到達経路を探索する。"""
        mocked = mocked_symbols or frozenset()
        if symbol and symbol in mocked:
            return None, False
        if symbol and symbol in GPU_EXEC_SYMBOLS:
            return f"{mod_name}.{symbol}", False

        cache_key = (mod_name, symbol or "*", is_entry, mocked)
        if cache_key in self._sym_cache:
            return self._sym_cache[cache_key], False

        seen = visiting if visiting is not None else set()
        if (mod_name, symbol) in seen:
            return None, True
        next_seen = seen | {(mod_name, symbol)}

        mod_idx = self.load_module(mod_name)
        if mod_idx is None:
            self._sym_cache[cache_key] = None
            return None, False

        any_cycle = False

        # 再エクスポート解決 (例: pkg/__init__.py の from .sub import sym)
        if symbol and symbol not in mod_idx.defs:
            if symbol in mod_idx.imports:
                tgt_mod, tgt_attr = mod_idx.imports[symbol]
                res, c = self._trace_symbol_inner(
                    tgt_mod,
                    tgt_attr,
                    mocked_symbols=mocked,
                    visiting=next_seen,
                )
                any_cycle = any_cycle or c
                if res:
                    full = f"{mod_name}.{symbol} -> {res}"
                    self._sym_cache[cache_key] = full
                    return full, False
            sub_mod = f"{mod_name}.{symbol}"
            if self._module_to_path(sub_mod) is not None:
                res, c = self._trace_symbol_inner(
                    sub_mod,
                    None,
                    mocked_symbols=mocked,
                    visiting=next_seen,
                )
                any_cycle = any_cycle or c
                if res:
                    full = f"{sub_mod} -> {res}"
                    self._sym_cache[cache_key] = full
                    return full, False
            for star_mod in mod_idx.star_imports:
                res, c = self._trace_symbol_inner(
                    star_mod,
                    symbol,
                    mocked_symbols=mocked,
                    visiting=next_seen,
                )
                any_cycle = any_cycle or c
                if res:
                    full = f"{mod_name}.{symbol} -> {res}"
                    self._sym_cache[cache_key] = full
                    return full, False
            if not any_cycle:
                self._sym_cache[cache_key] = None
            return None, any_cycle

        target_ast: ast.AST = mod_idx.defs[symbol] if symbol else mod_idx.tree
        effective_mocked = mocked
        if is_entry:
            extracted = self._extract_patch_targets(target_ast)
            if extracted:
                effective_mocked = frozenset(mocked | extracted)

        # symbol is None かつ is_entry=False（他モジュールの import 先）のときは
        # モジュールトップレベル実行文のみを走査し、未呼出の関数/クラス本体には入らない
        top_only = (symbol is None) and (not is_entry)
        direct_names, called_names, attr_calls, local_imports, subproc_hit = self._collect_refs_in_ast(
            target_ast,
            mod_idx=mod_idx,
            top_level_only=top_only,
            skip_blender_only=is_entry,
        )
        if subproc_hit:
            res = f"{mod_name}:{symbol or '<module>'} ({subproc_hit})"
            self._sym_cache[cache_key] = res
            return res, False

        for name in sorted(direct_names):
            if name in GPU_EXEC_SYMBOLS and name not in effective_mocked:
                # top_only (インポート先のトップレベル) では未呼出の再エクスポート名ではなく
                # 実際にトップレベルで呼び出されているか、またはトップレベルに直書き実行がある場合のみ検出
                if not top_only or name in called_names:
                    res = f"{mod_name}:{symbol or '<module>'} -> {name}"
                    self._sym_cache[cache_key] = res
                    return res, False

        # 同一モジュール内の他定義呼び出しを追跡
        if symbol:
            for name in sorted(direct_names):
                if name != symbol and name in mod_idx.defs:
                    res, c = self._trace_symbol_inner(
                        mod_name,
                        name,
                        mocked_symbols=effective_mocked,
                        visiting=next_seen,
                    )
                    any_cycle = any_cycle or c
                    if res:
                        full = f"{mod_name}.{symbol} -> {res}"
                        self._sym_cache[cache_key] = full
                        return full, False

        # クラス呼び出しの有無を確認し、未インスタンス化クラス（定数/属性参照のみ）の中身を除外
        def _is_uninstantiated_class(t_mod: str, t_attr: Optional[str], local_ref: str) -> bool:
            if not t_attr:
                return False
            t_idx = self.load_module(t_mod)
            if t_idx is None:
                return False
            t_def = t_idx.defs.get(t_attr)
            if isinstance(t_def, ast.ClassDef):
                return local_ref not in called_names
            return False

        # トップレベルおよびローカルインポートを経由して追跡
        candidate_imports: List[Tuple[str, Optional[str], str]] = [
            (m, None if top_only else a, a or m.split(".")[-1])
            for (m, a) in local_imports
        ]
        for name in sorted(direct_names):
            if name in mod_idx.imports:
                tgt_mod, tgt_attr = mod_idx.imports[name]
                if tgt_attr is not None:
                    # top_only のとき、トップレベルで実際に呼ばれていないシンボルは
                    # シンボル本体を追わず、定義元モジュールのインポート時実行のみを確認する
                    eff_attr = tgt_attr if (not top_only or name in called_names) else None
                    candidate_imports.append((tgt_mod, eff_attr, name))
                else:
                    attrs = attr_calls.get(name, set())
                    if attrs:
                        for attr in sorted(attrs):
                            eff_attr = attr if (not top_only or attr in called_names) else None
                            candidate_imports.append((tgt_mod, eff_attr, attr))
                    else:
                        candidate_imports.append((tgt_mod, None, name))

        for tgt_mod, tgt_attr, local_ref in candidate_imports:
            if not tgt_mod:
                continue
            if tgt_attr and tgt_attr in effective_mocked:
                continue
            if is_entry and _is_uninstantiated_class(tgt_mod, tgt_attr, local_ref):
                continue
            if tgt_attr:
                sub_mod = f"{tgt_mod}.{tgt_attr}"
                attrs = attr_calls.get(local_ref, set())
                if attrs and self._module_to_path(sub_mod) is not None:
                    hit_sub = None
                    for attr in sorted(attrs):
                        if attr in effective_mocked:
                            continue
                        r_sub, c_sub = self._trace_symbol_inner(
                            sub_mod,
                            attr,
                            mocked_symbols=effective_mocked,
                            visiting=next_seen,
                        )
                        any_cycle = any_cycle or c_sub
                        if r_sub:
                            hit_sub = r_sub
                            break
                    if hit_sub:
                        full = f"{mod_name} -> {sub_mod} -> {hit_sub}"
                        self._sym_cache[cache_key] = full
                        return full, False
            res, c = self._trace_symbol_inner(
                tgt_mod,
                tgt_attr,
                mocked_symbols=effective_mocked,
                visiting=next_seen,
            )
            any_cycle = any_cycle or c
            if res:
                via = f"{tgt_mod}.{tgt_attr}" if tgt_attr else tgt_mod
                full = f"{mod_name} -> {via} -> {res}"
                self._sym_cache[cache_key] = full
                return full, False

        if not any_cycle:
            self._sym_cache[cache_key] = None
        return None, any_cycle


def audit_test_lanes(
    *,
    repo_root: Path = REPO_ROOT,
    test_roots: Optional[Sequence[Path]] = None,
    scope: str = "standalone",
) -> Dict[str, Any]:
    """uses_gpu=False のスタンドアロンテストに GPU 実行漏れがないか監査する。"""
    units = discover_test_units(repo_root, test_roots=test_roots, scope=scope)
    cpu_files = sorted({u.file_path.resolve() for u in units if not u.uses_gpu})
    gpu_files = sorted({u.file_path.resolve() for u in units if u.uses_gpu})

    resolver = _RepoAstResolver(repo_root)
    violations: List[Dict[str, str]] = []

    for file_path in cpu_files:
        rel_posix = file_path.relative_to(repo_root.resolve()).as_posix()
        if rel_posix in SELF_TEST_FILES:
            continue
        mod_name = resolver.path_to_module(file_path)
        hit = resolver.trace_symbol(mod_name, None, is_entry=True)
        if hit:
            violations.append(
                {
                    "file": rel_posix,
                    "trace": hit,
                }
            )

    return {
        "status": "PASS" if not violations else "FAIL",
        "cpu_files_checked": len(cpu_files),
        "gpu_files_count": len(gpu_files),
        "violations": violations,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="Taremin Cloth テストレーン GPU 分類漏れ静的監査ツール")
    parser.add_argument("--check", action="store_true", help="分類漏れがあれば終了コード 1 を返す")
    parser.add_argument("--json", action="store_true", help="JSON 形式で結果を出力する")
    args = parser.parse_args(argv)

    report = audit_test_lanes(repo_root=REPO_ROOT)

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print("=" * 60)
        print("Taremin Cloth テストレーン分類監査")
        print("=" * 60)
        print(f"GPU レーン分類ファイル数: {report['gpu_files_count']}")
        print(f"CPU レーン検査ファイル数: {report['cpu_files_checked']}")
        if not report["violations"]:
            print("[OK] CPU レーンに GPU 実行 API へ到達するテストはありません。")
        else:
            print(f"[ERROR] CPU レーン誤分類の疑い ({len(report['violations'])} 件):")
            for v in report["violations"]:
                print(f"  - {v['file']}")
                print(f"      到達経路: {v['trace']}")
            print(
                "\n対処: tools/parallel_unittest.py の _GPU_IDENTIFIERS に識別子を追加するか、"
                "対象テストファイルに `# parallel: gpu` コメントを付与してください。"
            )
        print("=" * 60)

    if args.check and report["status"] != "PASS":
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
