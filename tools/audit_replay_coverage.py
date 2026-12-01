#!/usr/bin/env python3
"""リプレイ記録抜け防止のための静的監査スクリプト.

以下を検証する:
1. crates/cloth_py/src/lib.rs (`impl ClothSimulator`) の全 `&mut self` メソッドが
   `RECORDED_MUTATORS` または `EXEMPT_MUTATORS` に分類されていること。
   - 記録対象メソッド内で `self.simulator.<field> =` の直接フィールド代入がないこと。
   - 分類テーブルに存在しないメソッド・消滅メソッドがないこと。
2. crates/cloth_core/src/simulation/dispatch.rs の全ステップ進行メソッド
   (`step*`, `instant_drape`; `*_raw` 除外) が `debug_recorder.is_recording()` または
   `self.execute(` を経由していること。
3. crates/cloth_core/src/simulation/command.rs および recording.rs が単一実行=記録経路
   (`execute` / `SimCommand::` / `flush_pending_inputs`) を保持していること。
4. python/taremin_cloth/engine/*.py から呼ばれる `sim.<method>(...)` のうち
   ミューテータ呼び出しがすべて既知かつ記録/免除分類に含まれていること。
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

_REPO_ROOT = Path(__file__).resolve().parent.parent

# 物理状態・設定・入力を変更し、Rust コアの単一実行/dirty経路で v4 Command Log に記録されるべきメソッド群
RECORDED_MUTATORS: Set[str] = {
    "step",
    "step_single_substep",
    "instant_drape",
    "reset",
    "note_external_displacement",
    "set_positions_and_velocities",
    "set_solver_iterations",
    "set_solver_mode",
    "set_workgroup_size",
    "set_enable_self_collision",
    "set_self_collision_options",
    "set_coupled_self_collision_options",
    "set_coupled_collider",
    "set_auto_coupled_on_low_substeps",
    "set_auto_compensate_iterations",
    "set_adaptive_substep_options",
    "set_strain_adaptive_options",
    "set_self_collision_substep_interval",
    "set_self_collision_ee_substep_interval",
    "set_enable_pair_cache",
    "set_self_collision_algorithm",
    "set_pair_cache_options",
    "set_enable_pair_cache_final_fallback",
    "set_collider_options",
    "add_sphere_collider",
    "add_capsule_collider",
    "add_plane_collider",
    "set_mesh_collider_triangles",
    "clear_colliders",
    "set_bone_sdf_colliders",
    "update_bone_transforms",
    "set_dynamic_bone_sdf_dirty_bones",
    "clear_bone_sdf_colliders",
    "setup_dynamic_bone_sdf",
    "set_dynamic_bone_sdf_enabled",
    "set_dynamic_bone_sdf_update_interval",
    "set_pin",
    "release_pin",
    "release_pins_batch",
    "clear_pins",
    "set_pins_batch",
    "set_edge_rest_length_scales",
    "reset_edge_rest_lengths",
    "set_edge_stiffness_multipliers",
    "reset_edge_stiffness_multipliers",
    "set_vertex_inv_masses",
    "set_enable_edge_collision",
    "set_edge_margin_scale",
    "set_edge_margin_offset",
    "set_gravity",
    "set_damping",
    "set_damping_all",
    "set_stiffness",
    "set_stiffness_all",
    "set_sewing_stiffness",
    "set_sewing_shrink_speed",
    "set_enable_sewing_lock",
    "set_sewing_lock_distance",
    "set_areal_density",
    "set_sewing_priority_options",
    "set_sewing_priority_state",
    "update_sewing_priority",
    "set_sewing_current_rest_lengths",
    "apply_config_json",
    "set_enable_wrinkle_field",
    "set_wrinkle_field_params",
    "set_wrinkle_field_texture_2d",
}

# 物理状態を変えない制御/診断/Readback、または録画時に同期フォールバック済みのメソッド群
EXEMPT_MUTATORS: Dict[str, str] = {
    "set_profiling_enabled": "診断用 GPU 時刻クエリの有効化制御 (物理状態非変更)",
    "set_enable_compact_readback": "Readback バッファ出力形式制御 (物理挙動同一)",
    "start_debug_recording": "デバッグ録画の開始制御",
    "stop_debug_recording": "デバッグ録画の停止・クリア制御",
    "set_debug_recording_options": "スパース記録・トリガーオプション設定",
    "clear_frame_buffer": "バッファド Readback リングのクリア (物理状態非変更)",
    "fetch_positions": "非同期 Readback 結果の取得 (物理状態非変更)",
    "fetch_buffered_positions": "バッファド Readback 結果の取得 (物理状態非変更)",
    "measure_sewing_closure_ratio": "UI 表示用の縫合結合率測定・表示キャッシュのみ (物理状態非変更)",
    "step_async": "録画時は dispatch.rs 内で同期 step (execute(Step)) へフォールバック済み",
    "step_buffered": "録画時は dispatch.rs 内で同期 step (execute(Step)) へフォールバック済み",
}


def _strip_comments_and_strings(src: str) -> str:
    """Rust ソースから行コメント・ブロックコメント・文字列リテラルを同長の空白へ置換する."""
    out: List[str] = []
    n = len(src)
    i = 0
    while i < n:
        ch = src[i]
        # 行コメント
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
            continue
        # ブロックコメント
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            out.append("  ")
            i += 2
            depth = 1
            while i < n and depth > 0:
                if src[i] == "/" and i + 1 < n and src[i + 1] == "*":
                    out.append("  ")
                    i += 2
                    depth += 1
                elif src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    depth -= 1
                else:
                    out.append("\n" if src[i] == "\n" else " ")
                    i += 1
            continue
        # 文字列リテラル ("..." の簡易処理、char リテラル `'{'` も空白化)
        if ch == '"':
            out.append(" ")
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    out.append("  ")
                    i += 2
                    continue
                if src[i] == '"':
                    out.append(" ")
                    i += 1
                    break
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
            continue
        if ch == "'" and i + 2 < n and (src[i + 2] == "'" or (src[i + 1] == "\\" and i + 3 < n and src[i + 3] == "'")):
            end_c = i + 4 if src[i + 1] == "\\" else i + 3
            for j in range(i, min(end_c, n)):
                out.append(" ")
            i = end_c
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _find_matching_brace(masked: str, open_idx: int) -> int:
    depth = 0
    n = len(masked)
    for i in range(open_idx, n):
        if masked[i] == "{":
            depth += 1
        elif masked[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    return -1


def _find_matching_paren(masked: str, open_idx: int) -> int:
    depth = 0
    n = len(masked)
    for i in range(open_idx, n):
        if masked[i] == "(":
            depth += 1
        elif masked[i] == ")":
            depth -= 1
            if depth == 0:
                return i
    return -1


def extract_impl_blocks(src: str, impl_target: str) -> List[str]:
    """指定型に対するすべての `impl <Target> { ... }` ブロックを抽出する."""
    masked = _strip_comments_and_strings(src)
    blocks: List[str] = []
    for m in re.finditer(rf"\bimpl\s+{re.escape(impl_target)}\s*\{{", masked):
        open_idx = m.end() - 1
        close_idx = _find_matching_brace(masked, open_idx)
        if close_idx >= 0:
            blocks.append(src[open_idx + 1 : close_idx])
    return blocks


def extract_impl_block(src: str, impl_target: str) -> Optional[str]:
    """指定型に対する最初の `impl <Target> { ... }` の内側ブロックを抽出する."""
    blocks = extract_impl_blocks(src, impl_target)
    return blocks[0] if blocks else None


def extract_methods_from_block(block: str) -> List[Dict[str, Any]]:
    """Rust ブロックのトップレベルにある全 `fn` の名前・パラメータ・本体を抽出する."""
    masked = _strip_comments_and_strings(block)
    methods: List[Dict[str, Any]] = []
    n = len(masked)
    i = 0
    depth = 0
    fn_re = re.compile(r"\bfn\s+([a-zA-Z0-9_]+)\s*(?:<[^>]*>)?\s*\(")
    while i < n:
        ch = masked[i]
        if ch == "{":
            depth += 1
            i += 1
            continue
        if ch == "}":
            depth = max(0, depth - 1)
            i += 1
            continue
        if depth == 0 and masked[i : i + 2] == "fn" and (i == 0 or not (masked[i - 1].isalnum() or masked[i - 1] == "_")):
            m = fn_re.match(masked, i)
            if m:
                name = m.group(1)
                paren_open = m.end() - 1
                paren_close = _find_matching_paren(masked, paren_open)
                if paren_close < 0:
                    break
                params_str = block[paren_open + 1 : paren_close]
                brace_open = masked.find("{", paren_close + 1)
                semi_pos = masked.find(";", paren_close + 1)
                if brace_open < 0 or (semi_pos != -1 and semi_pos < brace_open):
                    i = (semi_pos + 1) if semi_pos != -1 else (paren_close + 1)
                    continue
                brace_close = _find_matching_brace(masked, brace_open)
                if brace_close < 0:
                    break
                body = block[brace_open + 1 : brace_close]
                is_mut_self = bool(re.search(r"&\s*mut\s+self\b", params_str))
                methods.append(
                    {
                        "name": name,
                        "params": params_str,
                        "is_mut_self": is_mut_self,
                        "body": body,
                    }
                )
                i = brace_close + 1
                continue
        i += 1
    return methods


def check_pymethods_src(lib_rs_src: str) -> Tuple[List[str], Dict[str, Any]]:
    """`impl ClothSimulator` の全 `&mut self` メソッドを検査する."""
    violations: List[str] = []
    block = extract_impl_block(lib_rs_src, "ClothSimulator")
    if block is None:
        return ["crates/cloth_py/src/lib.rs に `impl ClothSimulator` が見つかりません"], {}

    methods = extract_methods_from_block(block)
    mut_methods = {m["name"]: m for m in methods if m["is_mut_self"]}
    known = RECORDED_MUTATORS | set(EXEMPT_MUTATORS.keys())

    unclassified = sorted(set(mut_methods.keys()) - known)
    for name in unclassified:
        violations.append(
            f"未分類の `&mut self` メソッド `{name}` が `ClothSimulator` にあります。"
            "RECORDED_MUTATORS または EXEMPT_MUTATORS へ登録してください。"
        )

    dead_recorded = sorted(RECORDED_MUTATORS - set(mut_methods.keys()))
    for name in dead_recorded:
        violations.append(
            f"RECORDED_MUTATORS の `{name}` が `ClothSimulator` の `&mut self` に存在しません。"
        )
    dead_exempt = sorted(set(EXEMPT_MUTATORS.keys()) - set(mut_methods.keys()))
    for name in dead_exempt:
        violations.append(
            f"EXEMPT_MUTATORS の `{name}` が `ClothSimulator` の `&mut self` に存在しません。"
        )

    direct_assign_re = re.compile(r"\bself\.simulator\.([a-zA-Z0-9_]+)\s*=(?!=)")
    for name in sorted(RECORDED_MUTATORS & set(mut_methods.keys())):
        body = _strip_comments_and_strings(mut_methods[name]["body"])
        m = direct_assign_re.search(body)
        if m:
            violations.append(
                f"記録対象メソッド `{name}` 内で `self.simulator.{m.group(1)} = ...` の"
                "直接フィールド代入を行っています。必ず記録付きメソッド経由で更新してください。"
            )

    summary = {
        "total_pymethods": len(methods),
        "mut_pymethods": len(mut_methods),
        "recorded_mutators": len(RECORDED_MUTATORS),
        "exempt_mutators": len(EXEMPT_MUTATORS),
    }
    return violations, summary


def check_dispatch_src(dispatch_rs_src: str) -> Tuple[List[str], Dict[str, Any]]:
    """`dispatch.rs` の全 `pub fn step*` と `pub fn instant_drape` の録画経路を検証する."""
    violations: List[str] = []
    block = extract_impl_block(dispatch_rs_src, "GpuClothSimulator")
    if block is None:
        return ["crates/cloth_core/src/simulation/dispatch.rs に `impl GpuClothSimulator` が見つかりません"], {}

    methods = extract_methods_from_block(block)
    checked: List[str] = []
    for m in methods:
        name = m["name"]
        if name.endswith("_raw"):
            continue
        if name.startswith("step") or name == "instant_drape":
            checked.append(name)
            body = _strip_comments_and_strings(m["body"])
            has_guard = (
                "debug_recorder.is_recording()" in body
                or "self.execute(" in body
                or "self.execute_with_assets(" in body
            )
            if not has_guard:
                violations.append(
                    f"dispatch.rs の `{name}` に録画ガード (`debug_recorder.is_recording()`) "
                    "または `self.execute(...)` 経路がありません。"
                )

    if not checked:
        violations.append("dispatch.rs から公開ステップ関数が検出されませんでした。")

    return violations, {"checked_dispatch_steps": checked}


def check_core_command_path(
    command_rs_src: str,
    recording_rs_src: str,
    dispatch_rs_src: str,
) -> List[str]:
    """`command.rs` / `recording.rs` / `dispatch.rs` の単一実行・記録経路の存在を検証する."""
    violations: List[str] = []
    cmd_masked = _strip_comments_and_strings(command_rs_src)
    rec_masked = _strip_comments_and_strings(recording_rs_src)
    disp_masked = _strip_comments_and_strings(dispatch_rs_src)

    if "pub fn execute(" not in cmd_masked:
        violations.append("command.rs に `pub fn execute(` が見つかりません。")
    if "SimCommand::" not in cmd_masked:
        violations.append("command.rs に `SimCommand::` ディスパッチが見つかりません。")
    if "flush_pending_inputs" not in cmd_masked:
        violations.append("command.rs に `flush_pending_inputs` 実装が見つかりません。")
    if "flush_pending_inputs" not in disp_masked:
        violations.append("dispatch.rs に `flush_pending_inputs` 呼び出しが見つかりません。")
    if "commit_frame" not in rec_masked:
        violations.append("recording.rs に `commit_frame` 呼び出しが見つかりません。")
    return violations


_RECORDING_SIGNAL_RES = (
    re.compile(r"\bpending_(?:config|pins|colliders|bone_transforms)_dirty\s*=\s*true\b"),
    re.compile(r"\bself\s*\.\s*execute\s*\("),
    re.compile(r"\bdebug_recorder\s*\.\s*push_command\s*\("),
    re.compile(r"\bself\s*\.\s*record_current_frame\s*\("),
)


def _has_recording_signal(body: str) -> bool:
    return any(p.search(body) for p in _RECORDING_SIGNAL_RES)


def check_core_mutator_recording(
    lib_rs_src: str,
    sim_sources: List[str],
) -> List[str]:
    """RECORDED_MUTATORS の各 PyO3 メソッドが Rust コア側の記録経路へ到達していることを検証する."""
    violations: List[str] = []
    lib_block = extract_impl_block(lib_rs_src, "ClothSimulator")
    if lib_block is None:
        return []
    py_methods = {m["name"]: m for m in extract_methods_from_block(lib_block)}

    core_methods: Dict[str, str] = {}
    for src in sim_sources:
        for block in extract_impl_blocks(src, "GpuClothSimulator"):
            for m in extract_methods_from_block(block):
                if m["name"] not in core_methods:
                    core_methods[m["name"]] = _strip_comments_and_strings(m["body"])

    sub_call_re = re.compile(r"\bself\s*\.\s*([a-zA-Z0-9_]+)\s*\(")

    def _reaches_recording(fn_name: str, depth: int, seen: Set[str]) -> bool:
        if depth > 3 or fn_name in seen:
            return False
        seen.add(fn_name)
        body = core_methods.get(fn_name)
        if body is None:
            return False
        if _has_recording_signal(body):
            return True
        for sub_m in sub_call_re.finditer(body):
            if _reaches_recording(sub_m.group(1), depth + 1, seen):
                return True
        return False

    call_re = re.compile(r"\bself\s*\.\s*simulator\s*\.\s*([a-zA-Z0-9_]+)\s*\(")
    for py_name in sorted(RECORDED_MUTATORS):
        m = py_methods.get(py_name)
        if m is None:
            continue
        body = _strip_comments_and_strings(m["body"])
        core_calls = call_re.findall(body)
        if not core_calls:
            violations.append(
                f"RECORDED_MUTATORS の `{py_name}` が `self.simulator.<fn>(...)` を呼び出していません。"
            )
            continue
        if not any(_reaches_recording(c, 0, set()) for c in core_calls):
            violations.append(
                f"RECORDED_MUTATORS の `{py_name}` が呼ぶ `{', '.join(core_calls)}` から"
                " Rust 側の記録経路 (`pending_*_dirty` / `execute` / `push_command`) に到達していません。"
            )
    return violations


def check_python_calls(
    pkg_dir: Path,
    *,
    mut_methods: Set[str],
) -> Tuple[List[str], Dict[str, Any]]:
    """`python/taremin_cloth/**/*.py` (replayer/log_tools除外) の `sim.<method>()` 呼び出しを AST 監査する."""
    violations: List[str] = []
    called_mutators: Set[str] = set()
    known = RECORDED_MUTATORS | set(EXEMPT_MUTATORS.keys())
    excluded_files = {"replayer.py", "log_tools.py"}

    for py_path in sorted(pkg_dir.rglob("*.py")):
        if py_path.name in excluded_files:
            continue
        src = py_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not isinstance(func, ast.Attribute):
                continue
            target_is_sim = False
            if isinstance(func.value, ast.Name) and func.value.id in ("sim", "simulator"):
                target_is_sim = True
            elif isinstance(func.value, ast.Attribute) and func.value.attr in ("sim", "simulator"):
                target_is_sim = True
            if not target_is_sim:
                continue

            attr = func.attr
            if attr in mut_methods:
                called_mutators.add(attr)
                if attr not in known:
                    try:
                        rel = py_path.relative_to(_REPO_ROOT)
                    except ValueError:
                        rel = py_path
                    violations.append(
                        f"{rel}:{node.lineno} で未分類ミューテータ "
                        f"`{attr}()` が呼ばれています。"
                    )

    return violations, {"python_mutator_calls": sorted(called_mutators)}


def audit_replay_coverage(*, repo_root: Optional[Path] = None) -> Dict[str, Any]:
    """リプレイ網羅性監査を実行して結果を辞書で返す."""
    root = repo_root if repo_root is not None else _REPO_ROOT
    lib_rs = root / "crates" / "cloth_py" / "src" / "lib.rs"
    sim_dir = root / "crates" / "cloth_core" / "src" / "simulation"
    dispatch_rs = sim_dir / "dispatch.rs"
    command_rs = sim_dir / "command.rs"
    recording_rs = sim_dir / "recording.rs"
    config_impl_rs = sim_dir / "config_impl.rs"
    mod_rs = sim_dir / "mod.rs"
    pkg_dir = root / "python" / "taremin_cloth"

    violations: List[str] = []
    lib_src = lib_rs.read_text(encoding="utf-8")
    dispatch_src = dispatch_rs.read_text(encoding="utf-8")
    command_src = command_rs.read_text(encoding="utf-8")
    recording_src = recording_rs.read_text(encoding="utf-8")
    config_impl_src = config_impl_rs.read_text(encoding="utf-8")
    mod_src = mod_rs.read_text(encoding="utf-8")

    v1, s1 = check_pymethods_src(lib_src)
    violations.extend(v1)

    v2, s2 = check_dispatch_src(dispatch_src)
    violations.extend(v2)

    violations.extend(check_core_command_path(command_src, recording_src, dispatch_src))
    violations.extend(
        check_core_mutator_recording(
            lib_src, [mod_src, dispatch_src, config_impl_src, command_src]
        )
    )

    block = extract_impl_block(lib_src, "ClothSimulator")
    mut_methods = (
        {m["name"] for m in extract_methods_from_block(block) if m["is_mut_self"]}
        if block is not None
        else set()
    )
    v4, s4 = check_python_calls(pkg_dir, mut_methods=mut_methods)
    violations.extend(v4)

    summary = {**s1, **s2, **s4}
    return {
        "status": "PASS" if not violations else "FAIL",
        "violations": violations,
        "summary": summary,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="v4 リプレイ網羅性静的監査ツール")
    parser.add_argument("--check", action="store_true", help="違反があれば終了コード 1 を返す")
    parser.add_argument("--json", action="store_true", help="JSON 形式で結果を出力する")
    args = parser.parse_args(argv)

    result = audit_replay_coverage()
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"=== Replay Coverage Audit: {result['status']} ===")
        for k, v in result["summary"].items():
            print(f"  {k}: {v}")
        if result["violations"]:
            print("Violations:")
            for v in result["violations"]:
                print(f"  - {v}")

    if args.check and result["status"] != "PASS":
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
