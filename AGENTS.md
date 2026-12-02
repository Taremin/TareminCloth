# AGENTS.md: AIアシスタント開発・デバッグ運用ガイドライン

このドキュメントは、taremin_clothプロジェクトにおいてAIエージェントおよび開発者が従うべき、テスト・デバッグ・再現・可視化の運用ルールと推奨ワークフローを定めたものです。

---

## 1. プロジェクト基本構成
- **Rust Core (`crates/cloth_core`)**:
  - wgpu (WGSL) ベースのXPBD物理シミュレーションコアおよび `.jsonl.gz` デバッグレコーダー。
- **PyO3 バインディング (`crates/cloth_py` -> `taremin_cloth_core`)**:
  - Python拡張モジュール（C-extension）。
- **Python アドオン & ツール層 (`python/taremin_cloth`)**:
  - BlenderアドオンUI/オペレーター、およびBlender非依存の解析・レンダラー・CLIツール群。

---

## 2. デバッグ・再現の鉄則（重要）

> [!IMPORTANT]
> **「ログの確認・再現・可視化にBlender（`bpy`）を起動しない」**
> - Blenderの起動は数秒〜十数秒の遅延とプロセス管理のオーバーヘッドを生みます。
> - 問題の再現、サブステップ解析、貫通確認レンダリング、テストケース作成はすべて **CLIツール (`python -m taremin_cloth.log_tools`)** および **Pythonテストコード** 上で完結させてください。
>
> **「Blenderシミュレーション検証時は `sim.step()` を直接呼ばず、共通関数 `step_cloth_scene` を使用する」**
> - `sim.step()` のみを単独で呼ぶと、UI実行時に毎フレーム実行されるパラメータ同期（`sync_cloth_parameters`）やコライダー同期（`sync_colliders`）がバイパスされ、アドオンUI実行時の挙動（パラメータ再設定の副作用など）を検知できません。
> - テストや再現スクリプトを作成する際は、必ず `from taremin_cloth import step_cloth_scene` を呼び出し、本番と完全に同一のライフサイクルで検証してください。
>
> **「push前・コミット最終検証では必ず `python run_tests.py --pre-push` を実行する」**
> - `python run_tests.py --ci` のみでは GPU レーン分離・バイナリ鮮度・クロスバックエンド差分（DX12 / Vulkan）・各種静的監査が検証されません。
> - リモートへ push する前、およびコミット完了前の最終ゲートとして、必ず `python run_tests.py --pre-push`（Rust 側を変更した場合は `--pre-push --build`）を実行し、Rust（DX12 / Vulkan）・Python スタンドアロン（`software-gpu-lane` + `TAREMIN_CLOTH_FORBID_GPU=1`）・全静的監査の通過を確認してください。

---

## 3. 基本ビルド＆テストコマンド

```powershell
# 1. Rustコアの単体テスト & WGSL構造体アライメント自動検証テスト
cargo test

# 2. PyO3 モジュールのビルドと配置
cargo build --release -p taremin_cloth_core
Copy-Item "target/release/taremin_cloth_core.dll" "taremin_cloth_core.pyd" -Force
Copy-Item "target/release/taremin_cloth_core.dll" "python/taremin_cloth/taremin_cloth_core.pyd" -Force

# 3. Python側の主要単体・統合テストの実行（並列・高速スタンドアロン・Blender不要）
# 【push前推奨】Rust(DX12/Vulkan)・Python(GPUレーン分離+CPUレーンGPU禁止)・全静的監査を一括再現
python run_tests.py --pre-push
# ソース変更後の自動ビルド付きで実行する場合
python run_tests.py --pre-push --build
# 【軽量】GitHub Actions CIと同一の最小隔離環境（.venv_ci）でPythonスタンドアロンテストのみ実行（既定ワーカー数は CPU コア数の半分・最大 4）
python run_tests.py --ci
# ワーカー数や実行粒度を指定して実行（--workers 1 / -j 1 で順次実行にフォールバック）
python run_tests.py --ci -j 4
python run_tests.py --ci --granularity file
# 共有キュー + 常駐ワーカーランナーを直接実行する場合
python -m tools.parallel_unittest --standalone
# 特定のテストモジュールだけをピンポイントで試行錯誤
python run_tests.py --ci -t test_quick_pinning.py
python run_tests.py --ci -t test_i18n.py

# i18n 翻訳完全性監査（未登録 description / name / label / dead keys 検知・Blender不要）
python tools/audit_i18n.py

# プロトコル整合性監査（Blender/Python/Rust/WGSL間のパラメータ定義・型・孤立チェック・Blender不要）
python tools/audit_protocol.py --check

# 関数引数安全規約監査（キーワード専用引数・ブールトラップ検知・Blender不要）
python tools/audit_function_args.py --check

# リプレイ網羅性静的監査（PyO3ミューテータ・dispatch録画ガード・Python engine AST呼び出しの漏れ検知・Blender不要）
python tools/audit_replay_coverage.py --check

# テストレーンGPU分類漏れ監査（CPUレーンにGPU実行テストが混入していないか検査・Blender不要）
python tools/audit_test_lanes.py --check

# GPU バックエンド/制御用環境変数（CI再現・クロスバックエンド確認用）
#   TAREMIN_CLOTH_BACKEND=vulkan|dx12          : 既定GPUバックエンドの上書き
#   TAREMIN_CLOTH_FORCE_SOFTWARE_GPU=1         : WARP / Lavapipe 等のソフトウェアGPUを強制選択
#   TAREMIN_CLOTH_FORBID_GPU=1                 : GPU初期化を禁止（CPU専用レーン誤呼出の検知用）

# または現在の環境上で直接実行
python -m unittest tests/core/test_mesh_analysis.py
python -m unittest tests/core/test_mesh_renderer.py
python -m unittest tests/core/test_replayer_standalone.py
python -m unittest tests/core/test_debug_recorder.py
python -m unittest tests/core/test_sdf_baker_gpu.py
# または core ディレクトリ配下を一括実行
python -m unittest discover -s tests/core -t .

# 4. Blenderアドオン結合・E2Eテストの実行（tools/blender_manager による自動解決）
# 既定では Blender 実環境が必要なテストのみを並列実行（既定ワーカー数 2、--all でスタンドアロン含め全実行）
python run_tests.py
python run_tests.py --all -j 2
python run_tests.py --test test_simulation_e2e.py
python run_tests.py --test test_hood_self_collision_e2e.py

# 5. Pattern_Hood 性能・自己衝突品質 定点観測ベンチマーク
python benchmarks/benchmark_hood.py --scenario both
```


---

## 4. 推奨デバッグワークフロー（問題発生時）

シミュレーション中の破綻（貫通、裏返り、速度発散など）が発生した場合、以下の手順で最小テストケースを即座に構築してアルゴリズム修正に臨んでください。

### Step 1: ログの異常スキャン
```bash
python -m taremin_cloth.log_tools inspect path/to/cloth_debug.jsonl.gz
```
- 変位スパイクや急加速、NaNが起きたフレーム番号（例: Frame 71）が特定されます。

### Step 2: 貫通可視化レンダリング（0.1秒）
```bash
python -m taremin_cloth.log_tools render path/to/cloth_debug.jsonl.gz --frame 71 --color-by intersections --output scratch/f71.png
```
- **自己衝突・貫通の確認および Walkthrough での非貫通報告には、必ず `--color-by intersections`（および `find_triangle_intersections`）を使用してください**。
  - 自己交差面＝マゼンタ、自己交差線分＝黄（X-ray透視対応）／ コライダー貫通面＝オレンジ、コライダー交差線分＝赤 ／ 両方該当＝クリムゾン。非交差面は表面白・裏面淡青グレーで描画されます。
  - 縫合スプリング（`sewing_springs`）で結合された頂点クラスタを共有する型紙境界の隣接面は既定で除外されます（生カウントを含めたい場合は `--include-sewn-adjacent`、縫合線を重畳表示したい場合は `--show-sewing` を指定）。
  - 従来のデフォルト表示（`--color-by none`: 表面白・裏面赤）は法線反転や布の裏返り確認用であり、表同士の貫通や遮蔽部の交差を見逃し、正常な裏地を誤検出するため、**貫通判定の根拠に赤ピクセルを使用しないでください**。

### Step 3: 最小限の再現テストスクリプトを自動生成
```bash
python -m taremin_cloth.log_tools make-test path/to/cloth_debug.jsonl.gz --frame 71 --output tests/test_issue_f71.py
```
- 直前数フレーム（Frame 68〜71）だけを切り出した極小データと、自己完結型の `unittest.TestCase` が自動作成されます。

### Step 4: 高速TDDループ（Blender不要）
```bash
# 生成されたテストを実行（ミリ秒〜数秒で完了）
python -m unittest tests/test_issue_f71.py
```
- Rust側のWGSLシェーダーや拘束解決コードを修正し、テストが PASS するまで素早くイテレーションを回します。

### Step 5: サブステップ顕微鏡解析（必要に応じて）
- `ClothReplayer.trace_substeps(frame_idx)` を呼び出し、該当フレーム内のサブステップ 1〜10 の最大変位・最大速度推移を1ステップ刻みで確認します。

### Step 6: パス別ボトルネック特定（性能問題時のみ・任意）
- 実経過時間では分離できないパス別コストは、診断専用のGPU時刻問い合わせで特定する（既定で無効のため本番性能への影響なし）。内部は `wgpu-profiler 0.20系` 委譲の非同期回収である。
```python
ok = sim.set_profiling_enabled(True)  # TIMESTAMP_QUERY非対応環境ではFalseを返す
sim.step(dt, substeps)
for name, ms in sim.take_profile():
    print(name, ms)
sim.save_profile_trace("scratch/trace.json")  # chrome://tracing で開ける
```
- ログ再現での定型手順（壁時計併記・trace保存）: `python -m taremin_cloth.log_tools profile input.jsonl.gz -f 71 -o trace.json`
- Blender本番経路では `engine.runner.set_profiling_enabled_all/take_profiles/save_profile_traces` を使用する。
- 記録対象: `predict` / `solver_iter` / `sc_normals` / `hash_*` 6相 / `edge_hash_*` 6相 / `sc_solve` / `sc_solve_ee` / `sc_apply`（ペアキャッシュ使用時は `pair_*`）/ `update_vel` 等。自己衝突系は `self_collision_Outer` 親スコープ配下にネストされる。
- `take_profile` は最大数フレーム遅延の非同期回収のため、計測時のみ有効化すること。親は包含時間のため、平坦合計は二重計上になる。正味評価は `engine.profiling.aggregate_profile` の正味合計（親除外）または親1件で行うこと。
- 壁時計の初回はパイプライン遅延生成を含むため、比較時は2フレーム目以降を用いること。

---

## 5. CLIツール (`log_tools`) コマンドリファレンス

| コマンド | 説明 | 例 |
|---|---|---|
| `inspect` | ログ全体の異常値を走査してサマリー表示 | `python -m taremin_cloth.log_tools inspect input.jsonl.gz` |
| `slice` | 指定フレーム区間を切り出して新しい極小ログを作成 | `python -m taremin_cloth.log_tools slice input.jsonl.gz --start 68 --end 74 -o sliced.jsonl.gz` |
| `make-test` | 自己完結型 unittest テストスクリプトを自動生成 | `python -m taremin_cloth.log_tools make-test input.jsonl.gz -f 71 -o tests/test_f71.py` |
| `render` | 指定フレームまたは連番・APNG動画をレンダリング（縫合線・コライダー自動表示、交差面/交差線分ハイライト、速度・歪み・法線ヒートマップ対応、Blender不要） | `python -m taremin_cloth.log_tools render input.jsonl.gz -f 71 --color-by intersections -o f71_isect.png`<br>`python -m taremin_cloth.log_tools render input.jsonl.gz -f 71 -o f71.png`<br>`python -m taremin_cloth.log_tools render input.jsonl.gz --frames all --format apng -o anim.png`<br>`python -m taremin_cloth.log_tools render input.jsonl.gz -f 20 --color-by velocity -o vel.png`<br>`python -m taremin_cloth.log_tools render input.jsonl.gz -f 40 --color-by strain -o strain.png` |
| `render-coloring` | 制約グラフ彩色（Welsh-Powell法）を可視化レンダリング | `python -m taremin_cloth.log_tools render-coloring input.jsonl.gz --type distance -o coloring.png` |
| `check-intersections` | 指定フレームの自己交差三角形ペアを検出（`--with-colliders` でコライダー交差も併検） | `python -m taremin_cloth.log_tools check-intersections input.jsonl.gz -f 71 --with-colliders` |
| `diff` | 2つのシミュレーションログ間で頂点位置の差分・誤差を比較 | `python -m taremin_cloth.log_tools diff log1.jsonl.gz log2.jsonl.gz --tolerance 1.0` |
| `export-obj` | 指定フレームをOBJ形式でエクスポート | `python -m taremin_cloth.log_tools export-obj input.jsonl.gz -f 71 -o f71.obj` |
| `watch` | 条件付きブレーク付きリプレイで最初のHitフレームを特定し前後を切り出す | `python -m taremin_cloth.log_tools watch input.jsonl.gz --stop-on "disp>5,vt_sat" -o hit.jsonl.gz` |
| `audit` | cache ON/OFFの2本ログからPairCache見逃しを定量化 | `python -m taremin_cloth.log_tools audit cache.jsonl.gz direct.jsonl.gz --tolerance 1.0` |
| `audit-pairs` | GPU収集ペアとCPU真値のカバレッジ分類 (hit/stale/horizon/other/飽和) | `python -m taremin_cloth.log_tools audit-pairs input.jsonl.gz -f 71` |
| `audit-cache` | 同一ログのON/OFF再現で貫通起因を判定 (再記録不要) | `python -m taremin_cloth.log_tools audit-cache input.jsonl.gz -f 71 --lookback 3` |
| `profile` | 指定区間をGPU計測付きでリプレイし壁時計と内訳表示・trace保存 | `python -m taremin_cloth.log_tools profile input.jsonl.gz -f 71 -o trace.json` |
| `coverage` | エンジンコア機能・API・パラメータのBlender/独立GUI実装率を測定・比較（3軸カバレッジ監査） | `python -m taremin_cloth.log_tools coverage`<br>`python tools/audit_feature_coverage.py --format markdown` |
| `check-protocol` | Python-Rust-wgpu間のパラメータ定義・型・孤立を4層突合監査 | `python -m taremin_cloth.log_tools check-protocol`<br>`python tools/audit_protocol.py --check` |
| `audit_i18n` | UI/プロパティの description・name・選択肢の未翻訳およびデッドキーをAST解析で完全監査 | `python tools/audit_i18n.py`<br>`python tools/audit_i18n.py --check` |
| `audit_args` | 関数の引数順序ミス防止・ブールトラップ・キーワード専用引数規約をAST解析で監査 | `python tools/audit_function_args.py`<br>`python tools/audit_function_args.py --check` |
| `audit_replay` | PyO3ミューテータ・`dispatch.rs`・Python側呼び出しの記録抜けを静的AST監査 | `python tools/audit_replay_coverage.py --check` |
| `audit_test_lanes` | `parallel_unittest` の CPU レーンに GPU 実行テストが誤分類されていないかAST監査 | `python tools/audit_test_lanes.py --check` |

> [!TIP]
> **スパース記録 (2階層ロギング)**: `sim.set_debug_recording_options(full_stride=5, ring_size=3, lookahead=2, enable_triggers=True)` で間引きフル保存+トリガー時文脈復元。スタブ区間は `checkpoint`（座標・状態スナップショット）を省略し `commands` と `stats` のみを記録する (`inspect` はstats表示、`render/check/export-obj` は近傍フルを案内、`replay_range/replay_until/slice_debug_log` は `Header.initial_checkpoint` または最寄りのフル `SimCheckpoint` からコマンド列を逐次再生して入力連続性を保つ)。デバッグログは v4 Command Log × Checkpoint 形式（`version: 4` の `Header` + `Asset` + `Frame`）で保存される。
>
> [!TIP]
> **grab解放後の残存貫通の切り分け**: `watch --stop-on intersections --require-release --persist 5` で解放後の持続貫通を特定し、`audit-cache` でキャッシュ起因かを判定する (grab中の瞬間貫通は除外される)。

---

## 6. Blender結合・E2Eテスト運用ガイド (`tools/blender_manager.py`)

Blender API (`bpy`) に依存する統合テスト（オペレーター登録、頂点グループピン設定、縫合E2E、タイムライン再生など）の実行や、特定のBlenderバージョンでの検証には、`run_tests.py` および `tools/blender_manager.py` を使用します。

### .blend ファイルのヘッドレス構造解析 (`tools/inspect_blend.py`)
ユーザーから提供された `.blend` ファイルを開かずに、布・コライダー・ボーン構成・頂点数・面数をCLIで瞬時に把握できます：
```bash
python tools/inspect_blend.py path/to/model.blend
```

### Blenderバージョンの自動解決とテスト実行


```bash
# 利用可能なBlender一覧とキャッシュ容量を確認
python run_tests.py --list-blenders

# Blender依存のE2Eテストを実行（未インストールの場合は公式最新LTSを自動DL）
python run_tests.py --test test_simulation_e2e.py

# 特定のBlenderバージョン（例: 5.2 / 4.2 / 3.6）を指定して実行
python run_tests.py --blender 5.2 --test test_simulation_e2e.py
```

### Pythonスクリプトから Blender パスを動的解決する場合

```python
from tools.blender_manager import resolve_blender

# 最新LTS（または指定バージョン）の blender.exe パスを取得（必要に応じて自動DL）
blender_exe = resolve_blender("5.2")  # または resolve_blender("latest-lts")
```
> [!TIP]
> テストスクリプトや検証ツール内で `C:\Blender\...` などのパスをハードコードせず、必ず `tools.blender_manager.resolve_blender()` を利用して実行環境に依存しないパス解決を行ってください。

---

## 7. ドキュメントの保守・ライフサイクル管理基準

本プロジェクトでは、コードと同期して保守される「公式仕様書」と、作業完了後に陳腐化する「一時作業資料」を分離して管理します。

> [!IMPORTANT]
> **「一時的な作業計画書やタスクリストを公式 `docs/` に残さない」**
> - **公式仕様書 (`docs/`)**:
>   - 現在のコードベースの構造・データフロー・物理理論を規定する恒久的なドキュメント（`architecture.md`, `algorithms.md`, `hud.md`, `related_research.md`, `pattern_editor_agent_guide.md`）。
>   - 常に最新の実装状態と100%同期して保守する。
> - **ローカル作業領域 (`docs/internal/`)**:
>   - セッション進行用の一時的な実装計画書（WIP Plans）、タスク消化リスト、一時的な実験レポート。
>   - これらは作業完了後に不要・陳腐化するため、`.gitignore` された `docs/internal/` 配下で管理し、Gitコミット対象から除外する。
>   - 実装が完了して確定した設計・アーキテクチャのみを、正規の仕様書（`docs/architecture.md` 等）に反映する。

---

## 8. アーキテクチャ仕様書の同期運用 (`docs/architecture.md`)

プロジェクトの物理アルゴリズム、GPUデータ構造、パイプライン設計は [docs/architecture.md](docs/architecture.md) に体系化されています。

> [!IMPORTANT]
> **「実装変更とアーキテクチャ仕様書の同期」**
> - 新たな拘束（Constraint）の追加、GPUバッファレイアウト（`SimParams`, `GpuVertex` 等）の変更、またはパイプライン設計の改修を行う際は、必ず [docs/architecture.md](docs/architecture.md) の記述を最新の実装に合わせて更新・同期してください。
> - 仕様とコードが乖離することを防ぎ、将来のAIエージェントおよび開発者が常に最新の設計意図を正確に把握できるように保守します。

---

## 9. アルゴリズム設計仕様書の参照と却下済み判断の再提案防止 (`docs/algorithms.md`)

Taremin Cloth の詳細な物理計算理論、接触・衝突判定（V-T, E-E, CCD）、Coupled XPBDの協調収束設計、および学術参考文献（一次資料リンク付き）は [docs/algorithms.md](docs/algorithms.md) に集約されています。

すべてのAIエージェントおよび開発者は、アルゴリズムの提案や不具合修正に臨む前に必ず [docs/algorithms.md](docs/algorithms.md) を確認し、以下の2原則を厳守してください：

### 原則 1: 過去に却下・破綻が確認されたアプローチの安易な再採用防止 (Anti-Patterns)
過去の議論および実機検証において不具合や破綻を招くことが判明した以下のアプローチを、**原因の特定・不変条件の検証なしに場当たり的な応急処置として再採用してはなりません**（詳細は [docs/algorithms.md 第4章](docs/algorithms.md#4-却下された判断アンチパターン一覧-rejected-approaches--anti-patterns) を参照）：

#### A. 絶対禁止（GPU/並行計算上の破綻・環境障害を直接招くもの）
1. ❌ **V-T / E-E 作用・反作用分配における相手頂点への無同期書き込み**: GPU並列競合（Race Condition）によりメッシュ崩壊を引き起こすため禁止（相手頂点へ書き込む場合は固定小数点 `atomicAdd` 等の競合安全な機構を使用すること）。
2. ❌ **空ワークグループ（`0 count`）間接ディスパッチ**: D3D12/Vulkan 環境で GPU ドライバの TDR・画面暗転を引き起こすため禁止。

#### B. 原則禁止（無根拠な応急処置の禁止・合理的根拠がある場合は比較検討可）
3. ⚠️ **面法線（表側）方向への一律押し戻し**: 自己衝突での裏返り・多重折り畳み時に食い込みを加速させるため原則禁止（幾何学最短距離ベクトルおよびトポロジーCCDを基本とすること）。
4. ⚠️ **コライダー貫通時の法線方向直立リカバリー**: 球体突き上げ時に布が球状に膨らむエンバグを招いたため原則禁止。
5. ⚠️ **CCD（連続衝突判定）変位の無根拠な一律間引き (`relief_factor` 等)**: 単発・高速衝突における1ステップ非貫通および脱出可能性を損なうため原則禁止（過去の雑な一律削減 `0.2` 等を再採用しないこと）。ただし、**1ステップ非貫通等の既存回帰テストと物理整合性を維持したうえで合理的根拠と実測比較を示せる場合**（例: 位置補正と速度フィードバックの分離減衰、多方向・挟み込み時の過補正正規化、V-T/E-E 個別設計など）は例外として比較提案・検証してよい。
6. ⚠️ **形状変形モディファイアの無差別バイパス**: ラティス等の形状変更を無視するとコリジョン形状と不整合が生じるため原則禁止。

> [!NOTE]
> **比較調査・原因報告時の扱い**: B群（原則禁止）に該当する変更であっても、アブレーションや原因切り分けで挙動差が観測された事実や、不変条件を満たす根拠付きの代替案は候補から除外せず、トレードオフと検証条件を添えてユーザーへ報告すること（合意なく本番仕様として無断採用しないこと）。

### 原則 2: 不具合修正時の「本来の理想とするアルゴリズムからの乖離」チェック
眼前のバグや貫通を応急処置（ホットフィックス）するあまり、アドホックな値調整や打ち消し処理によって**本来の理想とする物理アルゴリズムから実装が離れていないか**を常にチェックしてください（詳細は [docs/algorithms.md 第5章](docs/algorithms.md#5-本来の理想とする物理アルゴリズムと現在実装との乖離チェック-gap-analysis--compromises) を参照）：
- [ ] **物理保存則**: エネルギー保存や運動量保存、対称性が崩れていないか？
- [ ] **幾何学的整合性**: 物理的な力や最短幾何ベクトルではなく、恣意的なマジックナンバーや非物理的な位置テレポートで誤魔化していないか？
- [ ] **Coupled収束ループの調和**: 拘束解決ループの内外の配置（Coupled XPBD）において、エッジ過剰伸長や不自然な伸びを招く構造になっていないか？
- [ ] **妥協点の明文化**: パフォーマンス制約等でやむを得ず理想と乖離した妥協実装を行う場合は、必ず [docs/algorithms.md](docs/algorithms.md) の「乖離分析」セクションに理由・トレードオフ・将来の改善策を記録すること。

---

## 10. 共通ユーティリティの利用義務と車輪の再発明禁止 (Code Reuse & Anti-Duplication)

> [!IMPORTANT]
> **「メッシュ抽出・評価メッシュ取得・ビュー制御をインラインで手動直書きしない」**
> - Blender API (`foreach_get` や `calc_loop_triangles`、画面再描画ループ等) を使った定型処理を各オペレーターやエンジン内にインラインでコピペ実装することを禁止します。
> - 必ず `taremin_cloth.utils` または共通モジュールに定義された関数を利用し、ロジックの一元性を保ってください。

### 共通ユーティリティ利用基準

| 用途 | ❌ 禁止アプローチ (直書き・重複) | ⭕ 必須アプローチ (共通ユーティリティ) |
|---|---|---|
| **布メッシュ全データ抽出** | 各所で `foreach_get("co")`、`calc_loop_triangles()`、エッジ分類、ピンウェイトを手動ループ | `from taremin_cloth.utils.mesh_extract import extract_cloth_mesh_data` |
| **汎用メッシュ頂点・面抽出** | 各所で `foreach_get("co")` や `loop_triangles.foreach_get` を直書き | `from taremin_cloth.utils.mesh_extract import extract_mesh_vertices_and_triangles` |
| **ピンウェイト・質量計算** | `vertex_groups.get()` と頂点ループでインバースマスを手動計算 | `from taremin_cloth.utils.mesh_extract import get_pin_inv_masses` |
| **3Dビュー再描画** | `for area in context.screen.areas: area.tag_redraw()` を手動ループ | `from taremin_cloth.utils.view3d import tag_redraw_view3d` |
| **アニメーション停止** | `bpy.ops.screen.animation_cancel()` を try-except で手動呼び出し | `from taremin_cloth.utils.view3d import stop_animation` |
| **モーダル操作判定・クリック/ドラッグ区別** | `event.type`/`event.value` の直書き分散や独自抑止フラグの再発明 | `from taremin_cloth.utils.modal_event import is_left_press, is_left_release, PressDragTracker` |

### 実装前チェックリスト (Pre-Implementation Check)
コードを追加・修正する前に、すべてのAIエージェントおよび開発者は必ず以下の点検を行ってください：
1. 「これから書こうとしている処理（メッシュデータ取得・幾何変換・Blender操作など）は、すでに `taremin_cloth.utils` や既存モジュールに存在しないか？」を `grep_search` 等で確認すること。
2. 複数箇所で同一または類似の処理が必要になった場合、インラインで重複実装せず、必ず `utils/` に共通関数として定義・分離すること。

### 関数引数のキーワード専用化規約 (Keyword-Only Arguments & Boolean Trap Prevention)
Python側で定義する関数における引数の順序ミスやブールトラップを防止するため、以下の規約を遵守してください：
1. **主語となる対象（1〜2個）以外は `*,` 以降のキーワード専用引数にする**:
   - オプショナル引数（デフォルト値付き）やフラグ（`bool`）は、必ず `*,` より後ろに定義してください。
   - 例: `def step_cloth_scene(scene, *, dt=1/60, update_mesh=True):`
2. **位置引数の故意な維持（除外指定）**:
   - `lerp(a, b, t)` や `clamp(val, min_val, max_val)` など、数学的に自明な順序を持つ低レイヤー関数の場合は、`@allow_positional` デコレータ（`taremin_cloth.utils`）を付与するか、行末に `# audit: allow-positional` を記載してください（実行時オーバーヘッドは 0 ナノ秒です）。
3. **Blender API規約メソッドの例外**:
   - `execute(self, context)` や `modal`、プロパティ更新コールバックなどのBlender側から位置引数で呼び出される関数はキーワード専用化の対象外です。
4. **監査ツールによる検証**:
   - コミット前に `python tools/audit_function_args.py` で引数設計規約に違反していないかを検証してください（`python run_tests.py --pre-push` でも全静的監査を一括検証できます）。

---

## 11. リリース運用ガイドライン (`tools/release.py`)

本プロジェクトでは、バージョン更新・事前テスト・Gitコミット・タグ付け・GitHub Actions自動リリース連携をワンストップで行うCLIツール `tools/release.py` を配備しています。

### 基本コマンド例

```bash
# 対話型メニューで次のバージョンを選択して実行
python tools/release.py

# パッチリリース (例: 0.0.1 -> 0.0.2)
python tools/release.py patch

# マイナーリリース (例: 0.0.1 -> 0.1.0)
python tools/release.py minor

# メジャーリリース (例: 0.0.1 -> 1.0.0)
python tools/release.py major

# メジャーのベータ / RC (例: 0.0.1 -> 1.0.0-beta.1 / 1.0.0-rc.1)
python tools/release.py major-beta
python tools/release.py major-rc

# マイナーのベータ / RC (例: 0.0.1 -> 0.1.0-beta.1 / 0.1.0-rc.1)
python tools/release.py minor-beta
python tools/release.py minor-rc

# プレリリース番号のインクリメント (例: 1.0.0-beta.1 -> 1.0.0-beta.2)
python tools/release.py next

# プレリリースから本番版への昇格 (例: 1.0.0-rc.1 -> 1.0.0)
python tools/release.py release

# 任意バージョン直接指定
python tools/release.py 0.0.1
```

### 主要オプション

| オプション | 説明 |
|---|---|
| `--dry-run` | ファイル変更やGit操作を行わず、動作内容をシミュレーション表示 |
| `--check` | 各ファイル（`__init__.py`, `pyproject.toml`, 各 `Cargo.toml`）のバージョン整合性チェックのみ実行 |
| `--skip-tests` | 時間短縮のため品質検証テスト（Rust/Python/Links）をスキップ |
| `--no-push` | Gitリモートプッシュを行わず、ローカルのコミット・タグ作成のみで終了 |
| `-y`, `--yes` | 確認プロンプトをすべて自動承認（CI/自動化向け） |

### リリース自動化の仕組み
1. `tools/release.py` により `__init__.py`、`pyproject.toml`、`Cargo.toml`（3クレート）、`Cargo.lock` が同期更新され、テスト通過後に `chore(release): vX.Y.Z` コミットと `vX.Y.Z` アノテーションタグが作成されます。
2. リモートへタグがプッシュされると、GitHub Actions の `release.yml` が自動起動し、Windows (x64)、Linux (x64)、macOS (Universal) のバイナリが並列ビルドされ、GitHub Releases に各プラットフォーム向けアドオンzipが添付された下書き（Draft）が作成されます（`beta` や `rc` が含まれるタグは Pre-release 属性が付きます。最終確認後にGitHub上で手動公開してください）。

---

## 12. README・ユーザー向けドキュメントの同期運用 (`README.md`)

プロジェクトの構成図や操作手順は [README.md](README.md) に記載されています。

> [!IMPORTANT]
> **「構成変更・機能追加とREADMEの同期」**
> - パッケージ・モジュール構成の変更（新設・移動・分割）、ユーザー操作手順の変更（キー操作・UI項目の追加/変更）、新機能の追加を行う際は、必ず README の該当箇所（プロジェクト構成図・操作手順）を最新の実装に合わせて更新・同期してください。
> - 背景: 構成図が `python/` 再配置前の平面レイアウトのまま放置され、実態と乖離した事例がありました。第8章の仕様書同期と同様、ドキュメントの陳腐化を防ぎます。

---

## 13. HUD表示指針の遵守 (`docs/hud.md`)

3DビューポートのHUD/オーバーレイ表示内容と描画方法は [docs/hud.md](docs/hud.md) に集約されています。

> [!IMPORTANT]
> **「HUD描画の直書き禁止と指針同期」**
> - 背景クアッド・`blf` 定型処理・ブラシ分岐を `draw_callback_2d` や `ops/interactive.py` に直書きせず、必ず `utils/drawing.py` の共通ヘルパーおよび `brush.get_brush_hud_info()` 経由で表示すること。
> - 表示分類の追加・Theme値の変更・新ブラシのHUD対応を行う際は、必ず [docs/hud.md](docs/hud.md) を最新の実装に合わせて更新・同期してください。

---

## 14. 型紙エディタ衣服制作・再現ワークフロー (`docs/pattern_editor_agent_guide.md`)

パターンエディタの公式 API・ツール操作のみを用いた全体 8 工程（事前計測〜2D 作図〜縫合〜3D 配置〜ビルド〜物理〜監査〜Quad リメッシュ）、自己交差検出時の原因究明・修正ループ、素体断面実測値、初期交差ゼロ化の配置基準、および本番物理設定との同期手順は [docs/pattern_editor_agent_guide.md](docs/pattern_editor_agent_guide.md) にまとめています。

> [!IMPORTANT]
> **「パターンエディタで衣服を作成する際は自己交差 0 と本番物理設定の同期を確認する」**
> - `BUILD` 時点および `AUDIT` 時点の自己交差 0 を必須ゲートとし、自己交差が残る場合は同ガイド第 6 章の手順（設定・トポロジ確認 → 初発フレーム特定 → 型紙/配置/分割ピッチへの差し戻し修正 → 全除外時のみ第 4 章のエンジン調査へ引継）に従って解消してください。
> - 検証・工程再生には `python tools/pattern_workflow_showcase.py --garment all --apng` および [tools/blender_workflow_player.py](tools/blender_workflow_player.py) を使用してください。


