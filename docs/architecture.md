# Taremin Cloth 技術設計・アーキテクチャ仕様書 (Technical Architecture & Specification)

本ドキュメントは、Blender向けGPU加速XPBD布シミュレータ「Taremin Cloth」のシステムアーキテクチャ、物理計算アルゴリズム、GPUデータ構造、およびテスト・品質設計方針を網羅的に定義した技術仕様書です。

---

## 1. システムアーキテクチャ概要

Taremin Cloth は、GPUコンピュートパイプライン（wgpu / WGSL）を活用したゼロコピー物理シミュレータコアと、Blender Python (`bpy`) 上のオペレーターおよびパネルUI層を分離したハイブリッド構成を採用しています。

```mermaid
graph TD
    BlenderMesh[Blender Mesh ジオメトリ] -->|ゼロコピー抽出| PythonLayer[Python アドオン層<br>taremin_cloth]
    PythonLayer -->|NumPy 配列渡| PyO3Binding[PyO3 C-Extension<br>taremin_cloth_core]
    PyO3Binding -->|Rust ポインタ渡| RustCore[Rust XPBD コア<br>cloth_core]
    RustCore -->|WGSL コンピュート| GPU[GPU / wgpu<br>DirectX 12 / Vulkan / Metal]
    GPU -->|非同期/同期 Readback| PyO3Binding
    PyO3Binding -->|foreach_set 座標更新| BlenderMesh
```

### 1.1 コンポーネント構成と技術選定

| コンポーネント | 技術 | 役割・選定理由 |
| :--- | :--- | :--- |
| **GPU API** | **wgpu (v24.0+)** | WebGPU仕様準拠のRust実装。DirectX 12, Vulkan, Metalへ自動抽象化し、ベンダー非依存（NVIDIA / AMD / Intel / Apple Silicon）で動作。 |
| **Shader言語** | **WGSL (WebGPU Shading Language)** | wgpu標準のコンピュートシェーダー言語。 |
| **ネイティブコア** | **Rust (2021 edition)** | メモリ安全性、並列処理性能、マルチプラットフォーム（Windows, Linux, macOS）対応。 |
| **Pythonバインディング** | **PyO3 + rust-numpy** | Blender PythonとRust間でNumPy配列メモリをゼロコピー転送。 |
| **ビルド基盤** | **Maturin** | RustクレートをBlenderから直接利用可能な拡張モジュール（`.pyd` / `.so`）として自動ビルド。 |
| **アドオンUI/連携** | **Blender Python (`bpy`)** | Blender 3.6 LTS / 4.x / 5.x 対応。モーダルオペレーター、NパネルUI、アニメーションドライバー統合。 |

### 1.2 シミュレーション実行パイプラインとフレーム進行ライフサイクル

シミュレーションの1フレーム進行ライフサイクルは、モーダルオペレーター（インタラクティブモード）、タイムライン再生ハンドラー、およびE2Eテスト環境の間で完全に同一の挙動を保証するため、共通関数 `step_cloth_scene` および `step_cloth_object` （`engine/runner.py`）に一元集約されています。

```mermaid
sequenceDiagram
    autonumber
    actor User as モーダルUI / タイムライン / テスト / 独立GUI
    participant Runner as step_cloth_scene / cloth_gui
    participant Anim as anim_driver
    participant SyncCol as sync_colliders
    participant SyncParam as sync_cloth_parameters & pins
    participant GPU as ClothSimulator (wgpu)
    participant Mesh as Blender Mesh / egui

    User->>Runner: 呼び出し (dt, anim_frame, ...)
    Runner->>Anim: コライダーアニメーション駆動
    opt コライダー変形時
        Runner->>Runner: view_layer.update() & depsgraph再取得
    end
    Runner->>SyncCol: コライダーSDF / メッシュ同期
    Runner->>SyncParam: パラメータ・剛性・ピン同期
    Runner->>GPU: sim.step(dt, substeps=None)
    Note over GPU: コア内部で CFL / 重力 / 外力による適応サブステップ自動判定
    opt update_mesh=True
        Runner->>GPU: sim.get_positions(coords) [ゼロオーバーヘッドキャッシュ]
        Runner->>Mesh: foreach_set("co") / egui 描画
    end
    Runner-->>User: (sim, coords) を返却
```

- **`step_cloth_object(obj, scene, dt, ...)`**:
  単一布オブジェクトに対する完全な同期・物理ステップ・メッシュ更新ライフサイクル。
- **`step_cloth_scene(scene, dt, anim_frame, ...)`**:
  シーン内のコライダーアニメーションを一括更新し、指定（または全）布オブジェクトに対して `step_cloth_object` を実行。テストや検証スクリプトでもこの関数を呼ぶことで、UI実行時と100%同一の物理・パラメータ同期環境で検証が可能。
- **コア一元管理の適応サブステップ**:
  サブステップ数の動的判定は Python 層ではなく Rust 物理コア（`cloth_core`）内で CFL 条件・重力フロア・ヒステリシスに基づいて自動計算されます。Blender アドオンと独立 GUI（`cloth_gui`）の双方が同一のコアロジックを共有し、`sim.step(dt, substeps=None)` の単一呼び出しで最適化されたステップ数が自動適用されます。

### 1.3 タイムライン再生とポイントキャッシュ管理 (Timeline & Point Cache)

タイムライン再生（`frame_change_post` ハンドラー）は、事前のベイクによってメモリへ保存された `_timeline_frame_cache` を参照する**読み取り専用方式**を採用しています（設計とワークフローの詳細は [§8](#8-タイムラインキャッシュとシミュレーションベイク設計-simulation-bake--read-only-playback) を参照）。

- **ハンドラー永続化 (`@_persistent`)**:
  `.blend` ファイルのロード時やシーン再読み込み時にハンドラーがBlenderにより自動削除されるのを防ぐため、`bpy.app.handlers.persistent` で登録します。
- **巻き戻し・ファイル切替時のキャッシュ保護と無効化**:
  ベイク済みキャッシュを保持したまま `scene.frame_start` への巻き戻しやスクラブを行え、`load_pre` / `undo_post` では古いシミュレータとキャッシュを破棄してメモリ不整合を防止します。
- **パラメータ変更の自動検知 (Dirty Cache Invalidation)**:
  主要物理パラメータのハッシュシグネチャ（`get_cloth_params_signature`: 剛性・減衰・重力・レイヤーID・ドレープガイド・紐引き絞り・トポロジー設定等）を照合し、変更時はシミュレータキャッシュを無効化します。
- **UIステータス表示と状態固定**:
  3D ViewportのNパネル（Simulation Bake）に、キャッシュ済みフレーム範囲・概算メモリ使用量を表示します。現在の変形状態のシェイプキー保存（`Save as Shape Key`）にも対応します。

### 1.4 GPU非同期リードバックパイプラインと外部変位連動 (Async Readback & Displacement Feedback)

GPUシミュレーション実行中におけるCPU同期待ち（リードバックブロック）を解消し、高フレームレートを維持するための非同期実行機構です。Blender設定の実験的機能（`enable_async_readback`）で解禁されます。

- **先頭回収・末尾発行パイプライン (`step_cloth_object`)**:
  - 各フレームのステップ開始時に、前フレームでGPUディスパッチされた頂点バッファを `fetch_positions(coords)` で回収し、即座にメッシュへ反映。
  - パラメータ同期およびピン更新後、末尾で `step_async(...)` を発行し、GPU計算の完了を待たずにCPU処理を復帰。
- **内部変位自動回収と外力変位通知 (`note_external_displacement`)**:
  - `fetch_positions` による頂点回収時、Rustコア内部で前回座標との差分から最大変位（`last_step_max_displacement`）および歪み率をネイティブ更新。同期実行と完全に同一の適応サブステップ計算と内部運動追従が、1フレーム遅延の非同期のまま自然に動作。
  - さらに、ブラシ操作時（`SingleGrabTool` / `RangeGrabTool`）のマウスドラッグ量（純粋な外力移動）を `sim.note_external_displacement(frame_disp)` で物理コアへ即時通知。
  - 物理コア内部で `last_step_effective_displacement` にこれらを保持し、CFL条件によるサブステップ数の動的引き上げと、コライダー侵入リスク判定（`is_penetration_risk`）による Coupled XPBD（反復内衝突解決）への自動昇格を即座に連動。これにより、布自体の自由反発（ピン解放時のリバウンド）による過剰な激重化を防ぎつつ、ドラッグ操作時のコライダーすり抜け・貫通を強力に防止。
- **同期保護とフラッシュ (`flush_async_simulation`)**:
  - タイムラインのベイク処理（`bake_cloth_scene`）では物理精度の決定性を保護するため同期モードで実行。
  - モーダル操作終了時やアニメーション停止時には、未回収の非同期フレームを `flush_async_simulation` / `flush_all_async_simulations` で待機・フラッシュし、メッシュ状態の最新性を保証。

### 1.5 3Dビューポート・オーバーレイ描画パイプライン (Drawing & Overlay Pipeline)

3Dビューポート上の視覚的フィードバック（ピン留め頂点、掴み操作ハイライト、縫合ライン、ゴム紐テンション色、操作HUD等）は、`SpaceView3D.draw_handler_add` を利用してGPU直描画されます。

- **シミュレーション実行中（インタラクティブ時）限定ライフサイクル**:
  通常の編集やビューポート操作時のオーバーヘッドを抑えるため、3D描画コールバック（`draw_callback_3d`）および2D描画コールバック（`draw_callback_2d`）は先頭で `_interactive_active` やオーバーレイ状態を検査し、非表示時は早期リターン（Early Return）します。
- **トポロジー・インデックスキャッシュ**:
  - **ピン留め頂点**: `(obj.name, vg_name)` をキーとして頂点インデックスリストをキャッシュ。
  - **縫合エッジ（Loose Edge）**: 孤立辺探索（`mesh.calc_loop_triangles` および全エッジの排他探索）はシミュレーション開始時の初回フレームのみ実行し、インデックスペアを `_sewing_edge_indices_cache` にキャッシュ。以降のフレームでは頂点座標の参照のみを行い、高ポリゴンメッシュにおけるリアルタイムFPS低下を防止。
  - **キャッシュの自動解放**: インタラクティブモード終了時（`set_interactive_active(False)`）にすべてのオーバーレイキャッシュを一括解放。
- **GPUシェーダーキャッシュ**:
  `gpu.shader.from_builtin` による組み込みシェーダー（ポイント・ライン・2Dクアッド）の取得結果をモジュール変数に保持し、毎フレームの例外ハンドリングを伴う名前解決コストを排除。
- **深度テスト（Depth Test Z）とバイアス補正**:
  物陰にある頂点やエッジのオクルージョン判定を行い、深度テスト有効時のZ-fighting（埋没）を解消するため、カメラ距離に応じた微小な手前方向オフセット（`apply_view_depth_bias`）を適用。
- **HUD表示指針**:
  表示内容の分類・Theme値・共通ヘルパーの使用義務・ブラシ状態の供給I/Fは [docs/hud.md](hud.md) に集約。本節との乖離を防ぐため、詳細はhud.mdを正本とする。

### 1.6 GPUリソース初期化と共有パイプラインキャッシュ (Shared Pipeline Cache)

`ClothSimulator` 生成時 (インタラクティブモード起動の「GPUを初期化中...」段階) の待ち時間の大半は、WGSL 16 本・コンピュートパイプライン 23 本のコンパイル (実測約 5.5 秒) でした。メッシュ非依存部分をプロセス全体で共有し、未使用機能を遅延生成することで、初回約 1 秒・2 個目以降 1 ミリ秒台に短縮しています。

- **共有単位 (`simulation/pipeline_cache.rs`)**:
  メッシュ非依存物 (シェーダ・BindGroupLayout・コンピュートパイプライン) を `(デバイス世代, workgroup_size, コンテキスト同一性)` キーの `SharedPipelines` として保持。per-sim 側 (`GpuClothSimulator`) はバッファと BindGroup のみを持つ。同一 BGL オブジェクトを使い回すことでレイアウト互換性を構造的に保証する。
- **常時 (eager) 8 本**:
  predict / distance / bending / sewing / pin / collision / update_vel / extract_positions。いずれも毎フレーム到達し得るため初回に生成する。
- **遅延 (lazy) 15 本**:
  Atomic ソルバー対 (`solver_mode == 1` 時のみ) / PairCache 3 本 (`enable_pair_cache` 時のみ) / Edge 衝突 (`enable_edge_collision` 時のみ) / 自己衝突 3 本 + 空間ハッシュ 6 本 (`enable_self_collision` 時のみ)。`set_enable_*()` およびディスパッチ到達時に `ensure_*()` で生成するため、初回有効化のフレームに約 0.3〜3 秒の1回限りのヒッチが発生する。
- **デバイス差し替えおよび Device Lost 時の無効化・自動復旧**:
  `set_gpu_device` (`GpuContext::init_or_reset`) でデバイス世代カウンタを進め、旧世代エントリを除去する。既存 sim は自前の `Arc` を保持するため動作継続し、新規 sim は新世代で構築される。また `create_device_async` では `set_device_lost_callback` / `on_uncaptured_error` によりインスタンス単位で `device_lost` 状態を追跡し、喪失後は `GpuContext::get_or_init()` 呼び出し時に直近のデバイス設定で自動再初期化して後続シミュレーションへの連鎖失敗を遮断する。
- **計測 API**:
  `ClothSimulator.get_build_timings()` (生成時内訳) および `shared_pipeline_cache_info()` (キャッシュ診断) で起動時間を検証可能。Blender を起動せず `python -m taremin_cloth.log_tools` / `tests/core/test_pipeline_cache.py` で回帰計測する。

### 1.7 高性能最適化機構と特化プレビューモード (Performance Optimizations & Specialized Modes)

Blender インタラクティブ操作における実行フレームレートを 20 FPS 台から 60〜120+ FPS へ引き上げるため、ホスト・GPUシェーダー・ビューポート描画にわたる多層最適化および特化モードが導入されています。

#### 1.7.1 GPUシェーダー＆パイプライン最適化
1. **ボーンSDF外接球プリフィルタ (`collision.wgsl`, `simulation/mod.rs`)**:
   - `GpuBoneInfo` の既存アライメントパディング（`aabb_min.w`, `aabb_max.w`, `uvw_scale.w`, `uvw_offset.w`）を活用し、ボーンのワールド外接球中心・半径を格納。
   - `solve_bone_sdf_collision` の先頭で頂点と外接球の二乗距離判定を行い、遠隔ボーンに対する 4×4 逆行列積を 90% 以上バイパス。構造体サイズ・アライメント・テスト（`test_shader_alignment.rs`）を一切壊さずに GPU 負荷を大幅削減。
   - **コライダー三角形・エッジの Morton Code 空間ソート (`simulation/mod.rs`, `mesh.rs`)**:
     - `upload_colliders` においてコライダー三角形を重心 Morton Code 順に空間ソート。16面クラスタの階層境界球（Bounding Sphere）が空間的に密になり、GPU側のクラスタカリング効率が向上。
     - メッシュ初期化時にも `gpu_edges` を Morton Code 順にソートし、コンピュートシェーダー実行時の GPU L1/L2 キャッシュ局所性を向上。
3. **E-E 自己衝突の最短距離二乗先行判定と二分探索遅延評価 (`self_collision_ee_direct.wgsl`)**:
   - 2線分の最短距離の二乗（`dist_sq`）を先に求め、接触閾値（`target_dist_sq`）を超えている安全ペアに対してはトポロジー2ホップ近傍判定（CSR二分探索）を完全にスキップ。実際に侵入・接触しているペアのみに限定して遅延評価。
4. **ハードウェアDMAゼロクリア (`spatial_hash.rs`)**:
   - 空間ハッシュテーブルのカウンタバッファクリアにおいて、コンピュートシェーダー起動を廃止し、`encoder.clear_buffer` による GPU コピーエンジン（DMA）直接ゼロクリアを採用。

#### 1.7.2 特化プレビューモード
1. **Active-Region Sculpt Mode (部分アクティブ・スカルプト)**:
   - スカルプトブラシ操作時、ブラシ影響半径外（`radius * active_scale`）の遠隔頂点をその瞬間の位置で一時ピン固定（`sim.set_pin`）。
   - ブラシ解放時に自動解除。数万頂点規模の大規模衣装でもブラシ周辺の局所領域のみが物理シミュレーションされるため、超高FPSでの滑らかなスカルプト操作を実現。
2. **Quasi-Static Instant Drape Mode (準静的一瞬ドレープ)**:
   - タイムライン再生を行わずに、ワンクリックで重力・衝突・拘束の静止釣り合い形状へ即座に収束させるオペレーター（`taremin_cloth.instant_drape`）。
   - 高減衰（Damping=0.85）かつ小刻みタイムステップで 40 サブステップを一括エンコード実行し、数ミリ秒〜数十ミリ秒で安定ドレープ状態を生成。

---

## 2. 物理シミュレーション仕様 (XPBD)

> [!TIP]
> 各アルゴリズムの詳細な選定理由、Coupled XPBDの協調収束設計、V-T/E-E/CCD接触判定、却下されたアンチパターン、および理想アルゴリズムとの乖離分析については、[docs/algorithms.md](algorithms.md) を参照してください。

### 2.1 適応サブステップ動的制御 (Adaptive Substeps Engine)

高剛性な布シミュレーションや接触・自己衝突処理において、サブステップ数 $`N_{\text{sub}}`$ の選定は安定性と計算パフォーマンスのトレードオフを決定づけます。Taremin Cloth では、これまで Blender Python 層（`runner.py`）に存在していた動的判定ロジックを **Rust 物理コア（`cloth_core`）へ移管・一元化** し、Blender アドオンと独立 GUI（`cloth_gui`）の双方が同一の判定ロジックを利用する統合アーキテクチャを採用しています。

#### 2.1.1 判定ロジックと数理モデル

1. **CFL 条件（Courant-Friedrichs-Lewy Condition）**:
   1サブステップ内の最大頂点変位がメッシュ厚みおよび幾何学的解像度に基づく許容マージン $`\ell_{\text{margin}}`$ を超えないよう、前フレームの最大頂点変位 $`d_{\max}`$ に基づいて必要サブステップ数を算出します。
   極小エッジ（1mm以下）による過度なマージン縮小（発振要因）を防ぐため、`min(0.5 * L_char, thickness)` に下限 `0.0025 m` (2.5mm) を保証します（`dispatch.rs`）：
   $$\ell_{\text{margin}} = \max\left( \min\left( 0.5 \, \ell_{\text{char}}, \; h_{\text{thickness}} \right), \; 0.0025 \right)$$
   $$N_{\text{cfl}} = \left\lceil \frac{d_{\max}}{\ell_{\text{margin}}} \right\rceil$$

2. **重力自由落下フロア (Gravity Free-Fall Floor)**:
   静止状態からの自由落下開始直後など、前フレームの変位が小さい状態から急激な加速が発生する局面での貫通・トンネリングを未然に防ぐため、重力加速度ベクトル $`\mathbf{g}`$ による1フレームあたりの自由落下変位量を下限フロアとして保証します。
   $$N_{\text{grav}} = \left\lceil \sqrt{\frac{0.5 \cdot \|\mathbf{g}\| \cdot \Delta t^2}{\ell_{\text{margin}}}} \right\rceil$$

3. **外力変位通知機構 (`note_external_displacement`)**:
   マウスドラッグ（Grab）やアタッチメントピン、あるいは `sync_colliders` で検出されるコライダーオブジェクト・Bone SDF / Mesh SDF ボーンアニメーションの急激な外部変位が発生した際、ホスト側から即座に変位量 $`d_{\text{ext}}`$ をコアへ通知し、次フレームの判定対象変位に反映させます（`set_adaptive_substep_options` でのパラメータ更新時は、適応機能が有効のまま継続する限り `effective_substeps` のヒステリシス履歴を保持して有効範囲でクランプし、無効化または無効からの切替時のみ履歴および保留中外部変位 `pending_external_displacement` をリセットします）。
   $$d_{\max} \leftarrow \max(d_{\max}, \; d_{\text{ext}})$$

4. **ヒステリシス制御（剛性変動リミットサイクル発振・チャタリング防止）**:
   XPBDではサブステップ数の増減が総反復回数（剛性）の変動を生み、非同期リードバックの1フレーム遅延と結合するとリミットサイクル自励振動を引き起こす可能性があります。これを抑えるため、以下の多段安定化フィルタを適用します：
   - **不感帯 (Deadband)**: 目標値と現在値の差が微小（$`|N_{\text{target}} - N_{\text{prev}}| \le 1`$）である場合はステップ数を変更せず現在値を維持し、量子化チャタリングを抑制。
   - **双方向レート制限**:
     - 通常の自然運動時: 急激な剛性跳ね上がり（引き戻しショック）を防ぐため、上昇時も1フレームあたり最大 $`+2`$ ステップに制限。
     - 急停止・減速時: 剛性の急激な喪失を防ぐため、下降時も1フレームあたり最大 $`-2`$ ステップ（$`-2`$）のレート制限を適用。
   - **緊急引き上げ (Emergency Boost)**: マウスドラッグ等の外部外力（$`d_{\text{ext}} > 0`$）または危険変位（$`d_{\max} > 4 \ell_{\text{margin}}`$）を検知した場合は、衝突貫通抑制を優先して目標値まで引き上げ。

5. **範囲クランプ**:
   $$N_{\text{effective}} = \text{clamp}\left( N_{\text{filtered}}, \; N_{\min}, \; N_{\max} \right)$$
   （既定値: $`N_{\min} = 4, \; N_{\max} = 64`$）

#### 2.1.2 非同期ダブルバッファリングとゼロストールリードバック (Zero-Stall Async Readback)

適応サブステップの変位計測には頂点座標のリードバックが必要ですが、従来の同期的リードバック（`Maintain::Wait`）を毎フレーム挟むと、GPUパイプラインが完全にフラッシュされCPU側で数ミリ秒〜十数ミリ秒の待機ストールが発生し、固定サブステップ時よりもフレームレートが著しく劣化する問題がありました。

Taremin Cloth では、専用の独立ダブルバッファ（`adaptive_staging_buffers: [wgpu::Buffer; 2]`）と `Arc<AtomicU8>` による**完全非同期・ゼロストール回収機構**を採用しています：
1. **シミュレーション提出時の同一エンコーダ統合**:
   シミュレーションパスと同一の `CommandEncoder` 内で専用ステージングバッファへのコンパクトコピー（12B/頂点）をエンコードして `queue.submit()` し、提出直後に `slice.map_async()` を発行して一切待機（`Wait`）せずに即座にCPU制御を返却します。
2. **次フレーム先頭でのノンブロッキング回収**:
   次フレームの `compute_effective_substeps()` 先頭で `device.poll(Maintain::Poll)` とアトミックステータス確認を行い、GPU処理完了済み（`Ready`）のバッファのみ即座に変位差分を計算してアンマップします。
3. **ダブルバッファ衝突の自動スキップ安全弁**:
   連続ステップなどで候補バッファがまだ GPU 実行中の場合、同期待機を行わず当該フレームの抽出コピーをスキップして前回の変位量を維持し、GPU・CPU間のパイプライン並列性を保ちます。
4. **上限・下限クランプの厳守**:
   ユーザーが指定した `max_substeps`（例: 25）を上限ガードとして順守し、静止時・整定時には `min_substeps`（例: 4〜5）までステップ数が低下してGPU負荷を削減します。
5. **CPUキャッシュ再利用**:
   回収された座標は `cached_cpu_positions` にキャッシュされ、Blenderメッシュ反映（`foreach_set("co")`）等で再利用されるため、重複したGPUリードバックを回避します。

### 2.2 サブステップ内の処理シーケンス

1. **位置予測 (Predict Positions)**:
   $$v_i \leftarrow v_i + dt \cdot M^{-1} f_{ext}$$
   $$p_i \leftarrow x_i + dt \cdot v_i$$
   （$`x_i`$: 現在位置, $`p_i`$: 予測位置, $`v_i`$: 速度, $`M`$: 質量行列, $`f_{ext}`$: 重力・空気抵抗・外力）

2. **空間ハッシュ・近傍探索 (Spatial Hashing)**:
   - **動的セルサイズ自動決定**:
     布の幾何学的解像度（最大・平均エッジ長）と物理厚みに応じ、セルサイズを以下の数式により動的に自動算出：
     $$\text{edge-based-size} = \min\left( \max(\text{max-edge-length} \times 0.85, \; \text{mean-edge-length}), \; 0.025 \right)$$
     $$\text{cell-size} = \max\left( \text{thickness} \times 4.0, \; \text{edge-based-size}, \; 0.01 \right)$$
     密なメッシュで三角形中央の死角を排除しつつ、粗大メッシュでセル肥大化によるバケット飽和（ペアキャッシュ枠あふれ等）を防ぐためエッジ由来項に `0.025m` (2.5cm) の上限クランプを設定。
   - **デュアル空間ハッシュパイプライン (Counting Sort 6相)**:
     - **頂点空間ハッシュ (`GpuSpatialHash`)**: 頂点座標 $`p_i`$ をキーとしてセルIDを算出し、V-T（頂点対面）およびマルチレイヤー・仮想粒子V-V接触候補を並列抽出。`algo=0/1` 用（実頂点数 `real_num_vertices`）と `algo=2` 用（仮想粒子含む総粒子数 `num_total_particles`）の2系統のパラメータバッファ／BindGroup（`real_grid_bind_group` / `grid_bind_group`）を保持して `dispatch_build` で動的切替を行い、V-T/E-E 経路における $`t=0`$ 凍結仮想頂点の混入・実行時モード切替汚染を防止。
     - **エッジ空間ハッシュ (`GpuEdgeSpatialHash`)**: エッジ中点 $`p_{\text{mid}} = (p_{u0} + p_{u1}) / 2`$ をキーとしてエッジインデックスを直接セルへソート（`spatial_grid_sort_edges.wgsl`）。E-E（エッジ対エッジ）接触解決専用の独立グリッド。
     - **2階層 Blelloch Scan 上限保証とテーブルサイズ統一**: GPU Counting Sort（`spatial_grid_sort.wgsl` / `spatial_grid_sort_edges.wgsl`）の2階層ワークグループ排他 Prefix Sum（`scan_top`: 最大256ブロック × 256要素）の上限に合わせ、頂点・エッジ双方のハッシュテーブルサイズを `table_size = (hash_capacity * 4).next_power_of_two().clamp(1024, 65536)` に統一・クランプし、ブロック超過によるバケット先頭番地への潰れ（要素消失）および頂点・エッジ間の `SimParams.table_size` 不一致を防止。

   - **位置予測と空気減衰 (`predict.wgsl`)**: 空気減衰は `predict` パスのみで1回適用します（`update_vel.wgsl` との二重乗算を解消）。
3. **拘束解消ループ (Constraint Projection Loop)**:
   - **距離拘束 (Distance Constraints)**: グラフ彩色（Welsh-Powell法）により色グループごとにGPU並列で伸縮補正。拘束毎ラムダを反復跨ぎで蓄積する正規XPBD（サブステップ先頭で零化）のため、剛性は反復数に非依存。頂点質量は三角形面積から算出（kg）、剛性はバネ定数（N/m）。四角面メッシュで対角せん断拘束（`constraint_type=1`）を生成する際は、同一頂点ペアに対する曲げ拘束との重複生成を排除します（対角線と面折り曲げの役割分離）。内部減衰（`tension_damping`, `compression_damping`, `shear_damping`）は `SimParams` 経由で渡され、`distance.wgsl` / `distance_atomic.wgsl` 内で拘束単位の XPBD Rayleigh 減衰（`RAYLEIGH_TIME_SCALE = 1e-5`）として適用されます。
   - **長距離拘束 (Long-Range Constraints, オプション `enable_coarse_constraints`)**: 2ホップ先頂点間の距離拘束（`constraint_type=2`、頂点あたり最大4件）を細層と同一ループで解く2階層法の粗層。反復1回あたりの伝播距離を約2倍にし、長尺布の残留伸びを低減する。
   - **曲げ拘束 (Bending Constraints)**: 共有エッジを持つ隣接2三角形の対向頂点間距離拘束（Quad 対角線と重複しないペアのみ生成）、1Dストランド（引き紐）の連続2ホップ頂点間曲げ拘束（`_pad0 = 2.0`）、および**縫合シーム（`sewing_springs`）を跨ぐ境界三角形間のシームゲート付き曲げ拘束（Seam-Gated Bending Constraint, `_pad0 = 1.0`）**。`bending_damping` に基づく XPBD Rayleigh 内部減衰を `bending.wgsl` 内で適用します。シーム跨ぎ曲げ拘束では、Union-Find縮約後の共有シーム辺を軸として2三角形を180度平坦展開した真の2D対向頂点間距離 $`L_0 = \sqrt{(s_a - s_b)^2 + (h_a + h_b)^2}`$ を自然長として算出し、縫合ペアが閉じており（$`\|p_{v0} - p_{v1}\| \le \max(0.5 L_0, 0.01)`$）かつ平坦距離より折れ曲がっている場合（$`d < L_0`$）にのみ復元力を適用することで、初期配置で離れた型紙パネルの引き寄せを阻害せず縫合境界での鋭角な折れ曲がり・裏返りを抑制。また、シーム跨ぎ曲げ拘束（`0.5 < _pad0 < 1.5`）はシェーダー内でシーム端点 `v0, v1` の座標を読み取るため、グラフ彩色（`color_bending_constraints`）では `v2, v3` に加えて `v0, v1` も競合頂点として登録し、同一色グループ内での Read-Write データ競合を回避。
   - **固定・追従ピン拘束 (Pin & Attachment Constraints)**: 頂点グループウェイトおよびターゲット位置・ボーン追従。
   - **縫合拘束 (Sewing Constraints)**: 型紙エッジ間を時間経過に伴い収縮（スプリング）させて衣服を仕立てる。自然長短縮はサブステップ毎1回の独立パス（`sewing_shrink.wgsl`）で時間進行し、反復数・自己衝突モードに非依存。縫合エッジペアはトポロジー近接判定においてUnion-Find縮約トポロジーグラフ（ホップ数0換算・結節点隣接の相互対称登録）として扱われ、自己衝突（2ホップ除外）との誤爆拮抗を回避する。また、収縮完了時および指定近接距離（`sewing_lock_distance`、既定20mm）以内到達時に自然長待ち時間をスキップして目標長0.0へラッチ・吸着し、高剛性結合する**密着剛体ロック・マグネット吸着オプション**（`enable_sewing_lock`）をサポート。衣装組立工程向けに、指定割合の縫合が結合するまで重力を抑制する**縫合優先モード**（Rustコアのラッチ・ランプ状態機械＋ホスト側測定、WGSL変更なし）をオプション提供する。さらに、袖や股下など円筒コライダーを跨ぐ二つ折り型紙（「く」の字型）において、直線スプリングによるコライダー貫通挟み込みを抑制するため、**中継点誘導縫合（Waypoint-guided Sewing）** をサポート。面を持たない細分化エッジ列（$`A - W_1 - \dots - W_k - B`$）をグラフ探索により検出し、中継点 $`W`$ をコライダー外周の固定アンカー／ガイドパスとして機能させることで、腕や脚の輪郭を迂回して最深部で合流・結合させる。縫合進行中は中継点を静止固定（`inv_mass = 0.0`）としてコライダー貫通を防ぎ、複数中継点の場合は布端点の接近通過（距離 $`\le d_{\text{pass}}`$）に伴い中間中継点を順次解放して次のターゲットへシフトする。両端点 $`A, B`$ が最終合流（距離 $`\le d_{\text{merge}}`$）した時点で、**結合完了時ピン解放（Dynamic Pin Release: `set_vertex_inv_masses`）** により全中継点ピンを布端点の通常質量へ動的復帰させ、コライダー表面に沿って自然にドレープさせる。縫合エッジ群の連結成分はグラフ探索で検証し、枝分かれ（次数 $`\ge 3`$）、閉ループ、孤立端等の不正トポロジーを除外して**単一経路（Single-Path）**を保証する。また、初期面積0の縮退面（Degenerate Faces）を検知して物理計算用面から除外・警告し、破綻を抑制する。
   - **ドレープガイド拘束 (Wrinkle Field / Drape Guide Constraints, `wrinkle_field.wgsl`) [実験的機能]**:
     スタイライズド表現で用いられる「山・谷の折り目」を布メッシュに自発的に座屈させるための外力加速度フィールド。ボーン直交基底および円柱座標系（$`\theta, z, r`$）に射影されたスプライン幾何カーブ群から生成される**円柱UV展開2D-SDFテクスチャ（RGBA8Unorm, $`128\times 128`$。本番経路固定。物理検証テストでは $`512\times 256`$ を使用）** および `texture_2d<f32>` サンプラー（$`U`$ 軸 `AddressMode::Repeat` による全周シームレス補間）に基づき、位置直接上書きではなく加速度積分を行う。各カーブは**個別強度（`strength`）**と**個別影響半径（`influence_radius`）**を保持可能で、テクスチャベイク時に各カーブのフォールオフが個別合成され、GPUシェーダー側で全体強度（`stiffness`）と乗算適用される。さらに**縫合優先モード（`sewing_priority`）**と連動し、縫合未完了フェーズ中はディスパッチをスキップ（外力ゼロ）し、縫合完了後にランプアップ復帰することで縫合工程を阻害しない。サブステップ先頭（`predict`直後）の外力パスとしてディスパッチされ、山領域への外向き風加速度（$`+r`$ 方向）と谷領域への内向き風加速度（$`-r`$ 方向）を速度 $`\vec{v}`$ および予測位置 $`\vec{p}_{\text{prev}}`$ に積分。反復ループ内の距離拘束・曲げ拘束との競合ノイズを抑え、布自身の張力と風圧が釣り合ったドレープとくびれを形成する。同角度 $`\theta`$ における多重シワや"Y"字分岐シワも2D平面上の独立座標として両立可能。ビューポートには角度・長さ帯と目標前後厚（谷は目標〜+Valley Depth、山は目標−Crest Depth〜目標。既定1.5cm/2.0cm、設定で変更可）を示す**影響範囲表示**（動径方向に `dist_factor` 比例の3分割フェード付き）と骨半径代理円柱を描画する（ドーナツ管表示は廃止）。骨代理半径は明示値（`wrinkle_bone_radius`）を優先し、未設定時は先尾平均、最終手段として骨長フォールバックで解決する。テクスチャベイクはCPU側 splat 反転（画素→全点の総当たりを廃止。各参照点の影響BOX内画素のみ更新し、U周期は mod 距離で厳密化）により 128px・谷山各1本で約23ms。同期層（`engine/params.py::sync_wrinkle_field`）は骨ローカル記述子（`describe_wrinkle_curves`）の許容値照合により剛体追従時はテクスチャ再送なし（uniformのみ更新・約0.6ms）、純粋スライド（dz・rアフィン）および一様強度変化は `z_range`/`r_range`/`stiffness` の uniform 更新のみで等価計算（`match_slide_transform`）、形状実変時のみフルベイクする。同一寸法の再送時はGPUテクスチャ・BindGroup再生成をスキップする高速パス（`set_wrinkle_field_texture_2d`）により編集中のヒッチを抑制する。
   - **衝突拘束 (Collisions)**:
     - **動的SDFコライダー**: GPUコンピュートシェーダーによるボーン・メッシュSDF高速ベイクと侵入位置押し出し。首や手足の切り口などの開放境界ループ（Open Boundary Loops）を自動検出して扇状キャップ三角形で閉鎖するオプション（`close_open_boundaries`、既定ON）および `bake_sdf.wgsl` における Pseudonormal Tie-Breaking・開放境界外側負符号防止により、ヘッドレス素体等での開口部上空のSDF符号反転（偽の内部生成）を防止。
     - **メッシュコライダー**: クラスタカリング付き三角パッチ衝突判定。
     - **コライダー協調解決オプション (`coupled_collider_mode`, `auto_coupled_on_low_substeps`)**:
       - **Decoupled モード (既定OFF / 高速・標準推奨)**: 反復ループ外で1回だけコライダー衝突を解決。物理質量化後の高い基底剛性を背景に、めり込みゼロを保ちながら反復内ディスパッチ削減により約15%高速化（+70 FPS）を達成。
       - **Coupled モード (オプション)**: 反復ループ内部で距離・縫合拘束と交互に同調解決（Coupled XPBD）。極めて激しい衝突下でのエッジ過剰伸長を抑制。
       - **低ステップ時自動協調モード (`auto_coupled_on_low_substeps`, 既定ON)**: サブステップあたりの重力自由落下・変位リスクに基づき（第2.7節の力学的判定参照）、Decoupled モードのままだと反復内の距離拘束収縮力に押し出しが負けて素体コライダーを貫通・滑落し得る条件で Coupled 解決を自動適用するフェイルセーフオプション。
     - **自己衝突 (Self-Collision)**:
        - **Solve パス (V-T / V-V 特化: `self_collision.wgsl`)**: 頂点スレッド駆動による頂点空間ハッシュ近傍探索（`j >= params.num_vertices` の仮想・範囲外インデックス防御付き）および V-T（頂点対面）/ V-V（頂点対頂点）幾何接触解決。エッジ直積二重ループを新 E-E パスへ分離したことでレジスタ使用量と分岐待ち合わせが削減され、検証環境で 78.4 ms から 15.7 ms 〜 22.7 ms（約 3.5〜5 倍高速）へ軽量化。多層布 Untangling のリカバリー押し出しは専用パス `self_collision_untangle.wgsl`（`sc_untangle`、毎サブステップ常時実行・`sc_solve`/`pair_vt` からの `untangle_cand_v` 候補引き継ぎにより空間ハッシュ走査ゼロ、Direct / Pair Cache 共通）へ分離し、`sc_solve` は毎サブステップ常時実行して厚み内侵入および CCD 衝突成立時のみ法線を読んで `is_untangling_*`（対向法線ガード＋裏側 `h < 0.0`）を遅延評価する。
          - **動的三角形との相対 V-T CCD**: 終点時刻 $`\tau=1`$ の相手三角形を静止基準とし、重心移動量 $`\Delta T`$ を考慮した相対始点 $`\mathbf{p}_{\text{rel-old}, i} = x_{\text{old}, i} + \Delta T`$（符号整合性保証）から相対ベクトル $`\mathbf{v}_{\text{rel}} = p_i - \mathbf{p}_{\text{rel-old}, i}`$ に対する Möller–Trumbore 交差判定を実施。衝突時刻 $`t_{\text{hit}}`$ 手前の安全位置 $`\mathbf{p}_{\text{safe}}`$ への補正量を、自頂点だけでなく相手三角形3頂点へ重心座標重みと逆質量比に応じた非減衰 CCD 変位としてアトミック分配（運動量保存）。多層布の Untangling 有効時は、自由外層頂点（`!is_pinned_i && v_i.layer_id > v_j.layer_id`）が内層裏側から表側へ復帰する軌道（`returning_front_ccd`）のうち、ピン固定基準面（`tri_has_pin`）・1D ストランド（`n_i_len <= 0.5`）・または同一側の向き（`dot(n_i_unit, tri_n_ccd) > 0.0`）を満たす軌道のみ `is_untangling_vt_ccd` として CCD 逆阻止から保護し、動的対向法線（表同士のめくり接触）でのすり抜けを防止する。
        - **Solve EE パス (Edge-Centric E-E 特化: `self_collision_ee_direct.wgsl`)**: エッジ自身（メッシュの全エッジ $`N_e`$ 本）をスレッドとしてディスパッチするアーキテクチャ。
          - **専用エッジ空間ハッシュによる多段アクセスの排除**: エッジ中点をキーとする `GpuEdgeSpatialHash` を直接走査することで、従来の「頂点セル $`\to`$ 頂点 $`\to`$ 隣接エッジリスト $`\to`$ 相手エッジ」という3段階の不規則メモリアクセスを、「エッジセル $`\to`$ 相手エッジ」の1段階直接アクセスに単純化。E-E計算時間を 44.95 ms から 27.73 ms へ約 38.3% 高速化。
          - **エッジ中点 27 セル固定走査**: エッジ中点 $`p_{\text{mid}} = (p_{u0} + p_{u1}) / 2`$ の空間セルを中心とする定数 27 近傍（$`3 \times 3 \times 3`$）のみを均一走査。布メッシュのエッジ半長が自動算出セルサイズに収まる条件で幾何学的カバレッジを保ち、スレッド間のループ回数ばらつき（SIMT ダイバージェンス）を抑える。
          - **エッジ辞書順序制約 (Global Canonical Ordering)**: 静止ピンエッジも含め全エッジスレッドを有効化したまま、`edge_idx < edge_b_idx` の辞書順チェックをメモリロード直前で行うことで全エッジペアの重複判定・半分のロードを早期スキップしつつ静止ピンとの対称衝突を保証する。
          - **AABB 先行枝切り (Topology Skip)**: 線分 AABB 重なり判定を CSR トポロジー二分探索（`is_topologically_near_folded` $`\times`$ 4回）の前に配置。空間的に離れたペアに対する無駄なグローバルメモリアクセスをバイパス。
          - **動的折り畳み検出（Bridson 2002方式: レスト長比率による除外解除）と縫合跨ぎ真2ホップ展開レスト距離**: 初期レスト長バッファ（`two_hop_rest_lengths: array<f32>`）を参照し、現在の端点間距離が初期距離の 50% 未満（$`d < 0.5 L_0`$）に圧縮された場合、鋭角なΩ型シワ・折り畳みと判定して2ホップ除外を自動解除し、深い座屈時のすり抜けを抑制。同一パネル内の直接接続エッジ（1ホップ）および縫合直近の縮約0〜1ホップペアは初期レスト長 $`L_0 = 0.0`$ を維持して1ホップ隣接クアッド同士の誤爆反発・縫合膠着を防ぎつつ、縮約グラフにおける真の2ホップ（`!orig_adj_lists[i].contains(&nbr)` を満たす2D布頂点同士）に対しては初期3D距離またはシーム共有辺の180度平坦展開長 $`L_0 = \sqrt{(s_a - s_b)^2 + (h_a + h_b)^2}`$・同一中継頂点まわりの初期2D距離を展開レスト距離として事前計算し設定。フード顔開口リムや裾スリットのように対向する開放境界エッジが正面から合掌した際、$`d < 0.5 L_0`$ を満たしてトポロジー除外が解除され、E-E CCD / E-E 反発が捕捉する。
          - **開放境界・ストランドおよび選択的内部エッジ連続衝突判定（Boundary/Strand & Selective Internal E-E CCD）**: メッシュ初期化時（`mesh.rs`）に、所属三角形 1 枚の真の開放境界エッジおよび所属三角形 0 枚の 1D ストランド線分（引き紐等）をビットパック（`edge_boundary_bits: array<u32>`）として GPU に供給。自エッジ A の AABB を開始位置を含む掃引 AABB に拡張し、境界・ストランド関与ペア（`is_boundary_a || is_boundary_b`）は全数、内部エッジ同士は終了時最短距離 `st1_cached`（離散パスにも再利用）と並進除去済み相対変位上界 `rel_disp_g` に基づく非接触早期枝切り（`dist_sq_ee_cached > (max_eff_thick_g + rel_disp_g)^2`）後に **G1（`rel_disp_g > eff_thick_cached * 0.5`）または G2（`dot(delta0_g, delta1_cached) <= 0.0`）** を満たすペアに対してのみ軌道最接近探索（粗サンプル 9 点＋三分探索 6 回）を実施。多層布 Untangling 保護は、離散パス（終了時最短差）では共通ヘルパー `is_outer_edge_behind_inner` により相手内層エッジ 2 端点平均法線と対向法線ガード・裏側条件（`h < 0.0`）を用いて `layer_id` の大小に対して対称判定し、E-E CCD パス（`is_untangling_ccd`）では動的エッジ間の交差すり抜けを抑止するため、固定基準エッジ（`edge_a_fixed` / `edge_b_fixed`）相手または 1D ストランド外層エッジ（`dot(n_outer, n_outer) <= 0.25`）が裏側から表側へ復帰する軌道のみ保護（`ee_ccd_count` も両端ピン基準エッジ相手は非カウントとしピン離散接触は `add_pin_disp_atomic` へ分離）。開始時の分離法線 $`\mathbf{n}_0`$ を保持し、終了時射影高さ $`h_{\text{end}} \le 0`$・離散法線反転・境界限定のかすめ条件によるクロスオーバー検知時に、非減衰 CCD 変位（`add_ccd_atomic`: 軸別符号付き包絡線へ `atomicMax`/`atomicMin` 蓄積）を 4 端点へ運動量保存を満たす逆質量比で分配し、自由縁・内部エッジ・引き紐の貫通を抑制。
          - **対称アトミック分配 (Coupled XPBD)**: 線分間最短距離が衝突閾値未満の場合、4 端点 $`(u_0, u_1, j, v_j)`$ へ質量比に応じた作用・反作用変位をアトミック加算（運動量保存・対称性維持）。
        - **エッジ衝突間隔制御 (`self_collision_ee_substep_interval`, 既定 `1`)**: E-E（エッジ対エッジ）接触解決の実行頻度を制御（`0`: 無効 [速度優先、約26.6 FPS]、`1`: 毎サブステップ実行 [精度重視]、`N >= 2`: Nサブステップ毎 [例: N=2 で 17.9 FPS]）。サブステップディスパッチ時に `solve_ee` パスの実行有無を直接分岐する。
        - **接触候補ペアキャッシュ (Active Pair Caching / I-Cloth 2018 方式, オプション `enable_pair_cache`)**:
          - **Collect Pairs パス (`self_collision_collect_pairs.wgsl`)**: フレーム先頭サブステップ（`sub_idx == 0`）でのみ空間ハッシュ近傍探索を実行し、接近頂点・面（V-T）および稜線（E-E）ペアを抽出して専用ストレージバッファにキャッシュ。`margin_mode=AUTO`（既定）では頂点速度×フレームdt×係数（`velocity_horizon_scale=1.3`、`max_horizon=0.02`でクランプ）のスイープホライゾンを収集 bound に加算し、フレーム内に接近するペアの取りこぼしを低減。`FIXED` では従来の静的収集（厚み+マージンのみ）。
          - **保持方式 (頂点メジャー固定枠) と E-E 正準所有権**: 頂点スレッドが候補を距離昇順の Top-K（V-Tは面トリプルで重複排除）に保持し、`index*quota+k` のコンパクト配置へ書き戻す（未使用枠はセンチネル）。E-E 収集では両エッジ $`E_1=\{i, u_i\}, E_2=\{j, v_j\}`$ の端点対全 8 候補のうち 27 近傍セル・広域バウンド・トポロジー条件を満たして到達可能なペアから辞書順最小 `(u*, w*)` のみを採用する正準所有権ガード（`can_ee_anchor_reach` / `is_smaller_anchor_reachable`）を用い、粗大メッシュでの片側到達不能による取りこぼしと重複収集を抑制。総予算 `max_pairs` から枠数 `quota = clamp(budget/N, 1, 8)` を導出。グローバルアトミックは統計（受理数・破棄数）のみで格納は競合なし・決定的。バッファ物理確保は N*8。
          - **Narrowphase Solve パス (`self_collision_solve_vt.wgsl` / `self_collision_solve_ee.wgsl`)**: キャッシュされた有効ペアのみを並列ディスパッチ（Direct 版と同等の E-E CCD・対称 Untangling・V-V 反発を搭載）。センチネル枠は早期リターン。解決パラメータの上限値はスロット数 (N*quota)。
          - **カウンタ (`PairCounters`)**: `vt/ee_count` は受理候補総数（枠超過分を含む）、`vt/ee_dropped` は枠不足破棄数。`get_pair_cache_stats()` の4値は従来通り（件数・予算上限）。
          - **時間的再利用（Amortization）**: 以降のサブステップ（`sub_idx > 0`）では空間ハッシュ構築および全頂点ペア収集パスをスキップ。フレームdtは `step()` 先頭で収集パラメータへ毎フレーム反映。
          - **最終サブステップフォールバック (`enable_pair_cache_final_fallback`, 既定ON)**: 最終サブステップのみ新鮮な空間ハッシュ構築＋直進フルSolveに置換し、速度確定前のトンネリングを抑制。追加コストは1構築+1フルSolve/frameに限定され、約1.8〜2.4倍の高速化を維持。
          - **仮想頂点サンプリング・球対球自己衝突方式 (Vertex-Vertex Mode, `self_collision_algorithm == 2`)**:
            - **幾何学的一貫性と軽量化**: V-T（点対面投影）および E-E（辺対辺線分間最短距離）の直積二重ループを使わず、エッジ等間隔サンプリング＋面内部サンプリングによってメッシュの隙間に仮想コライダー頂点を配置し、球対球（V-V: 粒子間ユークリッド距離 $`\|p_i - p_j\|`$) 判定へ一本化。サンプリング目標間隔は $`1.5 \times \text{thickness}`$（厚み 3mm の場合 4.5mm）に設定し、直交エッジ交差すり抜け境界（$`2.828 \times \text{thickness}`$）に対する安全マージンを確保。
            - **Forward パス (`virtual_vertices_forward.wgsl`)**: 親頂点 3 つの現在予測位置から重心座標補間により仮想頂点座標を毎サブステップ更新（実測所要時間 0.04 ms 未満）。仮想頂点は物理拘束には参加せず、衝突反発変位のみを親頂点へアトミック逆伝播するスレーブ粒子。
            - **V-V Solve パス (`self_collision_vv.wgsl`)**:
              - **単一空間ハッシュ共用 (ゼロコピー)**: 元頂点 $`0..N`$ と仮想頂点 $`N..N+M`$ を単一バッファに連続配置し、Counting Sort 空間ハッシュを共用。
              - **同一面自爆除外（Same-Face Exclusion）**: 同一三角形内部の粒子ペア（`parent_face_id` 一致、または元頂点と仮想頂点における親頂点包含判定）を除外し、同一面内の誤爆反発を遮断。
              - **幾何学早期枝切り**: 粒子間距離が $`D_{\text{min}}`$ 以上のペアは、二分探索等のトポロジー走査を行う前に `dist_sq >= min_dist * min_dist` でスキップ。
              - **トポロジー近傍判定と動的折り畳み判定（Rest-Distance Folded Thresholding）**:
                - 元頂点同士（Real - Real）: 2ホップ近傍テーブル（CSR形式: `two_hop_offsets`, `two_hop_indices`, `two_hop_rest_lengths`）を二分探索し、2ホップ以内のペアを特定。
                - 仮想頂点が絡むペア: 親面頂点に対する2ホップ二分探索または `share_any_parent` によりトポロジー近傍を判定。
                - トポロジー近傍要素に対し、初期レスト距離 $`L_0`$ を参照し、距離が $`L_0 \times 0.5`$ 未満に圧縮された鋭角なシワのみ反発を許可（$`D_{\text{threshold}} = \min(D_{\text{min}}, L_0 \times 0.5)`$）。平坦時の誤反発（裾這い上がり）を防ぎつつ、シワで折り畳まれた対向面同士の貫通・裏返りを抑制。トポロジー的に接続されていない独立面同士は通常の厚み $`D_{\text{min}}`$ で反発。
              - **固定小数点アトミック逆伝播**: 球対球反発変位 $`\vec{\delta} = \vec{n} \cdot (\text{pen} \cdot 0.5)`$ を重心座標重み $`w_k`$ に応じて親 3 頂点の固定小数点アキュムレータ (`SelfCollisionAccum`) へ `atomicAdd`。
            - **Apply パス (`self_collision_apply.wgsl`)**: 既存の Apply パスを共用し、元頂点 $`0..N`$ のみに対して蓄積された変位を適用。
        - **Apply パス (`self_collision_apply.wgsl`)**: 蓄積された変位を密度緩和・ステップクランプを適用して頂点座標へ反映し、アキュムレータをゼロクリア。
        - **協調収束設計 (Coupled Modes)**:
          - `OFF` モード（推奨標準デフォルト）: 物理質量化に伴い標準推奨。Post-Relaxationを行わず、厚み反発の押し広げ変位を維持してシワの自縛ロック（自己交差トラップ）を抑制。Grab解放後の自然解消を実現。
          - `RELAXATION` モード: 自己衝突直後に距離拘束および縫合拘束を2反復再適用（Post-Relaxation）。対向布の強い押し付け時にエッジ過剰伸長を約5割抑制。
          - `PER_ITERATION` モード（コア `coupled_mode = 2`）: 反復ループの各回で自己衝突を同調ディスパッチし、仕上げ緩和は行わない。`FULL_COUPLED` から仕上げ緩和を除いた構成で、独立GUI（`Per-Iteration`）とBlender（`PER_ITERATION`）から選択できる。
          - `FULL_COUPLED` モード（高精度設定。コア `coupled_mode = 3`）: 反復ループの各回で自己衝突を同調ディスパッチし、仕上げに1回緩和（距離拘束＋縫合拘束）を適用してエッジ伸びを約7割抑制（多重プリーツスカート等向け）。
          - コアの `coupled_mode` 値と動作: `0`=外側のみ、`1`=外側+仕上げ緩和、`2`=反復内のみ、`3`=反復内+仕上げ緩和。Blenderの列挙の保存値（`OFF=0 / RELAXATION=1 / FULL_COUPLED=2 / PER_ITERATION=3`）とは体系が異なり、`coupled_mode_from_settings` が変換する。
         - **レイヤー衝突階層と Face Attribute (Layer Hierarchy & Untangling)**:
           - **階層番号 (`layer_id: u32`)**: 頂点ごとに保持され、重ね着やレイヤードスカートの内外関係（0=最内層、1, 2...=外層）を決定。
           - **自律的脱出 (Untangling)**: 従来の V-V 接平面誤爆（シワの寄った凸内層面で斜め法線により表側近傍を裏側と誤認）を廃止し、**最近傍内層三角形ベース Untangling** を専用コンピュートパス `self_collision_untangle.wgsl`（`sc_untangle`）へ分離して**毎サブステップ常時**実行する（Direct / Pair Cache 両経路とも多層布かつ `enable_normal_untangling` 実効 ON 時にディスパッチし、`self_collision_bgl` と `accum` を共用）。`sc_solve`（`self_collision.wgsl`、Pair Cache 時は `self_collision_solve_vt.wgsl`）の走査内で外層自由頂点に対する最近傍の非 2 ホップ内層頂点 `j1` を `SelfCollisionAccum.untangle_cand_v`（`j1 + 1u`、`0` = 候補なし）へ記録・引き継ぎすることで、`sc_untangle` 側では空間ハッシュ走査を一切行わず、候補なしの L0・非接触頂点は先頭 1 リードで即リターンし、候補あり頂点のみが `j1` と `adj_indices` 経由の 1-ring 最近傍内層頂点 `j2` の `star`（最大約 10 三角形）を評価して最短距離となる内層三角形 1 件（`h_vt >= 0` の表側三角形を含む、`two_hop` 範囲キャッシュによる遅延トポロジー除外付き）だけを選出する。選出後の再評価ではピン固定基準面（`tri_has_pin`）・1D ストランド（`length(n_i) <= 0.5`）・または同一側の向き（`dot(n_i_unit, tri_n) > 0.0`）を満たし、さらに真裏円錐（`-h_vt > dist_vt * 0.707`）・面外はみ出し制限（`r_tan < effective_thick * 0.5`）・補間擬似法線裏側確認（`dot(delta, n_interp) < 0.0`）をすべて通過した場合にのみ表側法線方向へ押し出し、`depth_w` を廃して $`h \to 0^-`$ と $`h \to 0^+`$（通常幾何反発）を $`C^0`$ 連続接続する。また `sc_solve`（`self_collision.wgsl`）・`self_collision_solve_vt.wgsl`・`self_collision_ee_direct.wgsl`・`self_collision_solve_ee.wgsl` は毎サブステップ常時実行され、非接触時の法線ロードを回避しつつ V-T CCD（`is_untangling_vt_ccd`）・V-V/V-T 離散反発スキップ（`is_untangling_vv` 対称判定, `is_untangling_vt`）・対称 E-E 離散スキップ（`is_outer_edge_behind_inner`）・E-E CCD（`allow_ee_escape`）の判定を対向法線ガード＋裏側条件（`h < 0.0`）に統一し、フードを背中側へめくる等の動的対向法線（表同士接触）での誤発火や衝突死角を排除しつつ、浅い裏側からの脱出妨害（裏押し込み）を防いで 1D ストランドや折り込みの裏抜け脱出を保護する。動的頂点間では円錐ウェイト・面外減衰および質量比に応じた作用・反作用の対称ペナルティ分配（`add_disp_atomic`）を適用して運動量保存則を維持する。
           - **Face Attribute (`cloth_layer`)**: ボーンウェイト用頂点グループを汚染しないよう、Blender 3.0+ 標準の Mesh Attribute（Faceドメイン、Int型 `cloth_layer`）による面単位のレイヤー指定に対応。また、紐（Curve）パーツは接続先ガイド布頂点（`guide_cloth_verts`）のレイヤーIDを自動継承し、フード開口部等のアイレット結合部における異レイヤー誤反発を防止する。
           - **共有頂点の最大値 (Max) 則**: 内層と外層のウエスト結合部頂点など、複数レイヤーの面で共有される頂点は $`\max_{F_k \ni v} L_k`$ により自動的に上位レイヤー（外層）と整合し、接合部の引き裂かれやすり抜けを防止。属性未設定時はオブジェクト全体の `default_layer_id` へ安全にフォールバック。
            - **単一レイヤー自動省略**: 全頂点の layer_id が同一の場合、Untangling 条件は成立し得ないため、実効フラグをOFFにして法線計算パス（sc_normals）とシェーダー内分岐を省略する。法線バッファの読み手は Untangling 分岐のみのため結果は同一。ユーザー設定・記録値はONのまま保持され、多層メッシュでは従来通り動作する。

4. **反復後確定 (Final Passes & Velocity Update & Commit)**:
   - **Decoupled Collider Pass**: Decoupledモード時（`coupled_collider == false`）、反復ループ終了直後・Final Pin直前に1回だけコライダー衝突を実行。
   - **Final Pin Pass**: 反復終了後にピン位置を確定する（Grab等の目標追従）。
   - **Final Sewing Pass** (全モード共通): 速度確定の直前にもう一度だけ縫合解決を実行する。反復ループ内ではコライダー押し出しが縫合解決の後に実行されるため、身体上に載った縫合線は閉じた後に押し戻されて開いたままになる。直前で閉じ直してから速度を確定することで、自己衝突の有無にかかわらず同じ閉鎖結果になる。
   - **速度更新と位置確定**:
    $$v_i \leftarrow (p_i - x_i) / dt$$
    $$x_i \leftarrow p_i$$

5. **ドレープガイド (Stylized Wrinkle Field / Drape Guide 外力パイプライン)**:
   - **サブステップ先頭の外力加速度積分**: 位置の直接上書きではなく、`predict` 直後の外力積分タイミングで 2D-SDF テクスチャからサンプリングした加速度 $`\vec{a}_{\text{wrinkle}}`$ を速度と予測位置へ加算（$`v += a \Delta t, p_{\text{prev}} += a \Delta t^2`$）。距離拘束との競合による局所ノイズを抑え、布本来の引張剛性と調和した滑らかなドレープを形成。
   - **円柱UV展開 2D-SDF テクスチャ**: ボーン周りの円柱座標系（$`\theta, z`$）を平坦な 2D テクスチャに展開し、周期的境界（$`2\pi`$ ラップ）を考慮した距離変換（L2-SDF）をベイク。RGBA 4チャンネル（R: 谷フォールオフ, G: 山フォールオフ, B: 谷目標半径, A: 山目標半径）をバイリニアサンプリング。距離変換は総当たりではなく splat 反転（各参照点の影響 BOX 内のみ更新、U 周期は mod 距離で 3 コピー展開と等価・総当たり参照との一致をテストで検証）。
    - **ベイク回避（インタラクティブ調整用）**: 形状署名ハッシュではなく骨ローカル記述子の許容値照合（`wrinkles_descs_match`。量子化ハッシュの丸め境界非決定性を避ける）により、剛体追従時は再ベイクなし。純粋スライド・一様強度変化は uniform 更新のみで等価（`match_slide_transform`。定数半径リングの縮退時は軸中心スケール解釈）。
   - **カーブ単位の強度・影響半径とマルチカーブ合成**: 各シワカーブの個別強度・影響半径（グラデーション幅）を考慮した Smoothstep フォールオフを算出し、最大寄与合成（$`\max_k w_k`$）でスムーズにブレンディング。
   - **縫合優先モード (Sewing Priority) 連携**: 縫合フェーズ中（未完了時）はシワ外力ディスパッチをスキップ（外力ゼロ扱い）し、縫合完了後にランプアップ関数で滑らかに立ち上げ復帰。
   - **ボーンチェーン仮想リンク補間とスライド幾何**: 非連続ボーン（親Tail〜子Headのギャップ）を `BoneChain` が仮想リンクとして自動検知・補間。3Dビューポート上でのモーダルスライド操作（Gキー感覚、ホイール太さ、Shift+ホイール影響幅、Ctrl+ホイール強度）に対応。スライドは弧長Δsの面追従輸送（各点の最寄り弧長・角度・動径を回転最小輸送フレームで保持し、曲線順序に沿った連続割当て＋関節ブレンドでせん断を除去）により、屈曲関節跨ぎでもスリリングショットや形状崩壊なく移動する。

6. **中継点縫合（Waypoint Seams）ライフサイクルと縫合クラスタ同期 (Seam Cluster Synchronization)**:
   - **コライダー迂回中継点誘導**: 身体や腕などのコライダーを貫通せずに布を引き寄せるため、中継点（Waypoint）を経由した多段縫合パス（$`A \to W_1 \to \dots \to W_k \to B`$）をサポート。中継点は初期状態において固定ピン（`inv_mass = 0.0`）として機能し、コライダー外周の安全な経路へ布端点を誘導。
   - **動的通過と順次ピン解放 (`WaypointManager`)**: シミュレーション中、端点 $`A`$ または $`B`$ が中継点に近接（`pass_dist` 以下）すると、通過した中継点のピンが動的質量（`target_inv_mass`）へ順次解放され、目標ターゲットが次の中継点へとシフト。両端点が最終合流（`merge_dist` 以下）に達すると最後の中継点ピンも解放され、通常の自由ドレープへ移行。
   - **縫合クラスタマップとGrab同期ドラッグ**: 縫合完了後、同一点に重なった端点 $`A, B`$ および中継点 $`W`$ に対し、`SingleGrabTool` および `RangeGrabTool` は縫合クラスタマップ（`seam_cluster_map`）を参照して対向頂点群を同期ピン留め・ドラッグ。片側のみを掴むことによる過剰な引張抵抗（ソフトpin感）や、デプスフィルタによる裏面縫合頂点の脱落を防止。

7. **適応サブステップ制御 (Adaptive Substepping パイプライン)**:
   - **CFL条件・重力フロアによる動的ステップ決定**:
     - メッシュの特性長（エッジ長）と布厚みから安全変位マージン $`d_{\text{CFL}} = \max(\min(0.5 L_{\text{char}}, \text{thickness}), 0.0025)`$（下限 $`2.5\text{mm}`$ 保証）を算出。
     - 前フレームの最大頂点変位 $`\Delta x_{\text{max}}`$ および重力自由落下加速度 $`0.5 g dt^2`$ から必要サブステップ数を算出：
       $$N_{\text{target}} = \max\left(\left\lceil \frac{\Delta x_{\text{max}}}{d_{\text{CFL}}} \right\rceil, \left\lceil \sqrt{\frac{0.5 g dt^2}{d_{\text{CFL}}}} \right\rceil\right)$$
     - ユーザー指定の最小・最大サブステップ範囲 $`[N_{\text{min}}, N_{\text{max}}]`$ にクランプ。
   - **非同期変位回収 (Async Compact Readback)**:
     - 毎フレームの末尾で頂点変位の回収用コンパクトバッファをダブルバッファリングステージングへ非同期コピーし、`map_async` を発行。CPU側でブロッキング待機せず次フレーム先頭でポーリング回収することで GPU パイプラインストールを抑える。
   - **ヒステリシスと発振防止制御**:
     - 目標ステップ数と前ステップ数の差が $`\pm 1`$ の不感帯（Deadband）ではステップ数を維持し、量子化チャタリングを抑止。
     - ステップ数の変動レートをフレームあたり最大 $`\pm 2`$ に制限し、XPBD剛性の急激な変動によるリミットサイクル発振を抑止。
     - 外部操作（マウスドラッグ等）や危険な巨大変位検知時は即時引き上げ（Emergency Boost）を発動。
   - **情報伝播深度と適応イテレーション自動補償 (`auto_compensate_iterations`, 既定ON)**:
     - 拘束解決（XPBD）は1反復で隣接1ホップしか伝播しないため、メッシュ初期化時にバウンディングボックス対角長と平均エッジ長からグラフ直径 $`D_{\text{mesh}} \approx L_{\text{span}} / L_{\text{avg}}`$ を事前計算。
     - ユーザー基準予算 $`T_{\text{user}} = S_{\text{base}} \times I_{\text{base}}`$ と直径フロアから目標総反復数 $`T_{\text{target}}`$ を導出し、サブステップ $`S_{\text{eff}}`$ 低下時に $`I_{\text{eff}} = \text{clamp}(\lceil T_{\text{target}} / S_{\text{eff}} \rceil, I_{\text{base}}, \max(I_{\text{base}} \times 3, 6))`$ として自動補償。静止時の低サブステップ下でも布の伸び・垂れ下がりを固定20ステップ近傍に抑えつつ、70〜85 FPS を達成。
   - **力学的 Coupled 自動判定 (`auto_coupled_on_low_substeps`, 既定ON)**:
     - 固定の境界値（$`S \le 8`$）を廃止し、1サブステップあたりの重力自由落下変位 $`\Delta x_{\text{grav}} = 0.5 g (dt / S)^2`$ および直前最大変位から算出した $`\Delta x_{\text{step}}`$ がコライダー安全マージンの 25% を超えた場合に自動的に Coupled Collider 解決を発動。30 FPS / 60 FPS / 120 FPS などのフレームレート変動に対しても決定論的に貫通・滑落を抑制。
   - **残差・歪み駆動型品質補正 (enable_strain_adaptive, 既定ON)**:
     - 物理的な材料弾性（コンプライアンス）による本来の伸びと、反復不足・ステップ不足による数値的未収束を切り分けるため、非同期回収バッファから実測引張歪み率 $`\epsilon = \frac{L - L_0}{\max(L_0, 0.5 L_{\text{avg}})}`$ を高速算出。
     - 極小エッジによる発散を防ぐ分母下限保護（$`\min(0.5 L_{\text{avg}}, 2\text{mm})`$）と、コライダー押し出し等の外れ値を除外する **P95（95パーセンタイル）代表値** を採用。
     - 許容歪み率 $`\tau_{\text{strain}} \approx 0.8\%`$ を超過した場合、伝播不足と判断して目標総反復数 $`T_{\text{target}}`$ を動的に最大 2.0 倍までブーストし、深刻な超過時はサブステップ数も引き上げ。静止時の高FPSと布剛性の維持を両立。

---

## 3. データ構造と GPU メモリアライメント

GPU構造体は、16バイト境界アライメント（WGSL仕様）に厳密に準拠して設計されています。

```rust
// 頂点データ (GPU Buffer: Read/Write)
// inv_mass は三角形面積から算出した質量 (kg) の逆数。areal_density (kg/m2) から算出。
// 面積分配の正本は Rust (`mesh::areal_inv_masses`) であり、
// Python (`utils/mesh_extract.compute_areal_inv_masses`) は `taremin_cloth_core` 経由で委譲します（NumPy実装はフォールバック）。
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuVertex {
    pub position: [f32; 3],  // 現在位置 x_i
    pub inv_mass: f32,       // 逆質量 (0.0 = 完全固定)
    pub prev_pos: [f32; 3],  // 直前位置 (または予測位置 p_i)
    pub layer_id: u32,       // レイヤー番号 (0, 1, 2...)
    pub velocity: [f32; 3],  // 速度 v_i
    pub thickness: f32,      // 布の厚み (m)
}

// 物理シミュレーション基本パラメータ (GPU Uniform Buffer: Read-Only, 80 bytes)
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SimParams {
    pub gravity: [f32; 4],               // [gx, gy, gz, dt]
    pub damping: f32,                    // 空気減衰 (predict.wgsl で1回適用)
    pub substeps: u32,
    pub num_vertices: u32,
    pub num_distance_constraints: u32,
    pub num_bending_constraints: u32,
    pub num_sewing_constraints: u32,
    pub sewing_compliance: f32,
    pub enable_sewing_lock: f32,
    pub sewing_lock_distance: f32,
    pub tension_damping: f32,            // Rayleigh内部減衰 (引張)
    pub compression_damping: f32,        // Rayleigh内部減衰 (圧縮)
    pub shear_damping: f32,              // Rayleigh内部減衰 (せん断)
    pub bending_damping: f32,            // Rayleigh内部減衰 (曲げ)
    pub _pad0: [f32; 3],
}

// 距離拘束 (GPU Buffer: Read-Only)
// コンプライアンスは物理単位 alpha = 1/k (k: N/m)。5000 N/m以上は 0.0 (完全非伸縮)。
// constraint_type: 0=Stretch (引張/圧縮), 1=Shear, 2=Long-Range (2ホップ粗層)。
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuDistanceConstraint {
    pub v0: u32,             // 頂点インデックス 0
    pub v1: u32,             // 頂点インデックス 1
    pub rest_length: f32,    // 自然長
    pub tension_compliance: f32,    // 引張コンプライアンス
    pub compression_compliance: f32,// 圧縮コンプライアンス
    pub constraint_type: u32,
    pub _pad0: f32,
    pub _pad1: f32,
}

// XPBDラムダバッファ (GPU Storage Buffer: Read/Write, 拘束毎f32×3種)。
// サブステップ先頭で零化し、反復ループ内では蓄積する (binding 4)。

// 曲げ拘束 (GPU Buffer: Read-Only)
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuBendingConstraint {
    pub v0: u32,             // 共有稜線 頂点0 (1Dストランド時は中央頂点)
    pub v1: u32,             // 共有稜線 頂点1 (1Dストランド時は未使用)
    pub v2: u32,             // 翼頂点 0 / ストランド端0
    pub v3: u32,             // 翼頂点 1 / ストランド端1
    pub rest_length: f32,    // 対向頂点間の自然長 (m)
    pub compliance: f32,     // コンプライアンス
    pub _pad: [f32; 2],      // _pad[0]: 0.0=通常面間 / 1.0=シーム跨ぎ / 2.0=1Dストランド, _pad[1]: シームゲート閾値
}

// ピン・追従拘束 (GPU Buffer: Read/Write)
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuPinConstraint {
    pub vertex_idx: u32,     // 対象頂点インデックス
    pub weight: f32,         // ピン留め強度 (0.0〜1.0)
    pub _pad: [f32; 2],
    pub target_pos: [f32; 3],// 目標ワールド座標
    pub _pad2: f32,
}

// 縫合拘束 (GPU Storage Buffer: Read/Write)
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuSewingConstraint {
    pub v0: u32,             // 縫合頂点0
    pub v1: u32,             // 縫合頂点1
    pub current_rest_len: f32,// 現在の目標自然長 (m)
    pub target_rest_len: f32, // 最終収縮目標長 (通常 0.0)
    pub shrink_speed: f32,   // 収縮速度 (m/s)
    pub compliance: f32,     // コンプライアンス (0.0: 完全非伸縮 PBD)
    pub lock_on_close: f32,  // 1.0: 密着時に実効コンプライアンス0.0で剛体ロック
    pub _pad1: f32,          // 32バイトアライメントパディング
}

// メッシュコライダー三角形 (GPU Buffer: Read-Only)
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuMeshTriangle {
    pub p0: [f32; 3],        // 頂点0ワールド座標
    pub friction: f32,       // 摩擦係数
    pub p1: [f32; 3],        // 頂点1ワールド座標
    pub thickness: f32,      // コライダー表面厚み (m)
    pub p2: [f32; 3],        // 頂点2ワールド座標
    pub restitution: f32,    // 反発係数
    pub flags: u32,          // ビットフラグ (bit 0: 片面判定, bit 1: リカバリー無効)
    pub _pad: [f32; 3],      // 16バイトアライメントパディング
}
// flags ビットアサイン:
// - bit 0 (0x1): is_single_sided (1=片面メッシュ, 0=両面メッシュ)
// - bit 1 (0x2): recovery_disabled (1=片面裏抜け復帰無効, 0=復帰有効[デフォルト])

// コライダー稜線データ (GPU Buffer: Read-Only, 48 bytes)
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuColliderEdge {
    pub p0: [f32; 3],        // 始点ワールド座標
    pub thickness: f32,      // コライダー表面厚み (m)
    pub p1: [f32; 3],        // 終点ワールド座標
    pub friction: f32,       // 摩擦係数
    pub normal: [f32; 3],    // 隣接面平均法線 (片面判定用)
    pub flags: u32,          // bit 0: is_single_sided, bit 1: recovery_disabled
}

// エッジ衝突パラメータ (GPU Uniform Buffer: Read-Only, 32 bytes)
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct EdgeCollisionParams {
    pub cell_size: f32,          // 空間ハッシュセル幅
    pub table_size: u32,         // ハッシュテーブルサイズ
    pub num_cloth_edges: u32,    // 布エッジ総数
    pub num_collider_edges: u32, // コライダーエッジ総数
    pub edge_margin_scale: f32,  // エッジマージン倍率
    pub edge_margin_offset: f32, // エッジマージン固定加算 (m)
    pub _pad0: u32,
    pub _pad1: u32,
}

// ドレープガイド旧1Dプロファイルサンプル (GPU Storage Buffer: Read-Only, 32 bytes)
// 注意: 旧1Dプロファイルパスの残骸であり現行2D-SDF方式では未使用。型のみ保持する。
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuWrinkleProfileSample {
    pub valley_z: f32,       // 谷の軸方向ターゲット位置 (m)
    pub valley_radius: f32,  // 谷の径方向ターゲット半径 (m)
    pub crest_z: f32,        // 山の軸方向ターゲット位置 (m)
    pub crest_radius: f32,   // 山の径方向ターゲット半径 (m)
    pub valley_weight: f32,  // 谷のメタボールポテンシャル強度 (0.0〜1.0)
    pub crest_weight: f32,   // 山のメタボールポテンシャル強度 (0.0〜1.0)
    pub _pad0: f32,
    pub _pad1: f32,
}

// ドレープガイド パラメータ (GPU Uniform Buffer: Read-Only, 96 bytes, 16バイトアライメント)
// bone_origin.w は径方向カットオフ影響半径 (m, `wrinkle_field.wgsl` で使用)。
// valley/crest_window は旧予約パディング (_pad0/_pad1: u32) の転用でありサイズ不変。
// サイズ変更は WGSL・Rust・Python・alignmentテストの同時変更になるため行わない。
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct WrinkleFieldParams {
    pub bone_origin: [f32; 4],     // xyz: origin, w: influence_radius
    pub bone_axis: [f32; 4],       // xyz: axis, w: bone_radius
    pub bone_normal: [f32; 4],     // xyz: normal, w: stiffness
    pub bone_binormal: [f32; 4],   // xyz: binormal, w: blend_weight
    pub z_range: [f32; 2],         // x: z_min, y: z_max (V軸UVマッピング用)
    pub r_range: [f32; 2],         // x: r_min, y: r_max (目標半径デコード用)
    pub enabled: u32,              // 有効フラグ (0 or 1)
    pub use_texture: u32,          // 2Dテクスチャモードフラグ (0 or 1)
    pub valley_window: f32,        // 谷の径方向グラデーション窓 (m, 既定 0.015)
    pub crest_window: f32,         // 山の径方向グラデーション窓 (m, 既定 0.020)
}

// 自己衝突・エッジ衝突累積変位バッファ (GPU Storage Buffer: atomic<i32> / Read-Write, 64 bytes/vert)
// Rust: GpuSelfCollisionAccum (`types.rs`) / WGSL: struct SelfCollisionAccum {
//     dx: atomic<i32>, dy: atomic<i32>, dz: atomic<i32>, count: atomic<u32>,             // 近接反発ペナルティ変位 (sqrt(count)緩和適用)
//     pin_dx: atomic<i32>, pin_dy: atomic<i32>, pin_dz: atomic<i32>, pin_count: atomic<u32>, // ピン固定相手との離散接触変位 (平均適用・CCDと独立)
//     ccd_pos_x: atomic<i32>, ccd_pos_y: atomic<i32>, ccd_pos_z: atomic<i32>,            // 真のCCD 正方向包絡 (atomicMax・V-T入力は非緩和 1.0 倍)
//     ccd_neg_x: atomic<i32>, ccd_neg_y: atomic<i32>, ccd_neg_z: atomic<i32>,            // 真のCCD 負方向包絡 (atomicMin・V-T入力は非緩和 1.0 倍)
//     untangle_cand_v: atomic<u32>, ee_ccd_count: atomic<u32>,                            // Untangling候補内層頂点 (j+1, 0=なし) / E-E CCD 非ゼロ書き込み回数 (両端ピン固定基準エッジを除く4件以上で協調減衰)
// }
// 固定小数点 10^6 スケール (1μm 分解能) によりデータ競合なしに蓄積し、self_collision_apply.wgsl で
// ccd_env = ccd_pos + ccd_neg に対して ee_ccd_count >= 4 時に scale = max(0.5, sqrt(3.0 / ee_ccd_count)) を乗算後、
// hard_pos = max(max(ccd_env, 0), max(avg_pin, 0)), hard_neg = min(min(ccd_env, 0), min(avg_pin, 0)) により統合適用する。

// トポロジー2ホップ近傍バッファ (GPU Buffer: Read-Only)
// - two_hop_offsets: array<u32, N + 1>          (CSR行開始インデックス)
// - two_hop_indices: array<u32, TOTAL_2HOP>     (昇順ソート済み2ホップ近傍頂点インデックス)
// - two_hop_rest_lengths: array<f32, TOTAL_2HOP> (初期レストポーズ距離 L0。Bridson動的折り畳み検出用)

// 空間ハッシュバッファ (GPU Storage Buffer: Read/Write)
// - GpuSpatialHash (頂点用, GPU 6相 Counting Sort):
//   - cell_counts: array<atomic<u32>, TABLE_SIZE> (セル毎頂点数)
//   - cell_offsets: array<u32, TABLE_SIZE>        (Prefix Sum オフセット)
//   - sorted_indices: array<u32, N>              (セル順にソートされた頂点インデックス)
// - GpuEdgeSpatialHash (布エッジ用, GPU 6相 Counting Sort):
//   - cell_counts: array<atomic<u32>, TABLE_SIZE> (セル毎エッジ数)
//   - cell_offsets: array<u32, TABLE_SIZE>        (Prefix Sum オフセット)
//   - sorted_edge_indices: array<u32, NUM_EDGES> (セル順にソートされたエッジインデックス)
// - GpuColliderEdgeSpatialHash (コライダーエッジ用, CPU Counting Sort 構築):
//   - cell_starts: array<u32, TABLE_SIZE + 1>    (各セルの開始インデックス)
//   - sorted_indices: array<u32, NUM_COLLIDER_EDGES> (セル順コライダーエッジインデックス)
//   - collider_edges: array<GpuColliderEdge, NUM_COLLIDER_EDGES> (コライダー稜線本体)
```

---

## 4. 拘束並列化（グラフ彩色）仕様

GPU上でデータ競合（Race Condition）を起こさずに拘束を更新するため、**Welsh-Powell法（次数降順貪欲彩色）** を用いて制約グラフをグループ化します。

- 同一色グループ内の拘束は互いに頂点を共有しないため、アトミック操作なしに完全並列でディスパッチ可能です。
- 各色グループの拘束数およびバッファオフセットは `color_counts` / `color_offsets` によりGPUディスパッチ時に管理されます。
- 検証・可視化用途の汎用エッジ彩色は Rust (`coloring::color_edge_pairs`) を正本とし、`taremin_cloth_core.color_edge_pairs` 経由で `log_tools render-coloring` が利用します（Python実装はフォールバック）。

---

## 5. ソフトウェアテスト・品質保証原則

手戻りや退行（Regression）を防止し、物理挙動の安定性を担保するため、以下の工学的検証原則を定めています：

1. **物理不変量 (Invariants) 検証**:
   - シミュレーションの各ステップ後、全頂点座標および速度に NaN / Inf が発生しないことを自動テストにより常時検証。
   - 閉じた系でのエネルギー保存および対称メッシュでの幾何学的変形対称性の維持。
2. **自己衝突対称性・運動量保存テスト (`tests/core/test_self_collision_symmetry.py`)**:
   - 二枚の対向する布メッシュの自己衝突において、等質量時の上下対称変位（相対誤差 1% 未満）および異質量時（2:1）の質量比反比例変位・運動量保存則を検証。
3. **Coupled自己衝突・エッジ伸び抑制テスト (`tests/core/test_coupled_self_collision.py`)**:
   - 強い圧縮自己衝突下において、`RELAXATION` モードおよび `FULL_COUPLED` モードによりエッジ最大伸長率が大幅に抑制される物理品質を検証。
4. **ゴールデンマスター回帰テスト (`tests/regression/test_golden_regression.py` & `tests/regression/test_single_step_exact.py`)**:
   - 基準スナップショット (`tests/fixtures/golden_master/*.npz` の Case 1〜4 および Single-Step Case 1〜3) との頂点座標誤差・物理不変条件（非貫通・ピン維持・歪み上限）を検証。
5. **メモリアライメント自動検証 (`tests/test_shader_alignment.rs`)**:
   - Rust側の `repr(C)` 構造体サイズ・オフセットと WGSL シェーダー側の Uniform / Storage バッファレイアウトが一致することを `naga` による自動解析テストで常時検証。
6. **Blender非依存の高速解析 (`python -m taremin_cloth.log_tools`)**:
   - デバッグレコーダーが出力する `.jsonl.gz` (v4: Command Log × Checkpoint 統一形式) を活用し、Blender非依存のCLIおよびPythonテストコード上でサブステップ解析・異常検出を実行。
   - 可変パラメータは `SimConfig` (`crates/cloth_core/src/config.rs`) に一本化し、`export_config/apply_config` で記録・再生する。新規パラメータは `tests/core/test_config_parity.py` が写像漏れを検出し、全ミューテータ・`dispatch.rs` ガード・`engine/*.py` 呼び出しの記録経路は `tools/audit_replay_coverage.py --check` (`tests/core/test_audit_replay_coverage.py`) が静的監査する。
   - `FrameStats` に `vt/ee_count・vt_saturated・max_strain・config_hash` を記録し、`inspect` でPair飽和と設定変更を検出する。条件付きブレーク (`watch`) と精度監査 (`audit`) については `AGENTS.md` §5 を参照。ペア監査の真値判定 (`pair_audit.audit_frame`) の正本は Rust (`pair_audit::audit_pairs`) であり、Pythonは `taremin_cloth_core` 経由で委譲する（方策実験系はPython残留）。
   - **Command Log × Checkpoint 単一実行=記録アーキテクチャ (`replay_types.rs` / `command.rs` / `replay.rs`)**:
     - ログは `version: 4` の JSON Lines（1行目 `Header`: `SimInitSpec` + `initial_checkpoint` + `mesh_edges` + `initial_rest_lengths`、続く `Asset` 行群、以降の `Frame` 行群: `commands` + `stats` + 任意の `checkpoint`）で構成され、旧 v1–v3 形式への互換コードは持たない。
     - 大型データやバイナリデータ（静的 BONE_SDF 3Dテクスチャ、動的ボーンSDF用セットアップ `DynamicBoneSdfSetup`、ドレープガイド 2Dテクスチャ、属性グループ別 `MeshCollider`）は `AssetStore` によりコンテンツハッシュで重複排除し `Asset` レコードへ保存する。
     - 状態を変更するすべてのシミュレーション操作（設定、`set_collider_options`、動的ピン、プリミティブ/混在属性メッシュコライダー、辺自然長スケール・剛性倍率、動的 `inv_masses`、縫合自然長・優先ラッチ、ドレープガイド、適応サブステップ、`note_external_displacement`、ボーン姿勢・dirty通知等）は Rust コア側の単一パス（`GpuClothSimulator::execute` / ダーティ追跡付きラッパー群）で `SimCommand` として記録される。録画中の `step_async` / `step_buffered` は同期 `step` へ自動フォールバックし、非同期経路による記録抜けを防ぐ。
     - 再現の正本は Rust の `cloth_core::replay::ReplaySession`（PyO3 `ReplaySession`、`ClothSimulator::from_init_spec_json`）および `slice_debug_log` に一本化されている。2階層記録 (`DebugRecordOptions`, `debug_recorder.rs`) のスタブフレーム（`checkpoint` なし）に対しても、`Header.initial_checkpoint` または最寄りのフル `SimCheckpoint` (`positions`, `velocities`, `SimConfig`, `SimDynamicState`, `pins`, `colliders`, `bone_transforms` 等) からコマンド列を逐次再生することで全区間・途中開始・スパース途中スライス・`trace_substeps` を決定論的に再現する (`tests/core/test_sparse_recording.py`, `tests/core/test_param_deltas.py`, `tests/core/test_inv_mass_replay.py`, `tests/core/test_bone_sdf_recording.py`, `tests/core/test_replay_roundtrip_all_features.py`)。
   - パラメータ同期一本化 (`python/taremin_cloth/engine/simconfig.py`): Blender設定→`SimConfig`辞書の収集は本モジュールのみが行い、`params.py` (In-proc毎フレーム同期・署名差分スキップ)、`gui_client.py` (GUI転送辞書)、`cache.py` (無効化署名) が共有する。新パラメータは `tests/core/test_simconfig_sync.py` が収集網羅・往復一致・署名感度を検証する。GUIサーバー (`crates/cloth_gui`) のInitScene適用も `apply_config` 一括化し、旧来の `max_iterations=256` ハードコード等を排除した。転送プロトコルは serde 既定値により前後互換 (`protocol.rs` 単体テストで検証)。
   - `set_positions_and_velocities` は `original_inv_masses` と `dynamic_pins` に応じた有効 `inv_mass` を保持し、`init_spec.edges`（せん断対角を除外した元メッシュ辺）・頂点毎厚み/レイヤー・動的ボーンSDFセットアップと `dirty_bone_indices` による再ベイクもそのまま再現される。
   - 解放後残存貫通の診断: `watch --require-release --persist N` (ピン数減少でアームしN連続成立で発火。grab中の瞬間貫通を除外) と `audit-cache` (同一ログのON/OFF再現で起因判定。再記録不要) を併用する。
   - 検証幾何の正本は Rust (`geometry::tri_tri_intersect/tri_tri_intersection_segment/find_triangle_intersections(_with_sewing)/find_triangle_intersection_segments(_with_sewing)/find_mesh_collider_intersections/find_proximity_violations`) であり、Python (`analysis.py`) は `taremin_cloth_core` 経由で委譲する（NumPy実装はフォールバック）。parityは `tests/core/test_geometry_public_api.py` が検証する。また `renderer.rs` / `mesh_renderer.py` の面単位RGBAオーバーライド (`face_colors`) と交差線分オーバーレイにより、`log_tools render --color-by intersections` で縫合結合境界を除外した自己交差面・コライダー貫通面と3D交差線分を直接可視化できる。
   - 再現性の既知の制限: stiffなスナップ遷移・活発な自己接触下ではGPU実行順序の非決定性がmm級に増幅される (双子実行同士でも再現しない)。穏やかな regime ではbit級〜1e-5以下に一致する。`make-test` の厳密一致判定は穏やかな区間に用い、激しい区間は `audit-pairs` とトポロジー検査で診断すること。

7. **E2E garment fixtures**: OBJ-referenced manifests under tests/fixtures/bodies|garments feed Blender-free replay (tests/core/test_garment_standalone.py) and GUI InitScene transfer (utils/fixture_io.py). Body collider derives from SiroinoSotai Mobile rest shape; T-shirt has shaped bodice/sleeves with shoulder/side/cap seams and priority-held sewing.

---

## 6. Taremin Cloth GUI 独立高速プロセスアーキテクチャ

Blenderのメインスレッド依存（UI描画、Depsgraph再評価、タイムライン更新、GIL待ち）によるフレームレート低下（実測10〜15 FPS）のオーバーヘッドを解消するため、Rust+wgpu物理シミュレータコアを独立GUIプロセス「**Taremin Cloth GUI**」（`taremin_cloth_gui.exe`）として分離しました。

```mermaid
graph LR
    subgraph BlenderProcess["Blender プロセス (メインスレッド / 15 FPS)"]
        B_UI["Nパネル UI"]
        B_Timer["Live Preview タイマー (非同期PULL)"]
        B_Mesh["Blender Mesh ジオメトリ"]
    end

    subgraph GuiProcess["Taremin Cloth GUI プロセス (独立GPU / 300+ FPS)"]
        G_Server["TCP IPC サーバー (127.0.0.1:9055)"]
        G_Core["GpuClothSimulator (wgpu XPBD)"]
        G_Render["wgpu 3Dビューポート + egui (60〜144 FPS)"]
        G_State["SharedSimState (最新座標キャッシュ)"]
    end

    B_UI -->|1. Launch & InitScene| G_Server
    G_Server -->|GPUコンテキスト初期化| G_Core
    G_Core -->|VRAM内ゼロコピー描画| G_Render
    G_Core -->|最新座標コミット| G_State
    B_Timer -.->|"2. GetLatestCoords (非同期PULL)"| G_State
    G_State -.->|最新座標ストリーム| B_Mesh
    B_UI -->|"3. Apply Pose (確定ポーズ反映)"| G_Server
```

### 6.1 アーキテクチャの特長

1. **メインスレッド分離による高フレームレート動作（実測 300+ FPS）**:
   - 物理シミュレーションとwinit/eguiによる独立3D描画がBlenderと切り離されたプロセスで動作。
   - VRAM上の頂点バッファ（`vertex_buffer`）を直接レンダラーにバインドし、PCIeホスト・デバイス間転送を介さずに直接描画。
2. **非同期PULL型プレビュー（UDPライクな最新値同期）**:
   - Blender側はタイムライン同期ではなく、モーダルタイマー（15 FPS程度）でGUIサーバーから「最新座標のみ」をPULL取得。
   - Blenderの描画負荷やDepsgraph遅延がGUI側の物理シミュレーション速度に影響を与えにくい設計。
3. **安全な双方向コントロール**:
   - Blender側から Play / Pause / Reset / パラメータ変更を指示可能。
   - 目的の形状に変形した段階で「Apply Pose」を実行することで、確定した変形座標をBlenderのMeshへ1アクションで書き戻し可能。

### 6.2 性能比較ベンチマーク実測値（最大10万頂点）

同一マシン環境（RTX GPU / Windows 11）における、従来のBlender組み込みIn-process方式と、新アーキテクチャ「Taremin Cloth GUI」の物理計算性能実測比較：

| グリッド解像度 | 頂点数 | 面数 | 従来In-process (Blender同期) | Taremin Cloth GUI (独立物理) | 高速化倍率 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **55 × 55** | 3,025 | 5,832 | 241.2 FPS (4.15 ms) | **334.2 FPS** (2.99 ms) | **1.39×** |
| **100 × 100** | 10,000 | 19,602 | 223.3 FPS (4.48 ms) | **333.5 FPS** (3.00 ms) | **1.49×** |
| **173 × 173** | 29,929 | 59,168 | 45.2 FPS (22.15 ms) | **335.4 FPS** (2.98 ms) | **7.43×** |
| **316 × 316** | **99,856** | 198,450 | **9.2 FPS** (109.01 ms) | **317.5 FPS** (3.15 ms) | **34.61×** |

> [!NOTE]
> - 従来方式では、頂点数が3万〜10万頂点に達するとPython-C-extension間のバッファコピーとBlender側オーバーヘッドによりフレームレートが 9.2 FPS まで急落。
> - Taremin Cloth GUI では、10万頂点規模であっても **317.5 FPS（1フレーム 3.15 ms）** を維持し、従来方式比で約 **34.6倍** のフレームレート向上を記録しています。

### 6.3 コライダー自動転送および可視化レンダリング (Phase 2 Collider Integration)

Taremin Cloth GUI は、布メッシュだけでなくBlenderシーン内の全コライダーオブジェクトとのリアルタイム連動に対応しています。

```mermaid
graph LR
    subgraph Blender["Blender (bpy)"]
        SceneColliders["シーン内コライダー検出<br>(taremin_cloth_collider)"]
        Extractor["extract_scene_colliders<br>(球/平面/カプセル/メッシュ)"]
        SceneColliders --> Extractor
    end

    subgraph IPC["TCP プロトコル (JSON-Lines)"]
        InitMsg["SceneInitData<br>(colliders, mesh_triangles)"]
        UpdateMsg["UpdateColliders<br>(動的移動同期)"]
        Extractor --> InitMsg
        Extractor -.->|タイマー/手動ボタン| UpdateMsg
    end

    subgraph ClothGUI["Taremin Cloth GUI プロセス"]
        Sim["GpuClothSimulator<br>(XPBD衝突判定)"]
        Renderer["MeshRenderer<br>(collider_pipeline 3D描画)"]
        InitMsg --> Sim
        InitMsg --> Renderer
        UpdateMsg --> Sim
        UpdateMsg --> Renderer
    end
```

1. **コライダーの自動検出と抽出 (`extract_scene_colliders`)**:
   - シーン内の全オブジェクトを走査し、`taremin_cloth_collider.is_collider` が有効なオブジェクトを自動抽出。
   - **解析コライダー (Analytical Colliders)**: 球 (Sphere)、平面 (Plane)、カプセル (Capsule) のワールド変換済み中心座標・法線・半径・軸方向を `GuiColliderData` として抽出。
   - **メッシュコライダー (Mesh Colliders)**: `obj.to_mesh()` によるモディファイア適用済み評価ジオメトリから、ワールド変換された三角形頂点（$`v_0, v_1, v_2`$）を `GuiMeshTriangleData` として抽出。
2. **GPUコアへの登録と衝突判定 (`register_colliders`)**:
   - `GpuClothSimulator::add_sphere_collider`, `add_plane_collider`, `add_capsule_collider`, `add_mesh_collider` を呼び出し、XPBDサブステップループ内の衝突制約として直接登録。
3. **独立3Dビューポートでの可視化 (`collider_pipeline`)**:
   - コライダー専用のシェーダーパイプラインにより、スレートブルー・グレーの陰影付きメッシュとして描画。
   - 球・カプセル・平面はプロシージャルメッシュ（UV球、円筒＋半球キャップ、グリッド平面）を動的生成してVRAMバッファにバインド。

### 6.4 全シミュレーション機能・BONE_SDF・デバッグ可視化の機能パリティ仕様 (Phase 3 Feature Parity)

Taremin Cloth GUI は、Blender側（Python & PyO3）で提供されているXPBD物理シミュレーション機能およびデバッグ可視化機能と同等のパラメータ連携および描画に対応しています。

```mermaid
graph TD
    subgraph Blender["Blender (Python Client)"]
        Mesh["布メッシュ (頂点/面/エッジ/ピン)"]
        Params["全物理パラメータ (剛性4種/減衰4種/重力/反復)"]
        SelfCol["Coupled XPBD 自己衝突設定"]
        BoneSdf["ボーンSDF 3Dテクスチャ & 関節メッシュ"]
        Elastic["伸縮グループ (ゴム紐)"]
        DebugExtract["既存デバッグ可視化抽出 (表面ボクセル & AABB枠線)"]
    end

    subgraph Protocol["TCP JSON-Lines プロトコル"]
        SceneInit["SceneInitData (全データ同梱)"]
        BoneStream["UpdateBoneTransforms (ボーン姿勢ストリーム)"]
        ElasticStream["UpdateElasticScales (伸縮率更新)"]
        PinStream["UpdatePins (ピン追従更新)"]
        ParamStream["SetParams (リアルタイム物理更新)"]
    end

    subgraph GuiCore["Taremin Cloth GUI (Rust + wgpu)"]
        Sim["GpuClothSimulator (cloth_core)"]
        Renderer["MeshRenderer (wgpu 3Dパイプライン)"]
        UI["egui コントロールパネル"]
    end

    Mesh --> SceneInit
    Params --> SceneInit
    SelfCol --> SceneInit
    BoneSdf --> SceneInit
    Elastic --> SceneInit
    DebugExtract --> SceneInit

    SceneInit --> Sim
    SceneInit --> Renderer
    BoneStream --> Sim
    ElasticStream --> Sim
    PinStream --> Sim
    ParamStream --> Sim

    UI -.->|表示切替トグル| Renderer
```

#### 1. 物理パラメータおよび制約のサポート
- **異方性剛性 (Stiffness 4種)**: 引張（Tension）、圧縮（Compression）、剪断（Shear）、曲げ（Bending）を設定可能。
- **粘性減衰 (Damping 4種 + 空気抵抗)**: 空気抵抗（Air Damping）に加え、4種類の変形速度成分（引張・圧縮・剪断・曲げ）に対するXPBD相対粘性減衰（`set_damping_all`）を同期。
- **Coupled XPBD 自己衝突**:
  - モード切替（`OFF`, `RELAXATION`, `FULL_COUPLED`）
  - エッジ衝突（`enable_edge_collision`, `edge_margin_scale`, `edge_margin_offset`）
  - 表裏反転解消（`enable_normal_untangling`）
  - 緩和係数・ポストリラクゼーション反復回数
- **伸縮グループ（ゴム紐エフェクト）**:
  - 指定エッジグループの自然長スケール（`set_edge_rest_length_scales`）の初期登録およびリアルタイム変更。
  - `TareminClothElasticGroup` は `shrink_rate`（段階的収縮補間係数）、`wait_sewing_closure`（縫合完了率による収縮待機閾値）、`pattern_source_id`（型紙由来グループ識別子）を保持し、`stiffness_multiplier` はゴム紐の柔らかさを表現するため下限 `0.005` まで指定可能。
  - `wait_sewing_closure > 0` の待機判定は、`enable_sewing_priority=False`（既定）時でも `runner.py` が `sync_cloth_parameters` の直前に `sim.measure_sewing_closure_ratio(pos_2d)` を呼び出して最新結合率を計測し、一度閾値へ到達して解除されたグループは一時的な距離揺らぎで巻き戻らないようラッチキャッシュ（`_elastic_wait_released`）で管理する。
  - 縫合ルーズエッジ混在時にメッシュ辺番号とシミュレーション距離エッジ番号がずれないよう、`mesh_edge_to_sim_edge` マップを介して対象エッジを正確に対応付ける（独立 GUI の `ClothGuiClient.send_update_elastic_scales` も同様に `mesh_edge_to_sim_edge` を適用。なお独立 GUI プロトコル `UpdateElasticScales` は現時点で `scale` のみ同期する）。
  - Rust コアの `apply_distance_compliances` では、構造エッジに対して引張コンプライアンス（`tension_compliance`）へ `mult` を、圧縮コンプライアンス（`compression_compliance`）へ `mult.min(1.0)` を個別適用し、柔らかいゴム (`mult < 1.0`) では引張・圧縮双方の剛性を下げて座屈を抑え、強いゴム (`mult > 1.0`) では引張のみ強化して圧縮硬直を防止する。
- **動的アタッチメントピン**:
  - アーマチュアボーンや外部オブジェクトに追従する頂点ピン座標・重みの動的同期（`set_pin_target`）。

#### 2. BONE_SDF / MESH_SDF コライダーの統合
- **3Dテクスチャ転送 (Rg16Float)**:
  - Blender側でGPUベイクされたボーン別3D SDFテクスチャ（$`D, \alpha`$）をBase64デコードし、`GpuClothSimulator::set_bone_sdf_colliders` によりVRAM上の3Dテクスチャとしてバインド。
  - ボーンのAABB、UVWスケール/オフセット、摩擦、厚みなどの静的メタデータ（`GpuBoneInfo`）をGPUストレージバッファへアップロード。
  - 関節部メッシュコライダー（ハイブリッドモード）も同時転送・統合。
- **ボーン姿勢行列ストリーミング (`UpdateBoneTransforms`)**:
  - アーマチュアのポーズ変化に伴い、毎フレーム（約0.5秒おきのLive Preview同期）ボーンワールド行列（`GpuBoneTransform`）を更新し、布が動くキャラクターの体表に吸着・追従。

#### 3. 組み込みデバッグ可視化機能（SDFボクセル・AABB枠線・表示切替）
- **SDF表面ボクセル3D描画 (`voxel_pipeline`)**:
  - `mesh_renderer.py` の既存アセット（`extract_sdf_surface_voxels`）を活用し、SDFのゼロ交差表面近傍ボクセルキューブをインスタンシングパイプライン（12頂点キューブ × インスタンス数）で高速描画。
- **SDF AABB枠線3D描画 (`line_pipeline`)**:
  - 各ボーンの有効判定範囲を示す12本のエッジ枠線を専用3Dラインパイプラインでシアン色描画。
- **egui 表示切替チェックボックス**:
  - `Show Cloth Mesh` / `Wireframe` / `Colliders` / `SDF Voxels` / `SDF BBox` をチェックボックス1つで瞬時にトグル表示可能。

#### 4. コライダー同期の一元化とBlender挙動パリティ保証
- **コライダー抽出の一元化 (`extract_all_scene_colliders`)**:
  - Blender In-process (`sync_colliders`) と GUIクライアント (`gui_client.py`) で二重管理されていたコライダー抽出ロジックを `collider.extract_all_scene_colliders` に一元化。
  - アナリティックコライダー（球・カプセル・平面）、一般メッシュコライダーに加え、`BONE_SDF` の関節メッシュ（Joint Mesh）も動的アクティブ化判定（`joint_rotation_threshold`）および変形モディファイア評価（`depsgraph`）を含めて統一抽出。
  - 定期同期（`UpdateColliders`）時に関節メッシュが消失する不具合を解消し、変形モディファイア（Lattice, Mirror, Armature）の評価漏れも防止。
- **シーンFPSと物理タイムステップの同期**:
  - `SceneInitData` にシーンのFPS（`fps`）を送信し、GUI側の物理固定時間刻み（`fixed_dt = 1.0 / fps`）を動的設定。
  - ディスプレイ更新レート（144Hz〜300FPS+）に影響されないタイムアキュムレータ（Fix Your Timestep）方式により、Blenderのタイムライン再生と実時間・ステップ刻みの同期（パリティ）を確保。

### 6.5 インタラクティブ操作機能 (Interactive Grab & Dynamic Pinning)

Taremin Cloth GUI は、Blenderアドオンのインタラクティブモード（`ops/interactive.py`）と同様のマウス操作（布の掴み・引っ張り・ピン留め）をスタンドアロンビューポート上で提供します。

```mermaid
sequenceDiagram
    participant User as ユーザー (Mouse / Key)
    participant GUI as Taremin Cloth GUI (winit / egui)
    participant Core as GpuClothSimulator (cloth_core)

    Note over User,GUI: 1. 左クリック押下 (Grab 開始)
    User->>GUI: Mouse Left Click
    GUI->>GUI: pick_vertex (スクリーン半径45px以内探索)
    GUI->>Core: set_pin_target(v_idx, pos, 1.0)
    
    Note over User,GUI: 2. ドラッグ操作 (引っ張り)
    User->>GUI: Cursor Moved (Drag)
    GUI->>GUI: ビュー直交平面とのレイ交点計算 (ΔW)
    GUI->>Core: set_pin_target(v_idx, target_pos, 1.0)
    GUI->>GUI: egui 2D Overlay 描画 (黄丸 + 接続ライン)

    Note over User,GUI: 3. ピン固定 (P キー押下)
    User->>GUI: Key 'P' Pressed
    GUI->>GUI: pinned_verts に登録 (永続固定)
    GUI->>GUI: egui 2D Overlay 描画 (赤丸マーカー)

    Note over User,GUI: 4. マウス解放
    User->>GUI: Mouse Left Release
    alt ピン留めされていない頂点
        GUI->>Core: release_pin(v_idx) (物理運動に復帰)
    else ピン留め済み頂点
        Note over GUI,Core: ピン位置をドラッグ先座標で保持
    end
```

#### 1. オンデマンド・ピッキング設計
- **オンデマンド・スクリーン空間ピッキング**:
  - 毎フレームのCPUリードバックによる性能低下を避けるため、左クリック押下時またはキー押下時のみ1度 `sim.get_positions_flat` を実行して最近傍頂点（スクリーン半径45px以内）を特定。
- **ビュー平面投影ドラッグ**:
  - クリック時のカメラ視線前方向ベクトルを法線とする平面上でマウス移動差分 $`\Delta\vec{W}`$ を計算し、$`\vec{P}_{\text{target}} = \vec{P}_0 + \Delta\vec{W}`$ として `sim.set_pin_target` を更新。ドラッグ中は3D目標座標をGPUに渡すのみで、300+ FPSのシミュレーション速度を維持。

#### 2. 動的ピン留め（Dynamic Pinning）と一括解除
- **`P` キーによるトグル**:
  - ドラッグ中またはカーソル直下の頂点をその場に固定（Pin）。再度 `P` キーを押すと解除（Unpin）され物理運動に復帰。
- 「**📌 Clear Pins**」ボタン:
  - UIのControlパネルに配置されたボタン1つで、全ピン（`pinned_verts` および `dynamic_pins`）を一括解除。

#### 3. egui 2D オーバーレイ可視化
- **GPUベクタ即時描画 (`layer_painter`)**:
  - egui の `layer_painter(Order::Foreground)` を活用し、追加のGPUシェーダーや頂点バッファを生成することなく、固定ピン（赤丸）およびドラッグ目標位置・接続ライン（黄丸＋ライン）を論理ポイント座標系で即時テッセレーション・描画。

#### 4. ブラシ演算核 (Brush Kernel: `cloth_core::smooth`)
- **配置**: ブラシ演算の単一真実源としてRust核に純CPU関数群を置く。平滑化（`build_adjacency_csr` / `laplacian_smooth_targets` / `radial_expand_targets`）に加え、グラブ系の共通演算（`falloff_weights` / `verts_in_brush` / `depth_keep_mask` / `select_grab_pins` / `radial_adjust` / `grab_drag_targets` / `ray_plane_hit`）も同モジュールに集約する。GPU初期化不要・WGSL不使用のため、Blenderアドオン・GUI・ヘッドレステストの三者で再利用可能。単一グラブのピッキング（レイキャスト・画面最近傍・座標変換）は `bpy` 依存のため Python 側に残し、平面と差分のデータ境界で分離する。
- **PyO3公開**: `brush_*` 関数群および一括ピンAPI `ClothSimulator.set_pins_batch` (単一 `upload_pins` で確定し、毎頂点全量再送の O(N^2) を回避)。Python側 (`brush/math.py`・各ツール) はRust優先・NumPyフォールバックで、parity は `tests/core/test_smooth_parity.py` (許容誤差 1e-4) で保証する。
- **注意**: 入力は明示CSRであり、縫合展開済みの sim 内部隣接 (`ClothMesh::adj_*`) ではない。縫合トポロジーへの依存を排し、Python/Rust 間の決定性を優先した設計である。

### 6.6 高精度絶対時刻フレームペーシングとオンデマンドリードバック設計

Taremin Cloth GUI は、GPUの計算余力を活かしつつ、目標フレームレート（例: 60 FPS）の安定維持を目的とした絶対時刻フレームペーシング機構を備えています。

#### 1. 絶対時刻ペーシング（Absolute Time Pacing）
- **OSメッセージディスパッチ遅延の影響抑制**:
  - 描画ループ末尾でスリープする従来の方式では、Windows DWM や winit のイベント巡回遅延（約5ms）がフレーム周期に加算されてフレームレートが低下（16.6ms + 5ms = 21.6ms / 46 FPS）する問題がありました。
  - `RedrawRequested` の「先頭」で次フレーム予定時刻（`self.next_frame_time`）まで待機し、末尾では即座に `window.request_redraw()` を呼ぶ絶対時刻ペーシングへ刷新。OSディスパッチ遅延を待機時間内部で相殺し、安定した 60.0 FPS を維持します。
- **高精度ハイブリッド待機**:
  - `timeBeginPeriod(1)` により Windows タイマースケジューラ解像度を 1.0 ms に引き上げ。
  - 残り時間 2 ms 以上はスリープ、残り 1.5 ms 未満は `std::hint::spin_loop()` によるマイクロ秒同期を実施。
  - `about_to_wait` において実行中は `ControlFlow::Poll` を指定し、OS によるプロセス休止を防止。

#### 2. GPU 座標リードバックのオンデマンド化
- **GPU同期ストール（実測20〜25ms）の回避**:
  - Blender 連携において、定期的な `sim.get_positions_flat`（`device.poll(Maintain::Wait)`）による GPU パイプライン停止を防ぐため、Blender から `GetLatestCoords` が要求された直後の1フレームのみリードバックを実行するオンデマンド方式を採用。
  - 通常表示時および軽量ステータス要求時（`GetStatus`）はリードバックを行わず、同期待機オーバーヘッドを回避。

#### 3. Mailbox プレゼンテーションモード
- Surface の `present_mode` においてトリプルバッファリング（`Mailbox`）を優先選択し、DWM 垂直同期とアプリ内タイマーの干渉（ビート現象によるフレーム落ち）を防止。

### 6.7 配布パッケージへの同梱 (Release Bundling)

Taremin Cloth GUI 実行バイナリはプラットフォーム別にビルドされ、Blenderアドオン配布zip内に `bin/` として同梱されます（`tools/package_addon.py`、`.github/workflows/release.yml` の `Build standalone GUI` ステップ）。

- **同梱レイアウト**: `taremin_cloth/bin/taremin_cloth_gui[.exe]`（Windowsのみ `.exe`）。Linux/macOS用バイナリは zip 内で Unix 実行権限（`0o755`）付きで記録されます。
- **解決順序** (`ops/gui.py: resolve_gui_binary_path`): 配布レイアウト `bin/` を最優先し、開発レイアウト（`target/release/`、`target/<triple>/release/`、`target/debug/`）にフォールバックします。拡張子は実行プラットフォームに応じて `.exe` 付き・無しの両方を探索します。
- **macOS**: `x86_64` + `aarch64` を `lipo` で結合したUniversalバイナリを同梱します。
- **リリースCI**: パッケージング時に `--require-gui` を付与し、GUIバイナリ欠落をエラーとして検出します（ローカル開発時は警告のみでGUI無しパッケージも許容）。

---

## 7. 国際化 (i18n: Internationalization) 設計

Taremin Cloth は、Blender標準の翻訳システム（`bpy.app.translations`）に準拠した多言語UI管理モジュール（`taremin_cloth.i18n`）を備えています。デフォルト言語を英語（`en_US`）とし、日本語（`ja_JP`）に対応しています。

```mermaid
graph TD
    subgraph Blender UI
        Panel[パネル: TAREMIN_CLOTH_PT_*<br>bl_translation_context: TareminCloth]
        Prop[プロパティ: RNA定義 / bl_description]
        DynStr[動的UI文字列 / trans]
        OpBtn[オペレーターボタン / layout.operator]
    end

    subgraph i18n Subsystem
        Dict[TRANSLATIONS_DICT]
        AppTrans[bpy.app.translations API]
    end

    Panel -->|pgettext_iface msg, TareminCloth| AppTrans
    Prop -->|pgettext_iface msg, TareminCloth| AppTrans
    DynStr -->|trans msg, TareminCloth| AppTrans
    OpBtn -->|"trans msg, TareminCloth (事前翻訳)"| AppTrans
    Dict -->|TareminCloth 単一コンテキスト登録| AppTrans
    AppTrans -->|ja_JP: 日本語UI表示| Panel
    AppTrans -->|ja_JP: 日本語プロパティ・説明文| Prop
    AppTrans -->|ja_JP: 日本語ボタン| OpBtn
```

### 7.1 名前空間隔離アーキテクチャ (`TareminCloth` 単一コンテキスト + 事前翻訳)

- **他アドオンおよびBlender標準への干渉・被干渉の防止**:
  - 一般コンテキスト `*`（`bpy.app.translations.contexts.default`）や標準コンテキスト `Operator` にメッセージを登録すると、他のすべてのアドオンやBlender本体の同名メッセージを上書きしてしまう危険性や、逆に他アドオンによってTaremin Clothの翻訳が影響を受けるリスクが生じます。
  - 本アドオンでは、**一般コンテキスト `*` および `Operator` コンテキストへの登録を行わない（各0件維持）名前空間隔離** を採用しています。
- **RNAプロパティ描画におけるコンテキスト強制問題と事前翻訳（Pre-translation）**:
  - BlenderのC++描画ルーチン（`layout.prop`）は、親パネルの `bl_translation_context` を無視し、RNAプロパティ定義自身の `translation_context`（デフォルトは `*`）で辞書を検索します。このため、一般コンテキスト `*` を不使用とした環境では、カスタムラベル（`layout.prop(..., text="...")`）が英語のまま未翻訳になる問題が生じます。
  - これを回避するため、UI描画層（`panels.py`, `preferences.py`, `presets.py`）内の固定テキスト・オペレーターボタンを **`text=i18n.trans("...")` による事前翻訳** で渡すアーキテクチャを採用しています。これにより、Blender内部のコンテキスト強制を回避し、一般コンテキスト `*` や `Operator` を汚染することなく日本語翻訳が適用されます。
  - ラベルを指定しない自動プロパティ名描画に対しては、`properties.py` および `preferences.py` の全プロパティ定義関数（`FloatProperty`, `IntProperty`, `BoolProperty`, `EnumProperty`, `StringProperty`, `FloatVectorProperty`）にラッパー（`_wrap_prop`）を適用し、プロパティ定義側で `translation_context=i18n.CONTEXT`（`"TareminCloth"`）を自動付与しています。
- **オペレーターの `bl_translation_context` と `Operator` コンテキストの不使用化**:
  - UIパネル上のボタン描画は事前翻訳（`text=i18n.trans("...")`）されるため、Blender内部の `Operator` 辞書検索はバイパスされます。
  - パネル外での表示（F3オペレーター検索、Undo履歴、Keymap、ツールチップ等）に対しては、アドオン内の全オペレータークラス（`ops.*`, `presets.*`）に `bl_translation_context = i18n.CONTEXT`（`"TareminCloth"`）を明示的に付与しています。
  - Blender C++ 内部のオペレーター名解決ルーチン（`WM_operatortype_name`）は、`ot->translation_context` が指定されていれば `"Operator"` ではなくそのコンテキストで辞書引きを行う仕様となっているため、`i18n.py` の辞書登録側で `("Operator", msgid)` への自動展開を行う必要がなくなり、**`"TareminCloth"` 単一コンテキストのみへの統一** を達成しています。
- **動的ラベル・メニュータイトルの接頭辞分離翻訳**:
  - `Selected: {obj.name}` や `Cloth Objects ({count})` などの動的変数を埋め込むUI要素については、固定接頭辞部分（`Selected:`, `Cloth Objects` 等）を `i18n.trans()` 経由で翻訳してから文字列結合を行うパターンに統一しています。
- **英語マスター (`en_US.json`) 基準の JSON ファイル分離データ管理**:
  - 翻訳辞書データは `i18n.py` のソースコード内から完全に排除され、`python/taremin_cloth/translations/*.json` に独立ファイルとして分離管理されています。
  - `en_US.json` を英語マスター（全メッセージIDがキーと値として定義された基準ひな形）とし、各言語ファイル（`ja_JP.json`、将来の `zh_CN.json` 等）は `en_US.json` と 1:1 に完全対応するキー構造を持ちます。
  - `i18n.py` は純粋な動的ファイルローダーとして機能し、新言語の追加時にも Python コードの修正が一切不要（JSON を配置するだけで即座に自動認識）なアーキテクチャを実現しています。

### 7.2 翻訳完全性検証テストとライフサイクル管理

- **完全性検証テストスイート (`tests/core/test_i18n.py`)**:
  - `TestI18nStrictBlenderUsage`: アドオン登録時にBlenderが認識する全RNA構造体（Properties/Enum）、全オペレーター（`bl_label`/`bl_description`/プロパティ）、全パネル/メニュー、動的Enumアイテム、UI引数を完全抽出し、辞書内の全エントリが **100% 実際に使われていること（デッドキー0件）** を機械的に厳密検証。
  - `TestI18nDynamicUIDraw`: `MockLayout`（UIインスペクター）により、オブジェクト未選択、布・コライダー無効、簡単モード、詳細モード、全コライダー種別（Sphere, Capsule, Plane, Mesh, Bone SDF, Mesh SDF）、アニメーション駆動など **全UI状態マトリクスを網羅** して全パネルの `draw()` を動的実行。日本語文字（ひらがな・カタカナ・漢字）の含有判定により、事前翻訳された英字混じりテキスト（例: "Taremin Cloth GUIを起動", "FPSを表示"）の誤検知を防ぎつつ、未翻訳の英語テキストを1件の漏れもなく確実に検知。
  - `TestI18nRNACoverage`: 全設定クラス（RNA定義・Enum選択肢）および全オペレーターを走査し、辞書登録漏れ（未翻訳キー）を自動検知。
- **再登録・リロード耐性**:
  - `i18n.register()` では、アドオンの再読み込み（F8やスクリプト再実行）時に `ValueError` が発生することを防ぐため、事前に `bpy.app.translations.unregister(__name__)` を例外安全に呼び出してから再登録を行います。
- **CLI・スタンドアロン実行との透過性**:
  - `HAS_BPY` および `IS_REAL_BLENDER` チェックにより、Blender GUIが存在しないヘッドレス環境や単体テスト・CLIツール（`log_tools`）から呼び出された場合でも、未定義エラーを起こさず安全にフォールバック（原文英語をそのまま返却）します。

---

## 8. タイムラインキャッシュとシミュレーションベイク設計 (Simulation Bake & Read-only Playback)

### 8.1 課題と設計思想：オンザフライ計算から完全ベイク制への移行

XPBD物理シミュレーションは本質的に「直前フレーム（$`t-1`$）の状態から次フレーム（$`t`$）を積分する」時系列依存（マルコフ過程）を持ちます。
一方、Blenderのタイムラインはマウスによるスクラブ（任意フレームへのドラッグ移動）、逆再生、キーフレームジャンプなどの非連続・非決定論的なフレーム移動を許容します。

タイムライン再生中にオンザフライで1フレームずつ動的計算を行うアーキテクチャでは、飛び飛びのフレーム移動時に未計算フレームのスキップガードやGPU内部状態同期、穴あきキャッシュの検知など極めて複雑な例外処理が必要となり、不具合の温床となっていました。

これを抜本的に解決するため、Taremin Cloth ではBlender標準の物理シミュレーション（Clothモディファイア、Mantaflow等）に準拠した「**一括ベイク（Bake）＆タイムライン参照専用（Read-only Playback）**」アーキテクチャを採用しています。

```mermaid
graph TD
    subgraph "1. 試行錯誤フェーズ (Real-time Tuning)"
        Interactive[インタラクティブモード<br>Grab / Drag / Live GUI] -->|リアルタイム確認| Params[物理パラメータ調整]
    end

    subgraph "2. ベイクフェーズ (Bake)"
        Params -->|Bake Simulation 実行| EngineBake[一括計算ループ<br>bake_cloth_simulation]
        EngineBake -->|全フレーム頂点座標保存| CacheMap[_timeline_frame_cache<br>Memory PointCache]
    end

    subgraph "3. 再生・確認フェーズ (Playback)"
        CacheMap -->|タイムライン再生 / スクラブ| FrameHandler["cloth_frame_handler<br>O(1) 参照・メッシュ適用"]
        FrameHandler -->|Free Bake 実行| FreeBake[キャッシュ破棄・レスト復元]
        FreeBake --> Params
    end
```

### 8.2 コアコンポーネントと動作仕様

1. **一括ベイク実行 (`bake_cloth_simulation` / `taremin_cloth.bake`)**:
   - `scene.frame_start` から `scene.frame_end` までの全フレームをヘッドレスループで連続ステップ計算。
   - 不要なビューポート再描画を抑止し、純粋なGPU物理ステップと頂点座標収集を高速に実行。
   - 各フレームの座標を `_timeline_frame_cache[obj.name][frame]` に完全格納。
   - ウィンドウマネージャーのプログレスバー（`progress_begin` / `progress_update` / `progress_end`）により進捗を表示。
2. **タイムライン参照専用ハンドラー (`cloth_frame_handler`)**:
   - `frame_change_post` ハンドラー内では、**GPUシミュレーション計算を一切実行しない**。
   - `current_frame in obj_cache` の場合は、キャッシュされた頂点配列を $`O(1)`$ でメッシュに適用するのみ。
   - 未ベイク時またはキャッシュ範囲外の場合は初期レスト形状を維持。
   - これにより、高速スクラブ、逆再生、ジャンプを行ってもシミュレーション破綻や時系列崩壊が原理的に発生しない。
3. **ベイク破棄 (`free_scene_bake` / `taremin_cloth.free_bake`)**:
   - キャッシュを破棄し、メッシュを初期レストポーズ（`restore_rest_positions`）に復元し、タイムラインを開始フレームに巻き戻す。
4. **ベイク中のパラメータ保護（ロック）**:
   - ベイク完了後は、不用意なパラメータ変更による結果の齟齬を防ぐため、UIパネル上の物理設定を自動的にロック（`layout.active = False`）。
   - パラメータを再調整したい場合は `Free Bake` ボタンを押してロックを解除するワークフローを徹底。

---

## 9. 独立GUIおよびスタンドアロン・デモスイート設計 (Standalone GUI & Demo Suite Architecture)

### 9.1 課題と設計思想：Blender非依存の高速検証と定番ベンチマーク
布物理シミュレーションの開発・デバッグ・リファクタリングにおいて、Blenderの起動（数秒〜十数秒）を介さずにミリ秒単位でリアルタイム（60FPS以上）に対話検証できる環境が不可欠です。
また、学術論文や物理エンジンの標準テストベンチに準拠した定番シーンを備えることで、アルゴリズムの正当性と回帰耐性を客観的に評価できます。

Taremin Cloth では、Rust製スタンドアロンGUI（`crates/cloth_gui`）内に **全7種のプロシージャル・デモスイート (`demo_scenes.rs`)** を内蔵し、さらに同一の物理条件をヘッドレスCI自動回帰テスト（`tests/physics/test_demo_scenes.py`）と共有する統合検証基盤を配備しています。

```mermaid
flowchart TD
    subgraph DemoRegistry ["内蔵デモスイート (demo_scenes.rs)"]
        D1["1. Sphere Draping<br>(球体落下・ドレープ・摩擦)"]
        D2["2. Two-Point Curtain<br>(2点吊りカーテン・伸び耐性)"]
        D3["3. Ground Folding<br>(地面折り畳み・多層自己衝突)"]
        D4["4. Multi-Layer Cloth<br>(多層レイヤー・外側維持)"]
        D5["5. Cloth Twisting<br>(布のねじり絞り・極限接触)"]
        D6["6. Funnel Pass<br>(漏斗・挟み込み通過)"]
        D7["7. Garment Sewing<br>(衣服縫合・マネキン着用)"]
    end

    subgraph StandaloneGUI ["独立GUI (taremin_cloth_gui)"]
        GUI["winit + egui + wgpu<br>・60FPSリアルタイム描画<br>・ComboBoxで即時シーン切替<br>・マウスGrab / Pin操作<br>・剛性/重力/FPSスライダー"]
    end

    subgraph HeadlessCI ["CI自動回帰テスト (test_demo_scenes.py)"]
        CI["Python unittest (.venv_ci)<br>・球体貫通深さチェック<br>・エッジ最大伸び率 (<= 5%)<br>・地面下めり込み防止<br>・放射距離差分 (Outer >= Inner)"]
    end

    DemoRegistry -->|Standalone 実行| StandaloneGUI
    DemoRegistry -->|同一物理パラメータ| HeadlessCI
```

### 9.2 デモスイート全7種の検証仕様

| # | デモシーン | 構成概要 | 検証・アサーション指標 |
|---|---|---|---|
| **1** | **Sphere Draping**<br>（球体落下・ドレープ） | 球体コライダー（$`R=0.16`$m）の上方に水平正方形布（$`35 \times 35`$）を自重落下。 | ・球体表面へのドレープとシワ形成<br>・球体内部への貫通深さマージン維持（貫通なし）<br>・エッジ歪み率 $`\le 1.12`$<br>・NaN/発散の非発生 |
| **2** | **Two-Point Curtain**<br>（2点吊りカーテン） | 上端左右角頂点をピン固定した垂直布（$`35 \times 25`$）が自重で垂れ下がる。 | ・ピン位置の完全固定維持<br>・完全非伸縮剛性（Inextensible PBD: 伸び率 5% 以内）<br>・自然なカテナリー曲線（中央垂れ下がり・横幅収縮） |
| **3** | **Ground Folding**<br>（地面折り畳み） | 地面平面コライダー（$`Z=0`$）の上方に縦長布（$`15 \times 75`$）を初期正弦波たわみ付きで配置し落下。 | ・地面下（$`Z < 0`$）へのめり込み防止（厚みマージン内）<br>・アコーディオン状（蛇腹）の規則的な折り重なり<br>・多層自己衝突（V-T, E-E）による反発と安定スタック |
| **4** | **Multi-Layer Cloth**<br>（多層レイヤー布） | 球体上にインナー（`layer_id=0`）とアウター（`layer_id=1`）の2枚を重ねて配置。 | ・球体中心からの放射距離比較（$`d_{\text{outer}} \ge d_{\text{inner}}`$）<br>・アウター層の内側潜り込み防止（Untangling） |
| **5** | **Cloth Twisting**<br>（布のねじり絞り） | 長方形布の上下端をピン固定し、下端を逆方向に約270度ねじった初期変形を付与。 | ・極限の高密度自己接触下でのトポロジーCCD安定性<br>・ピン端の幾何固定維持<br>・局所ラプラシアン突起（トゲトゲ）なし |
| **6** | **Funnel Pass**<br>（漏斗・スリット通過） | カプセルコライダーで構成された円錐漏斗の開口部から布を自重通過。 | ・狭小空間における挟み込み・すり抜け耐性<br>・布全体の落下通過（重心 $`Z`$ の進行）<br>・コライダーと自己衝突の協調収束 |
| **7** | **Garment Sewing**<br>（衣服縫合・着用） | 人体胴体コライダーの前後から2枚の身頃布を縫合バネ（`sewing_springs`）で引き寄せる。 | ・縫合バネ収縮と密着剛体ロック（`enable_sewing_lock`）<br>・縫合優先モード（`sewing_priority`）による皺抑制とフィット<br>・過渡期過大歪みの回復と最終タイトフィット（歪み率 $`\le 1.80`$、自然長復元率 1.025） |

### 9.3 物理質量スケール（`areal_inv_masses`）とトゲトゲ・暴れ検知仕様

XPBD物理シミュレーションにおいて、頂点質量とコンプライアンス（$`\alpha = \frac{1}{k \Delta t^2}`$）の比率は拘束補正比率（$`\frac{\sum w}{\sum w + \alpha}`$）を決定づける最重要ファクターです。
デモスイートおよびCIテストでは、Blender本番環境と同一の `cloth_core::mesh::areal_inv_masses`（三角形面積 $`\times`$ 面密度 $`0.15 \sim 0.22\,\text{kg/m}^2`$）によるグラム単位（$`m \approx 0.1\,\text{g}`$）の物理質量を全シーンで統一適用しています。

また、局所的な高周波ジッター・トゲトゲ化・エッジ引き裂かれを確実に不合格とするため、CIテスト（`tests/physics/test_demo_scenes.py`）では以下の3重アサーションが毎ステップ実行されます：
1. **エッジ歪み率（Edge Strain Ratio）**: $`\max(L / L_0) < 1.30`$（通常デモ）、縫合時過渡期許容と結合後収束判定
2. **離散ラプラシアン（局所曲率・トゲトゲ度）**: 各頂点と接続隣接頂点群の平均位置とのズレが局所エッジ長平均に対して一定比率を超えて突出していないこと
3. **高周波速度スパイク検知**: 自由落下終端速度を大きく逸脱する異常加速（ジッター）の検知

### 9.4 布のしなやかさ適正化仕様（せん断柔軟性・座屈シワ・自然な薄さと減衰）

初期のデモシーンでは「布全体がプラスチック板のように硬く突っ張る」という課題が存在しました。物理的・幾何学的な根本原因を解明し、以下の4原則に基づいて全デモシーンのしなやかさを適正化しています：

1. **格子対角線の基本エッジ除外とせん断柔軟性（Shear Compliance）の確保**:
   - 織物（布）の本質は直交する縦糸・横糸であり、対角方向には容易に菱形変形（せん断）できる異方性を持ちます。
   - `generate_grid_mesh` において対角線 `(v00, v11)` を基本エッジ（Tension/Compression）から除外。対角方向の拘束は `ClothMesh` 内部で自動生成される対向頂点間のせん断拘束（`shear_stiffness: 50.0 ~ 80.0 N/m`）に委ねることで、剛体トラス化を防ぎ布らしいしなやかなせん断変形を実現しています。
2. **圧縮剛性（`compression_stiffness`）の低減とオイラー座屈シワの許容**:
   - 糸は圧縮荷重を受けると直ちに座屈してシワになります。圧縮剛性を過大（400〜600 N/m）に設定すると板のように突っ張るため、`50.0 ~ 60.0 N/m` に設定し、着地や覆いかぶさり時の自然な細かいシワ・アコーディオン折り畳みを可能にしました。
3. **曲げ剛性（`bending_stiffness`）の適正化**:
   - 秒間1500回（25サブステップ×4反復）のXPBDループにおいて、`bending_stiffness: 1.5 ~ 2.5` は毎フレーム約88%の曲がりを平坦へ強制復元する過大な値でした。これを `0.3 ~ 0.4 N/m` に調整し、重力に逆らわず曲面に美しく沿うドレープを獲得しました。
4. **布厚（`thickness`）と拘束減衰（`damping`）の自然化**:
   - 自己衝突の幾何学的厚みを 6〜7mm から `0.0035 m`（3.5mm）へと薄型化し、折り重なり時の不自然な大回り・浮き上がりを解消。
   - 折れ曲がり運動への粘性ブレーキ（`bending_damping: 1.0 -> 0.2`）を抑制し、布の軽快な揺れ・ヒラヒラ感を回復しました。

### 9.5 独立GUI自己衝突リアルタイム設定UI (Self-Collision Controls)

スタンドアロンGUI（`crates/cloth_gui`）の左ペインに `Self-Collision` CollapsingHeader を新設し、Blender UIと同等の詳細な自己衝突挙動をGUI実行中に動的リアルタイム変更可能です：

- **Enable Self-Collision (チェックボックス)**: 自己衝突パイプライン全体の有効化/無効化。
- **Algorithm (切り替えボタン: Direct / Pair Cache / V-V (Virtual))**:
  - `Direct`: 従来のV-T（頂点対面）+ E-E（辺対辺）直接探索方式。
  - `Pair Cache`: 接近ペアキャッシュ方式（I-Cloth 2018）。
  - `V-V (Virtual)`: 仮想コライダー粒子サンプリング＋純粋球対球反発方式。選択時は生成された仮想頂点数をリアルタイム表示し、不要なE-E/Untangling項目を自動省略。
- **Edge Collision (E-E) (チェックボックス)**: エッジ同士の交差防止（Edge-Centric E-E Directパス）の有効化/無効化（Direct / Pair Cache時のみ）。
- **Untangling (チェックボックス)**: レイヤー階層（`layer_id`）に基づく外層への自動押し出し機能の切り替え（Direct / Pair Cache時のみ）。
- **Relief Factor (スライダー: 0.05 〜 1.00)**: 自己衝突変位の反復あたり適用緩和係数。
- **Coupled Mode (ボタン4択: OFF / Relaxation / Per-Iteration / Full)**: 値と表示名の対応は `crates/cloth_gui/src/coupled_mode.rs` の `COUPLED_MODES` に集約（`0..=3` はコアの `coupled_mode` と同値）。
  - `OFF` (0): 緩和なし（標準推奨・自縛ロック防止）
  - `Relaxation` (1): 自己衝突後に距離拘束を再適用（対向押し付け時の過剰伸長抑制）
  - `Per-Iteration` (2): 各反復で自己衝突を同調解決し、仕上げ緩和は行わない
  - `Full` (3): 各反復で自己衝突を同調解決し、仕上げ緩和も行う（Blenderの `FULL_COUPLED` と同じ。多重プリーツ等向け高精度設定）

変更は `sim.set_enable_self_collision()`、`sim.set_self_collision_algorithm()`、`sim.set_enable_edge_collision()`、`sim.set_self_collision_options()`、`sim.set_coupled_self_collision_options()` を介して即座にGPU物理コアへ送信され、シミュレーションをリセットすることなく挙動差分を確認できます。

### 9.6 起動と運用
```bash
# デフォルト（Sphere Draping）で独立GUIを起動
cargo run -p cloth_gui

# 指定デモシーンを直接起動
cargo run -p cloth_gui -- --demo folding   # 地面折り畳み（アコーディオン）
cargo run -p cloth_gui -- --demo curtain   # カーテン（カテナリードレープ）
cargo run -p cloth_gui -- --demo layer     # 多層レイヤー布
cargo run -p cloth_gui -- --demo twist     # ねじり絞り
cargo run -p cloth_gui -- --demo funnel    # 漏斗通過
cargo run -p cloth_gui -- --demo sewing    # 衣服縫合

# CI最小隔離環境での自動回帰テスト実行
python run_tests.py --ci -t tests/physics/test_demo_scenes.py
```

---

## 10. エンジンコア機能・クライアント統合カバレッジ監査アーキテクチャ (Feature & Client Coverage Audit)

Taremin Cloth は、物理シミュレーション核（`crates/cloth_core`）に対して「Blender アドオン (`python/taremin_cloth`)」と「独立GUI (`crates/cloth_gui`)」の2つの異なるクライアントを持ちます。
新機能やパラメータの追加時に片方のクライアントへの反映漏れ（機能非対称性・同期漏れ）を防ぐため、3つの測定軸に基づく統合カバレッジ監査システムを配備しています。

### 10.1 3つの測定軸 (3 Audit Axes)

1. **軸 A: SimConfig 物理パラメータ・カバレッジ (全52項目)**
   - コアの正本である `SimConfig`（`crates/cloth_core/src/config.rs`）の全設定項目が、Blender側（`simconfig.py`, `properties.py`, `panels.py`）および独立GUI側（`SceneInitData`, `GuiParamsUpdate`, `app.rs`）にどこまで到達しているかを照合。
2. **軸 B: シミュレータ API / メソッド・カバレッジ (全129メソッド)**
   - `ClothSimulator`（PyO3 / Rustコア）が公開する全APIのうち、Blender Pythonアドオンおよび独立GUIから実際に呼び出されている割合を解析。
3. **軸 C: コライダー & 機能種別カバレッジ (全20機能)**
   - 形状コライダー（球/カプセル/平面/メッシュ/ボーンSDF）および対話機能（Grab/Pin/Cold Resume/GPUプロファイル/デバッグ録画等）のサポート状況を網羅。

### 10.2 カバレッジ測定サマリー (実測値)

| レイヤー / 軸 | 実装数 / 全数 | カバレッジ (%) | 状態 |
|---|:---:|:---:|:---:|
| **軸 A: Blender Engine** (`simconfig.py`) | 52 / 52 | **100.0%** | ✅ 完全網羅 |
| **軸 A: Blender Properties** (`properties.py`) | 52 / 52 | **100.0%** | ✅ |
| **軸 A: Blender Panels** (`panels.py`) | 49 / 52 | **94.2%** | ✅ |
| **軸 A: GUI IPC Init** (`SceneInitData`) | 52 / 52 | **100.0%** | ✅ 完全網羅 |
| **軸 A: GUI IPC Update** (`GuiParamsUpdate`) | 52 / 52 | **100.0%** | ✅ 完全網羅 |
| **軸 A: 独立GUI 単体UI** (`app.rs`) | 52 / 52 | **100.0%** | ✅ 完全網羅 |
| **軸 B: Blender API 利用率** | 83 / 129 | **64.3%** | ⚠️ |
| **軸 B: 独立GUI API 利用率** | 13 / 129 | **10.1%** | ⚠️ 最小利用 |
| **軸 C: Blender 機能・コライダー網羅** | 20 / 20 | **100.0%** | ✅ |
| **軸 C: 独立GUI 機能・コライダー網羅** | 15 / 20 | **75.0%** | ✅ |

### 10.3 監査ツールの実行とCI回帰テスト

```bash
# 1. コンソールにカバレッジサマリーと未実装差分を表示
python tools/audit_feature_coverage.py
# または log_tools 経由で実行
python -m taremin_cloth.log_tools coverage

# 2. Markdown形式でマトリクス表を出力 (ドキュメント貼り付け用)
python tools/audit_feature_coverage.py --format markdown

# 3. CI自動テスト (Blender Engine 100%パリティおよびGUIベースライン退行防止)
python run_tests.py --ci -t test_feature_coverage.py
```

---

## 11. アーキテクチャ防護・プロトコル検証体制 (Protocol & Integrity Verification)

Python（Blender UI / スクリプト）、Rust（物理コア / PyO3）、および wgpu / WGSL（GPUバッファ / コンピュートシェーダー）の3層間におけるデータの受け渡し不整合やパラメータ欠落を恒久的に防止するため、**静的4層監査**と**動的E2E GPUリードバック検証**の2重防護体制を配備しています。

```mermaid
flowchart TD
    subgraph Layer1["1. Blender UI / Python"]
        Prop["properties.py (UI定義)"]
        Collect["simconfig.py (収集辞書)"]
        FfiCall["ClothSimulator (PyO3呼び出し)"]
    end

    subgraph Layer2["2. Rust Core (PyO3)"]
        PyBinding["cloth_py / lib.rs"]
        RustSim["GpuClothSimulator"]
        Config["SimConfig / config_impl.rs"]
    end

    subgraph Layer3["3. wgpu / WGSL"]
        GpuBuf["params_buffer (Uniform) / Storage Buffer"]
        Shaders["predict.wgsl, collision.wgsl, etc."]
    end

    subgraph Defense["防護・検証システム"]
        Audit["tools/audit_protocol.py<br>(静的4層突合チェッカー)"]
        InspectApi["sim.inspect_*_params()<br>(GPU実値リードバックAPI)"]
        IntegrityTest["tests/core/test_protocol_integrity.py<br>(動的E2Eテスト)"]
    end

    Prop --> Collect --> FfiCall --> PyBinding --> RustSim --> GpuBuf --> Shaders
    Audit -.->|AST静的検査| Prop
    Audit -.->|辞書キー照合| Collect
    Audit -.->|構造体定義照合| Config
    Audit -.->|WGSL構造体照合| Shaders

    FfiCall -.->|ランタイム投入| IntegrityTest
    GpuBuf -.->|リードバック| InspectApi -.->|実値アサーション| IntegrityTest
```

### 11.1 静的プロトコル監査チェッカー (`tools/audit_protocol.py`)
Blender非依存でPython AST、Rustソースコード、およびWGSLシェーダー定義を静的解析し、以下の4層間の整合性を監査してすべての不整合を `is_ok` 合否判定へ統合します：
1. **Blender Property ↔ Python SimConfig**: 全 `PropertyGroup` および `AddonPreferences` を検査し、UIプロパティ定義が `simconfig.py` に正しく参照・接続されているかを検証（未接続・孤立プロパティを検知）。
2. **Python SimConfig ↔ Rust SimConfig**: `LIVE_KEYS` と `SimConfig` 構造体フィールドの1対1一致、および `Rust SimConfig::default()` ↔ `properties.py` デフォルト値の一致を検証。
3. **Rust Uniform ↔ WGSL Struct**: シェーダーUniform構造体（`SimParams`, `CollisionParams`, `SelfCollisionParams` 等、パディング除く）とRust側定義のフィールド突合を実施。

```bash
# プロトコル整合性監査の実行
python tools/audit_protocol.py
# CI用（不整合検知時に非ゼロコードで終了）
python tools/audit_protocol.py --check
# log_tools 経由
python -m taremin_cloth.log_tools check-protocol
```

### 11.2 動的E2Eプロトコル検証テスト (`tests/core/test_protocol_integrity.py`)
Rustの `GpuClothSimulator` にデバッグ・検証専用のGPUバッファ読戻しAPI（`inspect_sim_params()`, `inspect_collision_params()`, `inspect_self_collision_params()`, `inspect_gpu_vertex()`, `inspect_gpu_colliders()`, `inspect_gpu_pins()`）を配備。Pythonから一意なパラメータや幾何データを投入し、**GPU上のUniform/Storageバッファ内の実際のメモリバイト列と完全一致すること**を実機検証します。

```bash
# 動的プロトコル検証テストの実行
python run_tests.py --ci -t test_protocol_integrity.py
```

---

## 12. 紐（Curve）パーツ統合アーキテクチャ (Drawstring & 1D Strand Integration)

「紐付きフード（パーカー）」や巾着・水着の肩紐など、2Dの布型紙メッシュと1Dの紐（`bpy.types.Curve` オブジェクト）を組み合わせて一体シミュレーションするためのアーキテクチャです。

### 12.1 統一XPBDソルバーへのマージ構造
- **別オブジェクト維持とGPUバッファ結合 (`utils/curve_extract.py`, `utils/mesh_extract.py`)**:
  - Blender上では布（`Mesh`）と紐（`Curve`）を別オブジェクトとして保持し、マテリアルやベベル太さ（`bevel_depth`）を独立して管理します。
  - シミュレータ初期化時（`extract_cloth_mesh_data`）に、有効な `TareminClothStringPart` に登録された `Curve` オブジェクトから制御点座標・連続ラインエッジ・半径を抽出し、布の頂点配列 `[0 .. N_cloth)` の末尾 `[N_cloth .. N_cloth + N_curve)` に連結します。
- **1D線密度質量と2ホップ曲げ拘束 (`crates/cloth_core/src/mesh.rs`)**:
  - `compute_combined_inv_masses` により、三角形面積 $`\times`$ 面密度（$`\text{kg/m}^2`$）と1Dストランドエッジ長 $`\times`$ 線密度（$`\text{kg/m}`$）から各頂点の物理質量を算出し、布が紐の重さで引きずり落ちる現象を防止します。
  - 三角形に属さない1Dストランドエッジ列上の連続する2ホップ頂点ペア $`(v_{i-1}, v_{i+1})`$ に対して1D曲げ拘束を自動生成し（`_pad0 = 2.0`）、引き絞り（距離拘束の短縮）を阻害しないコンプライアンス（$`\alpha_{\text{strand}} = \max(10\alpha_{\text{bend}}, 0.5)`$）で紐のコシを表現します。

### 12.2 アイレット間引き結合と分割型紙ギャップ跨ぎ
- **アイレット（ハトメ）間引き結合 (`eyelet_stride`)**:
  - フード縁のガイド頂点列に対し、`eyelet_stride`（デフォルト3頂点おき）の間隔で紐のトンネル区間頂点と縫合拘束（目標距離 $`0.0\,\text{m}`$、密着後ロック）を生成します。
  - アイレット間の布頂点は紐に直接拘束されない自由頂点として残るため、紐だけを引き絞った際に「布のエッジ自然長（面積）は維持され、余った布地が面外へ座屈してギャザー（寄せジワ）を形成する」挙動が実現されます。
- **分割型紙の縫合ギャップ跨ぎ (`build_ordered_path_across_seams`)**:
  - 左右2枚に分かれたフード型紙の縁エッジから1本の紐を生成する際、`seam_cluster_map` を参照して縫合ペア間を自動ジャンプし、単一の連続パスを構築します。
  - 型紙間の初期ギャップを跨ぐ紐エッジは通常の距離拘束（`normal_edges`）から除外して `sewing_edges`（縫合拘束）へ変換されるため、初期の離れた型紙間距離が紐の自然長や質量に混入せず、フードの縫合と同期して頭頂部で1本に繋がります。

---

## 13. 2D型紙CAD製図 & プロダクションQuadリメッシュアーキテクチャ (2D Pattern CAD & Production Quad Remesh)

Taremin Cloth は、2D CAD 型紙製図と 3D 衣服シミュレーションの統合パイプラインを提供します（旧物件ベースの型紙管理系統および関連マイグレーションは廃止され、`Document` エディタへ一本化されています）。
Blender非依存の純粋Pythonドメインモデル（`Document`）を Single Source of Truth とし、UI描画（`renderer.py` / `canvas.py`）、メッシュ構築（`build.py`）、Undo/Redo履歴管理（`history.py`）を分離した疎結合設計を採用しています。

```mermaid
graph TD
    DOC[Document<br>Single Source of Truth<br>Piece / Path / Node / Seam] -->|描画コマンド生成| RENDER[DrawCommand 列<br>LINE / POLY / TEXT]
    RENDER -->|POST_PIXEL GPU描画| CANVAS[2Dキャンバスビュー<br>canvas.py]
    DOC -->|非破壊In-Placeビルド| BUILD[build_types.py / build.py]
    BUILD -->|CDT & Botsch-Kobbelt等方性| RUST_CDT[2D等方性三角メッシュ<br>remesh_pattern_2d]
    RUST_CDT -->|3D配置 & 縫合LooseEdge| MESH[Garment_Cloth<br>clear_geometry & from_pydata]
    MESH -->|XPBDシミュレーション| SIM[Taremin Cloth GPU XPBD]
    SIM -->|前処理/結合 quad_remesh_prep.py| QUAD[本番用Quadトポロジー<br>remesh_cloth_to_quad_3d_ext]
```

### 13.1 主要コンポーネント

1. **型紙コア文書データモデル (`python/taremin_cloth/pattern/document.py`, `history.py`)**:
   - `Document`: ピース（`Piece`）、パス（`Path`）、制御点ノード（`Node`）、縫合（`Seam`、`shrink` 倍率対応）、型紙連動伸縮バンド（`ElasticBand`：`scale`, `stiffness_multiplier`, `shrink_rate`, `wait_sewing_closure`）、ノッチ（`Notch`）、アンカー（`Anchor`）、3D配置（`Placement`）、下絵画像（`ReferenceImage`）を保持。辺分割（`insert_node_on_segment`）時は既存 `ElasticBand.edge_ranges` も分割辺へ自動再マッピングする。
   - `HistoryManager`: SHA-256 ハッシュ指紋計算による重複排除、インタラクティブ操作用トランザクション（`begin_transaction`, `commit_transaction`, `cancel_transaction`）、およびインプレース更新（`undo_in_place`, `redo_in_place`）を備えた最大50件の Undo/Redo スタック。
   - `Document.save_to_file` / `Document.load_from_file`: 外部 `.json` ファイルとの可逆シリアライズ（不正ファイルの読み込み失敗時は既存状態を保持）。
   - Blender 完全非依存であり、CLI やスタンドアロンテストで全操作をミリ秒単位で検証可能。
2. **2D幾何演算 & 弧長サンプリング (`python/taremin_cloth/pattern/geometry/`)**:
   - `bezier.py`: 制御点生成、AUTO ハンドル動的算出、de Casteljau アルゴリズムによる 3次ベジェ曲線2分割（`split_cubic_bezier`）、部分区間 $`[t_0, t_1]`$ 抽出（`extract_sub_cubic`）、弦ベクトル基準の形状転写（`match_segment_shape`）、ニュートン・ラフソン法による端点固定膨らみ・終点移動弧長微調整（`adjust_segment_arc_length`）、累積弧長テーブル構築、最近点探索。
   - `polygon.py`: Shoelace 符号付き面積、反時計回り (CCW) 正規化、耳刈り法（Ear-Clipping）による凹凸対応三角形化（`triangulate_polygon_2d`）、Winding Number 内外判定、自己交差検査、2線分交差（`segment_intersection`）、線分・AABB 交差判定（`segment_intersects_aabb`）。
   - `transform.py`: 2D アフィン変換（平行移動・回転・拡大縮小）、軸平行バウンディングボックス。
3. **対話ツール体系 & ヒットテスト (`python/taremin_cloth/pattern/tools/`, `session.py`, `transform_ops.py`, `editor.py`, `keymap.py`)**:
   - `hit_test`: 要素優先順位（ハンドル > ノード > ノッチ > 縫合/辺/内部線 > ピース内部）による選択判定。画面ピクセル換算（12px）の動的許容半径によるズーム倍率非依存のヒット判定。外周辺と内部線は距離の近い方を優先（同距離時は外周辺優先）し、同一ピース左右辺縫合のように縫合端線が外周辺と重なる場合は縫合が辺より明確に近い場合のみ縫合を優先する。
   - `SelectTool` & `transform_ops.py`:
     - ピース内部（`PIECE_BODY`）と外周辺/内部線（`EDGE` / `INTERNAL_PATH`）の選択・ドラッグ移動を分離（辺選択では `piece_ids` へ混入させず、辺ドラッグ時は端点ノード＋ベジェハンドル＋関連ノッチを相対形状維持で平行移動）。
     - 3px 移動閾値による Pending Click / `Shift+クリック` トグル状態機械、空白からの矩形ボックスドラッグによるノード・ピースおよび交差辺（`find_edges_intersecting_box`）一括選択、単一基準点スナップ付き平行移動。
     - **モーダル変形 (`G`: 移動 / `R`: 回転 / `S`: 拡縮)**: ピボット基準の即時変形、`X` / `Y` 軸ロック（2状態・単一辺時は法線 `N` 含む3状態循環）、`Shift` スナップ（直交クランプ / 15° / 0.05倍率）、`parse_length_input` による単位付き直接数値入力（cm/mm/m 等）に対応。回転・拡縮時は `piece.transform.inverse_apply()` を用いてローカル座標（`Node.position` / 相対ハンドル / `Anchor.position`）を直接更新し、`build_garment_mesh_geometry` の3D衣装へ即時反映（負スケール確定時は閉パスの CCW 向きを自動補正し、ゼロ縮退はキャンセル保護）。
     - **全選択/削除/整列**: `A` / `Alt+A` で全ピース選択・全解除、`X` / `Delete` で選択ノード・ピース・内部線・縫合・ノッチ等を削除（外周辺のみの誤削除は拒否ガード）、情報カード内ボタンから複数頂点の X/Y 方向整列（`Min` / `Ctr` / `Avg` / `Max`）を実行可能。
   - **辺操作・対称化・反転・複製体系**:
     - **辺の分割（Subdivide / Split Edge）**: 辺選択中に `W` キー押下で選択中の全辺（複数辺対応）を実寸弧長50%で一括分割。独立の `SplitEdgeTool`（`0` キー）または `SelectTool` の `Ctrl+クリック`・ダブルクリックにより、共通スナップ解決（`resolve_edge_point_snap(..., mode="SPLIT")`）および `insert_node_on_segment`（弧長 `1mm` 保護・ベジェ形状・周辺縫合 `CHAIN` 分割維持）を用いた任意位置ノード挿入が可能。`SelectTool` では `Ctrl` ホバー中にも分割プレビューを表示。
     - **選択辺基準の対称展開（Unfold）**: 選択辺を対称軸として $`2n-2`$ 頂点の単一反時計回り（CCW）閉ループに対称展開（わ展開、`U` キー）。未選択時は中点X座標最小辺を自動判定。
     - **選択辺基準の対称複製（Mirror Duplicate）**: 選択辺の法線外側 5cm 離間位置に対称ピースを生成し、対称軸同士を平行縫合（`reverse=True`）で自動接続（`Shift+U` キー）。
     - **ピースの複製と反転**: ピース単体複製（`Ctrl+D` / `Shift+D` / `Ctrl+C` & `Ctrl+V`）、左右反転複製（`Ctrl+Shift+D`、`Front_L` $`\to`$ `Front_R` 自動命名）、単体左右反転（`M` キー）、単体上下反転（`Shift+M` キー）。閉パスの反時計回り（CCW）向きを維持するためノード順を自動反転。
     - **縫合用の形状・長さコピー（Match Edge Shape & Seam Length）**:
       - *アプローチA（クリップボード）*: 辺選択中に Ctrl+C（または Ctrl+Shift+C）で形状・弧長コピー、対象辺を選択して Ctrl+V（または Ctrl+Shift+V）でペースト。ピース選択時はピース単位コピー＆ペーストに自動連動。
       - *アプローチB（Seam同期）*: 辺選択中または Seam 選択中に Ctrl+M で形状・弧長を同期（辺選択時は接続された Seam を自動特定して同期相手へ反映）。Seam 選択時は Ctrl+Shift+M で逆方向同期（B $`\to`$ A）。縫合の向き反転は `F` キー（`Flip Direction`）で実行。
       - *合わせ方モード*: `SIMILAR`（相似拡大）、`LENGTH_ADJUST_BULGE`（端点固定・膨らみ調整）、`LENGTH_MOVE_END`（終点ノード移動伸張）。進行方向反転（`reverse`）、膨らみ反転（`flip_curvature`）、イセコミ量（`+0.5cm` / `+5mm` / `+5%` 等）のインライン編集に対応。
   - `RectangleTool` / `PolygonTool` / `EllipseTool`: 矩形、多角形、楕円（Ramanujan近似と4点ベジェ）作図。
   - `InternalLineTool`: ピース内部への折れ線・曲線描画（Rust CDT内部拘束線に自動連携。閉じた内部線は情報カードやエディタ操作で `PathRole.HOLE`（切り抜き穴）へ切替可能）。
   - `NotchTool` & `SplitEdgeTool`:
     - `Document.resolve_edge_point_snap`（`mode="NOTCH"` / `"SPLIT"`、互換ラッパー `resolve_notch_snap`）による共通辺上スナップ解決（`Seam` 接続相手ノッチ・クリップボード辺長・中点 50%・1cm刻み・`Alt` 自由配置、ホバー位置プレビュー・分割後前後実寸弧長表示、`Alt`/`Ctrl` 修飾キー切替時の即時再評価）。
     - `NotchTool`: 外周辺上への合印切り込み（V字・U字・スリット）配置。既存ノッチ `< 1mm` 近接時は既存ノッチ選択へ自動切替。
     - `SplitEdgeTool`（`tools/split.py`）: 外周辺および内部線（`INTERNAL_PATH`）の任意位置分割・新規 `Node` 自動選択。既存ノッチ位置も `8mm` スナップ候補に含め、同位置で分割した場合はノッチを置換し別位置なら新セグメントへ自動再マッピングする。
   - `CutTool`: 弧長サンプリング交差判定と `split_cubic_bezier` による曲線対応ピース2分割、および元の縫合・ノッチ（$`t`$ 比率再計算）・アンカー（内外判定振り分け）・内部線/穴の自動引き継ぎ。
   - `DartTool`: 曲線弧長位置サンプリング（`point_at_arc_length`）による開口部2点算出、`[-/+]` / `W` / HUD `"dart_width"` による開口幅指定（cm）、ド・カステリョ曲線分割による接線・ベジェハンドル維持、および三角スリット切り込み・自動縫合。
   - `SewTool`: 外周辺（`EDGE`）および内部線（`INTERNAL_PATH`）への2辺クリック基本縫合（既定 `reverse=True`、3D配置済みかつ非直交・距離差明確時の向き自動判定、ねじれ警告表示）、1辺目通常クリック直後の同一ピース `Shift+クリック` による A 側鎖延長復帰、および `Shift+クリック`・`Enter` 確定による多対多鎖縫合（多ピース跨ぎ鎖の `match_seam_shape_and_length` / `copy_selected_edge_shape` 対応）。
   - `keymap.py` & モーダル状態保護 (`ops/pattern.py`): ツール切替ショートカットを数字キー（`1`〜`9`, `0`：`DEFAULT_TOOL_HOTKEYS`、`0`=`SPLIT_EDGE`）に統一。`resolve_tool_hotkey` / `get_tool_hotkey_label` はオプション `hotkeys` 辞書引数を備え、将来の `0`〜`9` カスタム割り当てに対応。`EditorController.is_modal_input_active` によりモーダル変形・数値入力・ドラッグ操作中はツール切替や `L` / `ESC` のオペレーター終了をバイパス。作図・ドラッグ中の右クリックはまず `tool.cancel` でツール操作をキャンセルし、未変更終了時は 3D 再ビルドをスキップする。
4. **イミュータブル描画コマンド生成 & GPU描画 (`renderer.py`, `cards.py`, `canvas.py`, `layout.py`)**:
   - `build_render_commands`: ドキュメントとセッション状態から `DrawCommand`（`LINE`, `POLYLINE`, `POLYGON`, `CIRCLE`, `RECT`, `TEXT`, `IMAGE`）のリストを純粋関数として生成。
   - 5領域HUDレイアウト（ヘッダーバー、左ツールレール、下部アクションバー、右上情報カード、数値入力カード）。
   - 選択辺のハイライト表示（`POLYLINE` 総数を不変に保ちつつ選択セグメントのみ専用色・太線描画）およびモーダル変形中の軸ロックガイドライン・ピボット円・ラバーバンド線・操作ヒント表示。
   - 単一/複数要素対応情報カード（`cards.py`）: 未選択＋下絵設定時（ファイル名、表示トグル、不透明度スライダー、幅・Offset X/Y 数値編集、Clear ボタン）、`DART` ツール時（ダーツ幅 cm 編集）、頂点（1点: 座標・種別 `[Corner][Smooth][Auto]` 直接ボタン・`in_handle`/`out_handle` cm 数値編集・`Reset Handles` / 複数点サマリー＆X/Y 8方向整列ボタン）、辺（単一辺 Subdivide/Unfold/Mirror/Match、複数辺 Subdivide All、`ElasticBand` トグル追加と名称・`scale`・`stiffness_multiplier`・`shrink_rate`・`wait_sewing_closure` インライン編集）、縫合（Match A->B, Match B->A, Mode, `Shrink` 倍率編集, Flip Direction (`F`), Flip Curvature, Ease, Mismatch常時表示）、ピース（単一選択時 `Piece.name` インラインリネーム・複数選択時の `Mixed` 表示・共通属性/配置一括更新・`active_piece_id` 基準スライダー/コンパス・`Placement.bone_tilt_deg` チルト角オフセット・非ボーン配置向け `Placement.preset` クイック配置および `offset_3d`/`euler_3d` 数値編集・穴切替）。2Dキャンバスでは `ElasticBand` 対象辺を専用色でハイライト描画する（`renderer.py`）。
   - ツールレールのクリックによるツール切替、下部「Build 3D」「Close」ボタンクリック、および情報カード内数値（解像度・レイヤーID・下絵幅/オフセット等）のインライン編集・cm単位解釈（`parse_length_input`）。
   - 寸法線表示（Lキートグル）、ノッチ描画・辺上プレビュー描画（`EdgePointPreviewState` / 後方互換 `NotchPreviewState` に基づき、`NotchTool` ホバー・`SelectTool` ノッチドラッグ・`SplitEdgeTool` 及び `SelectTool` `Ctrl` ホバー時に形状別マーカー（ノッチ形状 または 法線分割ガイド線＋円）、スナップ種別バッジ、分割後前後区間長を表示し、重なる既存 `dimension_text` を内部線含め抑止）、内部線描画、下絵画像（参考画像）に対応。下絵画像本体（`DrawCommandKind.IMAGE`）は背景グリッド線の背面に、境界枠線（`POLYLINE`）はグリッド前面に配置される。
   - `PatternCanvasRenderer`: Blender 3Dビューポートの `POST_PIXEL` コールバックで `gpu` / `blf` API を用いて描画（凹多角形は `triangulate_polygon_2d` による耳刈り分割）。下絵画像は組み込みシェーダー `IMAGE_COLOR` と `gpu.texture.from_image` を用いてアルファブレンド描画し、`bpy.data.images` データブロック名キャッシュ・失敗パス負キャッシュ・`size <= 0` ガード・`clear_image_cache` による明示無効化を備える。
   - Blender統合・Nパネル連携（`ops/pattern.py`, `panels.py`, `utils/view3d.py`）: モーダル中はアクティブセッション（`get_active_pattern_editor_controller`）経由で参照画像の読込・表示切替（`toggle_reference_image`）・削除（`clear_reference_image`）・JSON入出力の変更を即時反映し、UIクローム領域（`UI`/`TOOLS`/`HEADER`）上のマウス操作は `is_mouse_over_viewport_chrome` により `PASS_THROUGH` してNパネルと併用可能。
   - 対象アーマチュアの明示指定と単一ソース解決（`properties.py`, `utils/view3d.py`, `ops/pattern.py`, `panels.py`, `pattern/editor.py`, `pattern/cards.py`, `pattern/renderer.py`, `pattern/build.py`）:
     - `Scene.taremin_pattern_armature`（`PointerProperty`）を正本としてパターン単位の対象アーマチュアを保持し、`Document` JSON には保存しないことで Blender 内のリネーム追従と別キャラへの JSON ポータビリティを両立する。
     - `resolve_pattern_armature` により、明示指定済み（`EXPLICIT`）、未指定かつシーン内アーマチュア（表示・非表示問わず）が 1 体のみ（`AUTO`）、0 体（`NONE`）、2 体以上（`AMBIGUOUS`・自動選択せず要明示指定）を単一ルールで解決し、`extract_armature_bones_for_canvas` で現在姿勢（`pose.bones` / `data.bones`）の全ボーンをワールド座標抽出する。
     - Nパネルに対象アーマチュアピッカーおよび `Auto` / 複数検出警告を表示し、エディタ HUD ヘッダーへも参照状態バッジを表示する。ピースカードの `Bone` 行には Pick Bone（行クリック / `B`）に加えて `[List]` ボタン（`Shift+B`）を配備し、`TAREMIN_OT_pattern_select_bone`（`invoke_search_popup`）からインクリメンタル検索・解除できる。
     - 対象アーマチュアに存在しない `target_bone` は文字列を削除せず保持したままカード上で `(Missing)` 警告表示とし、3D ビルド時は `collect_missing_target_bones` で検知して非ボーン配置フォールバック＋警告通知を行う。`PointerProperty` の `update` コールバックおよび `depsgraph_update_post` / `frame_change_post` ハンドラにより、アーマチュア切替やポーズ・フレーム変更を差分ベースで軽量追従する。
5. **非破壊3Dメッシュ統合ビルド (`build_types.py`, `build.py`)**:
   - オブジェクトを削除・再生成せず、`clear_simulators()` 後に `mesh.clear_geometry()` と `mesh.from_pydata()` でジオメトリのみ In-Place 更新。
   - 既存オブジェクトのマテリアル、モディファイア、物理設定を維持し、既存のユーザー頂点グループ（`Cloth_Pin` 等）は旧 `UVMap_Pattern` 上の 2D 重心座標補間により新トポロジーへ自動引き継ぎする。
   - 部分縫合（`t0, t1`）境界位置および内部線（`INTERNAL`）拘束セグメントへのメッシュ頂点自動注入・回収（`sample_internal_path_constraints`, `_extract_internal_segment_verts_from_mesh`）、および累積弧長丸め配分（`_distribute_subdivisions`）による鎖縫合・部分縫合を含む全縫合ペアの両側ステップ数均等同期（`_synchronize_document_seams`）。
   - `ElasticBandGeometry` 出力および非破壊同期: `build_garment_mesh_geometry` が型紙連動 `ElasticBand`（`pattern_elastic`）と `Seam.shrink`（`seam_shrink`）に対応するメッシュ辺頂点ペアを抽出し、`build_garment_mesh_in_place` が `pattern_source_id` をキーに `taremin_cloth.elastic_groups` へ非破壊同期する（`pattern_source_id` が空の手動設定グループは保持）。
   - **ノッチ（合印）による辺分割と部分縫合の頂点同期**:
     - 外周辺上のノッチ位置および部分縫合（`EdgeRange` の `t0, t1`）境界において、実寸弧長近接統合（`merge_breakpoints_by_arc_length`、最小間隔1mm）を適用した上で、セグメントをサブセグメント `BoundarySegmentIR`（`@sub{j}`、`base_segment_id`, `t_start`, `t_end`）へ自動分割。
     - 各サブセグメントが独立した目標分割数を保持することで、同一辺を複数の相手ピースと部分縫合する際の上書き競合を解消。
     - 対向する合印ノッチ同士が縫合される場合、合印位置のメッシュ頂点同士が 1対1 で整列するようノッチ間区間ごとに分割数を独立同期。
     - 外周CCWと逆順に指定された `EdgeRange`（`end_node_id -> start_node_id`）において、サブセグメント列および各サブセグメント頂点列を幾何学的進行方向へ反転（`is_backward` 反転結合）し、3D縫合エッジのX字ねじれを防止。
     - 辺上ノード挿入（`insert_node_on_segment`）時に、分割点を跨ぐ `Seam` を `SeamMode.CHAIN`（鎖縫合）へ自動昇格・分割して縫合の連続性を維持。
     - ノッチのドラッグ移動（`Seam` 相手・クリップボード辺長・1cm刻み・中点スナップおよび分割弧長ライブプレビュー対応）およびHUDカードでのインライン実寸（cm）・比率指定編集。重複ノッチ生成抑止（1mm未満近接抑止）。
   - 共有端点を持つ中継点付き縫合における直接縫合エッジへのフォールバック（G1ギャップ解消・分岐エラー防止）。
   - UVレイアウト展開へのピース配置アフィン変換（`piece.transform`）適用と周囲 2% 余白パディング（`[0.02, 0.98]`）。
   - 閉じた内部穴パス（`role == PathRole.HOLE`）の Winding Number 三角形除去と、面・縫合から未参照となった穴内部の孤立スタイナー頂点のコンパクション（頂点インデックス再採番）による穴あきメッシュ構築。
   - 面属性（`pattern_piece_index`, `cloth_layer`）、頂点グループ（`Piece_<name>`, `Cloth_Pin`）を自動付与。
6. **3D配置プロキシ統合・非ボーン配置・ボーン追従配置 & 特許回避アーキテクチャ (`placement.py`, `build_types.py`)**:
   - `Document.placements` と 3D ビューポート内プロキシオブジェクト（`Proxy_<name>`）の双方向トランスフォーム同期（`sync_document_to_proxy_objects` / `sync_proxy_objects_to_document`）を 2D エディタ情報カードおよびビルド手順に接続。
   - **非ボーン配置のクイックプリセットと重心中心化**: 静的マネキン等アーマチュア不使用時は、`QUICK_PLACEMENT_PRESETS`（`CHEST_FRONT`, `BACK`, `ARM_LEFT`, `ARM_RIGHT`, `COLLAR`, `WAIST_SKIRT`）を適用可能。3D 配置時には外周 2D 重心を差し引いてから回転・移動（`offset_3d` / `euler_3d`）を適用し、パーツ同士の原点重なりを防止。
   - **3Dビューポート1:1実寸連動 (`sync_view2d_from_region_3d`)**: エディタ起動時に3Dビューカメラを正面正投影（Front Ortho）化し、カメラの投影スケール・原点と2Dキャンバスをピクセル単位で一致させ、中ボタンドラッグやホイールズームを双方向同期。
   - **ボーン追従平面配置 (`compute_bone_aligned_frame`, `project_2d_points_to_bone_plane`)**: アーマチュアボーンの `head`-`tail` 軸に対し、位置比率 `bone_t`、軸周りロール角度 `bone_angle_deg`、オフセット `surface_offset` に基づき接線 $`\mathbf{e}_x`$・法線 $`\mathbf{n}`$・縦軸 $`\mathbf{e}_z`$ を算出。下向きボーン（腕・脚等）でもワールド $+Z$ との内積判定により型紙の上下逆転を防止。さらに `pattern_up_angle_deg`（`T` / `Shift+T` で ±90° 回転・HUD スライダー/数値編集可）により、ボーン周囲のロールとは独立して 2D 型紙上のどの方向を $`\mathbf{e}_z`$（上向き）に揃えるかを面内回転でき、横長矩形など任意向きの袖型紙に対応。
   - **特許回避構造（縫合単位のボーン巻付け迂回中継点縫合: `SeamRouting.BONE_WRAP`）**: 円筒バウンディングボリュームによる「2Dメッシュ曲面プリベンド」を行わず、**型紙メッシュ自体は平面のまま配置**し、縫合（`Seam.routing`）ごとに直接縫合 (`DIRECT`) とボーン巻付け (`BONE_WRAP`、縫合選択中 `B` キーまたはカードクリックで切替) を明示選択できる設計。`BONE_WRAP` 指定の縫合エッジのみが関与ピースのボーン裏側（$`\pm 120^\circ`$）の2つの中継点（Waypoints）を経由する構造（$`\mathbf{v}_a \to \mathbf{w}_1 \to \mathbf{w}_2 \to \mathbf{v}_b`$）を自動生成し（分岐頂点 `cloth_degree > 1` やボーン未解決時は `DIRECT` にフォールバック）、袖ぐり等の通常縫合と混在させても破綻なく円筒状に巻き付く。
   - **HUD 角度コンパス・向きインジケーター**: 情報カード下部に円形コンパスを配備し、ボーン断面円、法線針、型紙平面バー、配置角度・上向き角度を表示（ドラッグ操作・Shiftで15度スナップ対応）。2Dキャンバスにはボーン設定済みピースの上向き方向矢印と `BONE_WRAP` 縫合の識別色・マークを、3Dビューには平面・上向き軸・実縫合辺に沿った迂回アーチプレビューを描画。
   - **対称複製時のボーン自動反転 (`flip_bone_name_left_right`)**: `Shift+U`（対称複製）および左右反転実行時、`.L` $`\leftrightarrow`$ `.R`、`_L` $`\leftrightarrow`$ `_R`、`Left` $`\leftrightarrow`$ `Right` のボーン名を自動反転し、ロール角度 `bone_angle_deg` およびパターン上方向角度 `pattern_up_angle_deg` を正負反転（$`-\theta, -\phi`$）してミラー配置。
7. **Rust 2D 幾何ユーティリティ & CDT / Botsch-Kobbelt 等方性リメッシュ (`crates/cloth_core/src/{geometry_2d.rs, pattern_remesh.rs}`)**:
   - `geometry_2d.rs` に共通 2D 幾何判定（符号付き面積、外周・穴ポリゴン内外判定、線分交差・厳密内部交差判定、厳密凸四角形・CCW 検証）を集約。
   - `spade` による Constrained Delaunay Triangulation (CDT) と重心 Winding Number 凹形状内外判定。
   - 境界頂点 `0..B` の座標・順序を保持（外周長・面積保存）および内部拘束線（`internal_constraints`）の強制維持（Edge Collapse 時の Link Condition および境界・内部拘束保護を含む）。
   - エッジ分割・縮約・Delaunay flip・ラプラシアン平滑化によるスリバー三角形の解消（最小角目標 $`\ge 18^\circ`$）。
8. **プロダクションQuadリメッシュ & 3D Barycentric 逆写像 (`crates/cloth_core/src/quad_remesh.rs`, `python/taremin_cloth/utils/{quad_remesh_prep.py,weight_transfer.py}`, `ops/pattern.py`)**:
   - 通常機能（`TAREMIN_OT_remesh_to_quad`）として、`invoke_props_dialog` 確認・Object モードガード・タイマー駆動モーダル HUD 進捗表示（`set_init_overlay_info` + `wm.progress_*`、`Esc` キャンセル、完了トースト `set_toast_overlay_info`）を提供。オブジェクト変換行列（非一様スケール含む）補正・親子関係/仕上げ用モディファイア（`SOLIDIFY`/`SUBSURF`/`WEIGHTED_NORMAL`）複製・スムーズシェーディング引き継ぎ・`is_cloth` 自動切替（`STATIC_MERGED` は `False`、`KEEP_PATTERN` は出力 `True`・`auto_triangulate_on_stop=False`、非置換時は元を `False`）を実行し、`replace_original=True` では `clear_simulator_for_object`（`clear_collider_cache_for_sim` による `id(sim)` 再利用誤ヒット防止含む）・バックアップ/カスタムプロパティ破棄・レスト座標再確定を一括実施。
   - Python 前処理 (`prepare_quad_remesh_islands`) による UV アイランド分割・半辺境界トレース（バタフライ頂点最小角分岐）・ネスト深度による外周/穴分類・内部拘束点/線分抽出（`internal_points_2d`, `internal_segments_2d`, `internal_orig_vi`）・縫い目トポロジー抽出、および `simplify_released_waypoint_seams` による `BONE_WRAP` 解放済み（部分・全解放）ウェイポイントのランタイム状態／ワールド空間幾何ベース簡約化。
   - Rust 拡張 API (`remesh_cloth_to_quad_3d_with_internals_core` / `remesh_cloth_to_quad_3d_ext_core` / `QuadRemeshOptions` / `QuadRemeshOutput.internal_vertex_indices`) による入力検証、3D 平均エッジ長基準の UV スケール換算 (`target_size_in_3d`)、外周 CCW / 穴 CW 正規化と鏡像 UV 出力巻き順反転 (`flip_output_winding`)、および内部制約（ベルト距離制限・ロールバック・グリッドクリアランス判定・CDT 注入・保護辺・平滑化固定）を実装。
   - 穴なし・厳密凸 4 辺形・境界辺長比 `0.65..=1.5` かつ TFI/平滑化後の全頂点領域内＆凸 CCW 検証に合格した場合のみ構造化グリッドを生成し、それ以外は Hybrid Quad（ベルト棄却時のロールバック、マイター/折り返し/非隣接距離/内角 `[20°, 160°]`/自己交差ガード付き境界ベルト＋内部正方グリッド＋`spade` CDT＋Greedy ＆ 増加路 2-opt 三角形ペアリング＋角 `[22°, 158°]` ガード付き平滑化）へフォールバック。
   - `BarycentricMapper`（参照三角形のみの AABB、ハッシュ上限 `256` クランプ、空ガードおよび真の三角形最近接点 `closest_barycentric_on_triangle_2d` による境界外フォールバック）で 3D 逆写像し、ピン・伸縮グループ（`remap_elastic_groups_to_quad_mesh` による 2 段階写像＋`compute_residual_elastic_scale` 残余スケール算出）・ユーザー頂点グループ（`weight_transfer.py` 共通 UV 重心補間、設定複製時 `update` コールバック上書き復元付き）を再構築。
   - Python 後処理 (`merge_island_outputs`) で `STATIC_MERGED`（縫合クラスタ・UV シームの 3D 重心統合、`~1.0mm` 外向き法線オフセット密着、重複スリバー面除外＋孤立頂点再コンパクション、`enable_sewing=False`）および `KEEP_PATTERN`（アイランド分離・1対1 内部線/外周 Loose Edge・`WaypointSeam` 中継点チェーン再構築、`enable_sewing=True`）に対応。
