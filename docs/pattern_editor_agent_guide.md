# エージェントによる型紙エディタ作成ガイド

AIエージェントおよび開発者が、`python/taremin_cloth/` や `crates/` を変更せずにパターンエディタの公式API、イベント、HUD、ビルド、物理シミュレーション、Quadリメッシュを一貫して実行し、自己交差のない衣服を構築するための手順書である。

基準リファレンス実装は [garments.py](../tools/pattern_workflow/garments.py)、録画ラッパーは [recorder.py](../tools/pattern_workflow/recorder.py)、シミュレーションと監査のパイプラインは [pipeline.py](../tools/pattern_workflow/pipeline.py) に配置されている。

---

## 1. 全体ワークフロー一覧

衣服制作からリメッシュ完了までの全8工程、各工程の完了ゲート、および異常時の差し戻し先を以下にまとめる。

| 工程 | フェーズ | 主な操作と使用API | 完了ゲート | 参照 |
|---|---|---|---|---|
| 1 | `MEASURE` 事前計測 | 素体ボーン座標と断面寸法の計測、布厚とコライダー厚のマージン設計 | 寸法と配置基準の確定 | 第2章 |
| 2 | `DRAFT / EDIT` 2D作図 | ピース作成、`CutTool` 分割直後の移動分離、ベジェ曲線、細分割 `INTERNAL` 線、非重複レイアウト | ピース重複0、未分割の長大内部線なし | 第3章 |
| 3 | `SEAM` 縫合定義 | `SewTool` 単一またはチェーン縫合、`CutTool` 自動縫合の活用、保護シームID (`protected_seam_ids`) の記録 | 重複シームなし | 第3章 |
| 4 | `PLACE` 3D配置・向き整合 | `project_2d_points_to_bone_plane` によるボーン配置または自由配置、3D端点距離確認と `flip_selected_seams()` | 初期配置と縫合向きの整合完了 | 第4章 |
| 5 | `BUILD` 3Dビルド・初期交差検査 | `build_garment_mesh_geometry`、`validate_sewing_topology`、`detect_degenerate_faces`、`find_triangle_intersection_segments` | トポロジ分岐と退化三角形0、初期自己交差0（NG時は工程2〜4へ差し戻し） | 第4・5章 |
| 6 | `SIMULATION` 物理シミュレーション | `properties.py` 既定値と同期した `ClothSimulator` 実行（`step`、`update_sewing_priority`、`WaypointManager.update`） | NaNなし、縫合完了率100% | 第5章 |
| 7 | `AUDIT` 交差監査・修正 | `find_triangle_intersection_segments`、`find_mesh_collider_intersections`、`color_by="intersections"` の前後目視 | 自己交差0（1件以上なら第6章の手順で原因を特定し該当工程へ差し戻し） | 第5・6章 |
| 8 | `QUAD_REMESH` Quadリメッシュ・再生 | `prepare_quad_remesh_islands`（ウェイポイント直接端ペア渡し）、`remesh_cloth_to_quad_3d_ext` (`STATIC_MERGED` / `KEEP_PATTERN`)、APNG・Blender再生確認 | `STATIC_MERGED` 統合と表示確認の完了 | 第5章 |

```mermaid
flowchart TD
    S1["1. MEASURE 事前計測"] --> S2["2. DRAFT / EDIT 2D作図・編集"]
    S2 --> S3["3. SEAM 縫合定義"]
    S3 --> S4["4. PLACE 3D配置・向き整合"]
    S4 --> S5["5. BUILD 3Dビルドと初期検査"]
    S5 --> G5{"初期自己交差 = 0 かつトポロジ正常?"}
    G5 -- "NG" --> S2
    G5 -- "OK" --> S6["6. SIMULATION 物理シミュレーション"]
    S6 --> S7["7. AUDIT 交差監査"]
    S7 --> G7{"自己交差 = 0?"}
    G7 -- "OK" --> S8["8. QUAD_REMESH リメッシュ・再生確認"]
    G7 -- "NG (1件以上)" --> D6["第6章 原因究明と切り分け"]
    D6 -- "型紙・配置・設定の要因" --> S2
    D6 -- "全要因を除外後も再現" --> ENG["デバッグログ記録・AGENTS.md 第4章へ引継"]
```

---

## 2. 事前計測とマージン設計

型紙を作図する前に、対象素体のボーン座標と断面寸法を計測し、配置オフセットと部品幅を決定する。E2E素体（`tests/fixtures/bodies/siroino/SiroinoSotai.blend`）における主要ボーンの実測値は次のとおりである。

### 2.1 主要ボーン座標 (`SiroinoSotai.blend` 実測)

| ボーン名 | `head_3d` (m) | `tail_3d` (m) | 長さ (m) | 主な割り当て対象 |
|---|---|---|---|---|
| `Hips` | `(0.000, -0.038, 0.740)` | `(0.000, -0.038, 0.794)` | `0.054` | 腰回り基準 |
| `Spine` | `(0.000, -0.038, 0.794)` | `(0.000, -0.041, 0.889)` | `0.095` | 腹部前面パーツ・下身頃 |
| `Chest` | `(0.000, -0.041, 0.889)` | `(0.000, -0.009, 1.035)` | `0.149` | 前身頃・後身頃・バックヨーク |
| `Neck` | `(0.000, -0.009, 1.035)` | `(0.000, -0.010, 1.104)` | `0.069` | シャツ襟など首回りパーツ |
| `UpperArm_L` / `R` | `(±0.085, 0.006, 1.018)` | `(±0.278, 0.008, 1.018)` | `0.193` | 半袖・長袖（LとRでX符号反転） |
| `UpperLeg_L` / `R` | `(±0.056, -0.015, 0.696)` | `(±0.056, -0.015, 0.414)` | `0.282` | 前後パンツパネル |

### 2.2 素体断面範囲と寸法設計ルール

`SiroinoSotai.blend` 各部位の断面範囲は、胸部 (`Z=0.98m`) が `X=[-0.138, 0.138]`, `Y=[-0.086, 0.033]`、ウエスト (`Z=0.82m`) が `X=[-0.083, 0.083]`, `Y=[-0.089, 0.013]`、臀部 (`Z=0.70m`) が `X=[-0.118, 0.118]`, `Y=[-0.070, 0.059]` である。左腕 (`X=0.18..0.30m`) は `Y=[-0.019, 0.029]`, `Z=[0.986, 1.041]`（幅約4.8cm × 厚さ約5.2cm、周囲長約15cm）、左脚 (`Z=0.50..0.62m`) は `X=[0.009, 0.119]`, `Y=[-0.078, 0.038]` に位置する。

本番既定では布厚 `thickness=0.005m` とコライダー厚 `collider_thickness=0.005m` が加算されるため、実効周囲長には素体断面より半径あたり約 `0.01m`（周長約 `+6.3cm`）の余裕を見込む必要がある。長袖や太腿のように筒状に巻くパーツで幅が不足すると腕や脚へ締め付けられてコライダー貫通が残るため、十分な袖幅を確保する。現行検証レシピ（[garments.py](../tools/pattern_workflow/garments.py)）では、長袖は袖口幅 18.0cm・袖下幅 22.0cm 程度とし、半袖の `TShirt_Sleeve` も `UpperArm_L/R` 周長に対して余裕を持たせた袖口幅 20.0cm・袖下幅 22.0cm（`bone_t=0.80`, `surface_offset_cm=3.8`）で着衣と肩フィットを両立している。

---

## 3. 2Dパターン作図・編集のルールと既知の落とし穴

### 3.1 非重複2Dレイアウトと `CutTool` 分割直後の移動

2Dキャンバス上に作成する全ピースは、作図や複製の直後に `translate_piece` 経由のモーダル移動で互いの外周が重ならない領域へ配置してください。`CutTool` で1枚のピースを2つへ分割した直後は、切り口の境界辺が2ピース間で同一座標に重なっている。分割後に境界辺や近傍の内部線へ `SewTool` を適用する場合は、分割直後に片側のピースを数センチ以上（`shirt` では `Shirt_Front_L` や `Shirt_Back_Yoke` を移動して）ずらし、外周のヒット判定が競合しないように分離する。

### 3.2 `CutTool` 自動縫合の活用と重複シーム禁止

`CutTool` は切断線に沿って2ピース間の `Seam` を自動生成する。切断線に対して手動で `SewTool` を重ねて呼び出すと、同一エッジペアへの重複シームが作られ、シミュレーション時の引き合い過剰や片側ねじれが生じるため、切り離した境界に手動縫合は追加しないでください。

### 3.3 ベジェ辺の中点・座標評価

`NodeKind.CORNER` のノードは `in_handle` と `out_handle` に `None` を保持する。ベジェノード（`NodeKind.SMOOTH` / `AUTO`）に隣接するセグメントを評価する際、`n0.out_handle` や `n1.in_handle` を直接数値変換すると `None` により `NaN` が生じ、探索処理から曲面辺が脱落してダーツ辺や袖下辺の誤縫合を招く。座標評価には公式メソッド `path.get_segment_controls(seg_idx)` から4つの制御点を取得して3次ベジェ評価を行い、逆方向セグメント (`i0 == (i1 + 1) % n`) の場合はパラメータ `1.0 - t` で反転評価する（実装例は [recorder.py](../tools/pattern_workflow/recorder.py) の `find_edge_point_by_node_ids`）。

### 3.4 内部線 (`INTERNAL`) の分割ピッチ

`DrawInternalLine` で2点のみの長大な直線（例として16cmの直線）を引くと、`build_garment_mesh_geometry` 内の `remesh_pattern_2d` へ未分割の長い拘束エッジとして渡される。その結果、周囲の三角形が細長いスレンダー形状（通常三角形面積の約1/10の極小三角形など）になり、物理シミュレーション開始1フレーム目から面内圧縮による座屈交差が発生する。内部線を配置する際は、対象ピースの `target_edge_length`（例として `2.5cm`）以下のピッチで中間頂点を刻んだ折れ線として渡してください。

### 3.5 `SewTool` チェーン操作と初期縫合向き

`SewTool` は新規縫合の既定向きを `reverse=True`（開いた向かい合わせパーツの標準）とし、A/B両側がすでに3D配置済みかつ弦方向が非直交で距離差が明確な場合のみ 3D 端点距離から `reverse` を自動判定する（直交配置や未配置時は安全な既定値 `True` を維持し、ねじれの可能性がある縫合には警告色およびカード表示を行う）。

`SewTool.on_mouse_down` は外周 (`EDGE`) および内部線 (`INTERNAL_PATH`) へのクリックを受け付ける。通常クリック1回で Side A の選択を受け付けて `step=1` へ仮遷移し、Side B も通常クリック1回で即座に縫合を確定する。**同一ピース上で**1辺目を通常クリックした直後に `Shift+クリック` を続けると `step=0` へ自動復帰して Side A の鎖を延長でき（最後に `ENTER` または通常クリックで `step=1` へ遷移）、別ピースへ跨ぐ A 側鎖や B 側鎖では `shift=True` で各辺を順次クリックして `ENTER` で確定する。自動クリックを行う前後には `ESCAPE` を送り、前回の中途半端な選択状態が残らないように制御してください。

縫合の選択カードでは、通常の向き反転・長さ合わせに加えて `Shrink`（`Seam.shrink`：目標縫合長倍率）をインライン数値編集できる。また、外周辺の選択カードからは `[Add Elastic Band]` / `[Remove Elastic Band]` トグル（またはコントローラの `add_elastic_band_from_selection`）で型紙連動の伸縮バンド (`ElasticBand`) を生成・解除し、対象名・目標倍率 (`scale`)・剛性倍率 (`stiffness_multiplier`)・段階収縮率 (`shrink_rate`)・縫合完了待機閾値 (`wait_sewing_closure`) を設定可能である。

### 3.6 ピース対称ライブリンク（左右鏡像・前後対向）

2つのピースをライブ連動させる対称リンク（`PieceLink`）により、2D形状・ノッチ・内部線・ダーツ・3D配置・対称縫合・伸縮バンドを同期編集できる。詳細は [symmetry.py](../python/taremin_cloth/pattern/symmetry.py) を参照。

- **モード**: `SymmetryMode.MIRROR_LR`（左右鏡像）と `SymmetryMode.OPPOSITE_FB`（前後対向）。同期フラグ `sync_shape` / `sync_placement` / `sync_seams` を個別に切り替え可能で、2Dキャンバス上のピース位置（`Piece.transform`）自体は独立移動できる。
- **作成・管理API**:
  - `EditorController.create_symmetric_linked_piece(mode=...)`（単一選択ピースからリンク付き複製を作成）
  - `EditorController.link_selected_pieces(mode=...)`（2ピースを後付けリンク。トポロジ一致時は全同期、不一致時は `sync_shape=False` として3D配置のみ同期）
  - `EditorController.unlink_selected_pieces()` / `EditorController.toggle_selected_link_flag(flag_name)`
  - UI操作 `mirror_duplicate_selected()`（`Shift+U`）は既定で左右対称リンク付き（`link=True`）で複製する（低レベルAPI `Document.mirror_duplicate_across_edge` の既定値 `link=False` は後方互換のため維持）。
- **縫合連動と切断時の安全解除**: ペアピース同士に関わる新規縫合（`SewTool`）・向き反転・`shrink`・`routing`・削除は対称シームへ自動連動する（ペア間を結ぶ中心縫合や未リンク単一ピースとの縫合は重複複製しない）。なお、`CutTool` でリンク済みピースを切断する場合はトポロジ破綻を防ぐため切断前に自動で対称リンクを解除する。

### 3.7 現在未実装の機能とワークフロー上の正規回避策

衣服制作ワークフローで確認されたパターンエディタの未実装項目と、スクリプトおよび手動運用での回避方針は次のとおりである（CLI 検証を実行すると `scratch/pattern_workflow_showcase/gap_report.md` へ詳細レポートが出力される）。

| 分類 | 課題内容 | 該当実装 | 回避策 |
|---|---|---|---|
| `UI_EDIT` | ピン固定 (`Anchor`) 作成ツールの未実装 | `python/taremin_cloth/pattern/tools/__init__.py` | ウエスト伸縮バンド (`ElasticBand`)・ダーツ絞り・肩形状で保持するか、着衣後3D頂点グループで補完 |

なお、伸縮バンドの接触・張力による自動収縮停止およびフード紐パーツ (`string_parts`) と型紙エッジの自動連携は、将来拡張として別フェーズで扱う。

---

## 4. 3D配置と初期交差ゼロ化の設計指針

### 4.1 `project_2d_points_to_bone_plane` の軸向きと `bone_t` 制限

エディタ側の `bone_t` 入力は `[0.0, 1.0]` にクランプされ、負値や1.0超は端へ丸められる。`Chest` ボーンの下端（腹部）より下へパーツを置きたい場合は、対応する位置の `Spine` や `Hips` へターゲットボーンを切り替える（たとえばパーカーのカンガルーポケットは `Hips` の `bone_t=0.70` を使用する）。

`UpperArm_L/R`（`bone_angle_deg=-90.0 / +90.0`, `pattern_up_angle_deg=180.0`）では袖が水平に上側へ配置され、袖山頂が `-X/+X` 胴体方向を向く。袖の `bone_t` が小さすぎる（例として `0.36`）と袖山が胸部コライダー (`|X|<=0.138m`) 内部にめり込み、袖が上へ跳ね上がるため、半袖は `bone_t=0.80`、長袖は `bone_t=0.95〜1.0` を目安にして胴体肩先の外側から袖をスタートさせてください。

### 4.2 初期ビルド (`BUILD`) での交差を避ける配置基準

シミュレーション中に残存する自己交差の多くは、3D配置完了直後（`BUILD` ステップ時点）の初期交差や過大な引き込み距離に起因する。特に注意すべき配置は次の3点である。

第一に、パンツ左右脚の配置では `UpperLeg_L/R` が `X=±0.056m` にしか離れていないため、正面真下（`±8° / ±172°`）に置くと内股側の頂点が正中線 `X=0` を越えて初期ビルド時点で交差する。`Front_L/R` を `±20.0°`（`surface_offset_cm=9.2`）、`Back_L/R` を `±156.0°`（`surface_offset_cm=10.6`, `bone_t=0.36`）の前後個別配置へ外向きに振り、股ぐり底の深さを素体股底 (`Z=0.65m`) に合わせて設計することで、初期交差0 (`BUILD=0/0`) とヒップ脇の角張り抑制を両立できる。

第二に、パーカーのフードなどの自由配置パーツを `±9.0cm` 離して低い高さに置くと、後身頃上端や首コライダーと初期交差したうえで中央ハギ線が高速正面衝突する。頭頂〜前髪上を含む中央ハギ 3 辺＋前後襟ぐりを接続しつつ左右間隔を適度に保ち頭上部から降ろす配置（`Hoodie_Hood_L/R` では `offset_3d_cm=(±4.5, 4.5, 117.0)`、`euler_3d_deg=(0, 0, ±92)`、前中心左右 `±2cm` の付け止め分離）と `Hoodie_Back` の `bone_tilt_deg=8.0` により `BUILD` / `AUDIT` ともに交差 0 を実現する。さらに、1枚パネルの前身頃 `Hoodie_Front`（`Spine, bone_t=0.92, bone_tilt_deg=-4.0, surface_offset_cm=10.6`）は後身頃 `Hoodie_Back`（`Chest, bone_t=0.30, bone_tilt_deg=8.0, surface_offset_cm=11.2`）と上下端の高さを揃え、前面の `Hoodie_Pocket`（高さ `17cm`、`Hips, bone_t=0.70, surface_offset_cm=13.0, layer_id=2`）を約 `2.4cm` 前方へ離して配置することで、脇のねじれや初期交差を防止できる。

第三に、背面パーツの `surface_offset_cm` を極端に大きく（13.0〜14.5cm等）して正面との距離を広げすぎると、肩や襟の縫合引き込み速度が過大になり、合流コーナーの折り畳みシワや裾の捲れ上がりを招く。前後差は無理のない範囲（Tシャツでは正面 `11.2cm`、背面 `11.8cm`・`bone_tilt_deg=6.0`、袖 `3.8cm`、パーカーでは1枚前身頃 `10.6cm`、背面 `11.2cm`、ポケット `13.0cm`、袖 `3.6cm`）に保つこと。また、両袖を対称に閉じるため、`BONE_WRAP` の Side A / Side B 順も左右で「後側 (`+Y`) → 前側 (`-Y`)」の鏡像対称に統一する。

### 4.3 縫合向き (`reverse`) の整合と保護

パーツの3D端点距離だけを機械的に比較して `flip_selected_seams()` を実行する自動補正は、前後パーツや肩線・脇線には有効だが、後身頃と水平腕袖・襟・フード付け根のようにクロスした向きの方が幾何直線距離が数ミリ短く見える箇所では、正しい縫合まで逆転させる誤判定を起こす。2D作図順と3D向きを明示して作成した腕・襟・フードの縫合IDは `protected_seam_ids` で保持し、距離ベースの自動再反転対象から除外してください。

---

## 5. 物理シミュレーション・交差監査・Quadリメッシュ・再生検証

### 5.1 本番アドオンと同一の物理既定値を使用する

検証スクリプトで `ClothSimulator` を駆動する場合、[properties.py](../python/taremin_cloth/properties.py) の本番アドオン既定値とパラメータを必ず同期させてください。`substeps` や `thickness` が本番より低い値のまま検証すると、本来防げるはずの自己交差やコライダー貫通を誤検出する。

| パラメータ | 本番既定値 (`properties.py`) | 備考 |
|---|---|---|
| `substeps` | `20` | 不足すると高速縫合時に自己交差が発生しやすい |
| `thickness` | `0.005` | 布の接触厚み (m) |
| `collider_thickness` | `0.005` | コライダー表面の押し出し厚み (m) |
| `sewing_shrink_speed` | `1.0` | 過大にすると衝突前に急激な面内座屈を招く |
| `sewing_lock_distance` | `0.02` | 縫合完了後のマグネットロック距離 (m) |
| `stiffness` / `compression` / `shear` / `bending` | `1500.0` / `150.0` / `100.0` / `15.0` | 標準XPBD剛性（1.0cm 高解像度時は曲げ `30〜40`、面内圧縮 `400〜500`・剪断 `200〜250` への引き上げを推奨） |
| `air_damping` / `tension` / `compression` / `shear` / `bending_damping` | `1.0` / `5.0` / `5.0` / `5.0` / `0.5` | 標準空気抵抗および各拘束減衰 |
| `solver_iterations` / `coupled_collider` / `enable_pair_cache` | `1` / `False` / `False` | `DIRECT` 自己衝突および標準1回反復 |
| `sewing_stiffness` | `10000.0` | 縫合剛性 |

なお、ワークフロー検証パイプライン（[pipeline.py](../tools/pattern_workflow/pipeline.py)）では、着衣時の重力落下を抑えて初期縫合を安定させるため `set_sewing_priority_options(True, 0.85, 0.015, 5, 180)` を、布滑走抑制のため `collider_friction=0.35` を明示設定して検証している（Blender 本番既定の `enable_sewing_priority=False` 環境でも `wait_sewing_closure` 自体は `measure_sewing_closure_ratio` により同等に動作する）。

高解像度化（`target_edge_length_cm=1.0`, `target_quad_size=0.01`）時は、三角形辺長が半減する分だけ離散実効曲げ剛性が低下するため、Tシャツ・パーカー等の余り布が多い衣服では `bending_stiffness` や `compression_stiffness`・`air_damping` を上記のとおり補償する。あわせて 2000 頂点超のメッシュでは `sim.set_self_collision_options(..., max_iterations=512)` へ自己衝突ソルバー反復上限を引き上げて収束を確保する（[pipeline.py](../tools/pattern_workflow/pipeline.py) 参照）。

### 5.2 `BUILD` と `AUDIT` での非交差確認ゲート

ビルド直後は `build_garment_mesh_geometry` の結果に対し `validate_sewing_topology` と `find_triangle_intersection_segments` を実行し、自己交差が0であることを確認する。ここで交差がある場合はシミュレーションへ進まず工程2〜4へ差し戻す。

シミュレーション完了後は `find_triangle_intersection_segments(..., ignore_adjacent=True, sewing_springs=...)` および `find_mesh_collider_intersections` で交差数を取得し、`--color-by intersections`（またはBlenderプレイヤーの監査ビュー）で面・X-ray交差線分を目視確認してください。自己交差が1件以上検出された場合はリメッシュへ進まず、第6章の原因究明・修正ループを実施する。

### 5.3 ポストシミュ `KEEP_PATTERN` リメッシュ時のウェイポイント扱い

`BONE_WRAP` 縫合の中間ウェイポイント頂点を含む生の `sewing_edges` を、シミュレーション完了後の `prepare_quad_remesh_islands` へそのまま渡すと、`KEEP_PATTERN` モード再構築時に解放・落下済みの古いウェイポイント座標を参照して足元方向へ長い `loose_edges` が生成される。シミュレーション後メッシュのリメッシュ時は、`simple_sewing` に加えて `waypoint_seams` の直接端ペア `[(int(ws.vert_a), int(ws.vert_b)) for ws in waypoint_seams]` を渡して回避してください（実装は [pipeline.py](../tools/pattern_workflow/pipeline.py) 参照）。

### 5.4 再生コマンドと4着のリファレンス実測値

```powershell
# 全4着の工程データ・APNG・HTML・画像付き検証レポートを生成（既定: 1.0cm 解像度）
python tools/pattern_workflow_showcase.py --garment all --apng --output scratch/pattern_workflow_showcase

# エッジ長 (cm) と Quad リメッシュサイズ (m) を明示指定して生成
python tools/pattern_workflow_showcase.py --garment all --edge-length-cm 1.0 --quad-size 0.01 --output scratch/pattern_workflow_showcase

# 生成済みの全工程を Blender 5.2 GUI 上の N パネル再生ツールでアニメーション確認
python tools/pattern_workflow_showcase.py --garment all --play --autoplay --output scratch/pattern_workflow_showcase

# リンク整合性とテストの検証
python tools/check_markdown_links.py docs/pattern_editor_agent_guide.md
python run_tests.py --ci -t test_pattern_workflow_showcase.py
```

現行レシピ4着（`target_edge_length_cm=1.0`, `target_quad_size=0.01`, 42〜60フレーム、`SiroinoSotai.blend` 使用）の実測値は次のとおりである。

| 衣服 | ピース / 縫合 | ビルド頂点 / 三角形 | `BUILD` 自己交差 / 貫通 | `AUDIT` 自己交差 / 貫通 | `STATIC_MERGED` Quad数 / 率 |
|---|---:|---:|---:|---:|---:|
| 半袖クルーネックTシャツ (`tshirt`) | `4 / 9` | `3085 / 5689` | `0 / 0` | `0 / 0` | `2766 (97.2%)` |
| ダーツ入りテーパードパンツ (`pants`) | `4 / 14` | `4168 / 7710` | `0 / 0` | `0 / 0` | `3958 (98.1%)` |
| 襟付きYシャツ (`shirt`) | `8 / 15` | `3898 / 6990` | `0 / 0` | `7 / 11` | `3541 (97.5%)` |
| カンガルーポケット付きパーカー (`hoodie`) | `7 / 20` | `4938 / 9057` | `0 / 0` | `0 / 0` | `4466 (97.9%)` |

> [!NOTE]
> `remesh_pattern_2d` (CDT) の微小な境界リサンプリング揺らぎにより、頂点数・三角形数・交差件数等は実行ごとに数単位前後することがあります。

---

## 6. 自己交差検出時の原因究明・修正ワークフロー

`BUILD` または `AUDIT` で自己交差が1件以上検出された場合、最初から物理エンジンやソルバーの不具合とみなさず、まず型紙形状、3D配置、縫合向き、および物理パラメータ設定の要因を点検し、自己交差が0になるまで修正と再監査を繰り返してください。

### 6.1 原因特定から修正までの5段階手順

1. **物理設定と縫合トポロジの点検**: `ClothSimulator` へ渡したパラメータが [properties.py](../python/taremin_cloth/properties.py) の本番既定値（`substeps=20`, `thickness=0.005`, `collider_thickness=0.005`, `sewing_shrink_speed=1.0`, `sewing_lock_distance=0.02`）と一致しているか確認する。あわせて `validate_sewing_topology` の分岐・自己結合警告の有無と、`CutTool` 自動縫合に対する重複シームの有無も確認する。
2. **初発タイミングと該当ピースの特定**: まず `BUILD` 直後の頂点座標で `find_triangle_intersection_segments` と `find_mesh_collider_intersections` を実行する。この時点で交差が1件以上あればシミュレーション原因ではないため、直ちに工程2〜4へ差し戻す。`BUILD` 交差が0の場合は、Frame 1から順に `find_triangle_intersection_segments` を走査して自己交差が初めて1件以上になった初発フレーム、交差三角形ペア、および所属ピース (`face_piece_indices`) を特定する。
3. **局所レンダリングによる原因切り分けと差し戻し修正**: 初発フレームのメッシュを `render_mesh_3d_image(..., color_by="intersections")` で出力し、赤・黄・マゼンタで強調された交差線分と面の状態を下表のパターンに照合して該当工程を修正する。
4. **再実行と通過条件の確認**: 修正後は必ず `BUILD` → `SIMULATION` → `AUDIT` を最初から再実行する。`BUILD` 自己交差0、`AUDIT` 自己交差0、`sewing_closure_ratio == 1.0`、および前後 `intersections` ビューの目視確認をすべて満たした時点で初めて `QUAD_REMESH` へ進む。
5. **型紙・配置・設定要因をすべて除外した後の切り分け**: `BUILD` 自己交差0、退化三角形0、縫合トポロジ正常、本番物理既定値への同期、および十分な寸法マージンをすべて満たしたうえでなお再現性のある自己交差や発散が残る場合のみ、エンジン不具合の可能性として調査を切り替える。この場合は型紙側の場当たり的な数値変更で回避しようとせず、`.jsonl.gz` デバッグログを記録して [AGENTS.md](../AGENTS.md) 第4章の標準解析ワークフロー（`log_tools inspect` → `render --color-by intersections` → `make-test`）へ引き継いでください。

### 6.2 症状別の原因診断と修正一覧

| 観測された症状 | 主な原因 | 修正アクション | 差し戻し工程 |
|---|---|---|---|
| `BUILD` 時点で複数ピースが重なる | 初期配置角度・`offset_3d`・`surface_offset_cm` の干渉（例: `pants` 左右脚、`hoodie` 左右フード） | ボーン配置角度を外向きに振る、自由配置間隔と高さを離す、余分なピース幅を詰める | 工程2 / 4 |
| Frame 1〜3の序盤で単一ピース内部が座屈する | 未分割の長大 `INTERNAL` 線や極小・細長三角形（例: `hoodie` の16cm内部線周辺） | 内部線を `target_edge_length`（例: 2.5cm）以下の中間頂点で折れ線分割し、退化・スレンダー三角形を解消する | 工程2 |
| 縫合引き寄せ中にねじれや折り畳みシワが残る | `protected_seam_ids` 漏れによる誤反転、`get_segment_controls` 未使用によるベジェ辺誤縫合、重複シーム、前後過大オフセット差 | 腕・襟・フード等のシームを `protected_seam_ids` で保護し、公式ベジェ評価へ統一、`CutTool` 境界への手動縫合削除、前後オフセット差を適正化する | 工程2〜4 |
| 腕・脚・胴体への締め付け後にコライダー近傍で交差が残る | 素体断面に対して布幅不足、または `bone_t` 過小による肩先めり込み | 布厚とコライダー厚を加味した周長（素体断面＋`6.3cm` 目安）を確保し、`bone_t` を外側の適正位置へ移す | 工程1〜2 / 4 |
| 本番アドオンと異なる条件だけで交差が出る | `GarmentSimSpec` の `substeps` や `thickness` が `properties.py` 既定値より低い | `properties.py` の本番既定値（`substeps=20`, `thickness=0.005` 等）へパラメータを同期して再検証する | 工程6 |
