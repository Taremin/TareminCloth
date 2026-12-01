use std::collections::BTreeMap;

use base64::Engine;
use serde::{Deserialize, Serialize};

use crate::config::SimConfig;
use crate::mesh::GpuMeshTriangle;
use crate::simulation::types::WrinkleFieldParams;
use crate::simulation::DynamicBoneSdfSetup;

/// ログフォーマットバージョン (v4: Command Log × Checkpoint 統一形式)
pub const DEBUG_LOG_VERSION: u32 = 4;

/// 重複排除アセットの識別子 (コンテンツハッシュ由来の安定ID)
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AssetId(pub String);

/// 同一属性を持つ連続メッシュコライダー三角形群
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct MeshColliderGroup {
    pub friction: f32,
    pub thickness: f32,
    pub restitution: f32,
    pub single_sided: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flags: Option<u32>,
    pub triangles: Vec<[f32; 9]>,
}

/// 同一録音セッション内の大型・静的アセット識別子キャッシュ
#[derive(Clone, Debug, Default)]
pub struct CheckpointAssetCache {
    pub static_bone_sdf: Option<(u64, AssetId)>,
    pub dynamic_bone_sdf: Option<(u64, AssetId)>,
    pub wrinkle_texture: Option<(u64, AssetId)>,
}

/// 重複排除アセットの実体ペイロード
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AssetPayload {
    /// BONE_SDF 3Dテクスチャアトラス (Rg16Float 密パックバイト列の base64)
    BoneSdfTexture {
        width: u32,
        height: u32,
        depth: u32,
        rg16f_base64: String,
        bone_infos: Vec<[f32; 20]>,
    },
    /// 動的ボーンSDF再ベイク用の元メッシュ・スキニング設定
    DynamicBoneSdfSetup {
        setup: DynamicBoneSdfSetup,
    },
    /// ドレープガイド 2D-SDF テクスチャ (RGBA8Unorm バイト列の base64)
    WrinkleTexture2d {
        width: u32,
        height: u32,
        rgba8_base64: String,
        z_range: [f32; 2],
        r_range: [f32; 2],
    },
    /// メッシュコライダー三角形群 (属性ごとにグループ化)
    MeshCollider {
        groups: Vec<MeshColliderGroup>,
    },
}

/// 2つの独立64bit FNV-1a で128bitコンテンツハッシュを生成するストリーミング計算器
struct Fnv128 {
    h1: u64,
    h2: u64,
    idx: u64,
}

impl Fnv128 {
    fn new() -> Self {
        Self {
            h1: 0xcbf29ce484222325,
            h2: 0xaf63bd4c8601b7df,
            idx: 0,
        }
    }

    fn update(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.h1 ^= b as u64;
            self.h1 = self.h1.wrapping_mul(0x100000001b3);
            self.h2 ^= (b as u64).wrapping_add(self.idx & 0xff);
            self.h2 = self.h2.wrapping_mul(0x100000001b3);
            self.idx = self.idx.wrapping_add(1);
        }
    }

    fn update_u32(&mut self, v: u32) {
        self.update(&v.to_le_bytes());
    }

    fn update_f32(&mut self, v: f32) {
        self.update(&v.to_bits().to_le_bytes());
    }

    fn finish_hex(&self) -> String {
        format!("asset_{:016x}{:016x}", self.h1, self.h2)
    }
}

/// AssetPayload の巨大 base64 JSON 化を避けてストリーミング FNV-1a でハッシュを算出する
fn hash_asset_payload(payload: &AssetPayload) -> String {
    let mut hasher = Fnv128::new();
    match payload {
        AssetPayload::BoneSdfTexture {
            width,
            height,
            depth,
            rg16f_base64,
            bone_infos,
        } => {
            hasher.update(b"bone_sdf_texture");
            hasher.update_u32(*width);
            hasher.update_u32(*height);
            hasher.update_u32(*depth);
            hasher.update(rg16f_base64.as_bytes());
            hasher.update_u32(bone_infos.len() as u32);
            for row in bone_infos {
                for &val in row {
                    hasher.update_f32(val);
                }
            }
        }
        AssetPayload::DynamicBoneSdfSetup { setup } => {
            hasher.update(b"dynamic_bone_sdf_setup");
            let bytes = serde_json::to_vec(setup).unwrap_or_default();
            hasher.update(&bytes);
        }
        AssetPayload::WrinkleTexture2d {
            width,
            height,
            rgba8_base64,
            z_range,
            r_range,
        } => {
            hasher.update(b"wrinkle_texture_2d");
            hasher.update_u32(*width);
            hasher.update_u32(*height);
            hasher.update(rgba8_base64.as_bytes());
            hasher.update_f32(z_range[0]);
            hasher.update_f32(z_range[1]);
            hasher.update_f32(r_range[0]);
            hasher.update_f32(r_range[1]);
        }
        AssetPayload::MeshCollider { groups } => {
            hasher.update(b"mesh_collider");
            hasher.update_u32(groups.len() as u32);
            for g in groups {
                hasher.update_f32(g.friction);
                hasher.update_f32(g.thickness);
                hasher.update_f32(g.restitution);
                hasher.update(&[u8::from(g.single_sided)]);
                hasher.update_u32(g.flags.unwrap_or(u32::from(g.single_sided)));
                hasher.update_u32(g.triangles.len() as u32);
                for tri in &g.triangles {
                    for &coord in tri {
                        hasher.update_f32(coord);
                    }
                }
            }
        }
    }
    hasher.finish_hex()
}

/// コンテンツアドレス指定・重複排除アセットストア
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AssetStore {
    entries: BTreeMap<String, AssetPayload>,
}

impl AssetStore {
    pub fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn get(&self, id: &AssetId) -> Option<&AssetPayload> {
        self.entries.get(&id.0)
    }

    pub fn iter(&self) -> impl Iterator<Item = (AssetId, &AssetPayload)> {
        self.entries.iter().map(|(k, v)| (AssetId(k.clone()), v))
    }

    /// 既存JSONLのAssetレコードから直接登録する
    pub fn insert_with_id(&mut self, id: AssetId, payload: AssetPayload) {
        self.entries.insert(id.0, payload);
    }

    /// ペイロードを重複排除して登録し、一意な AssetId を返す
    pub fn insert_payload(&mut self, payload: AssetPayload) -> AssetId {
        let base_id = hash_asset_payload(&payload);
        if let Some(existing) = self.entries.get(&base_id) {
            if existing == &payload {
                return AssetId(base_id);
            }
        } else {
            self.entries.insert(base_id.clone(), payload);
            return AssetId(base_id);
        }
        // 万一のハッシュ衝突時はサフィックスで別IDを割り当てる
        let mut suffix = 1u32;
        loop {
            let candidate = format!("{base_id}_{suffix}");
            if let Some(existing) = self.entries.get(&candidate) {
                if existing == &payload {
                    return AssetId(candidate);
                }
            } else {
                self.entries.insert(candidate.clone(), payload);
                return AssetId(candidate);
            }
            suffix += 1;
        }
    }

    pub fn insert_bone_sdf_texture(
        &mut self,
        width: u32,
        height: u32,
        depth: u32,
        rg16f_bytes: &[u8],
        bone_infos: Vec<[f32; 20]>,
    ) -> AssetId {
        let rg16f_base64 = base64::engine::general_purpose::STANDARD.encode(rg16f_bytes);
        self.insert_payload(AssetPayload::BoneSdfTexture {
            width,
            height,
            depth,
            rg16f_base64,
            bone_infos,
        })
    }

    pub fn insert_dynamic_bone_sdf_setup(&mut self, setup: DynamicBoneSdfSetup) -> AssetId {
        self.insert_payload(AssetPayload::DynamicBoneSdfSetup { setup })
    }

    pub fn insert_wrinkle_texture_2d(
        &mut self,
        width: u32,
        height: u32,
        rgba_bytes: &[u8],
        z_range: [f32; 2],
        r_range: [f32; 2],
    ) -> AssetId {
        let rgba8_base64 = base64::engine::general_purpose::STANDARD.encode(rgba_bytes);
        self.insert_payload(AssetPayload::WrinkleTexture2d {
            width,
            height,
            rgba8_base64,
            z_range,
            r_range,
        })
    }

    pub fn insert_mesh_collider_from_gpu(&mut self, tris: &[GpuMeshTriangle]) -> AssetId {
        let mut groups: Vec<MeshColliderGroup> = Vec::new();
        let mut prev_key: Option<(u32, u32, u32, u32)> = None;
        for t in tris {
            let key = (
                t.friction.to_bits(),
                t.thickness.to_bits(),
                t.restitution.to_bits(),
                t.flags,
            );
            let coords = [
                t.p0[0], t.p0[1], t.p0[2],
                t.p1[0], t.p1[1], t.p1[2],
                t.p2[0], t.p2[1], t.p2[2],
            ];
            if prev_key == Some(key) {
                if let Some(last) = groups.last_mut() {
                    last.triangles.push(coords);
                    continue;
                }
            }
            prev_key = Some(key);
            groups.push(MeshColliderGroup {
                friction: t.friction,
                thickness: t.thickness,
                restitution: t.restitution,
                single_sided: (t.flags & 1) != 0,
                flags: Some(t.flags),
                triangles: vec![coords],
            });
        }
        self.insert_payload(AssetPayload::MeshCollider { groups })
    }
}

/// 伸縮グループによる辺自然長スケール変更の記録 (edge_idx -> scale)
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ElasticScaleRecord {
    pub edge_idx: u32,
    pub scale: f32,
}

/// 辺個別剛性倍率変更の記録 (edge_idx -> multiplier)
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct EdgeStiffnessRecord {
    pub edge_idx: u32,
    pub multiplier: f32,
}

/// 動的ピン以外の基準逆質量 (original_inv_masses) 変更の記録 (vertex_idx -> inv_mass)
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct InvMassRecord {
    pub vertex_idx: u32,
    pub inv_mass: f32,
}

/// 動的ピン留め（Grab操作など）の記録
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct PinRecord {
    pub vertex_idx: u32,
    pub target_pos: [f32; 3],
    pub weight: f32,
}

/// BONE_SDF の毎フレーム姿勢 (ボーン姿勢行列)
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct BoneFrameState {
    pub world: Vec<[[f32; 4]; 4]>,
    pub inv_world: Vec<[[f32; 4]; 4]>,
}

/// プリミティブコライダー（球・カプセル・平面）の記録
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type")]
pub enum PrimitiveColliderRecord {
    #[serde(rename = "sphere")]
    Sphere {
        center: [f32; 3],
        radius: f32,
        friction: f32,
        restitution: f32,
    },
    #[serde(rename = "capsule")]
    Capsule {
        point_a: [f32; 3],
        point_b: [f32; 3],
        radius: f32,
        friction: f32,
        restitution: f32,
    },
    #[serde(rename = "plane")]
    Plane {
        point: [f32; 3],
        normal: [f32; 3],
        friction: f32,
        restitution: f32,
    },
}

/// CPU側に保持するドレープガイド 2D テクスチャのスナップショット
#[derive(Clone, Debug, PartialEq)]
pub struct WrinkleTextureSnapshot {
    pub width: u32,
    pub height: u32,
    pub rgba_bytes: Vec<u8>,
    pub z_range: [f32; 2],
    pub r_range: [f32; 2],
}

/// シミュレータ構築時の不変仕様 (from_init_spec による同一トポロジー再構築の正本)
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct SimInitSpec {
    pub object_name: String,
    pub positions: Vec<[f32; 3]>,
    /// 構築時に入力された元メッシュ辺 (original_edge_to_constraint と同順)
    pub edges: Vec<[u32; 2]>,
    pub faces: Vec<[u32; 3]>,
    pub inv_masses: Vec<f32>,
    pub sewing_springs: Vec<[u32; 2]>,
    pub layer_ids: Vec<u32>,
    pub thicknesses: Vec<f32>,
    pub default_layer_id: u32,
    pub default_thickness: f32,
    pub enable_coarse_constraints: bool,
    pub initial_config: SimConfig,
}

/// ステップを跨いで物理挙動に影響する CPU 側内部状態
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct SimDynamicState {
    pub cloth_thickness: f32,
    pub mesh_char_len: f32,
    pub enable_collider_cluster_culling: bool,
    pub enable_single_sided_recovery: bool,
    pub collider_sweep_margin_offset: f32,
    pub enable_dynamic_bone_sdf: bool,
    pub dynamic_sdf_update_interval: u32,
    pub dynamic_sdf_frame_counter: u32,
    pub dynamic_sdf_initial_baked: bool,
    pub active_dirty_bone_indices: Option<Vec<u32>>,
    pub enable_wrinkle_field: bool,
    pub wrinkle_field_params: WrinkleFieldParams,
    pub edge_rest_length_scales: Vec<ElasticScaleRecord>,
    pub edge_stiffness_multipliers: Vec<EdgeStiffnessRecord>,
    pub inv_masses: Vec<f32>,
    pub sewing_priority_latched: bool,
    pub sewing_priority_frame: u32,
    pub sewing_priority_ramp_t: f32,
    pub sewing_priority_ratio: f32,
    pub effective_substeps: u32,
    pub effective_solver_iterations: u32,
    pub last_step_max_displacement: f32,
    pub last_step_effective_displacement: f32,
    pub last_step_max_strain: f32,
    pub pending_external_displacement: f32,
    pub prev_step_positions: Option<Vec<[f32; 3]>>,
}

/// シミュレータの状態を変更するすべての操作を表すコマンド (Command Log の要素)
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum SimCommand {
    ApplyConfig {
        config: SimConfig,
    },
    SetThickness {
        thickness: f32,
    },
    SetColliderOptions {
        enable_cluster_culling: bool,
        enable_single_sided_recovery: bool,
        sweep_margin_offset: f32,
    },
    SetPins {
        pins: Vec<PinRecord>,
    },
    SetPrimitiveColliders {
        colliders: Vec<PrimitiveColliderRecord>,
    },
    SetMeshCollider {
        asset_id: AssetId,
    },
    ClearColliders,
    SetBoneSdf {
        asset_id: AssetId,
    },
    SetupDynamicBoneSdf {
        asset_id: AssetId,
    },
    SetDynamicBoneSdfOptions {
        enabled: bool,
        update_interval: u32,
    },
    UpdateBoneTransforms {
        world: Vec<[[f32; 4]; 4]>,
        inv_world: Vec<[[f32; 4]; 4]>,
        dirty_bones: Option<Vec<u32>>,
    },
    ClearBoneSdf,
    SetWrinkleFieldEnabled {
        enabled: bool,
    },
    SetWrinkleFieldParams {
        params: WrinkleFieldParams,
    },
    SetWrinkleFieldTexture2d {
        asset_id: AssetId,
    },
    ClearWrinkleFieldTexture,
    SetEdgeRestLengthScales {
        entries: Vec<ElasticScaleRecord>,
    },
    ResetEdgeRestLengths,
    SetEdgeStiffnessMultipliers {
        entries: Vec<EdgeStiffnessRecord>,
    },
    ResetEdgeStiffnessMultipliers,
    SetVertexInvMasses {
        entries: Vec<InvMassRecord>,
    },
    SetSewingPriorityState {
        latched: bool,
        frame: u32,
        ramp_t: f32,
        ratio: f32,
    },
    SetSewingRestLengths {
        values: Vec<f32>,
    },
    NoteExternalDisplacement {
        disp: f32,
    },
    SetPositionsAndVelocities {
        positions: Vec<[f32; 3]>,
        velocities: Option<Vec<[f32; 3]>>,
    },
    Step {
        dt: f32,
        substeps: u32,
        solver_iterations: Option<u32>,
    },
    StepSingleSubstep {
        dt_sub: f32,
    },
    InstantDrape {
        total_substeps: u32,
        drape_damping: f32,
    },
    Reset,
}

impl SimCommand {
    /// 本コマンドが参照している AssetId をすべて収集する
    pub fn referenced_assets(&self) -> Vec<&AssetId> {
        match self {
            SimCommand::SetMeshCollider { asset_id }
            | SimCommand::SetBoneSdf { asset_id }
            | SimCommand::SetupDynamicBoneSdf { asset_id }
            | SimCommand::SetWrinkleFieldTexture2d { asset_id } => vec![asset_id],
            _ => Vec::new(),
        }
    }
}

/// 任意時点の完全復元スナップショット (途中リプレイ・Undo/Redo 兼用 Memento)
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct SimCheckpoint {
    pub frame_index: u32,
    pub positions: Vec<[f32; 3]>,
    pub velocities: Vec<[f32; 3]>,
    pub config: SimConfig,
    pub dynamic_state: SimDynamicState,
    pub sewing_rest_lengths: Option<Vec<f32>>,
    pub pins: Vec<PinRecord>,
    pub primitive_colliders: Vec<PrimitiveColliderRecord>,
    pub mesh_collider_asset: Option<AssetId>,
    pub bone_sdf_asset: Option<AssetId>,
    pub dynamic_bone_sdf_asset: Option<AssetId>,
    pub bone_transforms: Option<BoneFrameState>,
    pub wrinkle_texture_asset: Option<AssetId>,
}

impl SimCheckpoint {
    /// 本チェックポイントが参照している AssetId をすべて収集する
    pub fn referenced_assets(&self) -> Vec<&AssetId> {
        let mut out = Vec::new();
        if let Some(ref id) = self.mesh_collider_asset {
            out.push(id);
        }
        if let Some(ref id) = self.bone_sdf_asset {
            out.push(id);
        }
        if let Some(ref id) = self.dynamic_bone_sdf_asset {
            out.push(id);
        }
        if let Some(ref id) = self.wrinkle_texture_asset {
            out.push(id);
        }
        out
    }
}

/// 2階層デバッグ記録の設定 (既定は従来通り毎フレームフル保存)
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct DebugRecordOptions {
    /// フルチェックポイント保存間隔 (1 = 毎フレーム, N > 1 = Nフレーム毎のみフル保存)
    pub full_stride: u32,
    /// トリガー発火時に遡及してフル昇格させる直前リング容量 (フレーム数)
    pub ring_size: usize,
    /// トリガー発火後にフル保存を継続するフレーム数
    pub lookahead: u32,
    /// 異常検出トリガーの有効化
    pub enable_triggers: bool,
    /// 変位スパイク閾値 (mm単位)
    pub disp_trigger_mm: f32,
    /// 速度スパイク閾値 (m/s)
    pub vel_trigger: f32,
    /// 歪みスパイク閾値 (比率)
    pub strain_trigger: f32,
    /// PairCache飽和発火
    pub saturate_trigger: bool,
    /// NaN/Inf発火
    pub nan_trigger: bool,
    /// パラメータ変化発火
    pub config_change_trigger: bool,
    /// PairCache統計読戻し間隔 (1 = 毎フレーム)
    pub pair_stats_stride: u32,
}

impl Default for DebugRecordOptions {
    fn default() -> Self {
        Self {
            full_stride: 1,
            ring_size: 3,
            lookahead: 2,
            enable_triggers: true,
            disp_trigger_mm: 5.0,
            vel_trigger: 50.0,
            strain_trigger: 0.30,
            saturate_trigger: true,
            nan_trigger: true,
            config_change_trigger: true,
            pair_stats_stride: 1,
        }
    }
}

/// フレーム統計情報 (スパース時でも毎フレーム保存)
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct FrameStats {
    pub max_velocity: f32,
    pub max_displacement: f32,
    pub has_nan_or_inf: bool,
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
    pub vt_count: u32,
    pub ee_count: u32,
    pub vt_saturated: bool,
    pub max_strain: f32,
    pub config_hash: u64,
}

/// 単一フレームの記録 (コマンド列 + 統計 + 任意チェックポイント)
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct FrameRecord {
    pub frame_index: u32,
    pub commands: Vec<SimCommand>,
    pub stats: FrameStats,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint: Option<SimCheckpoint>,
}

/// JSONL v4 形式の 1 行
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "record_type", rename_all = "snake_case")]
pub enum JsonlRecord {
    Header {
        version: u32,
        created_at: String,
        init_spec: SimInitSpec,
        initial_checkpoint: SimCheckpoint,
        mesh_edges: Vec<[u32; 2]>,
        initial_rest_lengths: Vec<f32>,
    },
    Asset {
        id: AssetId,
        payload: AssetPayload,
    },
    Frame(FrameRecord),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mesh_collider_run_length_preserves_order_and_flags() {
        let mk = |x: f32, flags: u32| GpuMeshTriangle {
            p0: [x, 0.0, 0.0],
            friction: 0.3,
            p1: [x, 1.0, 0.0],
            thickness: 0.01,
            p2: [x, 0.0, 1.0],
            restitution: 0.0,
            flags,
            _pad: [0.0; 3],
        };
        let tris = vec![mk(0.0, 1), mk(1.0, 0b10), mk(2.0, 1), mk(3.0, 1)];
        let mut store = AssetStore::new();
        let id = store.insert_mesh_collider_from_gpu(&tris);
        match store.get(&id).unwrap() {
            AssetPayload::MeshCollider { groups } => {
                // [0] -> flags=1, [1] -> flags=2, [2,3] -> flags=1 (順序維持で3グループ)
                assert_eq!(groups.len(), 3);
                assert_eq!(groups[0].flags, Some(1));
                assert_eq!(groups[1].flags, Some(0b10));
                assert_eq!(groups[2].flags, Some(1));
                assert_eq!(groups[2].triangles.len(), 2);
                assert_eq!(groups[0].triangles[0][0], 0.0);
                assert_eq!(groups[1].triangles[0][0], 1.0);
                assert_eq!(groups[2].triangles[0][0], 2.0);
                assert_eq!(groups[2].triangles[1][0], 3.0);
            }
            _ => panic!("expected MeshCollider"),
        }
    }
}
