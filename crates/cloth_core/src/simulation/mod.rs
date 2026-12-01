pub mod types;
pub mod pipelines;
pub mod pipeline_cache;
pub mod dispatch;
pub mod recording;
pub mod config_impl;
pub mod command;
pub(crate) mod profile;
#[cfg(test)]
pub mod tests;

use std::collections::HashMap;
use std::sync::Arc;

use crate::context::GpuContext;
use crate::debug_recorder::SimulationDebugRecorder;
use crate::mesh::{
    extract_collider_edges, ClothMesh, EdgeCollisionParams, GpuBendingConstraint, GpuCollider,
    GpuDistanceConstraint, GpuMeshTriangle, GpuPinConstraint, GpuSewingConstraint,
    GpuVertex, SelfCollisionParams,
};
use crate::spatial_hash::{GpuColliderEdgeSpatialHash, GpuEdgeSpatialHash, GpuSpatialHash};
use crate::sdf_baker::{GpuBakeParams, GpuBakeTriangle};
pub use self::types::{
    CollisionParams, GpuAtomicAccum, GpuBoneInfo, GpuBoneTransform, GpuBoneTriangleSource,
    GpuSkinningVertex, PinParams, WrinkleFieldParams,
};
use self::pipelines::build_simulation_resources;
use self::pipeline_cache::SharedPipelines;
use self::profile::GpuProfiler;

/// 頂点あたり保持枠数の上限。物理バッファは N*QUOTA_MAX 確保し、
/// 論理配置は index*quota+k のコンパクト配置 (収集時に毎回全範囲書換え)。
pub(crate) const PAIR_QUOTA_MAX: u32 = 8;

/// 総予算 (ペア数) と頂点数から頂点あたり枠数を導出する。
fn quota_for_budget(budget: u32, num_vertices: u32) -> u32 {
    if num_vertices == 0 {
        return 1;
    }
    (budget / num_vertices).clamp(1, PAIR_QUOTA_MAX)
}

/// 動的ボーンSDF（GPU LBS + インメモリSDF更新）の初期設定データ
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DynamicBoneSdfSetup {
    pub rest_verts: Vec<GpuSkinningVertex>,
    pub tri_sources: Vec<GpuBoneTriangleSource>,
    pub bone_bind_inv_matrices: Vec<[[f32; 4]; 4]>,
    pub bake_params: Vec<GpuBakeParams>,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub res: u32,
    pub bone_infos: Vec<GpuBoneInfo>,
}

pub struct GpuClothSimulator {
    pub context: Arc<GpuContext>,
    pub num_vertices: u32,
    pub num_distance_constraints: u32,
    pub num_bending_constraints: u32,
    pub num_sewing_constraints: u32,

    pub dist_color_offsets: Vec<u32>,
    pub dist_color_counts: Vec<u32>,
    pub bend_color_offsets: Vec<u32>,
    pub bend_color_counts: Vec<u32>,
    pub sew_color_offsets: Vec<u32>,
    pub sew_color_counts: Vec<u32>,

    pub(crate) initial_vertices: Vec<GpuVertex>,
    pub(crate) distance_constraints: Vec<GpuDistanceConstraint>,
    pub original_edge_to_constraint: Vec<usize>,
    pub initial_distance_rest_lengths: Vec<f32>,
    pub edge_stiffness_multipliers: Vec<f32>,
    pub(crate) base_tension_compliance: f32,
    pub(crate) base_compression_compliance: f32,
    pub(crate) base_shear_compliance: f32,
    pub(crate) base_bending_stiffness: f32,
    pub(crate) bending_constraints: Vec<GpuBendingConstraint>,
    pub(crate) sewing_constraints: Vec<GpuSewingConstraint>,

    pub(crate) vertex_buffer: wgpu::Buffer,
    pub(crate) dist_buffer: wgpu::Buffer,
    pub(crate) bend_buffer: wgpu::Buffer,
    #[allow(dead_code)]
    pub(crate) sew_buffer: wgpu::Buffer,
    pub(crate) params_buffer: wgpu::Buffer,

    pub(crate) staging_buffer: wgpu::Buffer,
    // 非同期ダブルバッファリング用
    pub(crate) staging_buffers: [wgpu::Buffer; 2],
    pub(crate) staging_idx: usize,
    pub(crate) async_pending: bool,
    pub(crate) async_receiver: Option<futures_intrusive::channel::shared::OneshotReceiver<Result<(), wgpu::BufferAsyncError>>>,

    // チューニングオプション
    pub workgroup_size: u32,
    pub solver_mode: u32, // 0: Coloring (Gauss-Seidel), 1: Atomic (Jacobi)
    #[allow(dead_code)]
    pub(crate) accum_buffer: wgpu::Buffer,
    pub(crate) distance_atomic_bind_group: wgpu::BindGroup,
    /// XPBDラグランジュ乗数バッファ (拘束毎f32、サブステップ先頭で零化)
    pub(crate) dist_lambda_buffer: wgpu::Buffer,
    pub(crate) bend_lambda_buffer: wgpu::Buffer,
    pub(crate) sew_lambda_buffer: wgpu::Buffer,

    // 共有パイプライン群 (プロセス全体でキャッシュ・メッシュ非依存)。
    // コンピュートパイプライン実体はここにのみ存在し、per-sim 側は
    // バッファと BindGroup のみを保持する。未使用機能のパイプラインは
    // `ensure_*()` で初回有効化時に遅延生成される。
    pub shared: Arc<SharedPipelines>,
    /// 生成時のビルド計測 (名前, ミリ秒)。先頭は共有キャッシュのヒット情報。
    pub build_timings: Vec<(String, f32)>,

    // コンパクトリードバック用 (頂点座標 12B/頂点 のみ抽出・転送)
    pub enable_compact_readback: bool,
    pub(crate) compact_position_buffer: wgpu::Buffer,
    pub(crate) compact_staging_buffers: [wgpu::Buffer; 2],
    pub(crate) adaptive_staging_buffers: [wgpu::Buffer; 2],
    pub(crate) extract_positions_bind_group: wgpu::BindGroup,

    // フレームバッファリング用 (直近NフレームをGPU上で保持し一括転送)
    pub(crate) buffered_position_buffer: wgpu::Buffer,
    pub(crate) buffered_staging_buffer: wgpu::Buffer,
    pub buffered_frame_count: u32,
    pub max_buffered_frames: usize,

    // 動的ピン用
    pub(crate) dynamic_pins: HashMap<u32, GpuPinConstraint>,
    pub(crate) pin_buffer: wgpu::Buffer,
    pub(crate) pin_buffer_capacity: usize,
    pub(crate) pin_params_buffer: wgpu::Buffer,
    pub(crate) pin_bind_group: wgpu::BindGroup,

    // プリミティブ & メッシュコライダー用
    pub(crate) colliders: Vec<GpuCollider>,
    pub(crate) mesh_triangles: Vec<GpuMeshTriangle>,
    pub(crate) collider_buffer: wgpu::Buffer,
    pub(crate) mesh_triangles_buffer: wgpu::Buffer,
    pub(crate) mesh_bounds_buffer: wgpu::Buffer,
    pub(crate) collider_group_bounds_buffer: wgpu::Buffer,
    pub(crate) collider_params_buffer: wgpu::Buffer,
    pub(crate) collider_bind_group: wgpu::BindGroup,

    // ボーンSDFコライダー用
    pub(crate) bone_infos: Vec<GpuBoneInfo>,
    pub(crate) bone_transforms: Vec<GpuBoneTransform>,
    pub(crate) enable_bone_sdf: bool,
    pub(crate) bone_sdf_texture: wgpu::Texture,
    pub(crate) bone_sdf_texture_view: wgpu::TextureView,
    pub(crate) bone_sdf_sampler: wgpu::Sampler,
    pub(crate) bone_info_buffer: wgpu::Buffer,
    pub(crate) bone_transform_buffer: wgpu::Buffer,

    // 動的ボーンSDF (GPU LBS + インメモリSDF更新) 用
    pub enable_dynamic_bone_sdf: bool,
    pub dynamic_sdf_update_interval: u32,
    pub(crate) dynamic_sdf_frame_counter: u32,
    pub(crate) dynamic_sdf_setup: Option<DynamicBoneSdfSetup>,
    pub active_dirty_bone_indices: Option<Vec<u32>>,
    pub dynamic_sdf_initial_baked: bool,

    pub(crate) rest_vertices_buffer: Option<wgpu::Buffer>,
    pub(crate) bone_skin_matrices_buffer: Option<wgpu::Buffer>,
    pub(crate) skinned_positions_buffer: Option<wgpu::Buffer>,
    pub(crate) tri_sources_buffer: Option<wgpu::Buffer>,
    pub(crate) dynamic_bake_triangles_buffer: Option<wgpu::Buffer>,
    pub(crate) dynamic_bake_params_buffer: Option<wgpu::Buffer>,
    pub(crate) dynamic_sdf_output_buffer: Option<wgpu::Buffer>,
    pub(crate) bone_inv_matrices_buffer: Option<wgpu::Buffer>,

    pub(crate) skinning_pipeline: Option<wgpu::ComputePipeline>,
    pub(crate) skinning_bind_group: Option<wgpu::BindGroup>,
    pub(crate) prep_triangles_pipeline: Option<wgpu::ComputePipeline>,
    pub(crate) prep_triangles_bind_group: Option<wgpu::BindGroup>,
    pub(crate) dynamic_bake_pipeline: Option<wgpu::ComputePipeline>,
    pub(crate) dynamic_bake_bind_group: Option<wgpu::BindGroup>,

    // 自己・レイヤー衝突 & 貫通解消 (Untangling) 用
    pub(crate) spatial_hash: GpuSpatialHash,
    pub(crate) edge_spatial_hash: GpuEdgeSpatialHash,
    pub(crate) self_collision_bind_group: wgpu::BindGroup,
    pub(crate) self_collision_ee_bind_group: wgpu::BindGroup,
    pub(crate) self_collision_params_buffer: wgpu::Buffer,
    #[allow(dead_code)]
    pub(crate) self_collision_accum_buffer: wgpu::Buffer,
    pub(crate) self_collision_apply_bind_group: wgpu::BindGroup,
    pub num_edges: u32,
    #[allow(dead_code)]
    pub(crate) edge_buffer: wgpu::Buffer,
    #[allow(dead_code)]
    pub(crate) normals_buffer: wgpu::Buffer,
    #[allow(dead_code)]
    pub(crate) local_edge_lengths_buffer: wgpu::Buffer,
    #[allow(dead_code)]
    pub(crate) adj_offsets_buffer: wgpu::Buffer,
    #[allow(dead_code)]
    pub(crate) adj_indices_buffer: wgpu::Buffer,
    #[allow(dead_code)]
    pub(crate) two_hop_offsets_buffer: wgpu::Buffer,
    #[allow(dead_code)]
    pub(crate) two_hop_indices_buffer: wgpu::Buffer,
    #[allow(dead_code)]
    pub(crate) two_hop_rest_lengths_buffer: wgpu::Buffer,
    #[allow(dead_code)]
    pub(crate) island_ids_buffer: wgpu::Buffer,
    pub(crate) compute_normals_bind_group: wgpu::BindGroup,

    // 接触候補ペアキャッシュ (Active Pair Caching) 用
    pub enable_pair_cache: bool,
    pub(crate) pair_cache_max_vt_pairs: u32,
    pub(crate) pair_cache_max_ee_pairs: u32,
    /// 頂点あたり保持枠数 (1..=PAIR_QUOTA_MAX)。予算/頂点数から導出。
    pub(crate) pair_cache_quota_vt: u32,
    pub(crate) pair_cache_quota_ee: u32,
    pub(crate) pair_cache_margin_mode: u32,
    pub(crate) pair_cache_safety_margin: f32,
    pub(crate) pair_cache_horizon_scale: f32,
    pub(crate) pair_cache_max_horizon: f32,
    pub(crate) enable_pair_cache_final_fallback: bool,
    #[allow(dead_code)]
    pub(crate) active_vt_pairs_buffer: wgpu::Buffer,
    #[allow(dead_code)]
    pub(crate) active_ee_pairs_buffer: wgpu::Buffer,
    pub(crate) pair_counters_buffer: wgpu::Buffer,
    pub(crate) pair_collect_params_buffer: wgpu::Buffer,
    pub(crate) pair_solve_params_buffer: wgpu::Buffer,
    pub(crate) pair_collect_bind_group: wgpu::BindGroup,
    pub(crate) pair_solve_vt_bind_group: wgpu::BindGroup,
    pub(crate) pair_solve_ee_bind_group: wgpu::BindGroup,


    pub(crate) predict_bind_group: wgpu::BindGroup,
    pub(crate) distance_bind_groups: Vec<wgpu::BindGroup>,
    pub(crate) bending_bind_groups: Vec<wgpu::BindGroup>,
    pub(crate) sewing_bind_groups: Vec<wgpu::BindGroup>,
    pub(crate) sew_shrink_bind_group: wgpu::BindGroup,
    pub(crate) update_vel_bind_group: wgpu::BindGroup,

    // ドレープガイド（スタイライズドな折り目誘発）用
    pub enable_wrinkle_field: bool,
    pub wrinkle_field_params: WrinkleFieldParams,
    pub(crate) wrinkle_field_params_buffer: Option<wgpu::Buffer>,
    pub(crate) wrinkle_texture: Option<wgpu::Texture>,
    pub(crate) wrinkle_texture_view: Option<wgpu::TextureView>,
    pub(crate) wrinkle_sampler: Option<wgpu::Sampler>,
    pub(crate) wrinkle_field_bind_group: Option<wgpu::BindGroup>,
    /// 現在確保済みシワテクスチャの寸法（同一寸法の高速パス判定用）
    pub(crate) wrinkle_texture_dims: Option<(u32, u32)>,

    pub solver_iterations: u32,
    pub gravity: [f32; 3],
    pub damping: f32,
    pub air_damping: f32,
    pub tension_damping: f32,
    pub compression_damping: f32,
    pub shear_damping: f32,
    pub bending_damping: f32,
    pub enable_self_collision: bool,
    pub self_collision_relief_factor: f32,
    pub self_collision_max_displacement_ratio: f32,
    pub self_collision_exclude_neighbors: bool,
    pub enable_normal_untangling: bool,
    /// 頂点レイヤーが2種類以上あるか (構築時に確定、init-only)。
    /// 単一レイヤーでは Untangling 条件が成立し得ないため、実効フラグは常にOFF。
    pub has_multiple_layers: bool,
    pub enable_edge_collision: bool,
    pub edge_margin_scale: f32,
    pub edge_margin_offset: f32,
    pub enable_collider_cluster_culling: bool,
    pub enable_single_sided_recovery: bool,
    pub collider_sweep_margin_offset: f32,
    pub self_collision_max_iterations: u32,
    pub coupled_self_collision_mode: u32,
    pub coupled_collider: bool,
    pub auto_coupled_on_low_substeps: bool,
    pub post_collision_relaxation_iters: u32,
    pub self_collision_substep_interval: u32,
    pub self_collision_ee_substep_interval: u32,
    pub(crate) collider_edge_hash: GpuColliderEdgeSpatialHash,
    pub(crate) edge_collision_params_buffer: wgpu::Buffer,
    pub(crate) edge_collision_bind_group: wgpu::BindGroup,

    pub sewing_stiffness: f32,
    pub sewing_shrink_speed: f32,
    pub enable_sewing_lock: bool,
    pub sewing_lock_distance: f32,
    /// 布の面密度 (kg/m2)。三角形面積と掛けて頂点質量を算出する条件の記録・再現用。
    /// 物理挙動自体は頂点逆質量バッファで決まり、本値は記録・署名用である。
    pub areal_density: f32,
    /// 長距離拘束 (constraint_type=2) の件数。メッシュ構築時のみ確定 (init-only)。
    pub coarse_constraint_count: u32,

    // 縫合優先モード (Sewing Priority): 指定割合の縫合が結合するまで重力を抑制する工程フェーズ制御。
    // 測定はホスト側の既知座標から行い、本コアはラッチ・ランプ・スケール算出の状態機械のみを持つ
    // (GPUリードバックを step 内部で追加発行しない設計)。
    pub sewing_priority_enabled: bool,
    pub sewing_priority_threshold: f32, // 0.0〜1.0 (結合とみなすペア割合)
    pub sewing_priority_merge_dist: f32, // 結合とみなす距離 (m)
    pub sewing_priority_ramp_frames: u32, // 重力復帰にかけるフレーム数
    pub sewing_priority_max_frames: u32, // フォールバック: このフレーム数を超えたら強制復帰 (0=無効)
    pub(crate) sewing_priority_latched: bool, // 閾値到達済み (片道ラッチ)
    pub(crate) sewing_priority_frame: u32, // 有効化後の経過フレーム数
    pub(crate) sewing_priority_ramp_t: f32, // 0.0〜1.0 (復帰ランプ進行度)
    pub(crate) sewing_priority_ratio: f32, // 最後に測定された結合率キャッシュ
    pub(crate) last_measured_sewing_closure_ratio: Option<f32>, // 優先モード外での結合率キャッシュ

    // デバッグ記録用
    pub mesh_edges: Vec<[u32; 2]>,
    pub mesh_faces: Vec<[u32; 3]>,
    pub debug_recorder: SimulationDebugRecorder,
    pub original_inv_masses: Vec<f32>,
    // 診断専用のGPU時刻問い合わせ計装 (既定で無効)
    pub(crate) profiler: GpuProfiler,

    // 自己衝突アルゴリズム選択 (0: DIRECT, 1: PAIR_CACHE, 2: VERTEX_VERTEX)
    pub self_collision_algorithm: u32,
    pub num_virtual_vertices: u32,
    #[allow(dead_code)]
    pub(crate) virt_defs_buffer: wgpu::Buffer,
    #[allow(dead_code)]
    pub(crate) virt_forward_params_buffer: wgpu::Buffer,
    pub(crate) virt_forward_bind_group: wgpu::BindGroup,
    #[allow(dead_code)]
    pub(crate) rest_positions_buffer: wgpu::Buffer,
    pub(crate) self_collision_vv_params_buffer: wgpu::Buffer,
    pub(crate) self_collision_vv_bind_group: wgpu::BindGroup,
    /// 仮想頂点サンプリングが安全上限（キャップ）で制限されたか
    pub is_virtual_sampling_clamped: bool,

    // 適応サブステップ (Adaptive Substeps)
    pub enable_adaptive_substep: bool,
    pub min_substeps: u32,
    pub max_substeps: u32,
    pub base_substeps: u32,
    pub(crate) effective_substeps: u32,
    pub(crate) mesh_char_len: f32,
    pub(crate) mesh_avg_edge_len: f32,
    pub(crate) mesh_diameter_hops: u32,
    pub auto_compensate_iterations: bool,
    pub enable_strain_adaptive: bool,
    pub strain_tolerance: f32,
    pub(crate) last_step_max_strain: f32,
    pub(crate) effective_solver_iterations: u32,
    pub(crate) cloth_thickness: f32,
    pub(crate) prev_step_positions: Vec<[f32; 3]>,
    pub(crate) last_step_max_displacement: f32,
    pub(crate) pending_external_displacement: f32,
    pub(crate) last_step_effective_displacement: f32,
    pub(crate) cached_cpu_positions: Vec<[f32; 3]>,
    pub(crate) cached_positions_frame_seq: u64,
    pub(crate) current_frame_seq: u64,
    pub(crate) adaptive_staging_idx: usize,
    pub(crate) adaptive_status: [Option<std::sync::Arc<std::sync::atomic::AtomicU8>>; 2],
    // v4 Command Log × Checkpoint 再現・構築用メタデータおよびダーティ追跡
    pub(crate) default_layer_id: u32,
    pub(crate) default_thickness: f32,
    pub(crate) enable_coarse_constraints: bool,
    pub(crate) wrinkle_texture_snapshot: Option<crate::replay_types::WrinkleTextureSnapshot>,
    pub(crate) pending_config_dirty: bool,
    pub(crate) pending_pins_dirty: bool,
    pub(crate) pending_colliders_dirty: bool,
    pub(crate) pending_bone_transforms_dirty: bool,
    pub(crate) static_bone_sdf_generation: u64,
    pub(crate) dynamic_bone_sdf_generation: u64,
    pub(crate) wrinkle_texture_generation: u64,
    pub(crate) sync_async_fallback_positions: Option<Vec<f32>>,
}


impl GpuClothSimulator {
    pub fn new(context: Arc<GpuContext>, mesh: ClothMesh) -> Self {
        Self::with_options(context, mesh, 32, 0)
    }

    pub fn with_options(
        context: Arc<GpuContext>,
        mesh: ClothMesh,
        workgroup_size: u32,
        solver_mode: u32,
    ) -> Self {
        let num_vertices = mesh.vertices.len() as u32;
        let num_distance_constraints = mesh.distance_constraints.len() as u32;
        let num_bending_constraints = mesh.bending_constraints.len() as u32;
        let num_sewing_constraints = mesh.sewing_constraints.len() as u32;

        let mut mesh = mesh;
        let res = build_simulation_resources(&context, &mut mesh, workgroup_size);

        let initial_vertices = mesh.vertices.clone();
        let mesh_edges: Vec<[u32; 2]> = mesh.distance_constraints.iter().map(|dc| [dc.v0, dc.v1]).collect();
        let mesh_faces: Vec<[u32; 3]> = mesh.triangles.iter().map(|tri| [tri.v0, tri.v1, tri.v2]).collect();

        // メッシュ特性長 (最小エッジ長と布厚み) の事前算出
        let mut min_edge_len_sq = f32::MAX;
        for dc in &mesh.distance_constraints {
            let p0 = mesh.vertices[dc.v0 as usize].position;
            let p1 = mesh.vertices[dc.v1 as usize].position;
            let dx = p0[0] - p1[0];
            let dy = p0[1] - p1[1];
            let dz = p0[2] - p1[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 > 1e-8 && d2 < min_edge_len_sq {
                min_edge_len_sq = d2;
            }
        }
        let min_edge_len = if min_edge_len_sq < f32::MAX {
            min_edge_len_sq.sqrt()
        } else {
            0.02
        };
        let cloth_thickness = 0.005f32;
        let mesh_char_len = (cloth_thickness * 2.0).min(min_edge_len).max(0.001);
        let mut min_pos = [f32::MAX; 3];
        let mut max_pos = [f32::MIN; 3];
        for v in &mesh.vertices {
            for i in 0..3 {
                min_pos[i] = min_pos[i].min(v.position[i]);
                max_pos[i] = max_pos[i].max(v.position[i]);
            }
        }
        let diag_len = ((max_pos[0] - min_pos[0]).powi(2)
            + (max_pos[1] - min_pos[1]).powi(2)
            + (max_pos[2] - min_pos[2]).powi(2))
        .sqrt();
        let avg_edge_len = if !mesh.distance_constraints.is_empty() {
            let total_len: f32 = mesh.initial_distance_rest_lengths.iter().sum();
            (total_len / mesh.initial_distance_rest_lengths.len() as f32).max(1e-4)
        } else {
            0.02
        };
        let mesh_diameter_hops = ((diag_len / avg_edge_len).ceil() as u32).clamp(10, 60);
        let prev_step_positions: Vec<[f32; 3]> = mesh.vertices.iter().map(|v| v.position).collect();

        let mut init_tension_c = None;
        let mut init_shear_c = None;
        for dc in &mesh.distance_constraints {
            if dc.constraint_type == 1 {
                if init_shear_c.is_none() {
                    init_shear_c = Some(dc.tension_compliance);
                }
            } else if init_tension_c.is_none() {
                init_tension_c = Some((dc.tension_compliance, dc.compression_compliance));
            }
        }
        let (base_tension_compliance, base_compression_compliance) =
            init_tension_c.unwrap_or((1.0 / 500.0, 1.0 / 500.0));
        let base_shear_compliance = init_shear_c.unwrap_or(1.0 / 250.0);
        let edge_stiffness_multipliers = vec![1.0f32; mesh.distance_constraints.len()];
        let initial_sewing_shrink_speed = mesh.sewing_shrink_speed;

        let sim = Self {
            context: Arc::clone(&context),
            num_vertices,
            num_distance_constraints,
            num_bending_constraints,
            num_sewing_constraints,
            dist_color_offsets: mesh.dist_color_offsets,
            dist_color_counts: mesh.dist_color_counts,
            bend_color_offsets: mesh.bend_color_offsets,
            bend_color_counts: mesh.bend_color_counts,
            sew_color_offsets: mesh.sew_color_offsets,
            sew_color_counts: mesh.sew_color_counts,
            initial_vertices,
            distance_constraints: mesh.distance_constraints,
            original_edge_to_constraint: mesh.original_edge_to_constraint,
            initial_distance_rest_lengths: mesh.initial_distance_rest_lengths,
            edge_stiffness_multipliers,
            base_tension_compliance,
            base_compression_compliance,
            base_shear_compliance,
            base_bending_stiffness: mesh.base_bending_stiffness,
            bending_constraints: mesh.bending_constraints,
            sewing_constraints: mesh.sewing_constraints,
            vertex_buffer: res.vertex_buffer,
            dist_buffer: res.dist_buffer,
            bend_buffer: res.bend_buffer,
            sew_buffer: res.sew_buffer,
            params_buffer: res.params_buffer,

            staging_buffer: res.staging_buffer,
            staging_buffers: res.staging_buffers,
            staging_idx: 0,
            async_pending: false,
            async_receiver: None,
            workgroup_size: res.shared.workgroup_size,
            solver_mode,
            accum_buffer: res.accum_buffer,
            distance_atomic_bind_group: res.distance_atomic_bind_group,
            dist_lambda_buffer: res.dist_lambda_buffer,
            bend_lambda_buffer: res.bend_lambda_buffer,
            sew_lambda_buffer: res.sew_lambda_buffer,
            shared: res.shared,
            build_timings: {
                let mut t = Vec::with_capacity(res.build_timings.len() + 1);
                t.push((
                    if res.shared_built_now {
                        "shared_cache_build"
                    } else {
                        "shared_cache_hit"
                    }
                    .to_string(),
                    res.build_timings
                        .iter()
                        .find(|(n, _)| n == "shared_cache_ms")
                        .map(|(_, ms)| *ms)
                        .unwrap_or(0.0),
                ));
                t.extend(res.build_timings.into_iter().filter(|(n, _)| n != "shared_cache_ms"));
                t
            },
            enable_compact_readback: true,
            compact_position_buffer: res.compact_position_buffer,
            compact_staging_buffers: res.compact_staging_buffers,
            adaptive_staging_buffers: res.adaptive_staging_buffers,
            extract_positions_bind_group: res.extract_positions_bind_group,
            buffered_position_buffer: res.buffered_position_buffer,
            buffered_staging_buffer: res.buffered_staging_buffer,
            buffered_frame_count: 0,
            max_buffered_frames: res.max_buffered_frames,
            dynamic_pins: HashMap::new(),
            pin_buffer_capacity: (res.pin_buffer.size() as usize) / std::mem::size_of::<GpuPinConstraint>(),
            pin_buffer: res.pin_buffer,
            pin_params_buffer: res.pin_params_buffer,
            pin_bind_group: res.pin_bind_group,
            colliders: Vec::new(),
            mesh_triangles: Vec::new(),
            collider_buffer: res.collider_buffer,
            mesh_triangles_buffer: res.mesh_triangles_buffer,
            mesh_bounds_buffer: res.mesh_bounds_buffer,
            collider_group_bounds_buffer: res.collider_group_bounds_buffer,
            collider_params_buffer: res.collider_params_buffer,
            collider_bind_group: res.collider_bind_group,
            bone_infos: Vec::new(),
            bone_transforms: Vec::new(),
            enable_bone_sdf: false,
            bone_sdf_texture: res.bone_sdf_texture,
            bone_sdf_texture_view: res.bone_sdf_texture_view,
            bone_sdf_sampler: res.bone_sdf_sampler,
            bone_info_buffer: res.bone_info_buffer,
            bone_transform_buffer: res.bone_transform_buffer,
            enable_dynamic_bone_sdf: false,
            dynamic_sdf_update_interval: 1,
            dynamic_sdf_frame_counter: 0,
            dynamic_sdf_setup: None,
            rest_vertices_buffer: None,
            bone_skin_matrices_buffer: None,
            skinned_positions_buffer: None,
            tri_sources_buffer: None,
            dynamic_bake_triangles_buffer: None,
            dynamic_bake_params_buffer: None,
            dynamic_sdf_output_buffer: None,
            bone_inv_matrices_buffer: None,
            skinning_pipeline: None,
            skinning_bind_group: None,
            prep_triangles_pipeline: None,
            prep_triangles_bind_group: None,
            dynamic_bake_pipeline: None,
            dynamic_bake_bind_group: None,
            active_dirty_bone_indices: None,
            dynamic_sdf_initial_baked: false,
            enable_wrinkle_field: false,
            wrinkle_field_params: WrinkleFieldParams::default(),
            wrinkle_field_params_buffer: None,
            wrinkle_texture: None,
            wrinkle_texture_view: None,
            wrinkle_sampler: None,
            wrinkle_field_bind_group: None,
            wrinkle_texture_dims: None,
            spatial_hash: res.spatial_hash,
            edge_spatial_hash: res.edge_spatial_hash,
            self_collision_bind_group: res.self_collision_bind_group,
            self_collision_ee_bind_group: res.self_collision_ee_bind_group,
            self_collision_params_buffer: res.self_collision_params_buffer,
            self_collision_accum_buffer: res.self_collision_accum_buffer,
            self_collision_apply_bind_group: res.self_collision_apply_bind_group,
            num_edges: res.num_edges,
            edge_buffer: res.edge_buffer,
            normals_buffer: res.normals_buffer,
            local_edge_lengths_buffer: res.local_edge_lengths_buffer,
            adj_offsets_buffer: res.adj_offsets_buffer,
            adj_indices_buffer: res.adj_indices_buffer,
            two_hop_offsets_buffer: res.two_hop_offsets_buffer,
            two_hop_indices_buffer: res.two_hop_indices_buffer,
            two_hop_rest_lengths_buffer: res.two_hop_rest_lengths_buffer,
            island_ids_buffer: res.island_ids_buffer,
            compute_normals_bind_group: res.compute_normals_bind_group,
            predict_bind_group: res.predict_bind_group,
            distance_bind_groups: res.distance_bind_groups,
            bending_bind_groups: res.bending_bind_groups,
            sewing_bind_groups: res.sewing_bind_groups,
            sew_shrink_bind_group: res.sew_shrink_bind_group,
            update_vel_bind_group: res.update_vel_bind_group,

            enable_pair_cache: false,
            pair_cache_max_vt_pairs: (num_vertices * 8).clamp(8192, 262144),
            pair_cache_max_ee_pairs: (num_vertices * 8).clamp(8192, 262144),
            pair_cache_quota_vt: quota_for_budget(
                (num_vertices * 8).clamp(8192, 262144),
                num_vertices,
            ),
            pair_cache_quota_ee: quota_for_budget(
                (num_vertices * 8).clamp(8192, 262144),
                num_vertices,
            ),
            pair_cache_margin_mode: 1,
            pair_cache_safety_margin: 0.005,
            pair_cache_horizon_scale: 1.3,
            pair_cache_max_horizon: 0.02,
            enable_pair_cache_final_fallback: true,
            active_vt_pairs_buffer: res.active_vt_pairs_buffer,
            active_ee_pairs_buffer: res.active_ee_pairs_buffer,
            pair_counters_buffer: res.pair_counters_buffer,
            pair_collect_params_buffer: res.pair_collect_params_buffer,
            pair_solve_params_buffer: res.pair_solve_params_buffer,
            pair_collect_bind_group: res.pair_collect_bind_group,
            pair_solve_vt_bind_group: res.pair_solve_vt_bind_group,
            pair_solve_ee_bind_group: res.pair_solve_ee_bind_group,

            solver_iterations: 2,
            gravity: [0.0, 0.0, -9.81],
            damping: 1.0,
            air_damping: 1.0,
            tension_damping: 0.0,
            compression_damping: 0.0,
            shear_damping: 0.0,
            bending_damping: 0.0,
            enable_self_collision: true,
            self_collision_relief_factor: res.self_collision_relief_factor,
            self_collision_max_displacement_ratio: res.self_collision_max_displacement_ratio,
            self_collision_exclude_neighbors: res.self_collision_exclude_neighbors,
            self_collision_max_iterations: res.self_collision_max_iterations,
            coupled_self_collision_mode: 0,
            coupled_collider: false,
            auto_coupled_on_low_substeps: true,
            post_collision_relaxation_iters: 1,
            self_collision_substep_interval: 1,
            self_collision_ee_substep_interval: 1,
            enable_normal_untangling: res.enable_normal_untangling,
            has_multiple_layers: res.has_multiple_layers,
            enable_edge_collision: false,
            edge_margin_scale: 1.0,
            edge_margin_offset: 0.0,
            enable_collider_cluster_culling: false,
            enable_single_sided_recovery: true,
            collider_sweep_margin_offset: 0.05,
            collider_edge_hash: res.collider_edge_hash,
            edge_collision_params_buffer: res.edge_collision_params_buffer,
            edge_collision_bind_group: res.edge_collision_bind_group,
            sewing_stiffness: 10000.0,
            sewing_shrink_speed: initial_sewing_shrink_speed,
            enable_sewing_lock: true,
            sewing_lock_distance: 0.02,
            areal_density: 0.15,
            coarse_constraint_count: mesh.coarse_constraint_count,
            sewing_priority_enabled: false,
            sewing_priority_threshold: 0.9,
            sewing_priority_merge_dist: 0.005,
            sewing_priority_ramp_frames: 3,
            sewing_priority_max_frames: 600,
            sewing_priority_latched: false,
            sewing_priority_frame: 0,
            sewing_priority_ramp_t: 0.0,
            sewing_priority_ratio: 0.0,
            last_measured_sewing_closure_ratio: None,
            mesh_edges,

            mesh_faces,
            debug_recorder: SimulationDebugRecorder::default(),
            original_inv_masses: mesh.vertices.iter().map(|v| v.inv_mass).collect(),
            profiler: GpuProfiler::new(&context),
            self_collision_algorithm: 0, // デフォルト: DIRECT (0)
            num_virtual_vertices: res.num_virtual_vertices,
            virt_defs_buffer: res.virt_defs_buffer,
            virt_forward_params_buffer: res.virt_forward_params_buffer,
            virt_forward_bind_group: res.virt_forward_bind_group,
            rest_positions_buffer: res.rest_positions_buffer,
            self_collision_vv_params_buffer: res.self_collision_vv_params_buffer,
            self_collision_vv_bind_group: res.self_collision_vv_bind_group,
            is_virtual_sampling_clamped: res.is_virtual_sampling_clamped,

            enable_adaptive_substep: false,
            min_substeps: 4,
            max_substeps: 64,
            base_substeps: 20,
            effective_substeps: 0,
            mesh_char_len,
            mesh_avg_edge_len: avg_edge_len,
            mesh_diameter_hops,
            auto_compensate_iterations: true,
            enable_strain_adaptive: true,
            strain_tolerance: 0.008,
            last_step_max_strain: 0.0,
            effective_solver_iterations: 0,
            cloth_thickness,
            prev_step_positions,
            last_step_max_displacement: 0.0,
            pending_external_displacement: 0.0,
            last_step_effective_displacement: 0.0,
            cached_cpu_positions: Vec::new(),
            cached_positions_frame_seq: 0,
            current_frame_seq: 1,
            adaptive_staging_idx: 0,
            adaptive_status: [None, None],
            default_layer_id: mesh.vertices.first().map(|v| v.layer_id).unwrap_or(0),
            default_thickness: mesh.vertices.first().map(|v| v.thickness).unwrap_or(0.005),
            enable_coarse_constraints: mesh.coarse_constraint_count > 0,
            wrinkle_texture_snapshot: None,
            pending_config_dirty: false,
            pending_pins_dirty: false,
            pending_colliders_dirty: false,
            pending_bone_transforms_dirty: false,
            static_bone_sdf_generation: 0,
            dynamic_bone_sdf_generation: 0,
            wrinkle_texture_generation: 0,
            sync_async_fallback_positions: None,
        };
        // ATOMIC モード指定時は初回から必要なため、ここで先行生成する
        if solver_mode == 1 {
            sim.shared.ensure_atomic();
        }
        sim
    }

    /// 自己衝突アルゴリズムを設定する
    /// - 0: DIRECT (従来のV-T + E-E)
    /// - 1: PAIR_CACHE (I-Cloth 接触候補ペアキャッシュ)
    /// - 2: VERTEX_VERTEX (仮想頂点サンプリング + 純粋球対球V-V)
    pub fn set_self_collision_algorithm(&mut self, algo: u32) {
        self.set_self_collision_algorithm_raw(algo);
        self.pending_config_dirty = true;
    }

    pub(crate) fn set_self_collision_algorithm_raw(&mut self, algo: u32) {
        if algo == 1 {
            self.shared.ensure_pair();
            self.enable_pair_cache = true;
        } else if algo == 2 {
            self.shared.ensure_virtual_forward();
            self.shared.ensure_self_collision_vv();
            self.enable_pair_cache = false;
        } else {
            self.enable_pair_cache = false;
        }
        self.self_collision_algorithm = algo;
    }

    /// 仮想頂点サンプリングが安全上限（キャップ）で制限されたかを返す
    pub fn is_virtual_sampling_clamped(&self) -> bool {
        self.is_virtual_sampling_clamped
    }

    /// 適応サブステップ設定を更新する
    pub fn set_adaptive_substep_options(
        &mut self,
        enabled: bool,
        min_substeps: u32,
        max_substeps: u32,
    ) {
        self.set_adaptive_substep_options_raw(enabled, min_substeps, max_substeps);
        self.pending_config_dirty = true;
    }

    pub(crate) fn set_adaptive_substep_options_raw(
        &mut self,
        enabled: bool,
        min_substeps: u32,
        max_substeps: u32,
    ) {
        let min_s = min_substeps.max(1);
        let max_s = max_substeps.max(min_s);
        let was_enabled = self.enable_adaptive_substep;
        self.enable_adaptive_substep = enabled;
        self.min_substeps = min_s;
        self.max_substeps = max_s;
        // 既に適応モードが有効なまま設定を再適用した際はヒステリシス履歴を保持して範囲クランプのみ行い、
        // 無効化時または無効→有効への初回切替時のみ履歴および保留中の外部変位をリセットする。
        if !enabled || !was_enabled {
            self.effective_substeps = 0;
            self.pending_external_displacement = 0.0;
        } else if self.effective_substeps > 0 {
            self.effective_substeps = self.effective_substeps.clamp(min_s, max_s);
        }
    }

    /// 直近の物理ステップで使用された実効サブステップ数を取得する
    pub fn effective_substeps(&self) -> u32 {
        self.effective_substeps
    }

    /// 直近の物理ステップで使用された実効イテレーション数を取得する
    pub fn effective_solver_iterations(&self) -> u32 {
        if self.effective_solver_iterations > 0 {
            self.effective_solver_iterations
        } else {
            self.solver_iterations
        }
    }

    /// 低サブステップ時のイテレーション自動補償 (Auto Compensate Iterations) を設定する
    pub fn set_auto_compensate_iterations(&mut self, enabled: bool) {
        self.set_auto_compensate_iterations_raw(enabled);
        self.pending_config_dirty = true;
    }

    pub(crate) fn set_auto_compensate_iterations_raw(&mut self, enabled: bool) {
        self.auto_compensate_iterations = enabled;
    }

    /// 直近フレームで観測された最大引張歪み率 (Strain) を取得する
    pub fn last_step_max_strain(&self) -> f32 {
        self.last_step_max_strain
    }

    /// メッシュの平均エッジ長を取得する
    pub fn mesh_avg_edge_len(&self) -> f32 {
        self.mesh_avg_edge_len
    }

    /// 歪み駆動型の適応制御オプションを設定する
    pub fn set_strain_adaptive_options(&mut self, enabled: bool, tolerance: f32) {
        self.set_strain_adaptive_options_raw(enabled, tolerance);
        self.pending_config_dirty = true;
    }

    pub(crate) fn set_strain_adaptive_options_raw(&mut self, enabled: bool, tolerance: f32) {
        self.enable_strain_adaptive = enabled;
        self.strain_tolerance = tolerance.clamp(0.0001, 0.1);
    }

    /// 布の厚みを設定し、CFL特性長を再計算する
    pub fn set_thickness(&mut self, thickness: f32) {
        let _ = self.execute(crate::replay_types::SimCommand::SetThickness { thickness });
    }

    pub(crate) fn set_thickness_raw(&mut self, thickness: f32) {
        self.cloth_thickness = thickness.max(0.0001);
        self.mesh_char_len = (self.cloth_thickness * 2.0).min(self.mesh_char_len.max(0.001)).max(0.001);
    }

    /// マウスドラッグやコライダー移動など外部から生じた変位量を通知する (次ステップのCFL計算に加算)
    pub fn note_external_displacement(&mut self, disp: f32) {
        if disp > self.pending_external_displacement {
            let _ = self.execute(crate::replay_types::SimCommand::NoteExternalDisplacement { disp });
        }
    }

    pub(crate) fn note_external_displacement_raw(&mut self, disp: f32) {
        if disp > self.pending_external_displacement {
            self.pending_external_displacement = disp;
        }
    }

    /// 現在の自己衝突アルゴリズムを取得する
    pub fn get_self_collision_algorithm(&self) -> u32 {
        self.self_collision_algorithm
    }

    /// 接触候補ペアキャッシュ (Active Pair Caching) の有効/無効を切り替える
    pub fn set_pair_cache_enabled(&mut self, enabled: bool) {
        self.set_enable_pair_cache(enabled);
    }

    /// 接触候補ペアキャッシュ (Active Pair Caching) の有効/無効を設定する。
    /// 初回有効化時は共有パイプラインの遅延生成のため約 1 秒のヒッチが発生する。
    pub fn set_enable_pair_cache(&mut self, enable: bool) {
        self.set_enable_pair_cache_raw(enable);
        self.pending_config_dirty = true;
    }

    pub(crate) fn set_enable_pair_cache_raw(&mut self, enable: bool) {
        if enable {
            self.shared.ensure_pair();
        }
        self.enable_pair_cache = enable;
    }

    /// 生成時のビルド計測 (名前, ミリ秒) を返す (起動時間の診断用)。
    /// 先頭エントリは共有キャッシュのヒット/ビルド結果を示す。
    pub fn build_timings(&self) -> &[(String, f32)] {
        &self.build_timings
    }

    /// 接触候補ペアキャッシュの有効/無効を取得する
    pub fn enable_pair_cache(&self) -> bool {
        self.enable_pair_cache
    }

    /// ペアキャッシュ詳細オプションを設定する (後方互換: 既存のsetterはそのまま動作)
    /// margin_mode: 0=Fixed(従来動作), 1=AutoVelocity(速度スイープ自動拡張, 推奨)
    #[allow(clippy::too_many_arguments)]
    pub fn set_pair_cache_options(
        &mut self,
        max_vt_pairs: u32,
        max_ee_pairs: u32,
        margin_mode: u32,
        safety_margin: f32,
        horizon_scale: f32,
        max_horizon: f32,
    ) {
        self.set_pair_cache_options_raw(
            max_vt_pairs,
            max_ee_pairs,
            margin_mode,
            safety_margin,
            horizon_scale,
            max_horizon,
        );
        self.pending_config_dirty = true;
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn set_pair_cache_options_raw(
        &mut self,
        max_vt_pairs: u32,
        max_ee_pairs: u32,
        margin_mode: u32,
        safety_margin: f32,
        horizon_scale: f32,
        max_horizon: f32,
    ) {
        // 上限262144でクランプ (頂点数連動の割合制を大規模メッシュまで維持)
        self.pair_cache_max_vt_pairs = max_vt_pairs.clamp(64, 262144);
        self.pair_cache_max_ee_pairs = max_ee_pairs.clamp(64, 262144);
        // 総予算から頂点あたり枠を導出 (頂点メジャー固定スロット配置)
        self.pair_cache_quota_vt =
            quota_for_budget(self.pair_cache_max_vt_pairs, self.num_vertices);
        self.pair_cache_quota_ee =
            quota_for_budget(self.pair_cache_max_ee_pairs, self.num_vertices);
        self.pair_cache_margin_mode = if margin_mode == 0 { 0 } else { 1 };
        self.pair_cache_safety_margin = safety_margin.clamp(0.0, 0.05);
        self.pair_cache_horizon_scale = horizon_scale.clamp(0.0, 4.0);
        self.pair_cache_max_horizon = max_horizon.clamp(0.0, 0.1);
        self.write_pair_collect_params(1.0 / 60.0);
        self.write_pair_solve_params();
    }

    /// 最終サブステップ直進フォールバックの有効/無効を設定する
    pub fn set_enable_pair_cache_final_fallback(&mut self, enable: bool) {
        self.set_enable_pair_cache_final_fallback_raw(enable);
        self.pending_config_dirty = true;
    }

    pub(crate) fn set_enable_pair_cache_final_fallback_raw(&mut self, enable: bool) {
        self.enable_pair_cache_final_fallback = enable;
    }

    /// 最終サブステップ直進フォールバック設定を取得する
    pub fn enable_pair_cache_final_fallback(&self) -> bool {
        self.enable_pair_cache_final_fallback
    }

    /// ペア収集パラメータバッファを現在の論理設定で書き込む
    pub(crate) fn write_pair_collect_params(&self, dt_frame: f32) {
        let collect_params = crate::mesh::PairCollectParams {
            cell_size: self.spatial_hash.cell_size,
            table_size: self.spatial_hash.table_size,
            num_vertices: self.num_vertices,
            max_vt_pairs: self.pair_cache_max_vt_pairs,
            max_ee_pairs: self.pair_cache_max_ee_pairs,
            safety_margin: self.pair_cache_safety_margin,
            exclude_neighbors: if self.self_collision_exclude_neighbors { 1 } else { 0 },
            margin_mode: self.pair_cache_margin_mode,
            dt_frame,
            velocity_horizon_scale: self.pair_cache_horizon_scale,
            max_horizon: self.pair_cache_max_horizon,
            quota_vt: self.pair_cache_quota_vt.clamp(1, PAIR_QUOTA_MAX),
            quota_ee: self.pair_cache_quota_ee.clamp(1, PAIR_QUOTA_MAX),
        };
        self.context.queue.write_buffer(
            &self.pair_collect_params_buffer,
            0,
            bytemuck::bytes_of(&collect_params),
        );
    }

    /// Untangling の実効フラグ。単一レイヤーでは条件 (layer_i > layer_j) が
    /// 成立し得ないため、ユーザー設定がONでもシェーダー分岐・法線パスを省略する。
    /// 法線バッファの読み手は Untangling 分岐のみであり、結果は同一になる。
    pub fn effective_normal_untangling(&self) -> bool {
        self.enable_normal_untangling && self.has_multiple_layers
    }

    /// ペア解決パラメータバッファを現在の論理設定で書き込む。
    /// max_* には予算ではなくスロット数 (N*quota) を格納し、
    /// 解決シェーダーの範囲ガードと頂点メジャー配置の除数に用いる。
    pub(crate) fn write_pair_solve_params(&self) {
        let solve_params = crate::mesh::PairSolveParams {
            num_vertices: self.num_vertices,
            max_vt_pairs: self.num_vertices * self.pair_cache_quota_vt.clamp(1, PAIR_QUOTA_MAX),
            max_ee_pairs: self.num_vertices * self.pair_cache_quota_ee.clamp(1, PAIR_QUOTA_MAX),
            enable_normal_untangling: if self.effective_normal_untangling() { 1 } else { 0 },
        };
        self.context.queue.write_buffer(
            &self.pair_solve_params_buffer,
            0,
            bytemuck::bytes_of(&solve_params),
        );
    }

    /// GPU頂点バッファへの参照を取得する（レンダーパイプラインへのバインド用）
    pub fn vertex_buffer(&self) -> &wgpu::Buffer {
        &self.vertex_buffer
    }

    /// GPU法線バッファへの参照を取得する
    pub fn normals_buffer(&self) -> &wgpu::Buffer {
        &self.normals_buffer
    }

    /// 自己衝突および貫通解消オプションを設定する
    pub fn set_self_collision_options(
        &mut self,
        relief_factor: f32,
        max_displacement_ratio: f32,
        exclude_neighbors: bool,
        enable_normal_untangling: bool,
        max_iterations: u32,
    ) {
        self.set_self_collision_options_raw(
            relief_factor,
            max_displacement_ratio,
            exclude_neighbors,
            enable_normal_untangling,
            max_iterations,
        );
        self.pending_config_dirty = true;
    }

    pub(crate) fn set_self_collision_options_raw(
        &mut self,
        relief_factor: f32,
        max_displacement_ratio: f32,
        exclude_neighbors: bool,
        enable_normal_untangling: bool,
        max_iterations: u32,
    ) {
        self.self_collision_relief_factor = relief_factor;
        self.self_collision_max_displacement_ratio = max_displacement_ratio;
        self.self_collision_exclude_neighbors = exclude_neighbors;
        self.enable_normal_untangling = enable_normal_untangling;
        self.self_collision_max_iterations = max_iterations;

        let params = SelfCollisionParams {
            cell_size: self.spatial_hash.cell_size,
            table_size: self.spatial_hash.table_size,
            num_vertices: self.num_vertices,
            num_edges: self.num_edges,
            relief_factor,
            max_displacement_ratio,
            enable_relief: if relief_factor < 0.999 { 1 } else { 0 },
            enable_normal_untangling: if self.effective_normal_untangling() { 1 } else { 0 },
            exclude_neighbors: if exclude_neighbors { 1 } else { 0 },
            max_search_iterations: max_iterations,
            enable_ee: 1,
            _pad3: 0,
        };

        self.context.queue.write_buffer(
            &self.self_collision_params_buffer,
            0,
            bytemuck::bytes_of(&params),
        );

        let collect_params = crate::mesh::PairCollectParams {
            cell_size: self.spatial_hash.cell_size,
            table_size: self.spatial_hash.table_size,
            num_vertices: self.num_vertices,
            max_vt_pairs: self.pair_cache_max_vt_pairs,
            max_ee_pairs: self.pair_cache_max_ee_pairs,
            safety_margin: self.pair_cache_safety_margin,
            exclude_neighbors: if exclude_neighbors { 1 } else { 0 },
            margin_mode: self.pair_cache_margin_mode,
            dt_frame: 1.0 / 60.0,
            velocity_horizon_scale: self.pair_cache_horizon_scale,
            max_horizon: self.pair_cache_max_horizon,
            quota_vt: self.pair_cache_quota_vt.clamp(1, PAIR_QUOTA_MAX),
            quota_ee: self.pair_cache_quota_ee.clamp(1, PAIR_QUOTA_MAX),
        };
        self.context.queue.write_buffer(
            &self.pair_collect_params_buffer,
            0,
            bytemuck::bytes_of(&collect_params),
        );

        let solve_params = crate::mesh::PairSolveParams {
            num_vertices: self.num_vertices,
            max_vt_pairs: self.num_vertices * self.pair_cache_quota_vt.clamp(1, PAIR_QUOTA_MAX),
            max_ee_pairs: self.num_vertices * self.pair_cache_quota_ee.clamp(1, PAIR_QUOTA_MAX),
            enable_normal_untangling: if self.effective_normal_untangling() { 1 } else { 0 },
        };
        self.context.queue.write_buffer(
            &self.pair_solve_params_buffer,
            0,
            bytemuck::bytes_of(&solve_params),
        );

        let sc_vv_params = crate::virtual_mesh::SelfCollisionVvParams {
            cell_size: self.spatial_hash.cell_size,
            table_size: self.spatial_hash.table_size,
            num_real_vertices: self.num_vertices,
            num_total_particles: self.num_vertices + self.num_virtual_vertices,
            relief_factor,
            max_displacement_ratio,
            _pad0: 0,
            _pad1: 0,
        };
        self.context.queue.write_buffer(
            &self.self_collision_vv_params_buffer,
            0,
            bytemuck::bytes_of(&sc_vv_params),
        );
    }


    /// エッジ詳細接触マージン倍率を設定する (1.0 = 標準, 1.2〜1.5 = 安全マージン付き)
    pub fn set_edge_margin_scale(&mut self, scale: f32) {
        self.set_edge_margin_scale_raw(scale);
        self.pending_config_dirty = true;
    }

    pub(crate) fn set_edge_margin_scale_raw(&mut self, scale: f32) {
        self.edge_margin_scale = scale.max(1.0);
        self.update_edge_collision_params();
    }

    /// エッジ詳細接触マージン固定加算値を設定する (m単位, 0.0 = 加算なし, 0.005 = 5mm安全クリアランス)
    pub fn set_edge_margin_offset(&mut self, offset: f32) {
        self.set_edge_margin_offset_raw(offset);
        self.pending_config_dirty = true;
    }

    pub(crate) fn set_edge_margin_offset_raw(&mut self, offset: f32) {
        self.edge_margin_offset = offset.max(0.0);
        self.update_edge_collision_params();
    }

    /// エッジ詳細接触判定の有効/無効を設定する。
    /// 初回有効化時は共有パイプラインの遅延生成のため約 0.3 秒のヒッチが発生する。
    pub fn set_enable_edge_collision(&mut self, enable: bool) {
        self.set_enable_edge_collision_raw(enable);
        self.pending_config_dirty = true;
    }

    pub(crate) fn set_enable_edge_collision_raw(&mut self, enable: bool) {
        if enable {
            self.shared.ensure_edge();
        }
        self.enable_edge_collision = enable;
    }

    /// 自己衝突・レイヤー衝突処理の有効/無効を設定する。
    /// 初回有効化時は共有パイプラインの遅延生成のため約 2 秒のヒッチが発生する。
    pub fn set_enable_self_collision(&mut self, enable: bool) {
        self.set_enable_self_collision_raw(enable);
        self.pending_config_dirty = true;
    }

    pub(crate) fn set_enable_self_collision_raw(&mut self, enable: bool) {
        if enable {
            self.shared.ensure_self_collision();
            self.shared.ensure_hash();
        }
        self.enable_self_collision = enable;
    }

    /// 診断用のGPU時刻計測の有効/無効を設定する。非対応環境では偽を返す。
    pub fn set_profiling_enabled(&mut self, enable: bool) -> bool {
        self.profiler.set_enabled(enable)
    }

    /// 直近の完成フレームの (パス名, ミリ秒) を回収する。非同期回収のため最大数フレーム遅延する。
    pub fn take_profile(&self) -> Vec<(String, f32)> {
        self.profiler.take_ms()
    }

    /// 直近の完成フレームを chrometrace JSON へ保存する。未完成時は前回値で保存する。
    pub fn save_profile_trace(&self, path: &std::path::Path) -> std::io::Result<()> {
        self.profiler.save_chrometrace(path)
    }

    /// Coupled自己衝突モードと緩和イテレーション数を設定する
    /// mode: 0: 外側のみ, 1: 外側+Post-Relaxation, 2: 反復内のみ, 3: 反復内+Post-Relaxation
    /// relaxation_iters: Post-Relaxation時の距離拘束反復回数
    pub fn set_coupled_self_collision_options(&mut self, mode: u32, relaxation_iters: u32) {
        self.set_coupled_self_collision_options_raw(mode, relaxation_iters);
        self.pending_config_dirty = true;
    }

    pub(crate) fn set_coupled_self_collision_options_raw(&mut self, mode: u32, relaxation_iters: u32) {
        self.coupled_self_collision_mode = mode;
        self.post_collision_relaxation_iters = relaxation_iters;
    }

    /// コライダー衝突拘束を反復ループ内で同調解決するか（Coupled XPBD）、反復外で1回解決するかを設定する
    pub fn set_coupled_collider(&mut self, enabled: bool) {
        self.set_coupled_collider_raw(enabled);
        self.pending_config_dirty = true;
    }

    pub(crate) fn set_coupled_collider_raw(&mut self, enabled: bool) {
        self.coupled_collider = enabled;
    }

    /// 低サブステップ・侵入リスク時にコライダー衝突を自動で Coupled 解決に強制切り替えするかを設定する
    pub fn set_auto_coupled_on_low_substeps(&mut self, enabled: bool) {
        self.set_auto_coupled_on_low_substeps_raw(enabled);
        self.pending_config_dirty = true;
    }

    pub(crate) fn set_auto_coupled_on_low_substeps_raw(&mut self, enabled: bool) {
        self.auto_coupled_on_low_substeps = enabled;
    }

    /// 自己衝突判定を実行するサブステップ間隔を設定する (1: 毎サブステップ, 2: 2サブステップ毎)
    pub fn set_self_collision_substep_interval(&mut self, interval: u32) {
        self.set_self_collision_substep_interval_raw(interval);
        self.pending_config_dirty = true;
    }

    pub(crate) fn set_self_collision_substep_interval_raw(&mut self, interval: u32) {
        self.self_collision_substep_interval = interval.max(1);
    }

    /// 自己衝突判定を実行するサブステップ間隔を取得する
    pub fn self_collision_substep_interval(&self) -> u32 {
        self.self_collision_substep_interval
    }

    /// エッジ対エッジ自己衝突判定を実行するサブステップ間隔を設定する (0: 無効, 1: 毎サブステップ, 2: 2サブステップ毎)
    pub fn set_self_collision_ee_substep_interval(&mut self, interval: u32) {
        self.set_self_collision_ee_substep_interval_raw(interval);
        self.pending_config_dirty = true;
    }

    pub(crate) fn set_self_collision_ee_substep_interval_raw(&mut self, interval: u32) {
        self.self_collision_ee_substep_interval = interval;
    }

    /// エッジ対エッジ自己衝突判定を実行するサブステップ間隔を取得する
    pub fn self_collision_ee_substep_interval(&self) -> u32 {
        self.self_collision_ee_substep_interval
    }

    /// 拘束解決の反復回数を設定する (1 サブステップあたり)
    pub fn set_solver_iterations(&mut self, iterations: u32) {
        self.set_solver_iterations_raw(iterations);
        self.pending_config_dirty = true;
    }

    pub(crate) fn set_solver_iterations_raw(&mut self, iterations: u32) {
        self.solver_iterations = iterations.max(1);
    }

    /// 重力ベクトルを設定する
    pub fn set_gravity(&mut self, gx: f32, gy: f32, gz: f32) {
        self.set_gravity_raw(gx, gy, gz);
        self.pending_config_dirty = true;
    }

    pub(crate) fn set_gravity_raw(&mut self, gx: f32, gy: f32, gz: f32) {
        self.gravity = [gx, gy, gz];
    }

    /// 剛性パラメータ（伸縮剛性・曲げ剛性）を動的に更新する (後方互換用)
    pub fn set_stiffness(&mut self, stretch_stiffness: f32, bending_stiffness: f32) {
        self.set_stiffness_all(stretch_stiffness, stretch_stiffness, stretch_stiffness * 0.5, bending_stiffness);
    }

    /// 剛性4種（引張・圧縮・せん断・曲げ）を動的に更新する
    pub fn set_stiffness_all(
        &mut self,
        tension_stiffness: f32,
        compression_stiffness: f32,
        shear_stiffness: f32,
        bending_stiffness: f32,
    ) {
        self.set_stiffness_all_raw(
            tension_stiffness,
            compression_stiffness,
            shear_stiffness,
            bending_stiffness,
        );
        self.pending_config_dirty = true;
    }

    pub(crate) fn set_stiffness_all_raw(
        &mut self,
        tension_stiffness: f32,
        compression_stiffness: f32,
        shear_stiffness: f32,
        bending_stiffness: f32,
    ) {
        let tension_comp = if tension_stiffness >= 5000.0 {
            0.0
        } else if tension_stiffness > 0.0 {
            1.0 / tension_stiffness
        } else {
            1e10
        };

        let compression_comp = if compression_stiffness >= 5000.0 {
            0.0
        } else if compression_stiffness > 0.0 {
            1.0 / compression_stiffness
        } else {
            1e10
        };

        let shear_comp = if shear_stiffness >= 5000.0 {
            0.0
        } else if shear_stiffness > 0.0 {
            1.0 / shear_stiffness
        } else {
            1e10
        };

        self.base_tension_compliance = tension_comp;
        self.base_compression_compliance = compression_comp;
        self.base_shear_compliance = shear_comp;
        self.base_bending_stiffness = if bending_stiffness > 0.0 {
            bending_stiffness
        } else {
            0.0
        };
        self.apply_distance_compliances();

        let bend_comp = if bending_stiffness > 0.0 {
            1.0 / bending_stiffness
        } else {
            1e10
        };
        for c in &mut self.bending_constraints {
            c.compliance = if c._pad[0] > 1.5 {
                // 1Dストランド曲げ拘束は柔軟倍率を保護する
                (bend_comp * 10.0).max(0.5)
            } else {
                bend_comp
            };
        }
        if !self.bending_constraints.is_empty() {
            self.context.queue.write_buffer(
                &self.bend_buffer,
                0,
                bytemuck::cast_slice(&self.bending_constraints),
            );
        }
    }

    /// ベースコンプライアンスに対して無効値 (1e9 以上) および剛性無限大 (0.0 以下) を保持したまま倍率除算する
    #[inline]
    pub(crate) fn scale_compliance(base: f32, mult: f32) -> f32 {
        if base >= 1e9 {
            base
        } else if base <= 0.0 {
            0.0
        } else {
            base / mult
        }
    }

    /// ベースコンプライアンスとエッジ個別剛性倍率 (stiffness_multiplier) を合成してGPUバッファを更新する
    pub(crate) fn apply_distance_compliances(&mut self) {
        let tension_comp = self.base_tension_compliance;
        let compression_comp = self.base_compression_compliance;
        let shear_comp = self.base_shear_compliance;

        for (idx, c) in self.distance_constraints.iter_mut().enumerate() {
            let mult = self
                .edge_stiffness_multipliers
                .get(idx)
                .copied()
                .unwrap_or(1.0)
                .max(1e-3);
            if c.constraint_type == 1 {
                c.tension_compliance = Self::scale_compliance(shear_comp, mult);
                c.compression_compliance = Self::scale_compliance(shear_comp, mult);
            } else {
                // やんわり収縮(mult < 1.0)では圧縮剛性も下げて座屈を抑え、
                // 強いゴム(mult > 1.0)では引張のみ強化して圧縮硬直を防ぐ
                c.tension_compliance = Self::scale_compliance(tension_comp, mult);
                c.compression_compliance = Self::scale_compliance(compression_comp, mult.min(1.0));
            }
        }
        if !self.distance_constraints.is_empty() {
            self.context.queue.write_buffer(
                &self.dist_buffer,
                0,
                bytemuck::cast_slice(&self.distance_constraints),
            );
        }
    }

    pub fn set_sewing_stiffness(&mut self, stiffness: f32) {
        self.set_sewing_stiffness_raw(stiffness);
        self.pending_config_dirty = true;
    }

    pub(crate) fn set_sewing_stiffness_raw(&mut self, stiffness: f32) {
        self.sewing_stiffness = stiffness.max(1.0);
    }

    /// 縫合の収縮速度 (m/s) を動的に更新し、進行中の自然長を維持したまま GPU バッファへ反映する
    pub fn set_sewing_shrink_speed(&mut self, speed: f32) {
        self.set_sewing_shrink_speed_raw(speed);
        self.pending_config_dirty = true;
    }

    pub(crate) fn set_sewing_shrink_speed_raw(&mut self, speed: f32) {
        let clamped = if speed.is_finite() { speed.max(0.0) } else { 1.0 };
        let changed = (self.sewing_shrink_speed - clamped).abs() > 1e-7;
        self.sewing_shrink_speed = clamped;
        if !changed || self.sewing_constraints.is_empty() {
            return;
        }
        let current_rests = self.read_sewing_current_rest_lengths();
        for (i, c) in self.sewing_constraints.iter_mut().enumerate() {
            if let Some(&cur_len) = current_rests.get(i) {
                if cur_len.is_finite() && cur_len >= 0.0 {
                    c.current_rest_len = cur_len;
                }
            }
            c.shrink_speed = clamped;
        }
        self.context.queue.write_buffer(
            &self.sew_buffer,
            0,
            bytemuck::cast_slice(&self.sewing_constraints),
        );
    }

    /// 布の面密度 (kg/m2) を設定する。記録・署名用の値であり、
    /// GPUバッファの書き換えは行わない (質量は頂点逆質量バッファで確定済み)。
    pub fn set_areal_density(&mut self, density: f32) {
        self.set_areal_density_raw(density);
        self.pending_config_dirty = true;
    }

    pub(crate) fn set_areal_density_raw(&mut self, density: f32) {
        if density.is_finite() {
            self.areal_density = density.clamp(0.0, 100.0);
        }
    }

    /// 縫合完了時の密着ロック有効/無効を設定する
    pub fn set_enable_sewing_lock(&mut self, enabled: bool) {
        self.set_enable_sewing_lock_raw(enabled);
        self.pending_config_dirty = true;
    }

    pub(crate) fn set_enable_sewing_lock_raw(&mut self, enabled: bool) {
        self.enable_sewing_lock = enabled;
    }

    /// 縫合の密着・吸着判定距離 (m) を設定する
    pub fn set_sewing_lock_distance(&mut self, dist: f32) {
        self.set_sewing_lock_distance_raw(dist);
        self.pending_config_dirty = true;
    }

    pub(crate) fn set_sewing_lock_distance_raw(&mut self, dist: f32) {
        self.sewing_lock_distance = dist.max(0.0);
    }

    /// 縫合優先モードのオプションを設定する (工程フェーズ制御)。
    /// threshold: 結合とみなすペア割合 (0.0〜1.0)。merge_dist: 結合判定距離 (m)。
    /// ramp_frames: 重力復帰にかけるフレーム数。max_frames: 強制復帰までの上限 (0=無効)。
    /// 設定変更時はラッチ状態をリセットし、次フレームから再評価する。
    #[allow(clippy::too_many_arguments)]
    pub fn set_sewing_priority_options(
        &mut self,
        enabled: bool,
        threshold: f32,
        merge_dist: f32,
        ramp_frames: u32,
        max_frames: u32,
    ) {
        self.set_sewing_priority_options_raw(enabled, threshold, merge_dist, ramp_frames, max_frames);
        self.pending_config_dirty = true;
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn set_sewing_priority_options_raw(
        &mut self,
        enabled: bool,
        threshold: f32,
        merge_dist: f32,
        ramp_frames: u32,
        max_frames: u32,
    ) {
        let threshold = threshold.clamp(0.0, 1.0);
        let merge_dist = merge_dist.clamp(0.0005, 0.1);
        let ramp_frames = ramp_frames.min(120);
        let max_frames = max_frames.min(100000);
        // 毎フレームの同期転送でラッチが消えないよう、変更時のみリセットする。
        if self.sewing_priority_enabled == enabled
            && self.sewing_priority_threshold == threshold
            && self.sewing_priority_merge_dist == merge_dist
            && self.sewing_priority_ramp_frames == ramp_frames
            && self.sewing_priority_max_frames == max_frames
        {
            return;
        }
        self.sewing_priority_enabled = enabled;
        self.sewing_priority_threshold = threshold;
        self.sewing_priority_merge_dist = merge_dist;
        self.sewing_priority_ramp_frames = ramp_frames;
        self.sewing_priority_max_frames = max_frames;
        self.sewing_priority_latched = false;
        self.sewing_priority_frame = 0;
        self.sewing_priority_ramp_t = 0.0;
        self.sewing_priority_ratio = 0.0;
        self.last_measured_sewing_closure_ratio = None;
    }

    /// 縫合優先モードのラッチ内部状態を取得する (記録・再現用)。
    /// 戻り値: (ラッチ済みか, 経過フレーム数, ランプ進行度, 結合率)
    pub fn sewing_priority_state(&self) -> (bool, u32, f32, f32) {
        (
            self.sewing_priority_latched,
            self.sewing_priority_frame,
            self.sewing_priority_ramp_t,
            self.sewing_priority_ratio,
        )
    }

    /// 縫合優先モードのラッチ内部状態を復元する (記録・再現用)。
    /// GPUバッファに触れないため安全。無効な値はクランプされる。
    pub fn set_sewing_priority_state(
        &mut self,
        latched: bool,
        frame: u32,
        ramp_t: f32,
        ratio: f32,
    ) {
        let _ = self.execute(crate::replay_types::SimCommand::SetSewingPriorityState {
            latched,
            frame,
            ramp_t,
            ratio,
        });
    }

    pub(crate) fn set_sewing_priority_state_raw(
        &mut self,
        latched: bool,
        frame: u32,
        ramp_t: f32,
        ratio: f32,
    ) {
        self.sewing_priority_latched = latched;
        self.sewing_priority_frame = frame;
        self.sewing_priority_ramp_t = ramp_t.clamp(0.0, 1.0);
        self.sewing_priority_ratio = ratio.clamp(0.0, 1.0);
    }

    /// ホスト側で既知の頂点座標から縫合結合率を測定し、ラッチ・ランプ状態を更新する。
    /// 戻り値: (結合率 0.0〜1.0, 実効重力スケール 0.0〜1.0, ラッチ済みか)。
    /// GPUリードバックは行わない。呼び出し側は step 前に直近座標で呼ぶこと。
    pub fn update_sewing_priority_from_positions(
        &mut self,
        positions: &[[f32; 3]],
    ) -> (f32, f32, bool) {
        if !self.sewing_priority_enabled || self.sewing_constraints.is_empty() {
            return (1.0, 1.0, true);
        }
        self.flush_pending_inputs();
        let ratio = Self::compute_sewing_closure_ratio(
            positions,
            &self.sewing_constraints,
            self.sewing_priority_merge_dist,
        );
        self.sewing_priority_ratio = ratio;
        self.last_measured_sewing_closure_ratio = Some(ratio);
        self.sewing_priority_frame = self.sewing_priority_frame.saturating_add(1);

        // 片道ラッチ: 閾値到達または上限フレーム超過で確定し、二度と戻さない (振動防止)。
        if !self.sewing_priority_latched
            && (ratio >= self.sewing_priority_threshold
                || (self.sewing_priority_max_frames > 0
                    && self.sewing_priority_frame >= self.sewing_priority_max_frames))
        {
            self.sewing_priority_latched = true;
        }

        if self.sewing_priority_latched && self.sewing_priority_ramp_frames > 0 {
            let step = 1.0 / (self.sewing_priority_ramp_frames as f32);
            self.sewing_priority_ramp_t = (self.sewing_priority_ramp_t + step).min(1.0);
        } else if self.sewing_priority_latched {
            self.sewing_priority_ramp_t = 1.0;
        } else {
            self.sewing_priority_ramp_t = 0.0;
        }
        if self.debug_recorder.is_recording() {
            self.debug_recorder.push_command(
                crate::replay_types::SimCommand::SetSewingPriorityState {
                    latched: self.sewing_priority_latched,
                    frame: self.sewing_priority_frame,
                    ramp_t: self.sewing_priority_ramp_t,
                    ratio: self.sewing_priority_ratio,
                },
            );
        }
        (ratio, self.sewing_priority_scale(), self.sewing_priority_latched)
    }

    /// 現在の実効重力スケール (0.0〜1.0) を返す。無効時・縫合なし・ラッチ完了後は 1.0。
    pub fn sewing_priority_scale(&self) -> f32 {
        if !self.sewing_priority_enabled || self.sewing_constraints.is_empty() {
            return 1.0;
        }
        if !self.sewing_priority_latched {
            return 0.0;
        }
        // ランプ完了までは 0→1 へ単調増加 (スナップ防止)。ramp_frames=0 は即時復帰。
        if self.sewing_priority_ramp_frames == 0 {
            return 1.0;
        }
        smoothstep01(self.sewing_priority_ramp_t)
    }

    /// 縫合優先モードの有効状態に関わらず現在座標から縫合結合率を測定してキャッシュする
    pub fn measure_sewing_closure_ratio(
        &mut self,
        positions: &[[f32; 3]],
        merge_dist: Option<f32>,
    ) -> f32 {
        if self.sewing_constraints.is_empty() {
            self.last_measured_sewing_closure_ratio = Some(1.0);
            return 1.0;
        }
        let dist = merge_dist
            .unwrap_or_else(|| {
                if self.sewing_priority_enabled {
                    self.sewing_priority_merge_dist
                } else {
                    self.sewing_lock_distance.max(0.015)
                }
            })
            .max(1e-4);
        let ratio = Self::compute_sewing_closure_ratio(positions, &self.sewing_constraints, dist);
        self.last_measured_sewing_closure_ratio = Some(ratio);
        ratio
    }

    /// 最後に測定された縫合結合率キャッシュを返す。
    pub fn sewing_closure_ratio(&self) -> f32 {
        if self.sewing_constraints.is_empty() {
            return 1.0;
        }
        if self.sewing_priority_enabled {
            return self.sewing_priority_ratio;
        }
        self.last_measured_sewing_closure_ratio.unwrap_or(1.0)
    }

    /// 縫合優先モードにより現在重力が抑制されているか (ラッチ前) を返す。
    pub fn is_sewing_priority_active(&self) -> bool {
        self.sewing_priority_enabled
            && !self.sewing_constraints.is_empty()
            && !self.sewing_priority_latched
    }

    /// 位置配列から縫合ペアの結合率を計算する純粋関数 (GPU不要・単体試験可能)。
    pub(crate) fn compute_sewing_closure_ratio(
        positions: &[[f32; 3]],
        sewing_constraints: &[crate::mesh::GpuSewingConstraint],
        merge_dist: f32,
    ) -> f32 {
        if sewing_constraints.is_empty() {
            return 1.0;
        }
        let merge_sq = merge_dist * merge_dist;
        let mut closed = 0usize;
        let mut total = 0usize;
        for sc in sewing_constraints {
            let a = sc.v0 as usize;
            let b = sc.v1 as usize;
            if a >= positions.len() || b >= positions.len() {
                continue;
            }
            total += 1;
            let pa = positions[a];
            let pb = positions[b];
            let dx = pa[0] - pb[0];
            let dy = pa[1] - pb[1];
            let dz = pa[2] - pb[2];
            if dx * dx + dy * dy + dz * dz <= merge_sq {
                closed += 1;
            }
        }
        if total == 0 {
            return 1.0;
        }
        closed as f32 / total as f32
    }

    /// 大域空気減衰率（Air Damping / Velocity Damping）を設定する。
    /// 4種内部減衰（tension/compression/shear/bending）は SimParams 経由で各拘束シェーダーの
    /// XPBD Rayleigh 減衰として適用されるため、空気減衰には合算しない。
    fn recompute_effective_damping(&mut self) {
        self.damping = self.air_damping.max(0.0);
    }

    pub fn set_damping(&mut self, damping: f32) {
        self.set_damping_raw(damping);
        self.pending_config_dirty = true;
    }

    pub(crate) fn set_damping_raw(&mut self, damping: f32) {
        self.air_damping = damping.max(0.0);
        self.recompute_effective_damping();
    }

    /// 減衰4種（引張・圧縮・せん断・曲げ）を反映して減衰率を設定する（冪等）
    pub fn set_damping_all(
        &mut self,
        tension_damp: f32,
        compression_damp: f32,
        shear_damp: f32,
        bending_damp: f32,
    ) {
        self.set_damping_all_raw(tension_damp, compression_damp, shear_damp, bending_damp);
        self.pending_config_dirty = true;
    }

    pub(crate) fn set_damping_all_raw(
        &mut self,
        tension_damp: f32,
        compression_damp: f32,
        shear_damp: f32,
        bending_damp: f32,
    ) {
        self.tension_damping = tension_damp.max(0.0);
        self.compression_damping = compression_damp.max(0.0);
        self.shear_damping = shear_damp.max(0.0);
        self.bending_damping = bending_damp.max(0.0);
        self.recompute_effective_damping();
    }

    /// 指定された元エッジインデックス群に対して自然長スケール（倍率）を設定し、GPUバッファに反映する
    pub fn set_edge_rest_length_scales(&mut self, edge_indices: &[u32], scales: &[f32]) {
        self.flush_pending_inputs();
        self.set_edge_rest_length_scales_raw(edge_indices, scales);
        if self.debug_recorder.is_recording() {
            let count = edge_indices.len().min(scales.len());
            let entries: Vec<crate::replay_types::ElasticScaleRecord> = (0..count)
                .map(|i| crate::replay_types::ElasticScaleRecord {
                    edge_idx: edge_indices[i],
                    scale: scales[i].max(0.01),
                })
                .collect();
            if !entries.is_empty() {
                self.debug_recorder.push_command(
                    crate::replay_types::SimCommand::SetEdgeRestLengthScales { entries },
                );
            }
        }
    }

    pub(crate) fn set_edge_rest_length_scales_raw(&mut self, edge_indices: &[u32], scales: &[f32]) {
        let count = edge_indices.len().min(scales.len());
        let mut changed = false;

        for i in 0..count {
            let edge_idx = edge_indices[i] as usize;
            if edge_idx < self.original_edge_to_constraint.len() {
                let constraint_idx = self.original_edge_to_constraint[edge_idx];
                if constraint_idx != usize::MAX && constraint_idx < self.distance_constraints.len() {
                    let base_len = self.initial_distance_rest_lengths[constraint_idx];
                    let scale = scales[i].max(0.01);
                    self.distance_constraints[constraint_idx].rest_length = base_len * scale;
                    changed = true;
                }
            }
        }

        if changed && !self.distance_constraints.is_empty() {
            self.context.queue.write_buffer(
                &self.dist_buffer,
                0,
                bytemuck::cast_slice(&self.distance_constraints),
            );
        }
    }

    /// 全エッジの自然長を初期長（スケール 1.0）にリセットし、GPUバッファに反映する
    pub fn reset_edge_rest_lengths(&mut self) {
        let _ = self.execute(crate::replay_types::SimCommand::ResetEdgeRestLengths);
    }

    pub(crate) fn reset_edge_rest_lengths_raw(&mut self) {
        if self.distance_constraints.len() != self.initial_distance_rest_lengths.len() {
            return;
        }
        for (c, &base_len) in self.distance_constraints.iter_mut().zip(&self.initial_distance_rest_lengths) {
            c.rest_length = base_len;
        }
        if !self.distance_constraints.is_empty() {
            self.context.queue.write_buffer(
                &self.dist_buffer,
                0,
                bytemuck::cast_slice(&self.distance_constraints),
            );
        }
    }

    /// 指定された元エッジインデックス群に対して剛性倍率 (stiffness_multiplier) を設定し、GPUバッファに反映する
    pub fn set_edge_stiffness_multipliers(&mut self, edge_indices: &[u32], multipliers: &[f32]) {
        self.flush_pending_inputs();
        self.set_edge_stiffness_multipliers_raw(edge_indices, multipliers);
        if self.debug_recorder.is_recording() {
            let count = edge_indices.len().min(multipliers.len());
            let entries: Vec<crate::replay_types::EdgeStiffnessRecord> = (0..count)
                .map(|i| crate::replay_types::EdgeStiffnessRecord {
                    edge_idx: edge_indices[i],
                    multiplier: if multipliers[i].is_finite() {
                        multipliers[i].max(1e-3)
                    } else {
                        1.0
                    },
                })
                .collect();
            if !entries.is_empty() {
                self.debug_recorder.push_command(
                    crate::replay_types::SimCommand::SetEdgeStiffnessMultipliers { entries },
                );
            }
        }
    }

    pub(crate) fn set_edge_stiffness_multipliers_raw(&mut self, edge_indices: &[u32], multipliers: &[f32]) {
        if self.edge_stiffness_multipliers.len() != self.distance_constraints.len() {
            self.edge_stiffness_multipliers
                .resize(self.distance_constraints.len(), 1.0);
        }
        let count = edge_indices.len().min(multipliers.len());
        let mut changed = false;

        for i in 0..count {
            let edge_idx = edge_indices[i] as usize;
            if edge_idx < self.original_edge_to_constraint.len() {
                let constraint_idx = self.original_edge_to_constraint[edge_idx];
                if constraint_idx != usize::MAX && constraint_idx < self.edge_stiffness_multipliers.len() {
                    let mult = if multipliers[i].is_finite() {
                        multipliers[i].max(1e-3)
                    } else {
                        1.0
                    };
                    if (self.edge_stiffness_multipliers[constraint_idx] - mult).abs() > 1e-6 {
                        self.edge_stiffness_multipliers[constraint_idx] = mult;
                        changed = true;
                    }
                }
            }
        }

        if changed {
            self.apply_distance_compliances();
        }
    }

    /// 全エッジの剛性倍率を 1.0 にリセットし、GPUバッファに反映する
    pub fn reset_edge_stiffness_multipliers(&mut self) {
        let _ = self.execute(crate::replay_types::SimCommand::ResetEdgeStiffnessMultipliers);
    }

    pub(crate) fn reset_edge_stiffness_multipliers_raw(&mut self) {
        if self.edge_stiffness_multipliers.iter().all(|&m| (m - 1.0).abs() <= 1e-6) {
            return;
        }
        self.edge_stiffness_multipliers.fill(1.0);
        self.apply_distance_compliances();
    }

    /// 指定された元エッジインデックスの現在の実効引張コンプライアンスを取得する
    pub fn get_edge_tension_compliance(&self, edge_idx: u32) -> f32 {
        let edge_idx = edge_idx as usize;
        if edge_idx < self.original_edge_to_constraint.len() {
            let constraint_idx = self.original_edge_to_constraint[edge_idx];
            if constraint_idx != usize::MAX && constraint_idx < self.distance_constraints.len() {
                return self.distance_constraints[constraint_idx].tension_compliance;
            }
        }
        0.0
    }

    /// 指定された元エッジインデックスの現在の実効圧縮コンプライアンスを取得する（テスト検証用）
    #[cfg(test)]
    pub fn get_edge_compression_compliance(&self, edge_idx: u32) -> f32 {
        let edge_idx = edge_idx as usize;
        if edge_idx < self.original_edge_to_constraint.len() {
            let constraint_idx = self.original_edge_to_constraint[edge_idx];
            if constraint_idx != usize::MAX && constraint_idx < self.distance_constraints.len() {
                return self.distance_constraints[constraint_idx].compression_compliance;
            }
        }
        0.0
    }

    /// 指定された元エッジインデックスの現在の自然長を取得する
    pub fn get_edge_rest_length(&self, edge_idx: u32) -> f32 {
        let edge_idx = edge_idx as usize;
        if edge_idx < self.original_edge_to_constraint.len() {
            let constraint_idx = self.original_edge_to_constraint[edge_idx];
            if constraint_idx != usize::MAX && constraint_idx < self.distance_constraints.len() {
                return self.distance_constraints[constraint_idx].rest_length;
            }
        }
        0.0
    }

    /// 指定された元エッジインデックスの初期自然長を取得する
    pub fn get_edge_initial_rest_length(&self, edge_idx: u32) -> f32 {
        let edge_idx = edge_idx as usize;
        if edge_idx < self.original_edge_to_constraint.len() {
            let constraint_idx = self.original_edge_to_constraint[edge_idx];
            if constraint_idx != usize::MAX && constraint_idx < self.initial_distance_rest_lengths.len() {
                return self.initial_distance_rest_lengths[constraint_idx];
            }
        }
        0.0
    }

    /// 球コライダーを追加
    pub fn add_sphere_collider(&mut self, center: [f32; 3], radius: f32, friction: f32, restitution: f32) {
        self.add_sphere_collider_raw(center, radius, friction, restitution);
        self.pending_colliders_dirty = true;
    }

    pub(crate) fn add_sphere_collider_raw(&mut self, center: [f32; 3], radius: f32, friction: f32, restitution: f32) {
        self.colliders.push(GpuCollider {
            collider_type: 0,
            friction,
            restitution,
            _pad0: 0.0,
            point_a: center,
            radius,
            point_b: [0.0; 3],
            _pad1: 0.0,
        });
        self.upload_colliders();
    }

    /// カプセルコライダーを追加
    pub fn add_capsule_collider(&mut self, a: [f32; 3], b: [f32; 3], radius: f32, friction: f32, restitution: f32) {
        self.add_capsule_collider_raw(a, b, radius, friction, restitution);
        self.pending_colliders_dirty = true;
    }

    pub(crate) fn add_capsule_collider_raw(&mut self, a: [f32; 3], b: [f32; 3], radius: f32, friction: f32, restitution: f32) {
        self.colliders.push(GpuCollider {
            collider_type: 1,
            friction,
            restitution,
            _pad0: 0.0,
            point_a: a,
            radius,
            point_b: b,
            _pad1: 0.0,
        });
        self.upload_colliders();
    }

    /// 平面コライダーを追加
    pub fn add_plane_collider(&mut self, point: [f32; 3], normal: [f32; 3], friction: f32, restitution: f32) {
        self.add_plane_collider_raw(point, normal, friction, restitution);
        self.pending_colliders_dirty = true;
    }

    pub(crate) fn add_plane_collider_raw(&mut self, point: [f32; 3], normal: [f32; 3], friction: f32, restitution: f32) {
        self.colliders.push(GpuCollider {
            collider_type: 2,
            friction,
            restitution,
            _pad0: 0.0,
            point_a: point,
            radius: 0.0,
            point_b: normal,
            _pad1: 0.0,
        });
        self.upload_colliders();
    }

    /// メッシュ三角形コライダーを設定
    pub fn set_mesh_triangles(&mut self, triangles: &[GpuMeshTriangle]) {
        self.set_mesh_triangles_raw(triangles);
        self.pending_colliders_dirty = true;
    }

    pub(crate) fn set_mesh_triangles_raw(&mut self, triangles: &[GpuMeshTriangle]) {
        self.mesh_triangles = triangles.to_vec();
        self.upload_colliders();
    }

    /// すべてのコライダー（球、カプセル、平面、動的メッシュ三角形）をクリア
    /// 注: ボーンSDFコライダーは静的アセットのためクリアしません（clear_bone_sdf_collidersを使用）
    pub fn clear_colliders(&mut self) {
        self.clear_colliders_raw();
        self.pending_colliders_dirty = true;
    }

    pub(crate) fn clear_colliders_raw(&mut self) {
        self.colliders.clear();
        self.mesh_triangles.clear();
        self.upload_colliders();
    }

    /// ボーンSDFコライダーの3Dテクスチャアトラスおよび静的情報を設定
    pub fn set_bone_sdf_colliders(
        &mut self,
        width: u32,
        height: u32,
        depth: u32,
        texture_data: &[u8],
        bone_infos: &[GpuBoneInfo],
    ) {
        self.flush_pending_inputs();
        self.set_bone_sdf_colliders_raw(width, height, depth, texture_data, bone_infos);
        if self.debug_recorder.is_recording() {
            let flat_infos = self.bone_infos_flat();
            let asset_id = self.debug_recorder.assets.insert_bone_sdf_texture(
                width,
                height,
                depth,
                texture_data,
                flat_infos,
            );
            self.debug_recorder.asset_cache.static_bone_sdf =
                Some((self.static_bone_sdf_generation, asset_id.clone()));
            self.debug_recorder.asset_cache.dynamic_bone_sdf = None;
            self.debug_recorder
                .push_command(crate::replay_types::SimCommand::SetBoneSdf { asset_id });
            let (world, inv_world) = self.bone_transforms_snapshot();
            self.debug_recorder.sync_bone_transforms_snapshot(
                &world,
                &inv_world,
                &self.active_dirty_bone_indices,
            );
        }
    }

    pub(crate) fn set_bone_sdf_colliders_raw(
        &mut self,
        width: u32,
        height: u32,
        depth: u32,
        texture_data: &[u8],
        bone_infos: &[GpuBoneInfo],
    ) {
        let device = &self.context.device;
        let queue = &self.context.queue;

        // 1. 新しい 3D テクスチャ (Rg16Float) を作成
        self.bone_sdf_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("TareminCloth Bone SDF 3D Texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: depth,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rg16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        self.bone_sdf_texture_view = self.bone_sdf_texture.create_view(&wgpu::TextureViewDescriptor::default());

        // 2. テクスチャデータを書き込み (Rg16Float は 1 ピクセル 4 バイト)
        let bytes_per_pixel = 4u32;
        let bytes_per_row = width * bytes_per_pixel;
        let rows_per_image = height;
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.bone_sdf_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            texture_data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(rows_per_image),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: depth,
            },
        );

        // 3. ボーン静的情報をアップロード
        self.bone_infos = bone_infos.to_vec();
        if !self.bone_infos.is_empty() {
            let req_size = (self.bone_infos.len() * std::mem::size_of::<GpuBoneInfo>()) as u64;
            if self.bone_info_buffer.size() < req_size {
                self.bone_info_buffer = self.context.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("TareminCloth Bone Info Buffer (Resized)"),
                    size: req_size.max(32768),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
            }

            queue.write_buffer(
                &self.bone_info_buffer,
                0,
                bytemuck::cast_slice(&self.bone_infos),
            );

            // デフォルトの単位行列でボーン変換行列を初期化（未設定時のゼロ行列によるNaN防止）
            let identity_transform = GpuBoneTransform {
                world_matrix: [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                inv_world_matrix: [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
            };
            let default_transforms = vec![identity_transform; self.bone_infos.len()];
            self.update_bone_transforms_raw(&default_transforms);
        }

        self.enable_bone_sdf = !self.bone_infos.is_empty();
        self.dynamic_sdf_setup = None;
        self.enable_dynamic_bone_sdf = false;
        self.active_dirty_bone_indices = None;
        self.dynamic_sdf_initial_baked = false;
        self.dynamic_sdf_frame_counter = 0;
        self.static_bone_sdf_generation = self.static_bone_sdf_generation.wrapping_add(1);
        self.dynamic_bone_sdf_generation = self.dynamic_bone_sdf_generation.wrapping_add(1);

        // 4. BindGroup を再作成
        self.recreate_collider_bind_group();
        self.upload_colliders();
    }

    /// BONE_SDFが有効な場合のテクスチャ寸法 (w, h, d) を返す
    pub fn bone_sdf_dims(&self) -> Option<(u32, u32, u32)> {
        if !self.enable_bone_sdf || self.bone_infos.is_empty() {
            return None;
        }
        let s = self.bone_sdf_texture.size();
        if s.width == 0 || s.height == 0 || s.depth_or_array_layers == 0 {
            return None;
        }
        Some((s.width, s.height, s.depth_or_array_layers))
    }

    /// BONE_SDFテクスチャ内容を密パックバイト列 (Rg16Float, 4B/voxel) で読戻す。
    /// デバッグ記録専用のブロッキング読戻し。異常時は None。
    pub fn read_bone_sdf_texture(&self) -> Option<Vec<u8>> {
        let (w, h, d) = self.bone_sdf_dims()?;
        let bytes_per_pixel = 4u64;
        let unpadded = (w as u64) * bytes_per_pixel;
        let padded = unpadded.div_ceil(256) * 256;
        let total = padded * (h as u64) * (d as u64);
        if total == 0 || total > 256 * 1024 * 1024 {
            return None;
        }
        let staging = self.context.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Bone SDF Texture Staging"),
            size: total,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.context.device.create_command_encoder(
            &wgpu::CommandEncoderDescriptor {
                label: Some("Read Bone SDF Texture Encoder"),
            },
        );
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.bone_sdf_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded as u32),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: d,
            },
        );
        self.context.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..total);
        let (sender, receiver) = futures_intrusive::channel::shared::oneshot_channel();
        slice.map_async(wgpu::MapMode::Read, move |v| {
            let _ = sender.send(v);
        });
        self.context.device.poll(wgpu::Maintain::Wait);
        match pollster::block_on(receiver.receive()) {
            Some(Ok(())) => {}
            other => {
                eprintln!("[TareminCloth] ボーンSDFリードバックに失敗しました: {:?}", other);
                return None;
            }
        }

        let data = slice.get_mapped_range();
        let mut out = Vec::with_capacity((unpadded * (h as u64) * (d as u64)) as usize);
        for slab in data.chunks((padded * (h as u64)) as usize) {
            for row in slab.chunks(padded as usize) {
                if row.len() < unpadded as usize {
                    return None;
                }
                out.extend_from_slice(&row[..unpadded as usize]);
            }
        }
        drop(data);
        staging.unmap();
        Some(out)
    }

    /// ボーン静的情報のスナップショット (20float/行: aabb×2, uvw×2, params)
    pub fn bone_infos_flat(&self) -> Vec<[f32; 20]> {
        self.bone_infos
            .iter()
            .map(|b| {
                let mut row = [0.0f32; 20];
                row[0..4].copy_from_slice(&b.aabb_min);
                row[4..8].copy_from_slice(&b.aabb_max);
                row[8..12].copy_from_slice(&b.uvw_scale);
                row[12..16].copy_from_slice(&b.uvw_offset);
                row[16..20].copy_from_slice(&b.params);
                // ランタイム最適化用の外接球キャッシュ成分を静的メタデータとして0クリア
                row[3] = 0.0;
                row[7] = 0.0;
                row[11] = 0.0;
                row[15] = 0.0;
                row
            })
            .collect()
    }

    /// ボーン変換行列のスナップショット (world行列群, inv行列群)
    pub fn bone_transforms_snapshot(
        &self,
    ) -> (Vec<[[f32; 4]; 4]>, Vec<[[f32; 4]; 4]>) {
        let mut world = Vec::with_capacity(self.bone_transforms.len());
        let mut inv = Vec::with_capacity(self.bone_transforms.len());
        for t in &self.bone_transforms {
            world.push(t.world_matrix);
            inv.push(t.inv_world_matrix);
        }
        (world, inv)
    }

    /// BONE_SDF有効フラグを取得する (デバッグ・検証用)
    pub fn bone_sdf_enabled(&self) -> bool {
        self.enable_bone_sdf
    }

    /// ボーン情報数を返す (デバッグ・検証用)
    pub fn bone_info_count(&self) -> usize {
        self.bone_infos.len()
    }

    /// ボーン変換行列数を返す (デバッグ・検証用)
    pub fn bone_transform_count(&self) -> usize {
        self.bone_transforms.len()
    }

    /// 各ボーンのワールド変換行列を更新（毎フレーム実行）
    pub fn update_bone_transforms(&mut self, transforms: &[GpuBoneTransform]) {
        self.update_bone_transforms_raw(transforms);
        self.pending_bone_transforms_dirty = true;
    }

    pub(crate) fn update_bone_transforms_raw(&mut self, transforms: &[GpuBoneTransform]) {
        self.bone_transforms = transforms.to_vec();
        if !self.bone_transforms.is_empty() {
            let req_size = (self.bone_transforms.len() * std::mem::size_of::<GpuBoneTransform>()) as u64;
            let mut need_recreate = false;
            if self.bone_transform_buffer.size() < req_size {
                self.bone_transform_buffer = self.context.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("TareminCloth Bone Transform Buffer (Resized)"),
                    size: req_size.max(65536),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                need_recreate = true;
            }

            self.context.queue.write_buffer(
                &self.bone_transform_buffer,
                0,
                bytemuck::cast_slice(&self.bone_transforms),
            );

            // ボーン外接球のワールド空間中心と半径を計算し、bone_infosの未使用.wスロットに格納
            if !self.bone_infos.is_empty() {
                let n = self.bone_infos.len().min(self.bone_transforms.len());
                for b in 0..n {
                    let info = &mut self.bone_infos[b];
                    let trans = &self.bone_transforms[b];

                    let min_x = info.aabb_min[0];
                    let min_y = info.aabb_min[1];
                    let min_z = info.aabb_min[2];
                    let max_x = info.aabb_max[0];
                    let max_y = info.aabb_max[1];
                    let max_z = info.aabb_max[2];

                    let c_local = [
                        (min_x + max_x) * 0.5,
                        (min_y + max_y) * 0.5,
                        (min_z + max_z) * 0.5,
                    ];
                    let r_local = 0.5 * ((max_x - min_x).powi(2) + (max_y - min_y).powi(2) + (max_z - min_z).powi(2)).sqrt();

                    let m = trans.world_matrix;
                    let c_world = [
                        m[0][0] * c_local[0] + m[1][0] * c_local[1] + m[2][0] * c_local[2] + m[3][0],
                        m[0][1] * c_local[0] + m[1][1] * c_local[1] + m[2][1] * c_local[2] + m[3][1],
                        m[0][2] * c_local[0] + m[1][2] * c_local[1] + m[2][2] * c_local[2] + m[3][2],
                    ];

                    let s_x = (m[0][0].powi(2) + m[0][1].powi(2) + m[0][2].powi(2)).sqrt();
                    let s_y = (m[1][0].powi(2) + m[1][1].powi(2) + m[1][2].powi(2)).sqrt();
                    let s_z = (m[2][0].powi(2) + m[2][1].powi(2) + m[2][2].powi(2)).sqrt();
                    let max_scale = s_x.max(s_y).max(s_z);

                    let r_world = r_local * max_scale + 0.1; // 10cmマージン

                    info.aabb_min[3] = c_world[0];
                    info.aabb_max[3] = c_world[1];
                    info.uvw_scale[3] = c_world[2];
                    info.uvw_offset[3] = r_world;
                }

                self.context.queue.write_buffer(
                    &self.bone_info_buffer,
                    0,
                    bytemuck::cast_slice(&self.bone_infos),
                );
            }

            if need_recreate {
                self.recreate_collider_bind_group();
            }
        }
    }

    /// ボーンSDFコライダーをクリア・無効化
    pub fn clear_bone_sdf_colliders(&mut self) {
        let _ = self.execute(crate::replay_types::SimCommand::ClearBoneSdf);
    }

    pub(crate) fn clear_bone_sdf_colliders_raw(&mut self) {
        self.bone_infos.clear();
        self.bone_transforms.clear();
        self.enable_bone_sdf = false;
        self.enable_dynamic_bone_sdf = false;
        self.dynamic_sdf_setup = None;
        self.active_dirty_bone_indices = None;
        self.dynamic_sdf_initial_baked = false;
        self.dynamic_sdf_frame_counter = 0;
        self.static_bone_sdf_generation = self.static_bone_sdf_generation.wrapping_add(1);
        self.dynamic_bone_sdf_generation = self.dynamic_bone_sdf_generation.wrapping_add(1);
        self.upload_colliders();
    }

    /// 動的ボーンSDFの有効/無効を切り替え
    pub fn set_dynamic_bone_sdf_enabled(&mut self, enabled: bool) {
        let _ = self.execute(crate::replay_types::SimCommand::SetDynamicBoneSdfOptions {
            enabled,
            update_interval: self.dynamic_sdf_update_interval,
        });
    }

    pub(crate) fn set_dynamic_bone_sdf_enabled_raw(&mut self, enabled: bool) {
        self.enable_dynamic_bone_sdf = enabled && self.dynamic_sdf_setup.is_some();
    }

    /// 動的ボーンSDFの更新間隔（フレーム数）を設定
    pub fn set_dynamic_bone_sdf_update_interval(&mut self, interval: u32) {
        let _ = self.execute(crate::replay_types::SimCommand::SetDynamicBoneSdfOptions {
            enabled: self.enable_dynamic_bone_sdf,
            update_interval: interval,
        });
    }

    pub(crate) fn set_dynamic_bone_sdf_update_interval_raw(&mut self, interval: u32) {
        self.dynamic_sdf_update_interval = interval.max(1);
    }

    /// 動的ボーンSDF出力バッファの行ピッチ (bytes) と総バイト数をオーバーフロー・GPU上限チェック付きで算出する
    pub(crate) fn validate_dynamic_sdf_output_size(
        width: u32,
        height: u32,
        depth: u32,
        res: u32,
        max_buffer_size: u64,
        max_storage_binding: u64,
    ) -> Result<(u32, u64), String> {
        if width == 0 || height == 0 || depth == 0 || res == 0 {
            return Err(format!(
                "無効な動的SDF解像度です: width={}, height={}, depth={}, res={}",
                width, height, depth, res
            ));
        }
        let bytes_per_row = u64::from(width)
            .checked_mul(4)
            .ok_or_else(|| "動的SDF bytes_per_row がオーバーフローしました".to_string())?;
        let aligned_bytes_per_row_u64 = bytes_per_row
            .checked_add(255)
            .map(|v| v & !255)
            .ok_or_else(|| "動的SDF aligned_bytes_per_row がオーバーフローしました".to_string())?;
        let aligned_bytes_per_row = u32::try_from(aligned_bytes_per_row_u64)
            .map_err(|_| "動的SDF aligned_bytes_per_row が u32 上限を超過しました".to_string())?;
        let total_output_bytes = aligned_bytes_per_row_u64
            .checked_mul(u64::from(height))
            .and_then(|v| v.checked_mul(u64::from(depth)))
            .ok_or_else(|| "動的SDF total_output_bytes が u64 オーバーフローしました".to_string())?;
        if total_output_bytes > max_buffer_size || total_output_bytes > max_storage_binding {
            return Err(format!(
                "動的SDF出力バッファ ({} bytes) がGPU上限 (max_buffer={}, max_storage_binding={}) を超過しました",
                total_output_bytes, max_buffer_size, max_storage_binding
            ));
        }
        Ok((aligned_bytes_per_row, total_output_bytes))
    }

    /// 動的ボーンSDF（GPU LBS + インメモリSDF更新）パイプラインのセットアップ
    pub fn setup_dynamic_bone_sdf(&mut self, setup: DynamicBoneSdfSetup) {
        self.flush_pending_inputs();
        let setup_for_record = if self.debug_recorder.is_recording() {
            Some(setup.clone())
        } else {
            None
        };
        self.setup_dynamic_bone_sdf_raw(setup);
        if let Some(s) = setup_for_record {
            if self.dynamic_sdf_setup.is_some() {
                let asset_id = self.debug_recorder.assets.insert_dynamic_bone_sdf_setup(s);
                self.debug_recorder.asset_cache.dynamic_bone_sdf =
                    Some((self.dynamic_bone_sdf_generation, asset_id.clone()));
                self.debug_recorder.asset_cache.static_bone_sdf = None;
                self.debug_recorder
                    .push_command(crate::replay_types::SimCommand::SetupDynamicBoneSdf { asset_id });
                let (world, inv_world) = self.bone_transforms_snapshot();
                self.debug_recorder.sync_bone_transforms_snapshot(
                    &world,
                    &inv_world,
                    &self.active_dirty_bone_indices,
                );
            }
        }
    }

    pub(crate) fn setup_dynamic_bone_sdf_raw(&mut self, setup: DynamicBoneSdfSetup) {
        let num_verts = setup.rest_verts.len();
        let num_tris = setup.tri_sources.len();
        let num_bones = setup.bone_bind_inv_matrices.len();

        if num_verts == 0 || num_tris == 0 || num_bones == 0 {
            return;
        }

        let limits = self.context.device.limits();
        let (aligned_bytes_per_row, total_output_bytes) = match Self::validate_dynamic_sdf_output_size(
            setup.width,
            setup.height,
            setup.depth,
            setup.res,
            limits.max_buffer_size,
            u64::from(limits.max_storage_buffer_binding_size),
        ) {
            Ok(v) => v,
            Err(msg) => {
                eprintln!("[TareminCloth] setup_dynamic_bone_sdf 中止: {}", msg);
                self.enable_dynamic_bone_sdf = false;
                return;
            }
        };

        // 1. 3Dテクスチャを setup.width, setup.height, setup.depth で作成
        self.bone_sdf_texture = self.context.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("TareminCloth Dynamic Bone SDF 3D Texture"),
            size: wgpu::Extent3d {
                width: setup.width,
                height: setup.height,
                depth_or_array_layers: setup.depth,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rg16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        self.bone_sdf_texture_view = self.bone_sdf_texture.create_view(&wgpu::TextureViewDescriptor::default());

        // 2. ボーン静的情報および変換行列バッファをリサイズ・初期化してから BindGroup を再作成
        self.bone_infos = setup.bone_infos.clone();
        if !self.bone_infos.is_empty() {
            let req_size = (self.bone_infos.len() * std::mem::size_of::<GpuBoneInfo>()) as u64;
            if self.bone_info_buffer.size() < req_size {
                self.bone_info_buffer = self.context.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("TareminCloth Bone Info Buffer (Resized)"),
                    size: req_size.max(32768),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
            }
            self.context.queue.write_buffer(&self.bone_info_buffer, 0, bytemuck::cast_slice(&self.bone_infos));
        }

        let req_transform_bones = num_bones.max(self.bone_infos.len());
        if req_transform_bones > 0 {
            let identity_mat = [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ];
            let identity_trans = GpuBoneTransform {
                world_matrix: identity_mat,
                inv_world_matrix: identity_mat,
            };
            if self.bone_transforms.len() < req_transform_bones {
                self.bone_transforms.resize(req_transform_bones, identity_trans);
            }
            let req_trans_size = (self.bone_transforms.len() * std::mem::size_of::<GpuBoneTransform>()) as u64;
            if self.bone_transform_buffer.size() < req_trans_size {
                self.bone_transform_buffer = self.context.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("TareminCloth Bone Transform Buffer (Resized)"),
                    size: req_trans_size.max(65536),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
            }
            self.context.queue.write_buffer(
                &self.bone_transform_buffer,
                0,
                bytemuck::cast_slice(&self.bone_transforms),
            );
        }

        self.enable_bone_sdf = !self.bone_infos.is_empty();
        self.recreate_collider_bind_group();
        self.upload_colliders();

        let device = &self.context.device;
        let queue = &self.context.queue;

        // 3. スキニング用バッファ
        let rest_verts_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Dynamic SDF Rest Vertices"),
            size: (std::mem::size_of::<GpuSkinningVertex>() * num_verts) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&rest_verts_buf, 0, bytemuck::cast_slice(&setup.rest_verts));

        let bone_skin_mats_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Dynamic SDF Bone Skin Matrices"),
            size: (std::mem::size_of::<[[f32; 4]; 4]>() * num_bones) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let skinned_pos_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Dynamic SDF Skinned Positions"),
            size: (std::mem::size_of::<[f32; 4]>() * num_verts) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        // 4. 三角形準備用バッファ
        let bone_inv_mats_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Dynamic SDF Bone Inv Matrices"),
            size: (std::mem::size_of::<[[f32; 4]; 4]>() * num_bones) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let tri_sources_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Dynamic SDF Triangle Sources"),
            size: (std::mem::size_of::<GpuBoneTriangleSource>() * num_tris) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&tri_sources_buf, 0, bytemuck::cast_slice(&setup.tri_sources));

        let dynamic_bake_tris_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Dynamic SDF Bake Triangles"),
            size: (std::mem::size_of::<GpuBakeTriangle>() * num_tris) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        // 5. ベイク用バッファ
        let row_pitch = aligned_bytes_per_row / 4;

        let mut setup = setup;
        for p in &mut setup.bake_params {
            p.row_pitch = row_pitch;
        }

        let bake_params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Dynamic SDF Bake Params"),
            size: (std::mem::size_of::<GpuBakeParams>() * setup.bake_params.len()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&bake_params_buf, 0, bytemuck::cast_slice(&setup.bake_params));

        let sdf_output_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Dynamic SDF Output Voxels Buffer"),
            size: total_output_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        // 6. シェーダーモジュール作成
        let skinning_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Dynamic Skinning Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/skinning.wgsl").into()),
        });
        let prep_triangles_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Dynamic Prep Triangles Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/prep_bone_triangles.wgsl").into()),
        });
        let dynamic_bake_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Dynamic SDF Bake Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/bake_sdf.wgsl").into()),
        });

        // 7. パイプライン作成
        let storage_bgl_entry = |binding: u32, read_only: bool| -> wgpu::BindGroupLayoutEntry {
            wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }
        };

        // (A) スキニング
        let skinning_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Dynamic Skinning BGL"),
            entries: &[
                storage_bgl_entry(0, true),
                storage_bgl_entry(1, true),
                storage_bgl_entry(2, false),
            ],
        });
        let skinning_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Dynamic Skinning Pipeline Layout"),
            bind_group_layouts: &[&skinning_bgl],
            push_constant_ranges: &[],
        });
        let skinning_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Dynamic Skinning Pipeline"),
            layout: Some(&skinning_pl),
            module: &skinning_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let skinning_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Dynamic Skinning BindGroup"),
            layout: &skinning_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: rest_verts_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: bone_skin_mats_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: skinned_pos_buf.as_entire_binding() },
            ],
        });

        // (B) 三角形準備
        let prep_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Dynamic Prep Triangles BGL"),
            entries: &[
                storage_bgl_entry(0, true),
                storage_bgl_entry(1, true),
                storage_bgl_entry(2, true),
                storage_bgl_entry(3, false),
            ],
        });
        let prep_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Dynamic Prep Triangles Pipeline Layout"),
            bind_group_layouts: &[&prep_bgl],
            push_constant_ranges: &[],
        });
        let prep_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Dynamic Prep Triangles Pipeline"),
            layout: Some(&prep_pl),
            module: &prep_triangles_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let prep_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Dynamic Prep Triangles BindGroup"),
            layout: &prep_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: skinned_pos_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: bone_inv_mats_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: tri_sources_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: dynamic_bake_tris_buf.as_entire_binding() },
            ],
        });

        // (C) ベイク
        let bake_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Dynamic SDF Bake BGL"),
            entries: &[
                storage_bgl_entry(0, true),
                storage_bgl_entry(1, true),
                storage_bgl_entry(2, false),
            ],
        });
        let bake_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Dynamic SDF Bake Pipeline Layout"),
            bind_group_layouts: &[&bake_bgl],
            push_constant_ranges: &[],
        });
        let bake_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Dynamic SDF Bake Pipeline"),
            layout: Some(&bake_pl),
            module: &dynamic_bake_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let bake_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Dynamic SDF Bake BindGroup"),
            layout: &bake_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: bake_params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: dynamic_bake_tris_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: sdf_output_buf.as_entire_binding() },
            ],
        });

        // 8. 内部状態の保存
        self.rest_vertices_buffer = Some(rest_verts_buf);
        self.bone_skin_matrices_buffer = Some(bone_skin_mats_buf);
        self.skinned_positions_buffer = Some(skinned_pos_buf);
        self.tri_sources_buffer = Some(tri_sources_buf);
        self.dynamic_bake_triangles_buffer = Some(dynamic_bake_tris_buf);
        self.dynamic_bake_params_buffer = Some(bake_params_buf);
        self.dynamic_sdf_output_buffer = Some(sdf_output_buf);
        self.bone_inv_matrices_buffer = Some(bone_inv_mats_buf);

        self.skinning_pipeline = Some(skinning_pipeline);
        self.skinning_bind_group = Some(skinning_bg);
        self.prep_triangles_pipeline = Some(prep_pipeline);
        self.prep_triangles_bind_group = Some(prep_bg);
        self.dynamic_bake_pipeline = Some(bake_pipeline);
        self.dynamic_bake_bind_group = Some(bake_bg);

        self.dynamic_sdf_setup = Some(setup);
        self.active_dirty_bone_indices = None;
        self.dynamic_sdf_initial_baked = false;
        self.enable_dynamic_bone_sdf = true;
        self.static_bone_sdf_generation = self.static_bone_sdf_generation.wrapping_add(1);
        self.dynamic_bone_sdf_generation = self.dynamic_bone_sdf_generation.wrapping_add(1);
    }

    /// 動的ボーンSDF復元時用: 現在のボーン姿勢で全ボーンSDFを即時・同期再ベイクする
    pub(crate) fn force_rebake_dynamic_bone_sdf_all(&mut self) {
        if self.dynamic_sdf_setup.is_none() || self.bone_transforms.is_empty() {
            return;
        }
        let saved_enabled = self.enable_dynamic_bone_sdf;
        let saved_interval = self.dynamic_sdf_update_interval;
        let saved_counter = self.dynamic_sdf_frame_counter;
        let saved_initial = self.dynamic_sdf_initial_baked;
        let saved_dirty = self.active_dirty_bone_indices.take();

        self.enable_dynamic_bone_sdf = true;
        self.dynamic_sdf_update_interval = 1;
        self.dynamic_sdf_frame_counter = 0;
        self.dynamic_sdf_initial_baked = false;

        let mut encoder = self.context.device.create_command_encoder(
            &wgpu::CommandEncoderDescriptor {
                label: Some("Replay Restore Dynamic Bone SDF Bake Encoder"),
            },
        );
        self.dispatch_dynamic_bone_sdf_update(&mut encoder);
        self.context.queue.submit(Some(encoder.finish()));
        self.context.device.poll(wgpu::Maintain::Wait);

        self.enable_dynamic_bone_sdf = saved_enabled;
        self.dynamic_sdf_update_interval = saved_interval;
        self.dynamic_sdf_frame_counter = saved_counter;
        self.dynamic_sdf_initial_baked = saved_initial;
        self.active_dirty_bone_indices = saved_dirty;
    }

    /// 動的ボーンSDFのDirtyボーンインデックス（再ベイク対象）を設定
    pub fn set_dynamic_bone_sdf_dirty_bones(&mut self, dirty_bones: Option<Vec<u32>>) {
        self.set_dynamic_bone_sdf_dirty_bones_raw(dirty_bones);
        self.pending_bone_transforms_dirty = true;
    }

    pub(crate) fn set_dynamic_bone_sdf_dirty_bones_raw(&mut self, dirty_bones: Option<Vec<u32>>) {
        self.active_dirty_bone_indices = dirty_bones;
    }

    /// 毎フレームの動的SDF更新ディスパッチ（GPUインメモリ完結）
    pub fn dispatch_dynamic_bone_sdf_update(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if !self.enable_dynamic_bone_sdf {
            return;
        }

        let setup = match self.dynamic_sdf_setup.as_ref() {
            Some(s) => s,
            None => return,
        };

        self.dynamic_sdf_frame_counter = self.dynamic_sdf_frame_counter.wrapping_add(1);
        if !(self.dynamic_sdf_frame_counter - 1).is_multiple_of(self.dynamic_sdf_update_interval) {
            return;
        }

        let num_bones = setup.bone_bind_inv_matrices.len();
        if self.bone_transforms.len() < num_bones {
            return;
        }

        // 1. 各ボーンの変形行列 S = M_curr * B_bind を計算してアップロード
        // self.bone_transforms[b].world_matrix は WGSL 用に Column-Major で格納されているため、
        // Row-Major に転置してから B_bind (Row-Major) と積を取り、再度 Column-Major に転置して GPU へ渡す
        let mut skin_mats = Vec::with_capacity(num_bones);
        let mut inv_mats = Vec::with_capacity(num_bones);
        for b in 0..num_bones {
            let w_row = mat4_transpose(&self.bone_transforms[b].world_matrix);
            let b_bind = &setup.bone_bind_inv_matrices[b];
            let s_row = mat4_mul(&w_row, b_bind);
            skin_mats.push(mat4_transpose(&s_row));
            inv_mats.push(self.bone_transforms[b].inv_world_matrix);
        }

        if let Some(ref buf) = self.bone_skin_matrices_buffer {
            self.context.queue.write_buffer(buf, 0, bytemuck::cast_slice(&skin_mats));
        }
        if let Some(ref buf) = self.bone_inv_matrices_buffer {
            self.context.queue.write_buffer(buf, 0, bytemuck::cast_slice(&inv_mats));
        }

        // 2. Pass 1: LBSスキニング
        let num_verts = setup.rest_verts.len() as u32;
        if let (Some(ref pipeline), Some(ref bg)) = (&self.skinning_pipeline, &self.skinning_bind_group) {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Dynamic SDF Skinning Pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(num_verts.div_ceil(64), 1, 1);
        }

        // 3. Pass 2: ボーン局所三角形準備
        let num_tris = setup.tri_sources.len() as u32;
        if let (Some(ref pipeline), Some(ref bg)) = (&self.prep_triangles_pipeline, &self.prep_triangles_bind_group) {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Dynamic SDF Prep Triangles Pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(num_tris.div_ceil(64), 1, 1);
        }

        // Dirty ボーン判定
        // 初期ベイクが未実行の場合は、Python側の指定にかかわらず強制的に全ボーンベイクを実行
        let (dirty_count, is_dirty_mode) = if !self.dynamic_sdf_initial_baked {
            (num_bones as u32, false)
        } else {
            match self.active_dirty_bone_indices {
                Some(ref list) => {
                    if list.is_empty() {
                        // ポーズ変化なし -> GPUディスパッチ・テクスチャコピーを完全スキップ (0ms)
                        return;
                    }
                    (list.len() as u32, true)
                }
                None => (num_bones as u32, false),
            }
        };

        // 4. Pass 3: SDFベイク用パラメータの準備
        if is_dirty_mode {
            let list = self.active_dirty_bone_indices.as_ref().unwrap();
            let mut dirty_params = Vec::with_capacity(list.len());
            for &b in list {
                if (b as usize) < setup.bake_params.len() {
                    dirty_params.push(setup.bake_params[b as usize]);
                }
            }
            if let Some(ref buf) = self.dynamic_bake_params_buffer {
                self.context.queue.write_buffer(buf, 0, bytemuck::cast_slice(&dirty_params));
            }
        } else {
            if let Some(ref buf) = self.dynamic_bake_params_buffer {
                self.context.queue.write_buffer(buf, 0, bytemuck::cast_slice(&setup.bake_params));
            }
        }

        // 4. Pass 3: SDFベイク
        if let (Some(ref pipeline), Some(ref bg)) = (&self.dynamic_bake_pipeline, &self.dynamic_bake_bind_group) {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Dynamic SDF Bake Pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bg, &[]);
            let wg_x = setup.res.div_ceil(4);
            let wg_y = setup.res.div_ceil(4);
            let wg_z = (setup.res * dirty_count).div_ceil(4);
            pass.dispatch_workgroups(wg_x, wg_y, wg_z);
        }

        // 5. Pass 4: 3D テクスチャへの直接GPU内コピー
        let bytes_per_row_u64 = u64::from(setup.width).saturating_mul(4);
        let aligned_bytes_per_row = u32::try_from((bytes_per_row_u64.saturating_add(255)) & !255)
            .unwrap_or(0);
        if let Some(ref out_buf) = self.dynamic_sdf_output_buffer {
            if aligned_bytes_per_row > 0 {
                encoder.copy_buffer_to_texture(
                wgpu::TexelCopyBufferInfo {
                    buffer: out_buf,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(aligned_bytes_per_row),
                        rows_per_image: Some(setup.height),
                    },
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &self.bone_sdf_texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: setup.width,
                    height: setup.height,
                    depth_or_array_layers: setup.depth,
                },
            );
            }
        }

        self.dynamic_sdf_initial_baked = true;
    }

    fn recreate_collider_bind_group(&mut self) {
        self.collider_bind_group = self.context.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Collider Bind Group (Recreated with Bone SDF)"),
            layout: &self.shared.collision_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.vertex_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.collider_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.mesh_triangles_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.collider_params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.mesh_bounds_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.collider_group_bounds_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&self.bone_sdf_texture_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::Sampler(&self.bone_sdf_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: self.bone_info_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: self.bone_transform_buffer.as_entire_binding(),
                },
            ],
        });
    }

    fn recreate_edge_collision_bind_group(&mut self) {
        self.edge_collision_bind_group = self.context.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Edge Collision Bind Group (Recreated)"),
            layout: &self.shared.edge_collision_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.edge_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.vertex_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.collider_edge_hash.collider_edges_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.collider_edge_hash.cell_starts_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.collider_edge_hash.sorted_indices_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.edge_collision_params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: self.self_collision_accum_buffer.as_entire_binding(),
                },
            ],
        });
    }

    fn update_edge_collision_params(&self) {
        let edge_params = EdgeCollisionParams {
            cell_size: self.collider_edge_hash.cell_size,
            table_size: self.collider_edge_hash.table_size,
            num_cloth_edges: self.num_edges,
            num_collider_edges: self.collider_edge_hash.num_edges,
            edge_margin_scale: self.edge_margin_scale,
            edge_margin_offset: self.edge_margin_offset,
            _pad0: 0,
            _pad1: 0,
        };
        self.context.queue.write_buffer(
            &self.edge_collision_params_buffer,
            0,
            bytemuck::bytes_of(&edge_params),
        );
    }
    /// コライダー最適化およびリカバリーのオプションを設定する
    pub fn set_collider_options(
        &mut self,
        enable_cluster_culling: bool,
        enable_single_sided_recovery: bool,
        sweep_margin: f32,
    ) {
        let _ = self.execute(crate::replay_types::SimCommand::SetColliderOptions {
            enable_cluster_culling,
            enable_single_sided_recovery,
            sweep_margin_offset: sweep_margin,
        });
    }

    pub(crate) fn set_collider_options_raw(
        &mut self,
        enable_cluster_culling: bool,
        enable_single_sided_recovery: bool,
        sweep_margin: f32,
    ) {
        self.enable_collider_cluster_culling = enable_cluster_culling;
        self.enable_single_sided_recovery = enable_single_sided_recovery;
        self.collider_sweep_margin_offset = sweep_margin;
        self.upload_colliders();
    }

    pub(crate) fn upload_colliders(&mut self) {
        let mut need_recreate_collider_bg = false;
        let num_colliders = self.colliders.len() as u32;
        if num_colliders > 0 {
            let req_collider_bytes = (self.colliders.len() * std::mem::size_of::<GpuCollider>()) as u64;
            if self.collider_buffer.size() < req_collider_bytes {
                let min_bytes = (256 * std::mem::size_of::<GpuCollider>()) as u64;
                self.collider_buffer = self.context.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("TareminCloth Collider Buffer (Resized)"),
                    size: req_collider_bytes.max(min_bytes),
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                need_recreate_collider_bg = true;
            }
            self.context.queue.write_buffer(
                &self.collider_buffer,
                0,
                bytemuck::cast_slice(&self.colliders),
            );
        }

        let num_mesh_triangles = self.mesh_triangles.len() as u32;
        if num_mesh_triangles > 0 {
            // クラスタカリング効率向上のため、三角形重心のMorton Code順に空間ソート
            let mut bmin = [f32::MAX; 3];
            let mut bmax = [f32::MIN; 3];
            for t in &self.mesh_triangles {
                let c = [
                    (t.p0[0] + t.p1[0] + t.p2[0]) / 3.0,
                    (t.p0[1] + t.p1[1] + t.p2[1]) / 3.0,
                    (t.p0[2] + t.p1[2] + t.p2[2]) / 3.0,
                ];
                for ax in 0..3 {
                    bmin[ax] = bmin[ax].min(c[ax]);
                    bmax[ax] = bmax[ax].max(c[ax]);
                }
            }
            let inv_ext = [
                1.0 / (bmax[0] - bmin[0]).max(1e-5),
                1.0 / (bmax[1] - bmin[1]).max(1e-5),
                1.0 / (bmax[2] - bmin[2]).max(1e-5),
            ];
            self.mesh_triangles.sort_by_cached_key(|t| {
                let c = [
                    (t.p0[0] + t.p1[0] + t.p2[0]) / 3.0,
                    (t.p0[1] + t.p1[1] + t.p2[1]) / 3.0,
                    (t.p0[2] + t.p1[2] + t.p2[2]) / 3.0,
                ];
                crate::mesh::morton_code_3d(c, bmin, inv_ext)
            });

            let req_tris_bytes = (self.mesh_triangles.len() * std::mem::size_of::<GpuMeshTriangle>()) as u64;
            if self.mesh_triangles_buffer.size() < req_tris_bytes {
                let min_bytes = (65536 * std::mem::size_of::<GpuMeshTriangle>()) as u64;
                self.mesh_triangles_buffer = self.context.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("TareminCloth Mesh Triangles Buffer (Resized)"),
                    size: req_tris_bytes.max(min_bytes),
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                need_recreate_collider_bg = true;
            }
            self.context.queue.write_buffer(
                &self.mesh_triangles_buffer,
                0,
                bytemuck::cast_slice(&self.mesh_triangles),
            );

            // 軽量境界球（中心vec3 + 外接半径f32）の事前計算とアップロード
            let mut bounds = Vec::with_capacity(self.mesh_triangles.len());
            for t in &self.mesh_triangles {
                let cx = (t.p0[0] + t.p1[0] + t.p2[0]) / 3.0;
                let cy = (t.p0[1] + t.p1[1] + t.p2[1]) / 3.0;
                let cz = (t.p0[2] + t.p1[2] + t.p2[2]) / 3.0;
                let d0 = (t.p0[0] - cx).powi(2) + (t.p0[1] - cy).powi(2) + (t.p0[2] - cz).powi(2);
                let d1 = (t.p1[0] - cx).powi(2) + (t.p1[1] - cy).powi(2) + (t.p1[2] - cz).powi(2);
                let d2 = (t.p2[0] - cx).powi(2) + (t.p2[1] - cy).powi(2) + (t.p2[2] - cz).powi(2);
                let r = d0.max(d1).max(d2).sqrt() + t.thickness;
                bounds.push([cx, cy, cz, r]);
            }
            let req_bounds_bytes = (bounds.len() * std::mem::size_of::<[f32; 4]>()) as u64;
            if self.mesh_bounds_buffer.size() < req_bounds_bytes {
                let min_bytes = (65536 * std::mem::size_of::<[f32; 4]>()) as u64;
                self.mesh_bounds_buffer = self.context.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("TareminCloth Mesh Bounds Buffer (Resized)"),
                    size: req_bounds_bytes.max(min_bytes),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                need_recreate_collider_bg = true;
            }
            self.context.queue.write_buffer(
                &self.mesh_bounds_buffer,
                0,
                bytemuck::cast_slice(&bounds),
            );

            // 16面クラスタごとの階層境界球の事前計算とアップロード
            let num_clusters = num_mesh_triangles.div_ceil(16);
            let mut group_bounds = Vec::with_capacity(num_clusters as usize);
            for g in 0..num_clusters {
                let start = (g * 16) as usize;
                let end = ((g * 16 + 16) as usize).min(bounds.len());
                let chunk = &bounds[start..end];
                let (mut min_x, mut min_y, mut min_z) = (f32::MAX, f32::MAX, f32::MAX);
                let (mut max_x, mut max_y, mut max_z) = (f32::MIN, f32::MIN, f32::MIN);
                for b in chunk {
                    min_x = min_x.min(b[0] - b[3]);
                    min_y = min_y.min(b[1] - b[3]);
                    min_z = min_z.min(b[2] - b[3]);
                    max_x = max_x.max(b[0] + b[3]);
                    max_y = max_y.max(b[1] + b[3]);
                    max_z = max_z.max(b[2] + b[3]);
                }
                let g_cx = (min_x + max_x) * 0.5;
                let g_cy = (min_y + max_y) * 0.5;
                let g_cz = (min_z + max_z) * 0.5;
                let g_r = ((max_x - min_x).powi(2) + (max_y - min_y).powi(2) + (max_z - min_z).powi(2)).sqrt() * 0.5;
                group_bounds.push([g_cx, g_cy, g_cz, g_r]);
            }
            if !group_bounds.is_empty() {
                let req_group_bytes = (group_bounds.len() * std::mem::size_of::<[f32; 4]>()) as u64;
                if self.collider_group_bounds_buffer.size() < req_group_bytes {
                    let min_bytes = (65536usize.div_ceil(16) * std::mem::size_of::<[f32; 4]>()) as u64;
                    self.collider_group_bounds_buffer = self.context.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("TareminCloth Collider Group Bounds Buffer (Resized)"),
                        size: req_group_bytes.max(min_bytes),
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    need_recreate_collider_bg = true;
                }
                self.context.queue.write_buffer(
                    &self.collider_group_bounds_buffer,
                    0,
                    bytemuck::cast_slice(&group_bounds),
                );
            }
        }
        if need_recreate_collider_bg {
            self.recreate_collider_bind_group();
        }

        // コライダー稜線の一意抽出および空間ハッシュの構築・更新
        let collider_edges = extract_collider_edges(&self.mesh_triangles);
        let old_edges_buf_size = self.collider_edge_hash.collider_edges_buffer.size();
        let old_indices_buf_size = self.collider_edge_hash.sorted_indices_buffer.size();

        self.collider_edge_hash.upload(&self.context, &collider_edges);

        if self.collider_edge_hash.collider_edges_buffer.size() != old_edges_buf_size
            || self.collider_edge_hash.sorted_indices_buffer.size() != old_indices_buf_size
        {
            self.recreate_edge_collision_bind_group();
        }

        self.update_edge_collision_params();

        let num_clusters = if num_mesh_triangles > 0 { num_mesh_triangles.div_ceil(16) } else { 0 };
        let params = CollisionParams {
            num_vertices: self.num_vertices,
            num_colliders,
            num_mesh_triangles,
            num_clusters,
            dt: 0.016 / 20.0,
            edge_margin_scale: self.edge_margin_scale,
            edge_margin_offset: self.edge_margin_offset,
            enable_cluster_culling: if self.enable_collider_cluster_culling { 1 } else { 0 },
            enable_single_sided_recovery: if self.enable_single_sided_recovery { 1 } else { 0 },
            sweep_margin_offset: self.collider_sweep_margin_offset,
            num_bones: self.bone_infos.len() as u32,
            enable_bone_sdf: if self.enable_bone_sdf { 1 } else { 0 },
        };
        self.context.queue.write_buffer(
            &self.collider_params_buffer,
            0,
            bytemuck::bytes_of(&params),
        );
    }

    /// 動的ピンを設定・更新する
    pub fn set_pin_target(&mut self, vertex_idx: u32, target_pos: [f32; 3], weight: f32) {
        self.set_pin_target_raw(vertex_idx, target_pos, weight);
        self.pending_pins_dirty = true;
    }

    pub(crate) fn set_pin_target_raw(&mut self, vertex_idx: u32, target_pos: [f32; 3], weight: f32) {
        if vertex_idx < self.num_vertices {
            self.dynamic_pins.insert(
                vertex_idx,
                GpuPinConstraint {
                    vertex_idx,
                    weight,
                    _pad: [0.0; 2],
                    target_pos,
                    _pad2: 0.0,
                },
            );
            self.upload_pins();

            let clamped_w = if weight.is_finite() { weight.clamp(0.0, 1.0) } else { 0.0 };
            // ピンウェイトに応じた連続的な質量ブレンド (w=0: 不変, w=1: 完全固定)。
            // 旧仕様の weight > 0.5 二値判定は、連続スライダー・減衰に対する
            // 不連続応答 (0.49/0.51 での重力・衝突挙動の反転) を招くため廃止。
            let orig_m = self.original_inv_masses[vertex_idx as usize];
            let new_inv_m = orig_m * (1.0 - clamped_w);
            let offset = (vertex_idx as usize * std::mem::size_of::<crate::mesh::GpuVertex>() + 12) as u64;
            self.context.queue.write_buffer(&self.vertex_buffer, offset, bytemuck::bytes_of(&new_inv_m));
        }
    }

    /// 複数の動的ピンを一括設定・更新する (単一upload_pinsで確定)。
    /// 長さ不一致時は最短に切り詰め、範囲外頂点は無視する。
    pub fn set_pin_targets_batch(
        &mut self,
        indices: &[u32],
        targets: &[[f32; 3]],
        weights: &[f32],
    ) {
        self.set_pin_targets_batch_raw(indices, targets, weights);
        self.pending_pins_dirty = true;
    }

    pub(crate) fn set_pin_targets_batch_raw(
        &mut self,
        indices: &[u32],
        targets: &[[f32; 3]],
        weights: &[f32],
    ) {
        let count = indices.len().min(targets.len()).min(weights.len());
        for i in 0..count {
            let vertex_idx = indices[i];
            if vertex_idx < self.num_vertices {
                self.dynamic_pins.insert(
                    vertex_idx,
                    GpuPinConstraint {
                        vertex_idx,
                        weight: weights[i],
                        _pad: [0.0; 2],
                        target_pos: targets[i],
                        _pad2: 0.0,
                    },
                );
                let clamped_w = if weights[i].is_finite() {
                    weights[i].clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let orig_m = self.original_inv_masses[vertex_idx as usize];
                let new_inv_m = orig_m * (1.0 - clamped_w);
                let offset =
                    (vertex_idx as usize * std::mem::size_of::<crate::mesh::GpuVertex>() + 12) as u64;
                self.context.queue.write_buffer(
                    &self.vertex_buffer,
                    offset,
                    bytemuck::bytes_of(&new_inv_m),
                );
            }
        }
        self.upload_pins();
    }

    /// 指定頂点の動的ピンを解除する
    pub fn release_pin(&mut self, vertex_idx: u32) {
        self.release_pin_raw(vertex_idx);
        self.pending_pins_dirty = true;
    }

    pub(crate) fn release_pin_raw(&mut self, vertex_idx: u32) {
        if self.dynamic_pins.remove(&vertex_idx).is_some() {
            self.upload_pins();
            if (vertex_idx as usize) < self.original_inv_masses.len() {
                let orig_m = self.original_inv_masses[vertex_idx as usize];
                let offset = (vertex_idx as usize * std::mem::size_of::<crate::mesh::GpuVertex>() + 12) as u64;
                self.context.queue.write_buffer(&self.vertex_buffer, offset, bytemuck::bytes_of(&orig_m));
            }
        }
    }

    /// 複数の動的ピンを一括解除する (GPU転送・upload_pinsは末尾で1回のみ実行)。
    pub fn release_pins_batch(&mut self, indices: &[u32]) {
        self.release_pins_batch_raw(indices);
        self.pending_pins_dirty = true;
    }

    pub(crate) fn release_pins_batch_raw(&mut self, indices: &[u32]) {
        let mut removed_any = false;
        for &vertex_idx in indices {
            if self.dynamic_pins.remove(&vertex_idx).is_some() {
                removed_any = true;
                if (vertex_idx as usize) < self.original_inv_masses.len() {
                    let orig_m = self.original_inv_masses[vertex_idx as usize];
                    let offset = (vertex_idx as usize * std::mem::size_of::<crate::mesh::GpuVertex>() + 12) as u64;
                    self.context.queue.write_buffer(&self.vertex_buffer, offset, bytemuck::bytes_of(&orig_m));
                }
            }
        }
        if removed_any {
            self.upload_pins();
        }
    }

    /// すべての動的ピンを解除する
    pub fn clear_dynamic_pins(&mut self) {
        self.clear_dynamic_pins_raw();
        self.pending_pins_dirty = true;
    }

    pub(crate) fn clear_dynamic_pins_raw(&mut self) {
        for &v_idx in self.dynamic_pins.keys() {
            if (v_idx as usize) < self.original_inv_masses.len() {
                let orig_m = self.original_inv_masses[v_idx as usize];
                let offset = (v_idx as usize * std::mem::size_of::<crate::mesh::GpuVertex>() + 12) as u64;
                self.context.queue.write_buffer(&self.vertex_buffer, offset, bytemuck::bytes_of(&orig_m));
            }
        }
        self.dynamic_pins.clear();
        self.upload_pins();
    }

    /// 特定頂点の逆質量 (inv_mass) を動的に更新する (GPUバッファへの即時反映)。
    /// original_inv_masses も更新され、動的ピン解除時の基準値となる。
    pub fn set_vertex_inv_masses(&mut self, indices: &[u32], inv_masses: &[f32]) {
        self.flush_pending_inputs();
        self.set_vertex_inv_masses_raw(indices, inv_masses);
        if self.debug_recorder.is_recording() {
            let count = indices.len().min(inv_masses.len());
            let entries: Vec<crate::replay_types::InvMassRecord> = (0..count)
                .filter(|&i| (indices[i] as usize) < self.num_vertices as usize)
                .map(|i| crate::replay_types::InvMassRecord {
                    vertex_idx: indices[i],
                    inv_mass: inv_masses[i],
                })
                .collect();
            if !entries.is_empty() {
                self.debug_recorder.push_command(
                    crate::replay_types::SimCommand::SetVertexInvMasses { entries },
                );
            }
        }
    }

    pub(crate) fn set_vertex_inv_masses_raw(&mut self, indices: &[u32], inv_masses: &[f32]) {
        let count = indices.len().min(inv_masses.len());
        for i in 0..count {
            let v_idx = indices[i];
            let inv_m = inv_masses[i];
            if (v_idx as usize) < self.num_vertices as usize {
                if (v_idx as usize) < self.original_inv_masses.len() {
                    self.original_inv_masses[v_idx as usize] = inv_m;
                }
                let effective_inv_m = if let Some(pin) = self.dynamic_pins.get(&v_idx) {
                    let clamped_w = if pin.weight.is_finite() { pin.weight.clamp(0.0, 1.0) } else { 0.0 };
                    inv_m * (1.0 - clamped_w)
                } else {
                    inv_m
                };
                let offset = (v_idx as usize * std::mem::size_of::<crate::mesh::GpuVertex>() + 12) as u64;
                self.context.queue.write_buffer(&self.vertex_buffer, offset, bytemuck::bytes_of(&effective_inv_m));
            }
        }
    }

    /// 頂点の現在の基準逆質量 (original_inv_masses) を取得する
    pub fn get_vertex_inv_masses(&self) -> Vec<f32> {
        self.original_inv_masses.clone()
    }

    fn rebind_pins(&mut self) {
        self.pin_bind_group = self.context.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("TareminCloth Pin Bind Group (Rebound)"),
            layout: &self.shared.pin_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.vertex_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.pin_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.pin_params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.params_buffer.as_entire_binding(),
                },
            ],
        });
    }

    pub(crate) fn upload_pins(&mut self) {
        let pin_vec: Vec<GpuPinConstraint> = self.dynamic_pins.values().copied().collect();
        let num_pins = pin_vec.len() as u32;

        if num_pins as usize > self.pin_buffer_capacity {
            let new_capacity = (num_pins as usize).next_power_of_two().max(8192);
            let pin_buffer_size = (new_capacity * std::mem::size_of::<GpuPinConstraint>()) as u64;
            self.pin_buffer = self.context.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("TareminCloth Pin Buffer (Resized)"),
                size: pin_buffer_size,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.pin_buffer_capacity = new_capacity;
            self.rebind_pins();
        }

        let write_count = (num_pins as usize).min(self.pin_buffer_capacity);
        if write_count > 0 {
            self.context.queue.write_buffer(
                &self.pin_buffer,
                0,
                bytemuck::cast_slice(&pin_vec[..write_count]),
            );
        }

        let pin_params = PinParams {
            num_pins: write_count as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        self.context.queue.write_buffer(
            &self.pin_params_buffer,
            0,
            bytemuck::bytes_of(&pin_params),
        );
    }

    /// コンパクトリードバックの有効/無効を設定する (true: 12B/頂点, false: 48B/頂点)
    pub fn set_enable_compact_readback(&mut self, enable: bool) {
        self.enable_compact_readback = enable;
    }

    /// ソルバーモードを設定する (0: Coloring, 1: Atomic Jacobi)。
    /// ATOMIC への初回切り替え時は共有パイプラインの遅延生成のため
    /// 約 0.5 秒のヒッチが発生する。
    pub fn set_solver_mode(&mut self, mode: u32) {
        self.set_solver_mode_raw(mode);
        self.pending_config_dirty = true;
    }

    pub(crate) fn set_solver_mode_raw(&mut self, mode: u32) {
        if mode == 1 {
            self.shared.ensure_atomic();
        }
        self.solver_mode = mode;
    }

    /// ワークグループサイズを設定する（共有パイプラインを差し替えて実効サイズを同期）
    pub fn set_workgroup_size(&mut self, wg_size: u32) {
        self.set_workgroup_size_raw(wg_size);
        self.pending_config_dirty = true;
    }

    pub(crate) fn set_workgroup_size_raw(&mut self, wg_size: u32) {
        let normalized = crate::simulation::pipeline_cache::normalize_workgroup_size(wg_size);
        if normalized != self.shared.workgroup_size {
            let (shared, _) = crate::simulation::pipeline_cache::get_or_create_shared(&self.context, normalized);
            self.shared = shared;
        }
        self.workgroup_size = self.shared.workgroup_size;
    }

    /// ドレープガイド有効フラグを設定する
    pub fn set_enable_wrinkle_field(&mut self, enable: bool) {
        let _ = self.execute(crate::replay_types::SimCommand::SetWrinkleFieldEnabled { enabled: enable });
    }

    pub(crate) fn set_enable_wrinkle_field_raw(&mut self, enable: bool) {
        if enable {
            self.shared.ensure_wrinkle_field();
        }
        self.enable_wrinkle_field = enable;
        self.wrinkle_field_params.enabled = if enable { 1 } else { 0 };
        if let Some(ref buffer) = self.wrinkle_field_params_buffer {
            self.context.queue.write_buffer(buffer, 0, bytemuck::bytes_of(&self.wrinkle_field_params));
        }
    }

    /// ドレープガイド有効フラグを取得する
    pub fn wrinkle_field_enabled(&self) -> bool {
        self.enable_wrinkle_field
    }

    /// ドレープガイドのメタパラメータを設定する
    pub fn set_wrinkle_field_params(&mut self, params: &WrinkleFieldParams) {
        let _ = self.execute(crate::replay_types::SimCommand::SetWrinkleFieldParams { params: *params });
    }

    pub(crate) fn set_wrinkle_field_params_raw(&mut self, params: &WrinkleFieldParams) {
        self.wrinkle_field_params = *params;
        self.wrinkle_field_params.enabled = if self.enable_wrinkle_field { 1 } else { 0 };
        if let Some(ref buffer) = self.wrinkle_field_params_buffer {
            self.context.queue.write_buffer(buffer, 0, bytemuck::bytes_of(&self.wrinkle_field_params));
        }
    }

    /// ドレープガイドの2D-SDFテクスチャ（円柱UV展開テクスチャ: RGBA8Unorm）を設定し、GPUテクスチャおよびBindGroupを更新する
    pub fn set_wrinkle_field_texture_2d(
        &mut self,
        width: u32,
        height: u32,
        rgba_bytes: &[u8],
        z_min: f32,
        z_max: f32,
        r_min: f32,
        r_max: f32,
    ) {
        self.flush_pending_inputs();
        self.set_wrinkle_field_texture_2d_raw(width, height, rgba_bytes, z_min, z_max, r_min, r_max);
        if self.debug_recorder.is_recording() {
            if width == 0 || height == 0 || rgba_bytes.is_empty() {
                self.debug_recorder.asset_cache.wrinkle_texture = None;
                self.debug_recorder
                    .push_command(crate::replay_types::SimCommand::ClearWrinkleFieldTexture);
            } else {
                let asset_id = self.debug_recorder.assets.insert_wrinkle_texture_2d(
                    width,
                    height,
                    rgba_bytes,
                    [z_min, z_max],
                    [r_min, r_max],
                );
                self.debug_recorder.asset_cache.wrinkle_texture =
                    Some((self.wrinkle_texture_generation, asset_id.clone()));
                self.debug_recorder.push_command(
                    crate::replay_types::SimCommand::SetWrinkleFieldTexture2d { asset_id },
                );
            }
        }
    }

    pub(crate) fn set_wrinkle_field_texture_2d_raw(
        &mut self,
        width: u32,
        height: u32,
        rgba_bytes: &[u8],
        z_min: f32,
        z_max: f32,
        r_min: f32,
        r_max: f32,
    ) {
        self.wrinkle_texture_generation = self.wrinkle_texture_generation.wrapping_add(1);
        if width == 0 || height == 0 || rgba_bytes.is_empty() {
            self.wrinkle_texture = None;
            self.wrinkle_texture_view = None;
            self.wrinkle_field_bind_group = None;
            self.wrinkle_texture_dims = None;
            self.wrinkle_texture_snapshot = None;
            self.wrinkle_field_params.use_texture = 0;
            if let Some(ref buffer) = self.wrinkle_field_params_buffer {
                self.context.queue.write_buffer(
                    buffer,
                    0,
                    bytemuck::bytes_of(&self.wrinkle_field_params),
                );
            }
            return;
        }
        self.wrinkle_texture_snapshot = Some(crate::replay_types::WrinkleTextureSnapshot {
            width,
            height,
            rgba_bytes: rgba_bytes.to_vec(),
            z_range: [z_min, z_max],
            r_range: [r_min, r_max],
        });

        // 同一寸法の高速パス: テクスチャ・ビュー・BindGroup を再生成せず中身だけ更新する。
        // インタラクティブ編集中のフルベイク連打時のオブジェクト churn と hitch を除去する。
        // BindGroup はテクスチャビューを参照しているため、ビュー不変＝再生成不要。
        if self.wrinkle_texture_dims == Some((width, height))
            && self.wrinkle_texture.is_some()
            && self.wrinkle_field_bind_group.is_some()
        {
            let texture_size = wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            };
            self.context.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: self.wrinkle_texture.as_ref().unwrap(),
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                rgba_bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4 * width),
                    rows_per_image: Some(height),
                },
                texture_size,
            );
            self.wrinkle_field_params.z_range = [z_min, z_max];
            self.wrinkle_field_params.r_range = [r_min, r_max];
            self.wrinkle_field_params.use_texture = 1;
            if let Some(ref buffer) = self.wrinkle_field_params_buffer {
                self.context.queue.write_buffer(
                    buffer,
                    0,
                    bytemuck::bytes_of(&self.wrinkle_field_params),
                );
            }
            return;
        }

        let device = &self.context.device;
        let queue = &self.context.queue;

        // 2D テクスチャの生成
        let texture_size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Wrinkle Field 2D Texture"),
            size: texture_size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        // データをGPUテクスチャに書き込み
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            rgba_bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * width),
                rows_per_image: Some(height),
            },
            texture_size,
        );

        let texture_view = texture.create_view(&wgpu::TextureViewDescriptor::default());

        if self.wrinkle_sampler.is_none() {
            let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("Wrinkle Field 2D Sampler"),
                address_mode_u: wgpu::AddressMode::Repeat,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                address_mode_w: wgpu::AddressMode::ClampToEdge,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::FilterMode::Nearest,
                ..Default::default()
            });
            self.wrinkle_sampler = Some(sampler);
        }

        self.wrinkle_field_params.z_range = [z_min, z_max];
        self.wrinkle_field_params.r_range = [r_min, r_max];
        self.wrinkle_field_params.use_texture = 1;

        if self.wrinkle_field_params_buffer.is_none() {
            use wgpu::util::DeviceExt;
            let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Wrinkle Field Params Buffer"),
                contents: bytemuck::bytes_of(&self.wrinkle_field_params),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            self.wrinkle_field_params_buffer = Some(params_buf);
        } else if let Some(ref buffer) = self.wrinkle_field_params_buffer {
            queue.write_buffer(buffer, 0, bytemuck::bytes_of(&self.wrinkle_field_params));
        }

        // BindGroup の作成
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Wrinkle Field Bind Group"),
            layout: &self.shared.wrinkle_field_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.vertex_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&texture_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(self.wrinkle_sampler.as_ref().unwrap()),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.wrinkle_field_params_buffer.as_ref().unwrap().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.params_buffer.as_entire_binding(),
                },
            ],
        });

        self.wrinkle_texture = Some(texture);
        self.wrinkle_texture_view = Some(texture_view);
        self.wrinkle_field_bind_group = Some(bind_group);
        self.wrinkle_texture_dims = Some((width, height));
    }
}

#[inline]
fn smoothstep01(t: f32) -> f32 {
    let x = t.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

#[inline]
fn mat4_mul(a: &[[f32; 4]; 4], b: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0.0f32; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            out[i][j] = a[i][0] * b[0][j]
                + a[i][1] * b[1][j]
                + a[i][2] * b[2][j]
                + a[i][3] * b[3][j];
        }
    }
    out
}

#[inline]
fn mat4_transpose(m: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0.0f32; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            out[i][j] = m[j][i];
        }
    }
    out
}

impl Drop for GpuClothSimulator {
    fn drop(&mut self) {
        // GPUキューの未完了コマンド（特にWARP/ソフトウェアアダプタ環境下での非同期実行）
        // を待機し、バッファ破棄時のuse-after-freeアクセス違反（SIGSEGV）を防止する
        self.context.device.poll(wgpu::Maintain::Wait);
    }
}

