pub mod context;
pub mod config;
pub mod mesh;
pub mod coloring;
pub use coloring::color_edge_pairs;
pub mod geometry;
pub use geometry::{
    find_mesh_collider_intersections, find_proximity_violations,
    find_triangle_intersection_segments, find_triangle_intersection_segments_with_sewing,
    find_triangle_intersections, find_triangle_intersections_with_sewing, tri_tri_intersect,
    tri_tri_intersection_segment,
};
pub mod pair_audit;
pub use pair_audit::{audit_pairs, AuditResult};
pub mod smooth;
pub mod spatial_hash;
pub mod simulation;
pub mod virtual_mesh;
pub mod replay_types;
pub mod debug_recorder;
pub mod replay;
pub mod renderer;
pub mod sdf_baker;
pub mod geometry_2d;
pub mod pattern_remesh;
pub mod quad_remesh;

pub use geometry_2d::{polygon_signed_area_2d, triangle_signed_area_2d};
pub use pattern_remesh::remesh_pattern_2d_core;
pub use quad_remesh::{
    remesh_cloth_to_quad_3d_core, remesh_cloth_to_quad_3d_ext_core,
    remesh_cloth_to_quad_3d_with_internals_core, QuadRemeshOptions, QuadRemeshOutput,
};

pub use context::{GpuBufferLimits, GpuContext, GpuContextError, GpuDeviceInfo};
pub use config::SimConfig;
pub use mesh::{ClothMesh, GpuBendingConstraint, GpuCollider, GpuDistanceConstraint, GpuMeshTriangle, GpuPinConstraint, GpuSewingConstraint, GpuVertex, SimParams, areal_inv_masses, compute_combined_inv_masses};
pub use smooth::{
    TENSION_EXPAND, GRAB_PIN_THRESHOLD,
    FALLOFF_SMOOTH, FALLOFF_SPHERE, FALLOFF_SHARP, FALLOFF_LINEAR, FALLOFF_CONSTANT,
    build_adjacency_csr, laplacian_smooth_targets, radial_expand_targets,
    falloff_weights, verts_in_brush, depth_keep_mask, select_grab_pins,
    radial_adjust, radial_adjust_with_scale, grab_drag_targets, ray_plane_hit,
};
pub use simulation::{DynamicBoneSdfSetup, GpuClothSimulator};
pub use simulation::types::{GpuBoneInfo, GpuBoneTransform, GpuBoneTriangleSource, GpuSkinningVertex};
pub use debug_recorder::SimulationDebugRecorder;
pub use replay::{slice_debug_log, DebugLogData, ReplayOverrides, ReplaySession};
pub use replay_types::{
    AssetId, AssetPayload, AssetStore, BoneFrameState, CheckpointAssetCache, DebugRecordOptions,
    EdgeStiffnessRecord, ElasticScaleRecord, FrameRecord, FrameStats, InvMassRecord, JsonlRecord,
    MeshColliderGroup, PinRecord, PrimitiveColliderRecord, SimCheckpoint, SimCommand,
    SimDynamicState, SimInitSpec, WrinkleTextureSnapshot, DEBUG_LOG_VERSION,
};
pub use renderer::{
    render_mesh_to_buffer, render_mesh_to_png_file, render_scene_to_buffer,
    render_scene_to_png_file, RenderOptions, RenderResult, SceneData,
};
pub use sdf_baker::{
    bake_bone_sdf_gpu, bake_bone_sdf_gpu_ext, bake_mesh_sdf_coarse, bake_mesh_sdf_coarse_ext,
    bake_mesh_sdf_gpu, bake_mesh_sdf_gpu_ext, bake_mesh_sdf_hierarchical,
    bake_mesh_sdf_hierarchical_ext, close_open_boundary_loops, close_open_boundary_loops_mesh,
    BoneInput, GpuBakeMeshParams, GpuBakeMeshTriangle, GpuHierFineParams, GpuMeshSdfBakeResult,
    GpuMeshSdfCoarseResult, GpuBakeParams, GpuBakeTriangle, GpuBoneSdfBakeResult,
    MESH_SDF_HIER_RATIO, MESH_SDF_HIER_SLAB_LAYERS,
};

