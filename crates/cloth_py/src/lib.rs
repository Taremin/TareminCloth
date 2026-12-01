use numpy::{
    PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3, PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use cloth_core::{
    compute_combined_inv_masses as core_combined_inv_masses,
    audit_pairs as core_audit_pairs,
    find_mesh_collider_intersections as core_mesh_collider_intersections,
    find_proximity_violations as core_proximity_violations,
    find_triangle_intersection_segments_with_sewing as core_triangle_intersection_segments_with_sewing,
    find_triangle_intersections_with_sewing as core_triangle_intersections_with_sewing,
    bake_bone_sdf_gpu_ext as core_bake_bone_sdf_gpu_ext,
    bake_mesh_sdf_gpu_ext as core_bake_mesh_sdf_gpu_ext,
    bake_mesh_sdf_hierarchical_ext as core_bake_mesh_sdf_hierarchical_ext,
    BoneInput, ClothMesh, DynamicBoneSdfSetup,
    color_edge_pairs as core_color_edge_pairs,
    tri_tri_intersect as core_tri_tri_intersect,
    tri_tri_intersection_segment as core_tri_tri_intersection_segment,
    GpuBakeParams, GpuBoneInfo, GpuBoneTransform, GpuBoneTriangleSource, GpuClothSimulator,
    GpuContext, GpuMeshTriangle, GpuSkinningVertex,
    build_adjacency_csr as core_build_adjacency_csr,
    laplacian_smooth_targets as core_smooth_targets,
    radial_expand_targets as core_expand_targets,
    falloff_weights as core_falloff_weights,
    verts_in_brush as core_verts_in_brush,
    depth_keep_mask as core_depth_keep_mask,
    select_grab_pins as core_select_grab_pins,
    radial_adjust as core_radial_adjust,
    grab_drag_targets as core_grab_drag_targets,
    ray_plane_hit as core_ray_plane_hit,
    remesh_pattern_2d_core as core_remesh_pattern_2d,
    remesh_cloth_to_quad_3d_core as core_remesh_cloth_to_quad_3d,
    remesh_cloth_to_quad_3d_with_internals_core as core_remesh_cloth_to_quad_3d_with_internals,
    QuadRemeshOptions as CoreQuadRemeshOptions,
    QuadRemeshOutput as CoreQuadRemeshOutput,
    ReplayOverrides,
    ReplaySession as CoreReplaySession,
    SimInitSpec,
    slice_debug_log as core_slice_debug_log,
};

/// GPUが利用可能かどうかを判定する
#[pyfunction]
fn is_gpu_available() -> bool {
    GpuContext::get_or_init().is_ok()
}

/// GPUデバイス名を取得する
#[pyfunction]
fn get_gpu_device_name() -> PyResult<String> {
    match GpuContext::get_or_init() {
        Ok(ctx) => {
            let info = ctx.get_adapter_info();
            Ok(info.name)
        }
        Err(e) => Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
            "GPU Contextの初期化に失敗しました: {e}"
        ))),
    }
}

/// 利用可能なGPUデバイスの一覧を取得する
#[pyfunction]
#[pyo3(signature = (backend=None))]
fn get_available_gpu_devices<'py>(
    py: Python<'py>,
    backend: Option<String>,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let backend_str = backend.as_deref();
    let devices = GpuContext::enumerate_available_devices(backend_str);
    let mut list = Vec::with_capacity(devices.len());
    for dev in devices {
        let dict = PyDict::new(py);
        dict.set_item("index", dev.index)?;
        dict.set_item("name", dev.name)?;
        dict.set_item("backend", dev.backend)?;
        dict.set_item("device_type", dev.device_type)?;
        dict.set_item("driver", dev.driver)?;
        list.push(dict);
    }
    Ok(list)
}

/// GPUバックエンドおよびデバイスを指定してGPUコンテキストを初期化・再設定する
#[pyfunction]
#[pyo3(signature = (backend=None, device_index=None))]
fn set_gpu_device(backend: Option<String>, device_index: Option<usize>) -> PyResult<()> {
    let backend_str = backend.as_deref();
    GpuContext::init_or_reset(backend_str, device_index).map_err(|e| {
        pyo3::exceptions::PyRuntimeError::new_err(format!("GPU再初期化に失敗しました: {e}"))
    })?;
    Ok(())
}

/// 現在アクティブなGPUデバイス情報を取得する
#[pyfunction]
fn get_current_gpu_device<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let dev = GpuContext::get_current_device_info().map_err(|e| {
        pyo3::exceptions::PyRuntimeError::new_err(format!("GPUデバイス情報の取得に失敗しました: {e}"))
    })?;
    let dict = PyDict::new(py);
    dict.set_item("index", dev.index)?;
    dict.set_item("name", dev.name)?;
    dict.set_item("backend", dev.backend)?;
    dict.set_item("device_type", dev.device_type)?;
    dict.set_item("driver", dev.driver)?;
    Ok(dict)
}

/// 現在のデバイスのバッファ関連上限値を取得する。
/// wgpu デフォルト下限（256MiB）ではなく実効値（アダプタ上限）を返す。
/// 戻り値: {"max_buffer_size": int (bytes), "max_storage_buffer_binding_size": int (bytes),
///          "max_texture_dimension_3d": int, "max_sdf_bytes": int (bytes), "max_sdf_mb": int (MB)}
#[pyfunction]
fn get_device_buffer_limits<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let lim = GpuContext::get_device_buffer_limits().map_err(|e| {
        pyo3::exceptions::PyRuntimeError::new_err(format!("GPUバッファ上限の取得に失敗しました: {e}"))
    })?;
    let max_sdf_bytes = lim.max_buffer_size.min(lim.max_storage_buffer_binding_size);
    let dict = PyDict::new(py);
    dict.set_item("max_buffer_size", lim.max_buffer_size)?;
    dict.set_item(
        "max_storage_buffer_binding_size",
        lim.max_storage_buffer_binding_size,
    )?;
    dict.set_item("max_texture_dimension_3d", lim.max_texture_dimension_3d)?;
    dict.set_item("max_sdf_bytes", max_sdf_bytes)?;
    dict.set_item("max_sdf_mb", max_sdf_bytes / (1024 * 1024))?;
    Ok(dict)
}

/// シーン（布メッシュ、縫合スプリング、コライダー）をUnlit/シェーディングで描画してPNG保存する
/// 戻り値: 赤色（裏面露出）ピクセル数
#[pyfunction]
#[pyo3(signature = (
    filepath,
    positions,
    faces,
    sewing_springs=None,
    mesh_colliders=None,
    width=800,
    height=600,
    camera_pos=None,
    camera_target=None,
    fov=45.0,
    draw_wireframe=true,
    wire_width=1.0,
    wireframe_only=false,
    wire_color=None,
    collider_color=None,
    sewing_color=None,
    vertex_colors=None,
    extra_lines=None,
    voxels=None,
    voxel_screen_size=None,
    face_colors=None,
    front_color=None,
    back_color=None,
    extra_line_width=2.0
))]
fn render_scene_to_png<'py>(
    _py: Python<'py>,
    filepath: &str,
    positions: PyReadonlyArray2<f32>,
    faces: PyReadonlyArray2<u32>,
    sewing_springs: Option<PyReadonlyArray2<u32>>,
    mesh_colliders: Option<PyReadonlyArray2<f32>>,
    width: u32,
    height: u32,
    camera_pos: Option<[f32; 3]>,
    camera_target: Option<[f32; 3]>,
    fov: f32,
    draw_wireframe: bool,
    wire_width: f32,
    wireframe_only: bool,
    wire_color: Option<[u8; 3]>,
    collider_color: Option<[u8; 3]>,
    sewing_color: Option<[u8; 3]>,
    vertex_colors: Option<PyReadonlyArray2<u8>>,
    extra_lines: Option<PyReadonlyArray2<f32>>,
    voxels: Option<PyReadonlyArray2<f32>>,
    voxel_screen_size: Option<f32>,
    face_colors: Option<PyReadonlyArray2<u8>>,
    front_color: Option<[u8; 3]>,
    back_color: Option<[u8; 3]>,
    extra_line_width: f32,
) -> PyResult<usize> {
    let pos_view = positions.as_array();
    let mut pos_vec = Vec::with_capacity(pos_view.shape()[0]);
    for row in pos_view.outer_iter() {
        if row.len() >= 3 {
            pos_vec.push([row[0], row[1], row[2]]);
        }
    }

    let face_view = faces.as_array();
    let mut face_vec = Vec::with_capacity(face_view.shape()[0]);
    for row in face_view.outer_iter() {
        if row.len() >= 3 {
            face_vec.push([row[0], row[1], row[2]]);
        }
    }

    let mut sew_vec = Vec::new();
    if let Some(sew_arr) = sewing_springs {
        let view = sew_arr.as_array();
        sew_vec.reserve(view.shape()[0]);
        for row in view.outer_iter() {
            if row.len() >= 2 {
                sew_vec.push([row[0], row[1]]);
            }
        }
    }

    let mut col_tris = Vec::new();
    if let Some(col_arr) = mesh_colliders {
        let view = col_arr.as_array();
        col_tris.reserve(view.shape()[0]);
        for row in view.outer_iter() {
            if row.len() >= 9 {
                col_tris.push([
                    row[0], row[1], row[2],
                    row[3], row[4], row[5],
                    row[6], row[7], row[8],
                ]);
            }
        }
    }

    let mut v_colors_vec = Vec::new();
    let has_vc = if let Some(vc_arr) = vertex_colors {
        let view = vc_arr.as_array();
        v_colors_vec.reserve(view.shape()[0]);
        for row in view.outer_iter() {
            if row.len() >= 3 {
                v_colors_vec.push([row[0], row[1], row[2]]);
            }
        }
        true
    } else {
        false
    };

    let mut lines_vec = Vec::new();
    if let Some(l_arr) = extra_lines {
        let view = l_arr.as_array();
        lines_vec.reserve(view.shape()[0]);
        for row in view.outer_iter() {
            if row.len() >= 9 {
                lines_vec.push([
                    row[0], row[1], row[2],
                    row[3], row[4], row[5],
                    row[6], row[7], row[8],
                ]);
            }
        }
    }

    let mut voxels_vec = Vec::new();
    if let Some(v_arr) = voxels {
        let view = v_arr.as_array();
        voxels_vec.reserve(view.shape()[0]);
        for row in view.outer_iter() {
            if row.len() >= 7 {
                voxels_vec.push([
                    row[0], row[1], row[2],
                    row[3],
                    row[4], row[5], row[6],
                ]);
            }
        }
    }

    let mut f_colors_vec = Vec::new();
    let has_fc = if let Some(fc_arr) = face_colors {
        let view = fc_arr.as_array();
        f_colors_vec.reserve(view.shape()[0]);
        for row in view.outer_iter() {
            if row.len() >= 4 {
                f_colors_vec.push([row[0], row[1], row[2], row[3]]);
            } else if row.len() == 3 {
                f_colors_vec.push([row[0], row[1], row[2], 255]);
            }
        }
        true
    } else {
        false
    };

    let mut options = cloth_core::RenderOptions {
        width,
        height,
        camera_pos,
        camera_target,
        fov_deg: fov,
        bg_color: [35, 35, 35],
        front_color: front_color.unwrap_or([255, 255, 255]),
        back_color: back_color.unwrap_or([255, 0, 0]),
        collider_color: [140, 160, 180],
        sewing_color: [0, 204, 255],
        draw_wireframe,
        wire_width_px: wire_width,
        wireframe_only,
        wire_color,
        voxel_screen_size,
        extra_line_width_px: extra_line_width,
    };

    if let Some(c) = collider_color {
        options.collider_color = c;
    }
    if let Some(c) = sewing_color {
        options.sewing_color = c;
    }

    let scene = cloth_core::SceneData {
        positions: &pos_vec,
        faces: &face_vec,
        sewing_springs: &sew_vec,
        mesh_triangles: &col_tris,
        vertex_colors: if has_vc { Some(&v_colors_vec) } else { None },
        face_colors: if has_fc { Some(&f_colors_vec) } else { None },
        extra_lines: &lines_vec,
        voxels: &voxels_vec,
    };

    let result = cloth_core::render_scene_to_png_file(filepath, &scene, &options)
        .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("PNG描画保存に失敗しました: {e}")))?;

    Ok(result.red_pixels)
}

/// 平滑化ブラシ用: 無向辺配列から1-ring隣接CSRを構築する (offsets, indices)。
/// 純CPU・GPU初期化不要。Python `brush/math.py` と同一仕様。
#[pyfunction]
fn brush_build_adjacency_csr<'py>(
    py: Python<'py>,
    num_vertices: usize,
    edges: PyReadonlyArray2<u32>,
) -> PyResult<(Bound<'py, PyArray1<u32>>, Bound<'py, PyArray1<u32>>)> {
    let e_view = edges.as_array();
    let mut e_vec = Vec::with_capacity(e_view.shape()[0]);
    for row in e_view.outer_iter() {
        if row.len() == 2 {
            e_vec.push([row[0], row[1]]);
        }
    }
    let (offsets, indices) = core_build_adjacency_csr(num_vertices, &e_vec);
    Ok((
        PyArray1::from_vec(py, offsets),
        PyArray1::from_vec(py, indices),
    ))
}

/// 平滑化ブラシ用: 1-ring平均への減衰ブレンド目標 [B, 3] を計算する。
/// 純CPU・GPU初期化不要。Python `brush/math.py` と同一仕様。
#[pyfunction]
#[pyo3(signature = (positions, adj_offsets, adj_indices, brush_idx, brush_weights, strength, exclude=None))]
fn brush_smooth_targets<'py>(
    py: Python<'py>,
    positions: PyReadonlyArray2<f32>,
    adj_offsets: PyReadonlyArray1<u32>,
    adj_indices: PyReadonlyArray1<u32>,
    brush_idx: PyReadonlyArray1<u32>,
    brush_weights: PyReadonlyArray1<f32>,
    strength: f32,
    exclude: Option<Vec<u32>>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let p_view = positions.as_array();
    let mut pos_vec = Vec::with_capacity(p_view.shape()[0]);
    for row in p_view.outer_iter() {
        if row.len() != 3 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "positions配列の各頂点は3次元である必要があります",
            ));
        }
        pos_vec.push([row[0], row[1], row[2]]);
    }
    let targets = core_smooth_targets(
        &pos_vec,
        adj_offsets.as_slice()?,
        adj_indices.as_slice()?,
        brush_idx.as_slice()?,
        brush_weights.as_slice()?,
        strength,
        exclude.as_deref().unwrap_or(&[]),
    )
    .map_err(pyo3::exceptions::PyValueError::new_err)?;
    let rows: Vec<Vec<f32>> = targets.iter().map(|t| t.to_vec()).collect();
    PyArray2::from_vec2(py, &rows)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("配列変換失敗: {e}")))
}

/// 平滑化ブラシ用: ブラシ中心からの放射拡張目標 [B, 3] を計算する (張力アシスト)。
/// 純CPU・GPU初期化不要。Python `brush/math.py` と同一仕様。
#[pyfunction]
#[pyo3(signature = (positions, center, brush_idx, brush_weights, strength, expand=0.05))]
fn brush_radial_expand_targets<'py>(
    py: Python<'py>,
    positions: PyReadonlyArray2<f32>,
    center: [f32; 3],
    brush_idx: PyReadonlyArray1<u32>,
    brush_weights: PyReadonlyArray1<f32>,
    strength: f32,
    expand: f32,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let p_view = positions.as_array();
    let mut pos_vec = Vec::with_capacity(p_view.shape()[0]);
    for row in p_view.outer_iter() {
        if row.len() != 3 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "positions配列の各頂点は3次元である必要があります",
            ));
        }
        pos_vec.push([row[0], row[1], row[2]]);
    }
    let targets = core_expand_targets(
        &pos_vec,
        center,
        brush_idx.as_slice()?,
        brush_weights.as_slice()?,
        strength,
        expand,
    )
    .map_err(pyo3::exceptions::PyValueError::new_err)?;
    let rows: Vec<Vec<f32>> = targets.iter().map(|t| t.to_vec()).collect();
    PyArray2::from_vec2(py, &rows)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("配列変換失敗: {e}")))
}

/// ブラシ用: 距離配列から減衰重み [N] を求める (shape: 0=SMOOTH..4=CONSTANT)。
/// 純CPU・GPU初期化不要。Python `brush/math.py` と同一仕様。
#[pyfunction]
fn brush_falloff_weights(distances: Vec<f32>, radius: f32, shape: u32) -> Vec<f32> {
    core_falloff_weights(&distances, radius, shape)
}

/// ブラシ用: ブラシ球内の頂点 (indices, weights) を列挙する。
/// 純CPU・GPU初期化不要。Python `brush/math.py` と同一仕様。
#[pyfunction]
fn brush_verts_in_brush<'py>(
    py: Python<'py>,
    positions: PyReadonlyArray2<f32>,
    center: [f32; 3],
    radius: f32,
    shape: u32,
) -> PyResult<(Bound<'py, PyArray1<u32>>, Bound<'py, PyArray1<f32>>)> {
    let p_view = positions.as_array();
    let mut pos_vec = Vec::with_capacity(p_view.shape()[0]);
    for row in p_view.outer_iter() {
        if row.len() != 3 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "positions配列の各頂点は3次元である必要があります",
            ));
        }
        pos_vec.push([row[0], row[1], row[2]]);
    }
    let (found, weights) = core_verts_in_brush(&pos_vec, center, radius, shape);
    Ok((
        PyArray1::from_vec(py, found),
        PyArray1::from_vec(py, weights),
    ))
}

/// ブラシ用: レイ命中面より奥の点を除外するマスク [N] (hit_t=None 時は全て真)。
/// 純CPU・GPU初期化不要。Python `brush/math.py` と同一仕様。
#[pyfunction]
#[pyo3(signature = (points, origin, direction, hit_t=None, eps=0.0))]
fn brush_depth_keep_mask<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<f32>,
    origin: [f32; 3],
    direction: [f32; 3],
    hit_t: Option<f32>,
    eps: f32,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let p_view = points.as_array();
    let mut pts_vec = Vec::with_capacity(p_view.shape()[0]);
    for row in p_view.outer_iter() {
        if row.len() != 3 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "points配列の各点は3次元である必要があります",
            ));
        }
        pts_vec.push([row[0], row[1], row[2]]);
    }
    Ok(PyArray1::from_vec(
        py,
        core_depth_keep_mask(&pts_vec, origin, direction, hit_t, eps),
    ))
}

/// ブラシ用: グラブ対象の選別 (閾値未満の裾野を除外)。
/// 純CPU・GPU初期化不要。Python `brush/math.py` と同一仕様。
#[pyfunction]
#[pyo3(signature = (found, weights, threshold=0.01))]
fn brush_select_grab_pins(
    found: Vec<u32>,
    weights: Vec<f32>,
    threshold: f32,
) -> PyResult<(Vec<u32>, Vec<f32>)> {
    core_select_grab_pins(&found, &weights, threshold)
        .map_err(pyo3::exceptions::PyValueError::new_err)
}

/// ブラシ用: ラジアル操作の相対値計算。
/// 純CPU・GPU初期化不要。Python `brush/math.py` と同一仕様。
#[pyfunction]
fn brush_radial_adjust(start_value: f64, dx_px: f64, min_value: f64, max_value: f64) -> f64 {
    core_radial_adjust(start_value, dx_px, min_value, max_value)
}

/// ブラシ用: 範囲グラブのドラッグ目標 [N, 3] (`init + delta * w * strength`)。
/// 純CPU・GPU初期化不要。Python `RangeGrabTool._move` と同一仕様。
#[pyfunction]
fn brush_grab_drag_targets<'py>(
    py: Python<'py>,
    initials: PyReadonlyArray2<f32>,
    delta: [f32; 3],
    weights: Vec<f32>,
    strength: f32,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let i_view = initials.as_array();
    let mut init_vec = Vec::with_capacity(i_view.shape()[0]);
    for row in i_view.outer_iter() {
        if row.len() != 3 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "initials配列の各頂点は3次元である必要があります",
            ));
        }
        init_vec.push([row[0], row[1], row[2]]);
    }
    let targets = core_grab_drag_targets(&init_vec, delta, &weights, strength)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    let rows: Vec<Vec<f32>> = targets.iter().map(|t| t.to_vec()).collect();
    PyArray2::from_vec2(py, &rows)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("配列変換失敗: {e}")))
}

/// ブラシ用: レイと平面の交点 (平行時は None)。
/// 純CPU・GPU初期化不要。Python 単一グラブの交点計算と同一仕様。
#[pyfunction]
fn brush_ray_plane_hit(
    origin: [f32; 3],
    direction: [f32; 3],
    plane_point: [f32; 3],
    plane_normal: [f32; 3],
) -> Option<[f32; 3]> {
    core_ray_plane_hit(origin, direction, plane_point, plane_normal)
}

/// 面密度、線密度、ピンウェイトから物理単位の逆質量配列 [N] を計算する。
/// 純CPU・GPU初期化不要。Python `utils/mesh_extract.compute_combined_inv_masses` と同一仕様でRustを正本とする。
#[pyfunction]
#[pyo3(signature = (positions, faces=None, strand_edges=None, pin_weights=None, areal_density=0.15, linear_density=0.0))]
fn compute_combined_inv_masses<'py>(
    py: Python<'py>,
    positions: PyReadonlyArray2<f32>,
    faces: Option<PyReadonlyArray2<u32>>,
    strand_edges: Option<PyReadonlyArray2<u32>>,
    pin_weights: Option<PyReadonlyArray1<f32>>,
    areal_density: f32,
    linear_density: f32,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let p_view = positions.as_array();
    let mut pos_vec = Vec::with_capacity(p_view.shape()[0]);
    for row in p_view.outer_iter() {
        if row.len() != 3 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "positions配列の各頂点は3次元である必要があります",
            ));
        }
        pos_vec.push([row[0], row[1], row[2]]);
    }
    let mut face_storage: Vec<[u32; 3]> = Vec::new();
    if let Some(f_arr) = faces {
        let f_view = f_arr.as_array();
        face_storage.reserve(f_view.shape()[0]);
        for row in f_view.outer_iter() {
            if row.len() >= 3 {
                face_storage.push([row[0], row[1], row[2]]);
            }
        }
    }
    let faces_opt = if face_storage.is_empty() {
        None
    } else {
        Some(face_storage.as_slice())
    };

    let mut strand_storage: Vec<[u32; 2]> = Vec::new();
    if let Some(s_arr) = strand_edges {
        let s_view = s_arr.as_array();
        strand_storage.reserve(s_view.shape()[0]);
        for row in s_view.outer_iter() {
            if row.len() >= 2 {
                strand_storage.push([row[0], row[1]]);
            }
        }
    }
    let strand_opt = if strand_storage.is_empty() {
        None
    } else {
        Some(strand_storage.as_slice())
    };

    let pin_vec: Option<Vec<f32>> = pin_weights.map(|arr| arr.as_array().to_vec());
    let inv = core_combined_inv_masses(&pos_vec, faces_opt, strand_opt, pin_vec.as_deref(), areal_density, linear_density);
    Ok(PyArray1::from_vec(py, inv))
}

/// 面密度とピンウェイトから物理単位の逆質量配列 [N] を計算する（後方互換ラッパー）。
/// 純CPU・GPU初期化不要。Python `utils/mesh_extract.compute_areal_inv_masses` と同一仕様でRustを正本とする。
#[pyfunction]
#[pyo3(signature = (positions, faces=None, pin_weights=None, areal_density=0.15, strand_edges=None, linear_density=0.0))]
fn compute_areal_inv_masses<'py>(
    py: Python<'py>,
    positions: PyReadonlyArray2<f32>,
    faces: Option<PyReadonlyArray2<u32>>,
    pin_weights: Option<PyReadonlyArray1<f32>>,
    areal_density: f32,
    strand_edges: Option<PyReadonlyArray2<u32>>,
    linear_density: f32,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    compute_combined_inv_masses(
        py,
        positions,
        faces,
        strand_edges,
        pin_weights,
        areal_density,
        linear_density,
    )
}

/// 汎用エッジペアのWelsh-Powell彩色で拘束ごとの色番号 [E] を返す。
/// 純CPU・GPU初期化不要。Python `log_tools.render-coloring` と同一仕様でRustを正本とする。
#[pyfunction]
fn color_edge_pairs(num_vertices: usize, edges: PyReadonlyArray2<u32>) -> PyResult<Vec<u32>> {
    let e_view = edges.as_array();
    let mut pairs = Vec::with_capacity(e_view.shape()[0]);
    for row in e_view.outer_iter() {
        if row.len() >= 2 {
            pairs.push([row[0], row[1]]);
        }
    }
    Ok(core_color_edge_pairs(num_vertices, &pairs))
}

/// 接触候補ペアキャッシュのカバレッジ監査。純CPU・GPU初期化不要。
/// Python `pair_audit.audit_frame` と同一仕様でRustを正本とする。
#[pyfunction]
#[pyo3(signature = (prev_pos, prev_vel, curr_pos, vt_pairs, ee_pairs, vt_count, ee_count, faces, edges, thickness=0.005, safety_margin=0.005, horizon_scale=1.3, max_horizon=0.02, margin_mode=1, dt_frame=0.016666667, max_vt_pairs=65536, max_ee_pairs=65536))]
fn audit_pairs<'py>(
    py: Python<'py>,
    prev_pos: PyReadonlyArray2<f64>,
    prev_vel: Option<PyReadonlyArray2<f64>>,
    curr_pos: PyReadonlyArray2<f64>,
    vt_pairs: PyReadonlyArray2<u32>,
    ee_pairs: PyReadonlyArray2<u32>,
    vt_count: u32,
    ee_count: u32,
    faces: PyReadonlyArray2<u32>,
    edges: PyReadonlyArray2<u32>,
    thickness: f64,
    safety_margin: f64,
    horizon_scale: f64,
    max_horizon: f64,
    margin_mode: u32,
    dt_frame: f64,
    max_vt_pairs: u32,
    max_ee_pairs: u32,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    fn to_v3(m: &numpy::ndarray::ArrayView2<f64>) -> PyResult<Vec<[f64; 3]>> {
        let mut out = Vec::with_capacity(m.shape()[0]);
        for row in m.outer_iter() {
            if row.len() != 3 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "座標配列の各行は3次元である必要があります",
                ));
            }
            out.push([row[0], row[1], row[2]]);
        }
        Ok(out)
    }
    let prev = to_v3(&prev_pos.as_array())?;
    let curr = to_v3(&curr_pos.as_array())?;
    if prev.len() != curr.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "prev_pos と curr_pos の頂点数が一致しません",
        ));
    }
    let vel_storage;
    let vel_opt = match prev_vel {
        Some(v) => {
            vel_storage = to_v3(&v.as_array())?;
            if vel_storage.len() != prev.len() {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "prev_vel の頂点数が一致しません",
                ));
            }
            Some(vel_storage.as_slice())
        }
        None => None,
    };
    let mut vt_vec = Vec::new();
    for row in vt_pairs.as_array().outer_iter() {
        if row.len() >= 4 {
            vt_vec.push([row[0], row[1], row[2], row[3]]);
        }
    }
    let mut ee_vec = Vec::new();
    for row in ee_pairs.as_array().outer_iter() {
        if row.len() >= 4 {
            ee_vec.push([row[0], row[1], row[2], row[3]]);
        }
    }
    let mut face_vec = Vec::new();
    for row in faces.as_array().outer_iter() {
        if row.len() >= 3 {
            face_vec.push([row[0], row[1], row[2]]);
        }
    }
    let mut edge_vec = Vec::new();
    for row in edges.as_array().outer_iter() {
        if row.len() >= 2 {
            edge_vec.push([row[0], row[1]]);
        }
    }
    let r = core_audit_pairs(
        &prev,
        vel_opt,
        &curr,
        &vt_vec,
        &ee_vec,
        vt_count,
        ee_count,
        &face_vec,
        &edge_vec,
        thickness,
        safety_margin,
        horizon_scale,
        max_horizon,
        margin_mode,
        dt_frame,
        max_vt_pairs,
        max_ee_pairs,
    );
    let d = pyo3::types::PyDict::new(py);
    d.set_item("vt_ground", r.vt_ground)?;
    d.set_item("vt_hit", r.vt_hit)?;
    d.set_item("vt_coverage", r.vt_coverage)?;
    d.set_item("vt_missed", r.vt_missed)?;
    d.set_item("vt_miss_horizon", r.vt_miss_horizon)?;
    d.set_item("vt_miss_other", r.vt_miss_other)?;
    d.set_item("vt_stale", r.vt_stale)?;
    d.set_item("vt_cached", r.vt_cached)?;
    d.set_item("vt_dropped", r.vt_dropped)?;
    d.set_item("ee_ground", r.ee_ground)?;
    d.set_item("ee_hit", r.ee_hit)?;
    d.set_item("ee_coverage", r.ee_coverage)?;
    d.set_item("ee_missed", r.ee_missed)?;
    d.set_item("ee_miss_horizon", r.ee_miss_horizon)?;
    d.set_item("ee_miss_other", r.ee_miss_other)?;
    d.set_item("ee_stale", r.ee_stale)?;
    d.set_item("ee_cached", r.ee_cached)?;
    d.set_item("ee_dropped", r.ee_dropped)?;
    d.set_item("check_static", r.check_static)?;
    Ok(d)
}

/// Möller (1997) 三角形交差判定1件。純CPU・GPU初期化不要。
#[pyfunction]
fn tri_tri_intersect(
    v0: [f32; 3],
    v1: [f32; 3],
    v2: [f32; 3],
    u0: [f32; 3],
    u1: [f32; 3],
    u2: [f32; 3],
) -> bool {
    core_tri_tri_intersect(v0, v1, v2, u0, u1, u2)
}

/// Möller (1997) 三角形交差判定＋3D交差線分抽出1件。純CPU・GPU初期化不要。
#[pyfunction]
fn tri_tri_intersection_segment(
    v0: [f32; 3],
    v1: [f32; 3],
    v2: [f32; 3],
    u0: [f32; 3],
    u1: [f32; 3],
    u2: [f32; 3],
) -> Option<([f32; 3], [f32; 3])> {
    core_tri_tri_intersection_segment(v0, v1, v2, u0, u1, u2)
}

fn read_positions_and_faces(
    positions: PyReadonlyArray2<f32>,
    faces: PyReadonlyArray2<u32>,
) -> PyResult<(Vec<[f32; 3]>, Vec<[u32; 3]>)> {
    let p_view = positions.as_array();
    let mut pos_vec = Vec::with_capacity(p_view.shape()[0]);
    for row in p_view.outer_iter() {
        if row.len() != 3 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "positions配列の各頂点は3次元である必要があります",
            ));
        }
        pos_vec.push([row[0], row[1], row[2]]);
    }
    let f_view = faces.as_array();
    let mut face_vec = Vec::with_capacity(f_view.shape()[0]);
    for row in f_view.outer_iter() {
        if row.len() >= 3 {
            face_vec.push([row[0], row[1], row[2]]);
        }
    }
    Ok((pos_vec, face_vec))
}

fn segments_to_pyarray3<'py>(
    py: Python<'py>,
    items: Vec<([u32; 2], [[f32; 3]; 2])>,
) -> PyResult<(Vec<(u32, u32)>, Bound<'py, PyArray3<f32>>)> {
    let k = items.len();
    if k == 0 {
        return Ok((Vec::new(), PyArray3::zeros(py, [0, 2, 3], false)));
    }
    let mut pairs = Vec::with_capacity(k);
    let mut flat = Vec::with_capacity(k * 6);
    for (pair, seg) in items {
        pairs.push((pair[0], pair[1]));
        flat.extend_from_slice(&seg[0]);
        flat.extend_from_slice(&seg[1]);
    }
    let arr = PyArray1::from_vec(py, flat).reshape([k, 2, 3])?;
    Ok((pairs, arr))
}

fn read_sewing_springs(
    sewing_springs: Option<PyReadonlyArray2<u32>>,
) -> Vec<[u32; 2]> {
    let mut sew_vec = Vec::new();
    if let Some(sew_arr) = sewing_springs {
        let view = sew_arr.as_array();
        sew_vec.reserve(view.shape()[0]);
        for row in view.outer_iter() {
            if row.len() >= 2 {
                sew_vec.push([row[0], row[1]]);
            }
        }
    }
    sew_vec
}

/// 自己交差三角形ペア検出。純CPU・GPU初期化不要。
/// Python `analysis.find_triangle_intersections` と同一仕様でRustを正本とする。
#[pyfunction]
#[pyo3(signature = (positions, faces, ignore_adjacent=true, cell_size=None, sewing_springs=None))]
fn find_triangle_intersections(
    positions: PyReadonlyArray2<f32>,
    faces: PyReadonlyArray2<u32>,
    ignore_adjacent: bool,
    cell_size: Option<f32>,
    sewing_springs: Option<PyReadonlyArray2<u32>>,
) -> PyResult<Vec<(u32, u32)>> {
    let (pos_vec, face_vec) = read_positions_and_faces(positions, faces)?;
    let sew_vec = read_sewing_springs(sewing_springs);
    let sew_opt = if sew_vec.is_empty() { None } else { Some(sew_vec.as_slice()) };
    Ok(core_triangle_intersections_with_sewing(
        &pos_vec,
        &face_vec,
        ignore_adjacent,
        cell_size,
        sew_opt,
    )
    .into_iter()
    .map(|[a, b]| (a, b))
    .collect())
}

/// 自己交差三角形ペアと 3D 交差線分 `(K, 2, 3)` を同時検出。純CPU・GPU初期化不要。
#[pyfunction]
#[pyo3(signature = (positions, faces, ignore_adjacent=true, cell_size=None, sewing_springs=None))]
fn find_triangle_intersection_segments<'py>(
    py: Python<'py>,
    positions: PyReadonlyArray2<f32>,
    faces: PyReadonlyArray2<u32>,
    ignore_adjacent: bool,
    cell_size: Option<f32>,
    sewing_springs: Option<PyReadonlyArray2<u32>>,
) -> PyResult<(Vec<(u32, u32)>, Bound<'py, PyArray3<f32>>)> {
    let (pos_vec, face_vec) = read_positions_and_faces(positions, faces)?;
    let sew_vec = read_sewing_springs(sewing_springs);
    let sew_opt = if sew_vec.is_empty() { None } else { Some(sew_vec.as_slice()) };
    let items = core_triangle_intersection_segments_with_sewing(
        &pos_vec,
        &face_vec,
        ignore_adjacent,
        cell_size,
        sew_opt,
    );
    segments_to_pyarray3(py, items)
}

/// 布メッシュとコライダー三角形メッシュの交差ペアと 3D 交差線分 `(K, 2, 3)` を検出。純CPU・GPU初期化不要。
#[pyfunction]
#[pyo3(signature = (positions, faces, collider_tris, cell_size=None))]
fn find_mesh_collider_intersections<'py>(
    py: Python<'py>,
    positions: PyReadonlyArray2<f32>,
    faces: PyReadonlyArray2<u32>,
    collider_tris: PyReadonlyArray2<f32>,
    cell_size: Option<f32>,
) -> PyResult<(Vec<(u32, u32)>, Bound<'py, PyArray3<f32>>)> {
    let (pos_vec, face_vec) = read_positions_and_faces(positions, faces)?;
    let col_view = collider_tris.as_array();
    let mut col_vec = Vec::with_capacity(col_view.shape()[0]);
    for row in col_view.outer_iter() {
        if row.len() >= 9 {
            col_vec.push([
                row[0], row[1], row[2],
                row[3], row[4], row[5],
                row[6], row[7], row[8],
            ]);
        }
    }
    let items = core_mesh_collider_intersections(&pos_vec, &face_vec, &col_vec, cell_size);
    segments_to_pyarray3(py, items)
}

/// 厚み未満接近の頂点-面ペア検出。純CPU・GPU初期化不要。
/// Python `analysis.find_proximity_violations` と同一仕様でRustを正本とする。
#[pyfunction]
#[pyo3(signature = (positions, faces, thickness=0.005, ignore_adjacent=true))]
fn find_proximity_violations(
    positions: PyReadonlyArray2<f32>,
    faces: PyReadonlyArray2<u32>,
    thickness: f32,
    ignore_adjacent: bool,
) -> PyResult<Vec<(u32, u32, f32)>> {
    let (pos_vec, face_vec) = read_positions_and_faces(positions, faces)?;
    Ok(core_proximity_violations(
        &pos_vec,
        &face_vec,
        thickness,
        ignore_adjacent,
    ))
}

/// メモリ上のRGBバイト配列を直接返却する高速レンダリング関数 (ディスクI/Oなし)
#[pyfunction]
#[pyo3(signature = (
    positions,
    faces,
    sewing_springs=None,
    mesh_colliders=None,
    width=800,
    height=600,
    camera_pos=None,
    camera_target=None,
    fov=45.0,
    draw_wireframe=true,
    wire_width=1.0,
    wireframe_only=false,
    wire_color=None,
    collider_color=None,
    sewing_color=None,
    vertex_colors=None,
    extra_lines=None,
    voxels=None,
    voxel_screen_size=None,
    face_colors=None,
    front_color=None,
    back_color=None,
    extra_line_width=2.0
))]
fn render_scene_to_rgb<'py>(
    py: Python<'py>,
    positions: PyReadonlyArray2<f32>,
    faces: PyReadonlyArray2<u32>,
    sewing_springs: Option<PyReadonlyArray2<u32>>,
    mesh_colliders: Option<PyReadonlyArray2<f32>>,
    width: u32,
    height: u32,
    camera_pos: Option<[f32; 3]>,
    camera_target: Option<[f32; 3]>,
    fov: f32,
    draw_wireframe: bool,
    wire_width: f32,
    wireframe_only: bool,
    wire_color: Option<[u8; 3]>,
    collider_color: Option<[u8; 3]>,
    sewing_color: Option<[u8; 3]>,
    vertex_colors: Option<PyReadonlyArray2<u8>>,
    extra_lines: Option<PyReadonlyArray2<f32>>,
    voxels: Option<PyReadonlyArray2<f32>>,
    voxel_screen_size: Option<f32>,
    face_colors: Option<PyReadonlyArray2<u8>>,
    front_color: Option<[u8; 3]>,
    back_color: Option<[u8; 3]>,
    extra_line_width: f32,
) -> PyResult<(Py<PyBytes>, usize)> {
    let pos_view = positions.as_array();
    let mut pos_vec = Vec::with_capacity(pos_view.shape()[0]);
    for row in pos_view.outer_iter() {
        if row.len() >= 3 {
            pos_vec.push([row[0], row[1], row[2]]);
        }
    }

    let face_view = faces.as_array();
    let mut face_vec = Vec::with_capacity(face_view.shape()[0]);
    for row in face_view.outer_iter() {
        if row.len() >= 3 {
            face_vec.push([row[0], row[1], row[2]]);
        }
    }

    let mut sew_vec = Vec::new();
    if let Some(sew_arr) = sewing_springs {
        let view = sew_arr.as_array();
        sew_vec.reserve(view.shape()[0]);
        for row in view.outer_iter() {
            if row.len() >= 2 {
                sew_vec.push([row[0], row[1]]);
            }
        }
    }

    let mut col_tris = Vec::new();
    if let Some(col_arr) = mesh_colliders {
        let view = col_arr.as_array();
        col_tris.reserve(view.shape()[0]);
        for row in view.outer_iter() {
            if row.len() >= 9 {
                col_tris.push([
                    row[0], row[1], row[2],
                    row[3], row[4], row[5],
                    row[6], row[7], row[8],
                ]);
            }
        }
    }

    let mut v_colors_vec = Vec::new();
    let has_vc = if let Some(vc_arr) = vertex_colors {
        let view = vc_arr.as_array();
        v_colors_vec.reserve(view.shape()[0]);
        for row in view.outer_iter() {
            if row.len() >= 3 {
                v_colors_vec.push([row[0], row[1], row[2]]);
            }
        }
        true
    } else {
        false
    };

    let mut lines_vec = Vec::new();
    if let Some(l_arr) = extra_lines {
        let view = l_arr.as_array();
        lines_vec.reserve(view.shape()[0]);
        for row in view.outer_iter() {
            if row.len() >= 9 {
                lines_vec.push([
                    row[0], row[1], row[2],
                    row[3], row[4], row[5],
                    row[6], row[7], row[8],
                ]);
            }
        }
    }

    let mut voxels_vec = Vec::new();
    if let Some(v_arr) = voxels {
        let view = v_arr.as_array();
        voxels_vec.reserve(view.shape()[0]);
        for row in view.outer_iter() {
            if row.len() >= 7 {
                voxels_vec.push([
                    row[0], row[1], row[2],
                    row[3],
                    row[4], row[5], row[6],
                ]);
            }
        }
    }

    let mut f_colors_vec = Vec::new();
    let has_fc = if let Some(fc_arr) = face_colors {
        let view = fc_arr.as_array();
        f_colors_vec.reserve(view.shape()[0]);
        for row in view.outer_iter() {
            if row.len() >= 4 {
                f_colors_vec.push([row[0], row[1], row[2], row[3]]);
            } else if row.len() == 3 {
                f_colors_vec.push([row[0], row[1], row[2], 255]);
            }
        }
        true
    } else {
        false
    };

    let mut options = cloth_core::RenderOptions {
        width,
        height,
        camera_pos,
        camera_target,
        fov_deg: fov,
        bg_color: [35, 35, 35],
        front_color: front_color.unwrap_or([255, 255, 255]),
        back_color: back_color.unwrap_or([255, 0, 0]),
        collider_color: [140, 160, 180],
        sewing_color: [0, 204, 255],
        draw_wireframe,
        wire_width_px: wire_width,
        wireframe_only,
        wire_color,
        voxel_screen_size,
        extra_line_width_px: extra_line_width,
    };

    if let Some(c) = collider_color {
        options.collider_color = c;
    }
    if let Some(c) = sewing_color {
        options.sewing_color = c;
    }

    let scene = cloth_core::SceneData {
        positions: &pos_vec,
        faces: &face_vec,
        sewing_springs: &sew_vec,
        mesh_triangles: &col_tris,
        vertex_colors: if has_vc { Some(&v_colors_vec) } else { None },
        face_colors: if has_fc { Some(&f_colors_vec) } else { None },
        extra_lines: &lines_vec,
        voxels: &voxels_vec,
    };

    let result = cloth_core::render_scene_to_buffer(&scene, &options);
    let bytes_obj = PyBytes::new(py, &result.framebuffer_rgb).unbind();
    Ok((bytes_obj, result.red_pixels))
}

/// 共有パイプラインキャッシュの診断情報を取得する。
/// 戻り値: [{"epoch": int, "workgroup_size": int, "eager_ms": float,
///           "lazy_built": [str], "lazy_ms": float}]
#[pyfunction]
fn shared_pipeline_cache_info<'py>(py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let mut list = Vec::new();
    for entry in cloth_core::simulation::pipeline_cache::cache_info() {
        let dict = PyDict::new(py);
        dict.set_item("epoch", entry.epoch)?;
        dict.set_item("workgroup_size", entry.workgroup_size)?;
        dict.set_item("eager_ms", entry.eager_ms)?;
        dict.set_item("lazy_built", entry.lazy_built)?;
        dict.set_item("lazy_ms", entry.lazy_ms)?;
        list.push(dict);
    }
    Ok(list)
}

/// 既存互換用のラッパー
#[pyfunction]
#[pyo3(signature = (filepath, positions, faces, width=800, height=600, camera_pos=None, camera_target=None, fov=45.0))]
fn render_mesh_to_png<'py>(
    py: Python<'py>,
    filepath: &str,
    positions: PyReadonlyArray2<f32>,
    faces: PyReadonlyArray2<u32>,
    width: u32,
    height: u32,
    camera_pos: Option<[f32; 3]>,
    camera_target: Option<[f32; 3]>,
    fov: f32,
) -> PyResult<usize> {
    render_scene_to_png(
        py, filepath, positions, faces,
        None, None,
        width, height, camera_pos, camera_target, fov,
        true, 1.0, false, None, None, None,
        None, None, None, None,
        None, None, None, 2.0,
    )
}

/// GPUコンピュートシェーダーを用いたボーンSDFアトラスの並列ベイク
#[pyfunction]
#[pyo3(signature = (
    mesh_verts,
    mesh_tris,
    bone_names,
    bone_weights,
    bone_bind_matrices,
    resolution=64,
    margin=0.2,
    weight_threshold=0.02,
    blend_k=0.05,
    friction=0.5,
    thickness=0.005,
    restitution=0.0,
    close_open_boundaries=true
))]
fn bake_bone_sdf_gpu<'py>(
    py: Python<'py>,
    mesh_verts: PyReadonlyArray2<f32>,
    mesh_tris: PyReadonlyArray2<i32>,
    bone_names: Vec<String>,
    bone_weights: Vec<PyReadonlyArray1<f32>>,
    bone_bind_matrices: PyReadonlyArray3<f32>,
    resolution: usize,
    margin: f32,
    weight_threshold: f32,
    blend_k: f32,
    friction: f32,
    thickness: f32,
    restitution: f32,
    close_open_boundaries: bool,
) -> PyResult<Bound<'py, PyDict>> {
    if resolution == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "resolution は 1 以上である必要があります",
        ));
    }

    let verts_view = mesh_verts.as_array();
    if verts_view.ndim() != 2 || verts_view.shape()[1] < 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "mesh_verts は shape (N, 3) である必要があります",
        ));
    }
    let n_verts = verts_view.shape()[0];
    let mut verts_vec = Vec::with_capacity(n_verts);
    for row in verts_view.outer_iter() {
        verts_vec.push([row[0], row[1], row[2]]);
    }

    let tris_view = mesh_tris.as_array();
    if tris_view.ndim() != 2 || tris_view.shape()[1] < 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "mesh_tris は shape (M, 3) である必要があります",
        ));
    }
    let n_tris = tris_view.shape()[0];
    let mut tris_vec = Vec::with_capacity(n_tris);
    for row in tris_view.outer_iter() {
        tris_vec.push([row[0], row[1], row[2]]);
    }

    let bind_mats_view = bone_bind_matrices.as_array();
    let n_bones = bone_names.len();
    if bone_weights.len() != n_bones {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "bone_names と bone_weights の要素数が一致しません",
        ));
    }
    if bind_mats_view.shape()[0] < n_bones
        || bind_mats_view.shape()[1] != 4
        || bind_mats_view.shape()[2] != 4
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "bone_bind_matrices は shape (N_bones, 4, 4) である必要があります",
        ));
    }
    let mut bones_input = Vec::with_capacity(n_bones);

    for (b_idx, name) in bone_names.into_iter().enumerate() {
        let w_view = bone_weights[b_idx].as_array();
        if w_view.len() != n_verts {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "bone_weights[{}] の長さ ({}) が頂点数 ({}) と一致しません",
                b_idx,
                w_view.len(),
                n_verts
            )));
        }
        let weights = w_view.to_vec();

        let mut bind_mat = [0.0f32; 16];
        let mut k = 0;
        for r in 0..4 {
            for c in 0..4 {
                bind_mat[k] = bind_mats_view[[b_idx, r, c]];
                k += 1;
            }
        }

        bones_input.push(BoneInput {
            name,
            weights,
            bind_matrix: bind_mat,
        });
    }

    let res = py
        .allow_threads(|| {
            core_bake_bone_sdf_gpu_ext(
                &verts_vec,
                &tris_vec,
                &bones_input,
                resolution,
                margin,
                weight_threshold,
                blend_k,
                friction,
                thickness,
                restitution,
                close_open_boundaries,
            )
        })
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("GPU SDFベイク失敗: {e}")))?;

    let dict = PyDict::new(py);
    dict.set_item("texture_bytes", PyBytes::new(py, &res.texture_bytes))?;
    dict.set_item("width", res.width)?;
    dict.set_item("height", res.height)?;
    dict.set_item("depth", res.depth)?;

    // bone_infos: [N, 20]
    let py_infos = PyArray2::from_vec2(
        py,
        &res.bone_infos.iter().map(|arr| arr.to_vec()).collect::<Vec<_>>(),
    ).map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("bone_infos変換失敗: {e}")))?;
    dict.set_item("bone_infos", py_infos)?;
    dict.set_item("active_bones", res.active_bones)?;

    // bind_matrices: [N, 4, 4]
    let mut mats_3d: Vec<Vec<Vec<f32>>> = Vec::with_capacity(res.bind_matrices.len());
    for mat in &res.bind_matrices {
        let mut mat_2d = Vec::with_capacity(4);
        for r in 0..4 {
            let mut row = Vec::with_capacity(4);
            for c in 0..4 {
                row.push(mat[r * 4 + c]);
            }
            mat_2d.push(row);
        }
        mats_3d.push(mat_2d);
    }
    let py_mats = PyArray3::from_vec3(py, &mats_3d)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("bind_matrices変換失敗: {e}")))?;
    dict.set_item("bind_matrices", py_mats)?;

    Ok(dict)
}

/// GPUコンピュートシェーダーを用いた単一メッシュ直方体SDFの並列ベイク
#[pyfunction]
#[pyo3(signature = (
    mesh_verts,
    mesh_tris,
    voxel_size=0.004,
    margin=0.02,
    friction=0.5,
    thickness=0.005,
    restitution=0.0,
    close_open_boundaries=true
))]
fn bake_mesh_sdf_gpu<'py>(
    py: Python<'py>,
    mesh_verts: PyReadonlyArray2<f32>,
    mesh_tris: PyReadonlyArray2<i32>,
    voxel_size: f32,
    margin: f32,
    friction: f32,
    thickness: f32,
    restitution: f32,
    close_open_boundaries: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let verts_view = mesh_verts.as_array();
    let n_verts = verts_view.shape()[0];
    let mut verts_vec = Vec::with_capacity(n_verts);
    for row in verts_view.outer_iter() {
        if row.len() >= 3 {
            verts_vec.push([row[0], row[1], row[2]]);
        }
    }

    let tris_view = mesh_tris.as_array();
    let n_tris = tris_view.shape()[0];
    let mut tris_vec = Vec::with_capacity(n_tris);
    for row in tris_view.outer_iter() {
        if row.len() >= 3 {
            tris_vec.push([row[0], row[1], row[2]]);
        }
    }

    let res = py
        .allow_threads(|| {
            core_bake_mesh_sdf_gpu_ext(
                &verts_vec,
                &tris_vec,
                voxel_size,
                margin,
                friction,
                thickness,
                restitution,
                close_open_boundaries,
            )
        })
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("GPU Mesh SDFベイク失敗: {e}")))?;

    let dict = PyDict::new(py);
    dict.set_item("texture_bytes", PyBytes::new(py, &res.texture_bytes))?;
    dict.set_item("width", res.width)?;
    dict.set_item("height", res.height)?;
    dict.set_item("depth", res.depth)?;

    let py_bone_info = PyArray1::from_slice(py, &res.bone_info);
    dict.set_item("bone_info", py_bone_info)?;

    Ok(dict)
}

/// 階層メッシュSDFベイク (Pass1粗グリッド + Pass2密グリッド)。
/// 戻り形式は bake_mesh_sdf_gpu と同一。大規模グリッド向け。
#[pyfunction]
#[pyo3(signature = (
    mesh_verts,
    mesh_tris,
    voxel_size=0.004,
    margin=0.02,
    friction=0.5,
    thickness=0.005,
    restitution=0.0,
    close_open_boundaries=true
))]
fn bake_mesh_sdf_hierarchical_gpu<'py>(
    py: Python<'py>,
    mesh_verts: PyReadonlyArray2<f32>,
    mesh_tris: PyReadonlyArray2<i32>,
    voxel_size: f32,
    margin: f32,
    friction: f32,
    thickness: f32,
    restitution: f32,
    close_open_boundaries: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let verts_view = mesh_verts.as_array();
    let n_verts = verts_view.shape()[0];
    let mut verts_vec = Vec::with_capacity(n_verts);
    for row in verts_view.outer_iter() {
        if row.len() >= 3 {
            verts_vec.push([row[0], row[1], row[2]]);
        }
    }

    let tris_view = mesh_tris.as_array();
    let n_tris = tris_view.shape()[0];
    let mut tris_vec = Vec::with_capacity(n_tris);
    for row in tris_view.outer_iter() {
        if row.len() >= 3 {
            tris_vec.push([row[0], row[1], row[2]]);
        }
    }

    let res = py
        .allow_threads(|| {
            core_bake_mesh_sdf_hierarchical_ext(
                &verts_vec,
                &tris_vec,
                voxel_size,
                margin,
                friction,
                thickness,
                restitution,
                close_open_boundaries,
            )
        })
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("GPU階層Mesh SDFベイク失敗: {e}")))?;

    let dict = PyDict::new(py);
    dict.set_item("texture_bytes", PyBytes::new(py, &res.texture_bytes))?;
    dict.set_item("width", res.width)?;
    dict.set_item("height", res.height)?;
    dict.set_item("depth", res.depth)?;

    let py_bone_info = PyArray1::from_slice(py, &res.bone_info);
    dict.set_item("bone_info", py_bone_info)?;

    Ok(dict)
}

/// 階層ベイク Pass1 (粗グリッド) の診断用公開。距離パック列と最近傍三角形列を返す。
#[pyfunction]
#[pyo3(signature = (
    mesh_verts,
    mesh_tris,
    voxel_size=0.004,
    margin=0.02,
    friction=0.5,
    thickness=0.005,
    restitution=0.0
))]
fn bake_mesh_sdf_coarse_gpu<'py>(
    py: Python<'py>,
    mesh_verts: PyReadonlyArray2<f32>,
    mesh_tris: PyReadonlyArray2<i32>,
    voxel_size: f32,
    margin: f32,
    friction: f32,
    thickness: f32,
    restitution: f32,
) -> PyResult<Bound<'py, PyDict>> {
    let verts_view = mesh_verts.as_array();
    let n_verts = verts_view.shape()[0];
    let mut verts_vec = Vec::with_capacity(n_verts);
    for row in verts_view.outer_iter() {
        if row.len() >= 3 {
            verts_vec.push([row[0], row[1], row[2]]);
        }
    }

    let tris_view = mesh_tris.as_array();
    let n_tris = tris_view.shape()[0];
    let mut tris_vec = Vec::with_capacity(n_tris);
    for row in tris_view.outer_iter() {
        if row.len() >= 3 {
            tris_vec.push([row[0], row[1], row[2]]);
        }
    }

    let res = cloth_core::bake_mesh_sdf_coarse(
        &verts_vec,
        &tris_vec,
        voxel_size,
        margin,
        friction,
        thickness,
        restitution,
    ).map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("GPU粗グリッドベイク失敗: {e}")))?;

    let dict = PyDict::new(py);
    let dist_arr = PyArray1::from_slice(py, &res.dist_packed);
    let tri_arr = PyArray1::from_slice(py, &res.nearest_tri);
    dict.set_item("dist_packed", dist_arr)?;
    dict.set_item("nearest_tri", tri_arr)?;
    dict.set_item("width", res.width)?;
    dict.set_item("height", res.height)?;
    dict.set_item("depth", res.depth)?;
    dict.set_item("coarse_voxel", res.coarse_voxel)?;

    Ok(dict)
}

/// GPU Cloth シミュレータ PyClass
#[pyclass]
pub struct ClothSimulator {
    simulator: GpuClothSimulator,
}

#[pymethods]
impl ClothSimulator {
    #[new]
    #[pyo3(signature = (positions, edges, faces=None, inv_masses=None, sewing_springs=None, layer_ids=None, thicknesses=None, layer_id=0, thickness=0.005, stiffness=1000.0, bending_stiffness=10.0, sewing_shrink_speed=1.0, sewing_stiffness=None, enable_sewing_lock=None, sewing_lock_distance=None, compression_stiffness=None, shear_stiffness=None, workgroup_size=32, solver_mode=0, enable_compact_readback=None, enable_pair_cache=None, areal_density=None, enable_coarse_constraints=None, self_collision_algorithm=None))]
    fn new(
        positions: PyReadonlyArray2<f32>,
        edges: PyReadonlyArray2<u32>,
        faces: Option<PyReadonlyArray2<u32>>,
        inv_masses: Option<PyReadonlyArray1<f32>>,
        sewing_springs: Option<PyReadonlyArray2<u32>>,
        layer_ids: Option<PyReadonlyArray1<u32>>,
        thicknesses: Option<PyReadonlyArray1<f32>>,
        layer_id: u32,
        thickness: f32,
        stiffness: f32,
        bending_stiffness: f32,
        sewing_shrink_speed: f32,
        sewing_stiffness: Option<f32>,
        enable_sewing_lock: Option<bool>,
        sewing_lock_distance: Option<f32>,
        compression_stiffness: Option<f32>,
        shear_stiffness: Option<f32>,
        workgroup_size: u32,
        solver_mode: u32,
        enable_compact_readback: Option<bool>,
        enable_pair_cache: Option<bool>,
        areal_density: Option<f32>,
        enable_coarse_constraints: Option<bool>,
        self_collision_algorithm: Option<u32>,
    ) -> PyResult<Self> {

        let pos_view = positions.as_array();
        let edge_view = edges.as_array();

        let n_verts = pos_view.shape()[0];
        let mut pos_vec = Vec::with_capacity(n_verts);
        for row in pos_view.outer_iter() {
            if row.len() != 3 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "positions配列の各頂点は3次元 (x, y, z) である必要があります",
                ));
            }
            pos_vec.push([row[0], row[1], row[2]]);
        }

        let n_edges = edge_view.shape()[0];
        let mut edge_vec = Vec::with_capacity(n_edges);
        for row in edge_view.outer_iter() {
            if row.len() != 2 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "edges配列の各エッジは2要素 (v0, v1) である必要があります",
                ));
            }
            if (row[0] as usize) >= n_verts || (row[1] as usize) >= n_verts {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "edges に頂点数 ({}) 以上のインデックスが含まれています: [{}, {}]",
                    n_verts, row[0], row[1]
                )));
            }
            edge_vec.push([row[0], row[1]]);
        }

        let mut face_vec = Vec::new();
        if let Some(f_arr) = faces {
            let f_view = f_arr.as_array();
            if f_view.shape()[1] != 3 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "faces配列の各面は3頂点 (v0, v1, v2) である必要があります",
                ));
            }
            for row in f_view.outer_iter() {
                if (row[0] as usize) >= n_verts
                    || (row[1] as usize) >= n_verts
                    || (row[2] as usize) >= n_verts
                {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "faces に頂点数 ({}) 以上のインデックスが含まれています: [{}, {}, {}]",
                        n_verts, row[0], row[1], row[2]
                    )));
                }
                face_vec.push([row[0], row[1], row[2]]);
            }
        }
        let faces_opt = if face_vec.is_empty() {
            None
        } else {
            Some(face_vec.as_slice())
        };

        let mut sew_vec = Vec::new();
        if let Some(s_arr) = sewing_springs {
            let s_view = s_arr.as_array();
            if s_view.shape()[1] != 2 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "sewing_springs配列の各ペアは2頂点 (v0, v1) である必要があります",
                ));
            }
            for row in s_view.outer_iter() {
                if (row[0] as usize) >= n_verts || (row[1] as usize) >= n_verts {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "sewing_springs に頂点数 ({}) 以上のインデックスが含まれています: [{}, {}]",
                        n_verts, row[0], row[1]
                    )));
                }
                sew_vec.push([row[0], row[1]]);
            }
        }
        let sew_opt = if sew_vec.is_empty() {
            None
        } else {
            Some(sew_vec.as_slice())
        };

        let inv_m_vec: Option<Vec<f32>> = match inv_masses {
            Some(arr) => {
                let v = arr.to_vec().map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!("inv_massesの変換失敗: {e}"))
                })?;
                if v.len() != n_verts {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "inv_masses の長さ ({}) が頂点数 ({}) と一致しません",
                        v.len(),
                        n_verts
                    )));
                }
                Some(v)
            }
            None => None,
        };
        let layer_id_vec: Option<Vec<u32>> = match layer_ids {
            Some(arr) => {
                let v = arr.to_vec().map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!("layer_idsの変換失敗: {e}"))
                })?;
                if v.len() != n_verts {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "layer_ids の長さ ({}) が頂点数 ({}) と一致しません",
                        v.len(),
                        n_verts
                    )));
                }
                Some(v)
            }
            None => None,
        };
        let thick_vec: Option<Vec<f32>> = match thicknesses {
            Some(arr) => {
                let v = arr.to_vec().map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!("thicknessesの変換失敗: {e}"))
                })?;
                if v.len() != n_verts {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "thicknesses の長さ ({}) が頂点数 ({}) と一致しません",
                        v.len(),
                        n_verts
                    )));
                }
                Some(v)
            }
            None => None,
        };

        let ctx = GpuContext::get_or_init().map_err(|e| {
            pyo3::exceptions::PyRuntimeError::new_err(format!("GPU初期化失敗: {e}"))
        })?;

        let tension_stiffness = stiffness;
        let comp_stiffness = compression_stiffness.unwrap_or(stiffness);
        let sh_stiffness = shear_stiffness.unwrap_or(stiffness * 0.5);

        let mesh = ClothMesh::from_raw_with_opts(
            &pos_vec,
            &edge_vec,
            faces_opt,
            inv_m_vec.as_deref(),
            sew_opt,
            layer_id_vec.as_deref(),
            thick_vec.as_deref(),
            layer_id,
            thickness,
            tension_stiffness,
            comp_stiffness,
            sh_stiffness,
            bending_stiffness,
            sewing_shrink_speed,
            sewing_stiffness,
            enable_sewing_lock,
            enable_coarse_constraints.unwrap_or(false),
        );


        let mut simulator = GpuClothSimulator::with_options(ctx, mesh, workgroup_size, solver_mode);
        if let Some(density) = areal_density {
            simulator.set_areal_density(density);
        }
        if let Some(dist) = sewing_lock_distance {
            simulator.set_sewing_lock_distance(dist);
        }
        if let Some(compact) = enable_compact_readback {
            simulator.set_enable_compact_readback(compact);
        }
        if let Some(pair_cache) = enable_pair_cache {
            simulator.set_enable_pair_cache(pair_cache);
        }
        if let Some(algo) = self_collision_algorithm {
            simulator.set_self_collision_algorithm(algo);
        }

        Ok(Self { simulator })

    }

    /// SimInitSpec JSON から直接シミュレータを構築する
    #[staticmethod]
    fn from_init_spec_json(json_str: &str) -> PyResult<Self> {
        let spec: SimInitSpec = serde_json::from_str(json_str).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("SimInitSpec JSON解析失敗: {e}"))
        })?;
        let ctx = GpuContext::get_or_init().map_err(|e| {
            pyo3::exceptions::PyRuntimeError::new_err(format!("GPU初期化失敗: {e}"))
        })?;
        Ok(Self {
            simulator: GpuClothSimulator::from_init_spec(ctx, &spec),
        })
    }

    /// シミュレーションを 1 フレーム進める（同期）
    /// substeps が None の場合、コアの適応サブステップ設定（または既定値）に基づき実効ステップ数を自動算出
    /// 戻り値: 実際に実行された実効サブステップ数
    #[pyo3(signature = (dt=0.016666667, substeps=None, solver_iterations=None))]
    fn step(
        &mut self,
        py: Python<'_>,
        dt: f32,
        substeps: Option<u32>,
        solver_iterations: Option<u32>,
    ) -> u32 {
        if let Some(iters) = solver_iterations {
            self.simulator.set_solver_iterations(iters);
        }
        let requested = substeps.unwrap_or(0);
        py.allow_threads(|| {
            self.simulator.step(dt, requested);
        });
        self.simulator.effective_substeps()
    }

    /// 直近の物理ステップで使用された実効サブステップ数を取得する
    fn get_effective_substeps(&self) -> u32 {
        self.simulator.effective_substeps()
    }

    /// 直近の物理ステップで使用された実効イテレーション数を取得する
    fn get_effective_solver_iterations(&self) -> u32 {
        self.simulator.effective_solver_iterations()
    }

    /// 適応サブステップ設定を更新する
    fn set_adaptive_substep_options(&mut self, enabled: bool, min_substeps: u32, max_substeps: u32) {
        self.simulator.set_adaptive_substep_options(enabled, min_substeps, max_substeps);
    }

    /// 外部変位量（マウスドラッグやコライダー移動等）を通知する
    fn note_external_displacement(&mut self, disp: f32) {
        self.simulator.note_external_displacement(disp);
    }

    /// 単一サブステップのみ計算を進める（オンデマンド・サブステップ顕微鏡解析用）
    #[pyo3(signature = (dt_sub=0.0016666667))]
    fn step_single_substep(&mut self, py: Python<'_>, dt_sub: f32) {
        py.allow_threads(|| {
            self.simulator.step_single_substep(dt_sub);
        });
    }

    /// 準静的一瞬ドレープを実行し、重力・衝突・拘束の釣り合い位置へ即座に収束させる
    #[pyo3(signature = (substeps=40, damping=0.85))]
    fn instant_drape(&mut self, py: Python<'_>, substeps: Option<u32>, damping: Option<f32>) -> u32 {
        let actual_substeps = substeps.unwrap_or(40);
        let actual_damping = damping.unwrap_or(0.85);
        py.allow_threads(|| self.simulator.instant_drape(actual_substeps, actual_damping))
    }

    /// シミュレーションを非同期に 1 フレーム進める（GPU計算を発行しCPUブロックなしで即座に復帰）
    #[pyo3(signature = (dt=0.016666667, substeps=None, solver_iterations=None))]
    fn step_async(&mut self, dt: f32, substeps: Option<u32>, solver_iterations: Option<u32>) {
        if let Some(iters) = solver_iterations {
            self.simulator.set_solver_iterations(iters);
        }
        let requested = substeps.unwrap_or(0);
        self.simulator.step_async(dt, requested);
    }

    /// 非同期実行された前フレームの頂点位置を回収する（成功時 True, 未実行/失敗時 False）
    fn fetch_positions<'py>(&mut self, _py: Python<'py>, out_array: Bound<'py, PyArray1<f32>>) -> PyResult<bool> {
        let mut out_rw = out_array.try_readwrite().map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "out_array は書き込み可能な NumPy 配列である必要があります: {}",
                e
            ))
        })?;
        let out_slice = out_rw.as_slice_mut()?;
        let ok = self.simulator.fetch_positions_flat(out_slice);
        Ok(ok)
    }

    /// シミュレーションを 1 フレーム進め、計算結果座標をGPU内部のリングバッファに保存する（待機・転送ゼロで即座に復帰）
    /// 戻り値: 現在バッファリングされているフレーム数 (1 ..= 8)
    #[pyo3(signature = (dt=0.016666667, substeps=None, solver_iterations=None))]
    fn step_buffered(&mut self, dt: f32, substeps: Option<u32>, solver_iterations: Option<u32>) -> u32 {
        if let Some(iters) = solver_iterations {
            self.simulator.set_solver_iterations(iters);
        }
        let requested = substeps.unwrap_or(0);
        self.simulator.step_buffered(dt, requested)
    }

    /// リングバッファにたまっている全フレームの頂点座標を一度のPCIe転送でまとめて取得する
    /// out_array の長さは (buffered_frame_count * num_vertices * 3) 以上である必要があります
    /// 戻り値: 取得したフレーム数
    fn fetch_buffered_positions<'py>(&mut self, _py: Python<'py>, out_array: Bound<'py, PyArray1<f32>>) -> PyResult<u32> {
        let mut out_rw = out_array.try_readwrite().map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "out_array は書き込み可能な NumPy 配列である必要があります: {}",
                e
            ))
        })?;
        let out_slice = out_rw.as_slice_mut()?;
        let count = self.simulator.fetch_buffered_positions(out_slice);
        Ok(count)
    }

    /// 現在リングバッファにたまっているフレーム数を取得
    fn get_buffered_frame_count(&self) -> u32 {
        self.simulator.get_buffered_frame_count()
    }

    /// リングバッファの蓄積カウントをクリアする
    fn clear_frame_buffer(&mut self) {
        self.simulator.clear_frame_buffer();
    }

    /// 拘束解決の反復回数を設定 (1サブステップあたり)
    fn set_solver_iterations(&mut self, iterations: u32) {
        self.simulator.set_solver_iterations(iterations);
    }

    /// ソルバーモードを設定 (0: Coloring, 1: Atomic Jacobi)
    fn set_solver_mode(&mut self, mode: u32) {
        self.simulator.set_solver_mode(mode);
    }

    /// 現在のソルバーモードを取得
    fn get_solver_mode(&self) -> u32 {
        self.simulator.solver_mode
    }

    /// ワークグループサイズを設定 (32 または 64)
    fn set_workgroup_size(&mut self, wg_size: u32) {
        self.simulator.set_workgroup_size(wg_size);
    }

    /// 現在のワークグループサイズを取得
    fn get_workgroup_size(&self) -> u32 {
        self.simulator.workgroup_size
    }

    /// 自己衝突・レイヤー衝突処理の有効/無効を設定
    fn set_enable_self_collision(&mut self, enable: bool) {
        self.simulator.set_enable_self_collision(enable);
    }

    /// 自己衝突および貫通解消 (Untangling) オプションを設定
    #[pyo3(signature = (relief_factor=0.2, max_displacement_ratio=0.2, exclude_neighbors=true, enable_normal_untangling=true, max_iterations=128))]
    fn set_self_collision_options(
        &mut self,
        relief_factor: f32,
        max_displacement_ratio: f32,
        exclude_neighbors: bool,
        enable_normal_untangling: bool,
        max_iterations: u32,
    ) {
        self.simulator.set_self_collision_options(
            relief_factor,
            max_displacement_ratio,
            exclude_neighbors,
            enable_normal_untangling,
            max_iterations,
        );
    }

    /// Coupled自己衝突モードと緩和イテレーション数を設定
    /// mode: 0: 外側のみ, 1: 外側+Post-Relaxation, 2: 反復内のみ, 3: 反復内+Post-Relaxation
    /// relaxation_iters: Post-Relaxation時の距離拘束反復回数
    #[pyo3(signature = (mode=0, relaxation_iters=1))]
    fn set_coupled_self_collision_options(&mut self, mode: u32, relaxation_iters: u32) {
        self.simulator.set_coupled_self_collision_options(mode, relaxation_iters);
    }

    /// コライダー衝突拘束を反復ループ内で同調解決するか（Coupled XPBD）、反復外で1回解決するかを設定
    fn set_coupled_collider(&mut self, enabled: bool) {
        self.simulator.set_coupled_collider(enabled);
    }

    /// 低サブステップ・侵入リスク時にコライダー衝突を自動で Coupled 解決に強制切り替えするかを設定
    fn set_auto_coupled_on_low_substeps(&mut self, enabled: bool) {
        self.simulator.set_auto_coupled_on_low_substeps(enabled);
    }

    /// 低サブステップ時にトポロジー伝播深度を維持するためイテレーション数を自動補償するかを設定
    fn set_auto_compensate_iterations(&mut self, enabled: bool) {
        self.simulator.set_auto_compensate_iterations(enabled);
    }

    /// 直近フレームで観測された最大引張歪み率 (Strain) を取得する
    fn get_last_step_max_strain(&self) -> f32 {
        self.simulator.last_step_max_strain()
    }

    /// 歪み駆動型の適応制御オプションを設定する
    #[pyo3(signature = (enabled=true, tolerance=0.008))]
    fn set_strain_adaptive_options(&mut self, enabled: bool, tolerance: f32) {
        self.simulator.set_strain_adaptive_options(enabled, tolerance);
    }

    /// 自己衝突判定を実行するサブステップ間隔を設定 (1: 毎サブステップ, 2: 2サブステップ毎)
    fn set_self_collision_substep_interval(&mut self, interval: u32) {
        self.simulator.set_self_collision_substep_interval(interval);
    }

    /// エッジ対エッジ自己衝突判定を実行するサブステップ間隔を設定 (0: 無効, 1: 毎サブステップ, 2: 2サブステップ毎)
    fn set_self_collision_ee_substep_interval(&mut self, interval: u32) {
        self.simulator.set_self_collision_ee_substep_interval(interval);
    }

    /// 診断用のGPU時刻計測の有効/無効を設定する。非対応環境では偽を返す
    fn set_profiling_enabled(&mut self, enable: bool) -> bool {
        self.simulator.set_profiling_enabled(enable)
    }

    /// 直近の完成フレームの (パス名, ミリ秒) を回収する
    fn take_profile(&self) -> Vec<(String, f32)> {
        self.simulator.take_profile()
    }

    /// 直近の完成フレームを chrometrace JSON へ保存する
    fn save_profile_trace(&self, path: String) -> PyResult<()> {
        self.simulator
            .save_profile_trace(std::path::Path::new(&path))
            .map_err(|e| pyo3::exceptions::PyOSError::new_err(e.to_string()))
    }

    /// 現在の自己衝突サブステップ間隔を取得
    fn get_self_collision_substep_interval(&self) -> u32 {
        self.simulator.self_collision_substep_interval()
    }

    /// 現在のエッジ対エッジ自己衝突サブステップ間隔を取得
    fn get_self_collision_ee_substep_interval(&self) -> u32 {
        self.simulator.self_collision_ee_substep_interval()
    }

    /// 法線展開 (Untangling) の実効フラグを取得。単一レイヤーでは
    /// ユーザー設定がONでも偽を返す (法線パス省略・結果は同一)。
    fn get_effective_normal_untangling(&self) -> bool {
        self.simulator.effective_normal_untangling()
    }

    /// 頂点レイヤーが2種類以上あるかを取得 (構築時に確定)。
    fn get_has_multiple_layers(&self) -> bool {
        self.simulator.has_multiple_layers
    }

    /// コンパクトリードバックの有効/無効を設定 (true: 12B/頂点, false: 48B/頂点)
    fn set_enable_compact_readback(&mut self, enable: bool) {
        self.simulator.set_enable_compact_readback(enable);
    }

    /// 現在のコンパクトリードバック設定を取得
    fn get_enable_compact_readback(&self) -> bool {
        self.simulator.enable_compact_readback
    }

    /// 生成時のビルド計測 [(名前, ミリ秒)] を取得する (起動時間の診断用)。
    /// 先頭エントリは共有キャッシュのヒット/ビルド結果を示す。
    fn get_build_timings(&self) -> Vec<(String, f32)> {
        self.simulator.build_timings().to_vec()
    }

    /// 接触候補ペアキャッシュ (Active Pair Caching) の有効/無効を設定
    fn set_enable_pair_cache(&mut self, enable: bool) {
        self.simulator.set_enable_pair_cache(enable);
    }

    /// 現在の接触候補ペアキャッシュ設定を取得
    fn get_enable_pair_cache(&self) -> bool {
        self.simulator.enable_pair_cache()
    }

    /// 自己衝突アルゴリズムを設定 (0: DIRECT, 1: PAIR_CACHE, 2: VERTEX_VERTEX)
    fn set_self_collision_algorithm(&mut self, algo: u32) {
        self.simulator.set_self_collision_algorithm(algo);
    }

    /// 現在の自己衝突アルゴリズムを取得
    fn get_self_collision_algorithm(&self) -> u32 {
        self.simulator.get_self_collision_algorithm()
    }

    /// 仮想頂点数を取得
    fn get_num_virtual_vertices(&self) -> u32 {
        self.simulator.num_virtual_vertices
    }

    /// 仮想頂点サンプリングが安全上限（キャップ）で制限されたかを返す
    fn is_virtual_sampling_clamped(&self) -> bool {
        self.simulator.is_virtual_sampling_clamped()
    }

    /// ペアキャッシュ詳細オプションを設定
    /// margin_mode: 0=Fixed(従来), 1=AutoVelocity(速度スイープ自動拡張)
    #[pyo3(signature = (max_vt_pairs=65536, max_ee_pairs=65536, margin_mode=1, safety_margin=0.005, horizon_scale=1.3, max_horizon=0.02))]
    fn set_pair_cache_options(
        &mut self,
        max_vt_pairs: u32,
        max_ee_pairs: u32,
        margin_mode: u32,
        safety_margin: f32,
        horizon_scale: f32,
        max_horizon: f32,
    ) {
        self.simulator.set_pair_cache_options(
            max_vt_pairs,
            max_ee_pairs,
            margin_mode,
            safety_margin,
            horizon_scale,
            max_horizon,
        );
    }

    /// 最終サブステップ直進フォールバックの有効/無効を設定
    fn set_enable_pair_cache_final_fallback(&mut self, enable: bool) {
        self.simulator.set_enable_pair_cache_final_fallback(enable);
    }

    /// 最終サブステップ直進フォールバック設定を取得
    fn get_enable_pair_cache_final_fallback(&self) -> bool {
        self.simulator.enable_pair_cache_final_fallback()
    }

    /// ペアキャッシュ統計を取得 (vt_count, ee_count, max_vt, max_ee)。飽和検出用。
    fn get_pair_cache_stats(&self) -> (u32, u32, u32, u32) {
        self.simulator.get_pair_cache_stats()
    }

    /// 収集中のアクティブペア一覧を取得 (vt_count, ee_count, vt4頂点ID列, ee4頂点ID列)。
    /// デバッグ専用ブロッキング読戻し。監査サンプリング等に限定すること。
    fn get_active_pairs(&self) -> (u32, u32, Vec<Vec<u32>>, Vec<Vec<u32>>) {
        let (vt_count, ee_count, vt_pairs, ee_pairs) = self.simulator.get_active_pairs();
        (
            vt_count,
            ee_count,
            vt_pairs.iter().map(|p| p.to_vec()).collect(),
            ee_pairs.iter().map(|p| p.to_vec()).collect(),
        )
    }


    /// 頂点位置を NumPy フラット配列 (len = num_vertices * 3) に同期的に書き戻す
    fn get_positions<'py>(&self, _py: Python<'py>, out_array: Bound<'py, PyArray1<f32>>) -> PyResult<()> {
        let mut out_rw = out_array.try_readwrite().map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "out_array は書き込み可能な NumPy 配列である必要があります: {}",
                e
            ))
        })?;
        let out_slice = out_rw.as_slice_mut()?;
        self.simulator.get_positions_flat(out_slice);
        Ok(())
    }

    /// 頂点座標および速度ベクトルを直接設定し、シミュレーション状態を任意フレームへ復元する
    #[pyo3(signature = (positions, velocities=None))]
    fn set_positions_and_velocities<'py>(
        &mut self,
        _py: Python<'py>,
        positions: PyReadonlyArray2<f32>,
        velocities: Option<PyReadonlyArray2<f32>>,
    ) -> PyResult<()> {
        let pos_view = positions.as_array();
        let mut pos_vec = Vec::with_capacity(pos_view.shape()[0]);
        for row in pos_view.outer_iter() {
            if row.len() >= 3 {
                pos_vec.push([row[0], row[1], row[2]]);
            }
        }

        let vel_vec = if let Some(vels) = velocities {
            let vel_view = vels.as_array();
            let mut v_vec = Vec::with_capacity(vel_view.shape()[0]);
            for row in vel_view.outer_iter() {
                if row.len() >= 3 {
                    v_vec.push([row[0], row[1], row[2]]);
                }
            }
            Some(v_vec)
        } else {
            None
        };

        self.simulator.set_positions_and_velocities(&pos_vec, vel_vec.as_deref());
        Ok(())
    }

    /// 球コライダーを追加
    #[pyo3(signature = (center, radius, friction=0.0, restitution=0.0))]
    fn add_sphere_collider(&mut self, center: [f32; 3], radius: f32, friction: f32, restitution: f32) {
        self.simulator.add_sphere_collider(center, radius, friction, restitution);
    }

    /// カプセルコライダーを追加
    #[pyo3(signature = (point_a, point_b, radius, friction=0.0, restitution=0.0))]
    fn add_capsule_collider(&mut self, point_a: [f32; 3], point_b: [f32; 3], radius: f32, friction: f32, restitution: f32) {
        self.simulator.add_capsule_collider(point_a, point_b, radius, friction, restitution);
    }

    /// 平面コライダーを追加
    #[pyo3(signature = (point, normal, friction=0.0, restitution=0.0))]
    fn add_plane_collider(&mut self, point: [f32; 3], normal: [f32; 3], friction: f32, restitution: f32) {
        self.simulator.add_plane_collider(point, normal, friction, restitution);
    }

    /// メッシュ三角形コライダーを設定 (triangles: shape [N, 3, 3], attributes: shape [N, 4] optional)
    #[pyo3(signature = (triangles, friction=0.3, thickness=0.01, restitution=0.0, single_sided=true, attributes=None))]
    fn set_mesh_collider_triangles(
        &mut self,
        triangles: PyReadonlyArray3<f32>,
        friction: f32,
        thickness: f32,
        restitution: f32,
        single_sided: bool,
        attributes: Option<PyReadonlyArray2<f32>>,
    ) -> PyResult<()> {
        let tri_view = triangles.as_array();
        let n_triangles = tri_view.shape()[0];
        let mut mesh_triangles = Vec::with_capacity(n_triangles);
        let default_flags = if single_sided { 1u32 } else { 0u32 };

        let attr_opt = attributes.as_ref().map(|a| a.as_array());
        if let Some(ref attr_view) = attr_opt {
            if attr_view.shape()[0] < n_triangles || attr_view.shape()[1] < 4 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "attributes は shape (N_triangles, >=4) である必要があります",
                ));
            }
        }

        for (i, tri) in tri_view.outer_iter().enumerate() {
            if tri.shape() != [3, 3] {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "各三角形は 3 頂点 x 3 座標 (shape [3, 3]) である必要があります",
                ));
            }
            let p0 = [tri[[0, 0]], tri[[0, 1]], tri[[0, 2]]];
            let p1 = [tri[[1, 0]], tri[[1, 1]], tri[[1, 2]]];
            let p2 = [tri[[2, 0]], tri[[2, 1]], tri[[2, 2]]];

            let (fric, thick, rest, flags) = if let Some(ref attr_view) = attr_opt {
                let row = attr_view.row(i);
                let f = row[0];
                let t = row[1];
                let r = row[2];
                let s = row[3].round() as u32;
                (f, t, r, s)
            } else {
                (friction, thickness, restitution, default_flags)
            };

            mesh_triangles.push(GpuMeshTriangle {
                p0,
                friction: fric,
                p1,
                thickness: thick,
                p2,
                restitution: rest,
                flags,
                _pad: [0.0; 3],
            });
        }

        self.simulator.set_mesh_triangles(&mesh_triangles);
        Ok(())
    }

    /// すべてのコライダーをクリア
    fn clear_colliders(&mut self) {
        self.simulator.clear_colliders();
    }

    /// ボーンSDFコライダーを設定
    /// - width, height, depth: 3Dテクスチャ解像度
    /// - texture_bytes: 生バイト列 (Rg16Float)
    /// - bone_infos: shape [N, 20] (各ボーンの aabb_min:4, aabb_max:4, uvw_scale:4, uvw_offset:4, params:4)
    #[pyo3(signature = (width, height, depth, texture_bytes, bone_infos))]
    fn set_bone_sdf_colliders(
        &mut self,
        width: u32,
        height: u32,
        depth: u32,
        texture_bytes: &[u8],
        bone_infos: PyReadonlyArray2<f32>,
    ) -> PyResult<()> {
        let info_view = bone_infos.as_array();
        let n_bones = info_view.shape()[0];
        let mut gpu_bone_infos = Vec::with_capacity(n_bones);

        for row in info_view.outer_iter() {
            if row.len() < 20 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "bone_infos の各行は少なくとも 20 要素必要です",
                ));
            }
            gpu_bone_infos.push(GpuBoneInfo {
                aabb_min: [row[0], row[1], row[2], row[3]],
                aabb_max: [row[4], row[5], row[6], row[7]],
                uvw_scale: [row[8], row[9], row[10], row[11]],
                uvw_offset: [row[12], row[13], row[14], row[15]],
                params: [row[16], row[17], row[18], row[19]],
            });
        }

        self.simulator.set_bone_sdf_colliders(
            width,
            height,
            depth,
            texture_bytes,
            &gpu_bone_infos,
        );
        Ok(())
    }

    /// 各ボーンのワールド変換行列を更新（毎フレーム実行）
    /// - world_matrices: shape [N, 4, 4]
    /// - inv_world_matrices: shape [N, 4, 4]
    /// - dirty_bone_indices: オプション。更新対象のボーンID配列（None: 全ボーン、空配列: 更新スキップ）
    #[pyo3(signature = (world_matrices, inv_world_matrices, dirty_bone_indices=None))]
    fn update_bone_transforms(
        &mut self,
        world_matrices: PyReadonlyArray3<f32>,
        inv_world_matrices: PyReadonlyArray3<f32>,
        dirty_bone_indices: Option<PyReadonlyArray1<u32>>,
    ) -> PyResult<()> {
        let w_view = world_matrices.as_array();
        let inv_view = inv_world_matrices.as_array();
        let n_bones = w_view.shape()[0];
        if w_view.shape()[1] != 4
            || w_view.shape()[2] != 4
            || inv_view.shape()[0] != n_bones
            || inv_view.shape()[1] != 4
            || inv_view.shape()[2] != 4
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "world_matrices と inv_world_matrices は一致する shape (N, 4, 4) である必要があります",
            ));
        }

        let mut transforms = Vec::with_capacity(n_bones);
        for i in 0..n_bones {
            let mut w_mat = [[0.0f32; 4]; 4];
            let mut inv_mat = [[0.0f32; 4]; 4];

            for r in 0..4 {
                for c in 0..4 {
                    w_mat[r][c] = w_view[[i, r, c]];
                    inv_mat[r][c] = inv_view[[i, r, c]];
                }
            }

            transforms.push(GpuBoneTransform {
                world_matrix: w_mat,
                inv_world_matrix: inv_mat,
            });
        }

        self.simulator.update_bone_transforms(&transforms);

        let dirty_vec = dirty_bone_indices.map(|arr| arr.as_array().to_vec());
        self.simulator.set_dynamic_bone_sdf_dirty_bones(dirty_vec);
        Ok(())
    }

    /// 動的ボーンSDFのDirtyボーンインデックス（再ベイク対象）を設定
    #[pyo3(signature = (dirty_bone_indices=None))]
    fn set_dynamic_bone_sdf_dirty_bones(
        &mut self,
        dirty_bone_indices: Option<PyReadonlyArray1<u32>>,
    ) {
        let dirty_vec = dirty_bone_indices.map(|arr| arr.as_array().to_vec());
        self.simulator.set_dynamic_bone_sdf_dirty_bones(dirty_vec);
    }

    /// ボーンSDFコライダーをクリア
    fn clear_bone_sdf_colliders(&mut self) {
        self.simulator.clear_bone_sdf_colliders();
    }

    /// フルGPU動的SDFコライダーを初期化・設定する
    #[pyo3(signature = (
        width,
        height,
        depth,
        res,
        bone_infos,
        rest_verts,
        bone_indices,
        bone_weights,
        tri_sources,
        tri_weights,
        bone_bind_inv_matrices,
        update_interval=1
    ))]
    fn setup_dynamic_bone_sdf(
        &mut self,
        width: u32,
        height: u32,
        depth: u32,
        res: u32,
        bone_infos: PyReadonlyArray2<f32>,
        rest_verts: PyReadonlyArray2<f32>,
        bone_indices: PyReadonlyArray2<u32>,
        bone_weights: PyReadonlyArray2<f32>,
        tri_sources: PyReadonlyArray2<u32>,
        tri_weights: PyReadonlyArray2<f32>,
        bone_bind_inv_matrices: PyReadonlyArray3<f32>,
        update_interval: u32,
    ) -> PyResult<()> {
        if res == 0 || width == 0 || height == 0 || depth == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "width, height, depth, res はすべて 1 以上である必要があります",
            ));
        }
        let info_view = bone_infos.as_array();
        let n_bones = info_view.shape()[0];
        let mut gpu_bone_infos = Vec::with_capacity(n_bones);
        for row in info_view.outer_iter() {
            if row.len() < 20 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "bone_infos の各行は少なくとも 20 要素必要です",
                ));
            }
            gpu_bone_infos.push(GpuBoneInfo {
                aabb_min: [row[0], row[1], row[2], row[3]],
                aabb_max: [row[4], row[5], row[6], row[7]],
                uvw_scale: [row[8], row[9], row[10], row[11]],
                uvw_offset: [row[12], row[13], row[14], row[15]],
                params: [row[16], row[17], row[18], row[19]],
            });
        }

        let rv_view = rest_verts.as_array();
        let bi_view = bone_indices.as_array();
        let bw_view = bone_weights.as_array();
        let n_verts = rv_view.shape()[0];

        if rv_view.shape()[1] < 3 || bi_view.shape()[1] < 4 || bw_view.shape()[1] < 4 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "rest_verts は >=3 列、bone_indices / bone_weights は >=4 列である必要があります",
            ));
        }
        if bi_view.shape()[0] != n_verts || bw_view.shape()[0] != n_verts {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "rest_verts, bone_indices, bone_weights の頂点数が一致しません",
            ));
        }

        let mut gpu_rest_verts = Vec::with_capacity(n_verts);
        for i in 0..n_verts {
            let r_row = rv_view.row(i);
            let b_idx = bi_view.row(i);
            let b_w = bw_view.row(i);

            let pos = [r_row[0], r_row[1], r_row[2]];
            let normal = if r_row.len() >= 6 {
                [r_row[3], r_row[4], r_row[5]]
            } else {
                [0.0, 1.0, 0.0]
            };

            gpu_rest_verts.push(GpuSkinningVertex {
                pos,
                _pad0: 0.0,
                normal,
                _pad1: 0.0,
                bone_indices: [b_idx[0], b_idx[1], b_idx[2], b_idx[3]],
                bone_weights: [b_w[0], b_w[1], b_w[2], b_w[3]],
            });
        }

        let ts_view = tri_sources.as_array();
        let tw_view = tri_weights.as_array();
        let n_tris = ts_view.shape()[0];
        if tw_view.shape()[0] != n_tris {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "tri_sources と tri_weights の三角形数が一致しません",
            ));
        }

        let mut gpu_tri_sources = Vec::with_capacity(n_tris);
        let mut seen_tris: std::collections::HashSet<[u32; 3]> =
            std::collections::HashSet::with_capacity(n_tris);
        let mut unique_tris: Vec<[i32; 3]> = Vec::with_capacity(n_tris);

        for i in 0..n_tris {
            let ts_row = ts_view.row(i);
            let tw_row = tw_view.row(i);
            if ts_row.len() < 4 || tw_row.len() < 3 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "tri_sources は 4要素 (i0, i1, i2, bone_idx)、tri_weights は 3要素 (w0, w1, w2) 必要です",
                ));
            }
            let (i0, i1, i2) = (ts_row[0], ts_row[1], ts_row[2]);
            let mut sorted = [i0, i1, i2];
            sorted.sort_unstable();
            if seen_tris.insert(sorted) {
                if let (Ok(a), Ok(b), Ok(c)) = (
                    i32::try_from(i0),
                    i32::try_from(i1),
                    i32::try_from(i2),
                ) {
                    unique_tris.push([a, b, c]);
                }
            }
            gpu_tri_sources.push(GpuBoneTriangleSource {
                i0,
                i1,
                i2,
                bone_idx: ts_row[3],
                w0: tw_row[0],
                w1: tw_row[1],
                w2: tw_row[2],
                _pad: 0.0,
            });
        }

        // 重複排除済み元メッシュ三角形から開放境界エッジビットマスク (1|2|4) を構築し動的スキニングへ伝播
        let open_edges = cloth_core::sdf_baker::collect_open_boundary_undirected_edges(
            &unique_tris,
            gpu_rest_verts.len(),
        );
        for ts in &mut gpu_tri_sources {
            if let (Ok(i0), Ok(i1), Ok(i2)) = (
                i32::try_from(ts.i0),
                i32::try_from(ts.i1),
                i32::try_from(ts.i2),
            ) {
                if i0 != i1 && i1 != i2 && i2 != i0 {
                    let mut bmask = 0u32;
                    if open_edges.contains(&(i0.min(i1), i0.max(i1))) {
                        bmask |= 1;
                    }
                    if open_edges.contains(&(i1.min(i2), i1.max(i2))) {
                        bmask |= 2;
                    }
                    if open_edges.contains(&(i2.min(i0), i2.max(i0))) {
                        bmask |= 4;
                    }
                    ts._pad = bmask as f32;
                }
            }
        }

        let inv_view = bone_bind_inv_matrices.as_array();
        if inv_view.shape()[0] < n_bones
            || inv_view.shape()[1] != 4
            || inv_view.shape()[2] != 4
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "bone_bind_inv_matrices は shape (N_bones, 4, 4) である必要があります",
            ));
        }
        let mut bind_inv_mats = Vec::with_capacity(n_bones);
        for i in 0..n_bones {
            let mut mat = [[0.0f32; 4]; 4];
            for r in 0..4 {
                for c in 0..4 {
                    mat[r][c] = inv_view[[i, r, c]];
                }
            }
            bind_inv_mats.push(mat);
        }

        // 各ボーンの三角形範囲 (tri_start, tri_count) を算出
        let mut bone_tri_counts = vec![0u32; n_bones];
        let mut bone_tri_starts = vec![0u32; n_bones];
        for (idx, ts) in gpu_tri_sources.iter().enumerate() {
            let b = ts.bone_idx as usize;
            if b < n_bones {
                if bone_tri_counts[b] == 0 {
                    bone_tri_starts[b] = idx as u32;
                }
                bone_tri_counts[b] += 1;
            }
        }

        let n_cols = (width / res).max(1);
        let n_rows = (height / res).max(1);
        let b_per_layer = n_cols * n_rows;

        let mut bake_params = Vec::with_capacity(n_bones);
        for b in 0..n_bones {
            let l = b as u32 / b_per_layer;
            let rem = b as u32 % b_per_layer;
            let r = rem / n_cols;
            let c = rem % n_cols;

            let info = &gpu_bone_infos[b];
            bake_params.push(GpuBakeParams {
                local_min: [info.aabb_min[0], info.aabb_min[1], info.aabb_min[2]],
                tri_start: bone_tri_starts[b],
                local_max: [info.aabb_max[0], info.aabb_max[1], info.aabb_max[2]],
                tri_count: bone_tri_counts[b],
                tile_col: c,
                tile_row: r,
                tile_layer: l,
                res,
                total_width: width,
                total_height: height,
                total_depth: depth,
                row_pitch: 0,
            });
        }

        let setup = DynamicBoneSdfSetup {
            width,
            height,
            depth,
            res,
            bone_infos: gpu_bone_infos,
            rest_verts: gpu_rest_verts,
            tri_sources: gpu_tri_sources,
            bone_bind_inv_matrices: bind_inv_mats,
            bake_params,
        };

        self.simulator.setup_dynamic_bone_sdf(setup);
        self.simulator.set_dynamic_bone_sdf_update_interval(update_interval);
        Ok(())
    }

    /// 動的ボーンSDFの有効/無効を切り替え
    fn set_dynamic_bone_sdf_enabled(&mut self, enabled: bool) {
        self.simulator.set_dynamic_bone_sdf_enabled(enabled);
    }

    /// 動的ボーンSDFの更新間隔（フレーム数）を設定
    fn set_dynamic_bone_sdf_update_interval(&mut self, interval: u32) {
        self.simulator.set_dynamic_bone_sdf_update_interval(interval);
    }

    /// コライダー最適化およびリカバリーのオプションを設定する
    #[pyo3(signature = (enable_cluster_culling=false, enable_single_sided_recovery=true, sweep_margin=0.05))]
    fn set_collider_options(
        &mut self,
        enable_cluster_culling: bool,
        enable_single_sided_recovery: bool,
        sweep_margin: f32,
    ) {
        self.simulator.set_collider_options(
            enable_cluster_culling,
            enable_single_sided_recovery,
            sweep_margin,
        );
    }

    /// 動的ピンを設定する
    #[pyo3(signature = (vertex_idx, target_pos, weight=1.0))]
    fn set_pin(&mut self, vertex_idx: u32, target_pos: [f32; 3], weight: f32) {
        self.simulator.set_pin_target(vertex_idx, target_pos, weight);
    }

    /// 指定頂点の動的ピンを解除する
    fn release_pin(&mut self, vertex_idx: u32) {
        self.simulator.release_pin(vertex_idx);
    }

    /// 複数の動的ピンを一括解除する (単一upload_pinsで確定)。
    fn release_pins_batch(&mut self, indices: Vec<u32>) {
        self.simulator.release_pins_batch(&indices);
    }

    /// すべての動的ピンを解除する
    fn clear_pins(&mut self) {
        self.simulator.clear_dynamic_pins();
    }

    /// 複数の動的ピンを一括設定する (単一upload_pinsで確定)。
    /// targets: [N, 3] 目標位置、weights: [N] ピンウェイト。
    fn set_pins_batch(
        &mut self,
        indices: Vec<u32>,
        targets: PyReadonlyArray2<f32>,
        weights: Vec<f32>,
    ) -> PyResult<()> {
        let t_view = targets.as_array();
        let mut t_vec = Vec::with_capacity(t_view.shape()[0]);
        for row in t_view.outer_iter() {
            if row.len() != 3 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "targets配列の各目標は3次元である必要があります",
                ));
            }
            t_vec.push([row[0], row[1], row[2]]);
        }
        self.simulator
            .set_pin_targets_batch(&indices, &t_vec, &weights);
        Ok(())
    }

    /// 指定された頂点インデックス群の逆質量 (inv_mass) を動的に更新する (GPUバッファへの即時反映)
    #[pyo3(signature = (indices, inv_masses))]
    fn set_vertex_inv_masses(
        &mut self,
        indices: PyReadonlyArray1<u32>,
        inv_masses: PyReadonlyArray1<f32>,
    ) -> PyResult<()> {
        let idx_slice = indices.as_slice()?;
        let inv_m_slice = inv_masses.as_slice()?;
        self.simulator.set_vertex_inv_masses(idx_slice, inv_m_slice);
        Ok(())
    }

    /// 現在の頂点基準逆質量 (original_inv_masses) の配列を取得する
    fn get_vertex_inv_masses<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let masses = self.simulator.get_vertex_inv_masses();
        Ok(PyArray1::from_vec(py, masses))
    }

    /// 初期状態にリセット
    fn reset(&mut self) {
        self.simulator.reset();
    }

    /// 指定された元エッジインデックス群に対して自然長スケール（倍率）を設定
    #[pyo3(signature = (edge_indices, scales))]
    fn set_edge_rest_length_scales(
        &mut self,
        edge_indices: PyReadonlyArray1<u32>,
        scales: PyReadonlyArray1<f32>,
    ) -> PyResult<()> {
        let indices_slice = edge_indices.as_slice()?;
        let scales_slice = scales.as_slice()?;
        self.simulator.set_edge_rest_length_scales(indices_slice, scales_slice);
        Ok(())
    }

    /// 全エッジの自然長を初期状態（スケール 1.0）にリセット
    fn reset_edge_rest_lengths(&mut self) {
        self.simulator.reset_edge_rest_lengths();
    }

    /// 指定された元エッジインデックス群に対して剛性倍率 (stiffness_multiplier) を設定
    #[pyo3(signature = (edge_indices, multipliers))]
    fn set_edge_stiffness_multipliers(
        &mut self,
        edge_indices: PyReadonlyArray1<u32>,
        multipliers: PyReadonlyArray1<f32>,
    ) -> PyResult<()> {
        let indices_slice = edge_indices.as_slice()?;
        let mult_slice = multipliers.as_slice()?;
        self.simulator
            .set_edge_stiffness_multipliers(indices_slice, mult_slice);
        Ok(())
    }

    /// 全エッジの剛性倍率を初期状態 (1.0) にリセット
    fn reset_edge_stiffness_multipliers(&mut self) {
        self.simulator.reset_edge_stiffness_multipliers();
    }

    /// 指定エッジの現在の実効引張コンプライアンスを取得
    fn get_edge_tension_compliance(&self, edge_idx: u32) -> f32 {
        self.simulator.get_edge_tension_compliance(edge_idx)
    }

    /// 指定エッジの現在の自然長を取得
    fn get_edge_rest_length(&self, edge_idx: u32) -> f32 {
        self.simulator.get_edge_rest_length(edge_idx)
    }

    /// 指定エッジの初期自然長を取得
    fn get_edge_initial_rest_length(&self, edge_idx: u32) -> f32 {
        self.simulator.get_edge_initial_rest_length(edge_idx)
    }

    /// エッジ詳細接触判定の有効/無効を設定
    fn set_enable_edge_collision(&mut self, enable: bool) {
        self.simulator.set_enable_edge_collision(enable);
    }

    /// エッジ詳細接触マージン倍率を設定
    fn set_edge_margin_scale(&mut self, scale: f32) {
        self.simulator.set_edge_margin_scale(scale);
    }

    /// エッジ詳細接触マージン固定加算値を設定 (m単位)
    fn set_edge_margin_offset(&mut self, offset: f32) {
        self.simulator.set_edge_margin_offset(offset);
    }

    /// 重力の設定
    fn set_gravity(&mut self, gx: f32, gy: f32, gz: f32) {
        self.simulator.set_gravity(gx, gy, gz);
    }

    /// 減衰率の設定
    /// 減衰率を動的に更新 (Air Damping / Velocity Damping)
    fn set_damping(&mut self, damping: f32) {
        self.simulator.set_damping(damping);
    }

    /// 剛性パラメータ（伸縮剛性・曲げ剛性）を動的に更新 (後方互換用)
    fn set_stiffness(&mut self, stretch_stiffness: f32, bending_stiffness: f32) {
        self.simulator.set_stiffness(stretch_stiffness, bending_stiffness);
    }

    /// 剛性4種（引張・圧縮・せん断・曲げ）を動的に更新
    fn set_stiffness_all(
        &mut self,
        tension_stiffness: f32,
        compression_stiffness: f32,
        shear_stiffness: f32,
        bending_stiffness: f32,
    ) {
        self.simulator.set_stiffness_all(
            tension_stiffness,
            compression_stiffness,
            shear_stiffness,
            bending_stiffness,
        );
    }

    /// 減衰4種（引張・圧縮・せん断・曲げ）を動的に反映
    fn set_damping_all(
        &mut self,
        tension_damp: f32,
        compression_damp: f32,
        shear_damp: f32,
        bending_damp: f32,
    ) {
        self.simulator.set_damping_all(
            tension_damp,
            compression_damp,
            shear_damp,
            bending_damp,
        );
    }

    /// 縫合剛性を動的に更新する
    #[pyo3(signature = (stiffness=10000.0))]
    fn set_sewing_stiffness(&mut self, stiffness: f32) {
        self.simulator.set_sewing_stiffness(stiffness);
    }

    /// 縫合の収縮速度 (m/s) を動的に設定する
    #[pyo3(signature = (speed=1.0))]
    fn set_sewing_shrink_speed(&mut self, speed: f32) {
        self.simulator.set_sewing_shrink_speed(speed);
    }

    /// 縫合の収縮速度 (m/s) を取得する
    fn get_sewing_shrink_speed(&self) -> f32 {
        self.simulator.sewing_shrink_speed
    }

    /// 縫合完了時の密着ロック有効/無効を動的に設定する
    #[pyo3(signature = (enabled=true))]
    fn set_enable_sewing_lock(&mut self, enabled: bool) {
        self.simulator.set_enable_sewing_lock(enabled);
    }

    /// 縫合の密着・吸着判定距離 (m) を動的に設定する
    #[pyo3(signature = (distance=0.02))]
    fn set_sewing_lock_distance(&mut self, distance: f32) {
        self.simulator.set_sewing_lock_distance(distance);
    }

    /// 縫合の密着・吸着判定距離 (m) を取得する
    fn get_sewing_lock_distance(&self) -> f32 {
        self.simulator.sewing_lock_distance
    }

    /// 布の面密度 (kg/m2) を設定する。記録・署名用の値。
    #[pyo3(signature = (density=0.15))]
    fn set_areal_density(&mut self, density: f32) {
        self.simulator.set_areal_density(density);
    }

    /// 縫合優先モードのオプションを設定する (工程フェーズ制御)。
    /// threshold: 結合とみなすペア割合 (0.0〜1.0)。merge_dist: 結合判定距離 (m)。
    /// ramp_frames: 重力復帰にかけるフレーム数。max_frames: 強制復帰までの上限 (0=無効)。
    #[pyo3(signature = (enabled, threshold=0.9, merge_dist=0.005, ramp_frames=3, max_frames=600))]
    fn set_sewing_priority_options(
        &mut self,
        enabled: bool,
        threshold: f32,
        merge_dist: f32,
        ramp_frames: u32,
        max_frames: u32,
    ) {
        self.simulator.set_sewing_priority_options(
            enabled,
            threshold,
            merge_dist,
            ramp_frames,
            max_frames,
        );
    }

    /// 縫合優先モードのラッチ内部状態を復元する (記録・再現用)
    #[pyo3(signature = (latched, frame, ramp_t, ratio))]
    fn set_sewing_priority_state(&mut self, latched: bool, frame: u32, ramp_t: f32, ratio: f32) {
        self.simulator.set_sewing_priority_state(latched, frame, ramp_t, ratio);
    }

    /// 直近座標から縫合結合率を測定し、ラッチ・ランプ状態を更新する。
    /// 戻り値: (結合率, 実効重力スケール, ラッチ済みか)。GPU読戻しは行わない。
    fn update_sewing_priority(&mut self, positions: PyReadonlyArray2<f32>) -> (f32, f32, bool) {
        let view = positions.as_array();
        let mut pos_vec = Vec::with_capacity(view.shape()[0]);
        for row in view.outer_iter() {
            if row.len() >= 3 {
                pos_vec.push([row[0], row[1], row[2]]);
            }
        }
        self.simulator
            .update_sewing_priority_from_positions(&pos_vec)
    }

    /// 縫合優先モードの有効状態に関わらず直近座標から縫合結合率を測定・キャッシュする。
    #[pyo3(signature = (positions, merge_dist=None))]
    fn measure_sewing_closure_ratio(
        &mut self,
        positions: PyReadonlyArray2<f32>,
        merge_dist: Option<f32>,
    ) -> PyResult<f32> {
        let view = positions.as_array();
        if view.ndim() != 2 || view.shape()[1] < 3 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "positions must have shape (N, 3)",
            ));
        }
        let mut pos_vec = Vec::with_capacity(view.shape()[0]);
        for row in view.outer_iter() {
            pos_vec.push([row[0], row[1], row[2]]);
        }
        Ok(self.simulator.measure_sewing_closure_ratio(&pos_vec, merge_dist))
    }

    /// ボーンSDFコライダーの状態を取得 (デバッグ・検証用)
    fn get_bone_sdf_info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        use pyo3::types::PyDict;
        let d = PyDict::new(py);
        d.set_item("enabled", self.simulator.bone_sdf_enabled())?;
        let (w, h, dep) = self.simulator.bone_sdf_dims().unwrap_or((0, 0, 0));
        d.set_item("width", w)?;
        d.set_item("height", h)?;
        d.set_item("depth", dep)?;
        d.set_item("num_bones", self.simulator.bone_info_count())?;
        d.set_item("num_transforms", self.simulator.bone_transform_count())?;
        Ok(d)
    }

    /// ボーンSDFテクスチャ内容を読戻す (デバッグ・検証用、密パックバイト列)
    fn read_bone_sdf_texture_bytes(&self) -> PyResult<Vec<u8>> {
        self.simulator.read_bone_sdf_texture().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("BONE_SDFテクスチャの読戻しに失敗")
        })
    }

    /// 縫合拘束の現在自然長を読戻す (デバッグ・再現用)
    fn get_sewing_current_rest_lengths(&self) -> Vec<f32> {
        self.simulator.read_sewing_current_rest_lengths()
    }

    /// 縫合拘束の現在自然長を復元する (デバッグ・再現用)
    fn set_sewing_current_rest_lengths(&mut self, values: Vec<f32>) {
        self.simulator.set_sewing_current_rest_lengths(&values);
    }

    /// 現在の実効重力スケール (0.0〜1.0) を返す。
    fn get_sewing_priority_scale(&self) -> f32 {
        self.simulator.sewing_priority_scale()
    }

    /// 最後に測定された縫合結合率キャッシュを返す。
    fn get_sewing_closure_ratio(&self) -> f32 {
        self.simulator.sewing_closure_ratio()
    }

    /// 縫合優先モードにより現在重力が抑制されているかを返す。
    fn is_sewing_priority_active(&self) -> bool {
        self.simulator.is_sewing_priority_active()
    }

    /// 頂点数を取得

    #[getter]
    fn get_num_vertices(&self) -> u32 {
        self.simulator.num_vertices
    }

    /// 距離拘束数を取得
    #[getter]
    fn get_num_distance_constraints(&self) -> u32 {
        self.simulator.num_distance_constraints
    }

    /// 曲げ拘束数を取得
    #[getter]
    fn get_num_bending_constraints(&self) -> u32 {
        self.simulator.num_bending_constraints
    }

    /// 縫合拘束数を取得
    #[getter]
    fn get_num_sewing_constraints(&self) -> u32 {
        self.simulator.num_sewing_constraints
    }

    // ==========================================
    // デバッグ記録 (Debug Recording)
    // ==========================================

    /// デバッグ状態のフレーム単位記録を開始する
    #[pyo3(signature = (object_name="Cloth", max_frames=None))]
    fn start_debug_recording(&mut self, object_name: &str, max_frames: Option<usize>) {
        self.simulator.start_debug_recording(object_name, max_frames);
    }

    /// 現在デバッグ状態記録中かどうか
    fn is_debug_recording(&self) -> bool {
        self.simulator.is_debug_recording()
    }

    /// 現在記録されているデバッグフレーム数を取得
    fn get_debug_frame_count(&self) -> usize {
        self.simulator.get_debug_frame_count()
    }

    /// 記録されたデバッグトレースをgzip圧縮ファイルとして保存する
    fn save_debug_recording(&self, file_path: &str) -> PyResult<String> {
        self.simulator.save_debug_recording(file_path).map_err(|e| {
            pyo3::exceptions::PyIOError::new_err(format!("デバッグ記録の保存に失敗しました: {e}"))
        })
    }

    /// デバッグ状態記録を停止しメモリバッファを解放する
    fn stop_debug_recording(&mut self) {
        self.simulator.stop_debug_recording();
    }

    /// 2階層記録オプションを設定する (full_stride=1で従来動作)
    #[pyo3(signature = (full_stride=1, ring_size=0, lookahead=0, enable_triggers=false, disp_trigger_mm=5.0, vel_trigger=10.0, strain_trigger=0.5, pair_stats_stride=1))]
    fn set_debug_recording_options(
        &mut self,
        full_stride: u32,
        ring_size: usize,
        lookahead: u32,
        enable_triggers: bool,
        disp_trigger_mm: f32,
        vel_trigger: f32,
        strain_trigger: f32,
        pair_stats_stride: u32,
    ) {
        self.simulator.set_debug_recording_options(
            full_stride,
            ring_size,
            lookahead,
            enable_triggers,
            disp_trigger_mm,
            vel_trigger,
            strain_trigger,
            pair_stats_stride,
        );
    }

    /// 現在の2階層記録オプションを辞書で返す
    fn get_debug_recording_options<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        use pyo3::types::PyDict;
        let o = self.simulator.debug_recording_options();
        let d = PyDict::new(py);
        d.set_item("full_stride", o.full_stride)?;
        d.set_item("ring_size", o.ring_size)?;
        d.set_item("lookahead", o.lookahead)?;
        d.set_item("enable_triggers", o.enable_triggers)?;
        d.set_item("disp_trigger_mm", o.disp_trigger_mm)?;
        d.set_item("vel_trigger", o.vel_trigger)?;
        d.set_item("strain_trigger", o.strain_trigger)?;
        d.set_item("pair_stats_stride", o.pair_stats_stride)?;
        Ok(d)
    }

    /// (保存数, フル数, スタブ数) を返す
    fn get_debug_sparse_info(&self) -> (usize, usize, usize) {
        self.simulator.debug_recording_sparse_info()
    }

    /// 現在の全可変パラメータを SimConfig JSON として書き出す (記録・差分用)
    fn get_config_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.simulator.export_config()).map_err(|e| {
            pyo3::exceptions::PyRuntimeError::new_err(format!("設定のシリアライズに失敗: {e}"))
        })
    }

    /// SimConfig JSON を一括適用する (再生・初期化用)
    fn apply_config_json(&mut self, json_str: &str) -> PyResult<()> {
        let cfg: cloth_core::config::SimConfig = serde_json::from_str(json_str).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("設定JSONの解析に失敗: {e}"))
        })?;
        self.simulator.apply_config(&cfg);
        Ok(())
    }

    /// 現在設定のハッシュ (フレーム途中変更検出用)
    fn get_config_hash(&self) -> u64 {
        self.simulator.config_hash_u64()
    }

    /// ドレープガイド有効フラグを設定する
    fn set_enable_wrinkle_field(&mut self, enable: bool) {
        self.simulator.set_enable_wrinkle_field(enable);
    }

    /// ドレープガイド有効フラグを取得する
    fn wrinkle_field_enabled(&self) -> bool {
        self.simulator.wrinkle_field_enabled()
    }

    /// ドレープガイドのメタパラメータを設定する
    #[pyo3(signature = (origin, axis, normal, binormal, influence_radius=0.05, bone_radius=0.05, stiffness=1.0, blend_weight=1.0, z_min=None, z_max=None, r_min=None, r_max=None, valley_window=0.015, crest_window=0.020))]
    fn set_wrinkle_field_params(
        &mut self,
        origin: [f32; 3],
        axis: [f32; 3],
        normal: [f32; 3],
        binormal: [f32; 3],
        influence_radius: f32,
        bone_radius: f32,
        stiffness: f32,
        blend_weight: f32,
        z_min: Option<f32>,
        z_max: Option<f32>,
        r_min: Option<f32>,
        r_max: Option<f32>,
        valley_window: f32,
        crest_window: f32,
    ) {
        let existing = &self.simulator.wrinkle_field_params;
        let p = cloth_core::simulation::types::WrinkleFieldParams {
            bone_origin: [origin[0], origin[1], origin[2], influence_radius],
            bone_axis: [axis[0], axis[1], axis[2], bone_radius],
            bone_normal: [normal[0], normal[1], normal[2], stiffness],
            bone_binormal: [binormal[0], binormal[1], binormal[2], blend_weight],
            z_range: [
                z_min.unwrap_or(existing.z_range[0]),
                z_max.unwrap_or(existing.z_range[1]),
            ],
            r_range: [
                r_min.unwrap_or(existing.r_range[0]),
                r_max.unwrap_or(existing.r_range[1]),
            ],
            enabled: if self.simulator.wrinkle_field_enabled() { 1 } else { 0 },
            use_texture: 1,
            valley_window: if valley_window > 0.0 { valley_window } else { 0.015 },
            crest_window: if crest_window > 0.0 { crest_window } else { 0.020 },
        };
        self.simulator.set_wrinkle_field_params(&p);
    }

    /// ドレープガイドの2D-SDFテクスチャ（RGBA8Unorm, bytes）を設定する
    #[pyo3(signature = (width, height, texture_bytes, z_min, z_max, r_min, r_max))]
    fn set_wrinkle_field_texture_2d(
        &mut self,
        width: u32,
        height: u32,
        texture_bytes: &[u8],
        z_min: f32,
        z_max: f32,
        r_min: f32,
        r_max: f32,
    ) -> PyResult<()> {
        let expected_len = u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|v| v.checked_mul(4))
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(format!(
                    "テクスチャサイズ計算がオーバーフローしました (width={}, height={})",
                    width, height
                ))
            })?;
        if texture_bytes.len() != expected_len {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "texture_bytes のサイズが不正です: actual={}, expected={} (width={}, height={})",
                texture_bytes.len(),
                expected_len,
                width,
                height
            )));
        }
        self.simulator.set_wrinkle_field_texture_2d(
            width, height, texture_bytes, z_min, z_max, r_min, r_max,
        );
        Ok(())
    }

    /// GPU上の SimParams バッファ内容を読戻す (プロトコル検証・デバッグ用)
    fn inspect_sim_params<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let p = match self.simulator.read_sim_params_buffer() {
            Some(p) => p,
            None => return Ok(None),
        };
        let d = PyDict::new(py);
        d.set_item("gravity", vec![p.gravity[0], p.gravity[1], p.gravity[2]])?;
        d.set_item("substep_dt", p.gravity[3])?;
        d.set_item("damping", p.damping)?;
        d.set_item("substeps", p.substeps)?;
        d.set_item("num_vertices", p.num_vertices)?;
        d.set_item("num_distance_constraints", p.num_distance_constraints)?;
        d.set_item("num_bending_constraints", p.num_bending_constraints)?;
        d.set_item("num_sewing_constraints", p.num_sewing_constraints)?;
        d.set_item("sewing_compliance", p.sewing_compliance)?;
        d.set_item("enable_sewing_lock", p.enable_sewing_lock)?;
        d.set_item("sewing_lock_distance", p.sewing_lock_distance)?;
        d.set_item("tension_damping", p.tension_damping)?;
        d.set_item("compression_damping", p.compression_damping)?;
        d.set_item("shear_damping", p.shear_damping)?;
        d.set_item("bending_damping", p.bending_damping)?;
        Ok(Some(d))
    }

    /// GPU上の CollisionParams バッファ内容を読戻す (プロトコル検証・デバッグ用)
    fn inspect_collision_params<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let p = match self.simulator.read_collision_params_buffer() {
            Some(p) => p,
            None => return Ok(None),
        };
        let d = PyDict::new(py);
        d.set_item("num_vertices", p.num_vertices)?;
        d.set_item("num_colliders", p.num_colliders)?;
        d.set_item("num_mesh_triangles", p.num_mesh_triangles)?;
        d.set_item("num_clusters", p.num_clusters)?;
        d.set_item("dt", p.dt)?;
        d.set_item("edge_margin_scale", p.edge_margin_scale)?;
        d.set_item("edge_margin_offset", p.edge_margin_offset)?;
        d.set_item("enable_cluster_culling", p.enable_cluster_culling)?;
        d.set_item("enable_single_sided_recovery", p.enable_single_sided_recovery)?;
        d.set_item("sweep_margin_offset", p.sweep_margin_offset)?;
        d.set_item("num_bones", p.num_bones)?;
        d.set_item("enable_bone_sdf", p.enable_bone_sdf)?;
        Ok(Some(d))
    }

    /// GPU上の SelfCollisionParams バッファ内容を読戻す (プロトコル検証・デバッグ用)
    fn inspect_self_collision_params<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let p = match self.simulator.read_self_collision_params_buffer() {
            Some(p) => p,
            None => return Ok(None),
        };
        let d = PyDict::new(py);
        d.set_item("cell_size", p.cell_size)?;
        d.set_item("table_size", p.table_size)?;
        d.set_item("num_vertices", p.num_vertices)?;
        d.set_item("num_edges", p.num_edges)?;
        d.set_item("relief_factor", p.relief_factor)?;
        d.set_item("max_displacement_ratio", p.max_displacement_ratio)?;
        d.set_item("enable_relief", p.enable_relief)?;
        d.set_item("enable_normal_untangling", p.enable_normal_untangling)?;
        d.set_item("exclude_neighbors", p.exclude_neighbors)?;
        d.set_item("max_search_iterations", p.max_search_iterations)?;
        d.set_item("enable_ee", p.enable_ee)?;
        Ok(Some(d))
    }

    /// GPU上の Vertex バッファから特定頂点の内容を読戻す (プロトコル検証・デバッグ用)
    #[pyo3(signature = (vertex_idx))]
    fn inspect_gpu_vertex<'py>(&self, py: Python<'py>, vertex_idx: usize) -> PyResult<Option<Bound<'py, PyDict>>> {
        if vertex_idx >= self.simulator.num_vertices as usize {
            return Ok(None);
        }
        let verts = self.simulator.read_gpu_vertices_buffer(vertex_idx + 1);
        if let Some(v) = verts.get(vertex_idx) {
            let d = PyDict::new(py);
            d.set_item("position", vec![v.position[0], v.position[1], v.position[2]])?;
            d.set_item("inv_mass", v.inv_mass)?;
            d.set_item("prev_pos", vec![v.prev_pos[0], v.prev_pos[1], v.prev_pos[2]])?;
            d.set_item("layer_id", v.layer_id)?;
            d.set_item("velocity", vec![v.velocity[0], v.velocity[1], v.velocity[2]])?;
            d.set_item("thickness", v.thickness)?;
            Ok(Some(d))
        } else {
            Ok(None)
        }
    }

    /// GPU上の Collider バッファからコライダー一覧を読戻す (プロトコル検証・デバッグ用)
    #[pyo3(signature = (count=None))]
    fn inspect_gpu_colliders<'py>(&self, py: Python<'py>, count: Option<usize>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let cols = self.simulator.read_gpu_colliders_buffer(count);
        let mut list = Vec::with_capacity(cols.len());
        for c in cols {
            let d = PyDict::new(py);
            d.set_item("collider_type", c.collider_type)?;
            d.set_item("friction", c.friction)?;
            d.set_item("restitution", c.restitution)?;
            d.set_item("point_a", vec![c.point_a[0], c.point_a[1], c.point_a[2]])?;
            d.set_item("radius", c.radius)?;
            d.set_item("point_b", vec![c.point_b[0], c.point_b[1], c.point_b[2]])?;
            list.push(d);
        }
        Ok(list)
    }

    /// GPU上の Pin バッファから動的ピン一覧を読戻す (プロトコル検証・デバッグ用)
    #[pyo3(signature = (count=None))]
    fn inspect_gpu_pins<'py>(&self, py: Python<'py>, count: Option<usize>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let pins = self.simulator.read_gpu_pin_constraints_buffer(count);
        let mut list = Vec::with_capacity(pins.len());
        for p in pins {
            let d = PyDict::new(py);
            d.set_item("vertex_idx", p.vertex_idx)?;
            d.set_item("weight", p.weight)?;
            d.set_item("target_pos", vec![p.target_pos[0], p.target_pos[1], p.target_pos[2]])?;
            list.push(d);
        }
        Ok(list)
    }
}

/// 2D型紙境界ループと内部拘束線から等方性三角形メッシュを生成する
#[pyfunction]
#[pyo3(signature = (
    boundary_loop,
    internal_constraints=None,
    target_edge_length=0.015,
    iterations=6,
    min_edge_ratio=0.8,
    max_edge_ratio=1.333,
    smoothing_strength=0.5
))]
fn remesh_pattern_2d<'py>(
    py: Python<'py>,
    boundary_loop: PyReadonlyArray2<f32>,
    internal_constraints: Option<Vec<PyReadonlyArray2<f32>>>,
    target_edge_length: f32,
    iterations: u32,
    min_edge_ratio: f32,
    max_edge_ratio: f32,
    smoothing_strength: f32,
) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<u32>>)> {
    let b_shape = boundary_loop.shape();
    if b_shape.len() != 2 || b_shape[1] != 2 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "boundary_loop must have shape [B, 2]",
        ));
    }
    let b_slice = boundary_loop.as_slice().map_err(|e| {
        pyo3::exceptions::PyValueError::new_err(format!("boundary_loop is not contiguous: {e}"))
    })?;
    let boundary_points: Vec<[f32; 2]> = b_slice.chunks_exact(2).map(|c| [c[0], c[1]]).collect();

    let constraints_vec: Option<Vec<Vec<[f32; 2]>>> = match internal_constraints {
        Some(list) => {
            let mut all = Vec::with_capacity(list.len());
            for arr in list {
                let s = arr.shape();
                if s.len() != 2 || s[1] != 2 {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "internal constraint must have shape [M, 2]",
                    ));
                }
                let sl = arr.as_slice().map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!(
                        "internal constraint is not contiguous: {e}"
                    ))
                })?;
                all.push(sl.chunks_exact(2).map(|c| [c[0], c[1]]).collect());
            }
            Some(all)
        }
        None => None,
    };

    let constraints_ref: Option<&[Vec<[f32; 2]>]> = constraints_vec.as_deref();

    let (verts, tris) = core_remesh_pattern_2d(
        &boundary_points,
        constraints_ref,
        target_edge_length,
        iterations,
        min_edge_ratio,
        max_edge_ratio,
        smoothing_strength,
    )
    .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e))?;

    let mut flat_verts = Vec::with_capacity(verts.len() * 2);
    for v in &verts {
        flat_verts.push(v[0]);
        flat_verts.push(v[1]);
    }

    let mut flat_tris = Vec::with_capacity(tris.len() * 3);
    for t in &tris {
        flat_tris.push(t[0]);
        flat_tris.push(t[1]);
        flat_tris.push(t[2]);
    }

    let py_verts_1d = PyArray1::from_vec(py, flat_verts);
    let py_verts = py_verts_1d.reshape([verts.len(), 2])?;

    let py_tris_1d = PyArray1::from_vec(py, flat_tris);
    let py_tris = py_tris_1d.reshape([tris.len(), 3])?;

    Ok((py_verts, py_tris))
}

/// シミュレーション済み布メッシュをプロダクションQuadトポロジーに変換し、3D重心逆写像を行う
fn parse_array_nx3_f32(arr: &PyReadonlyArray2<f32>, name: &str) -> PyResult<Vec<[f32; 3]>> {
    let shape = arr.shape();
    if shape[1] != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{name} の列数は 3 である必要があります (指定: {})",
            shape[1]
        )));
    }
    Ok(arr.as_array().rows().into_iter().map(|r| [r[0], r[1], r[2]]).collect())
}

fn parse_array_nx2_f32(arr: &PyReadonlyArray2<f32>, name: &str) -> PyResult<Vec<[f32; 2]>> {
    let shape = arr.shape();
    if shape[1] != 2 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{name} の列数は 2 である必要があります (指定: {})",
            shape[1]
        )));
    }
    Ok(arr.as_array().rows().into_iter().map(|r| [r[0], r[1]]).collect())
}

fn parse_array_nx2_u32(arr: &PyReadonlyArray2<u32>, name: &str) -> PyResult<Vec<[u32; 2]>> {
    let shape = arr.shape();
    if shape[1] != 2 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{name} の列数は 2 である必要があります (指定: {})",
            shape[1]
        )));
    }
    Ok(arr.as_array().rows().into_iter().map(|r| [r[0], r[1]]).collect())
}

fn parse_array_nx3_u32(arr: &PyReadonlyArray2<u32>, name: &str) -> PyResult<Vec<[u32; 3]>> {
    let shape = arr.shape();
    if shape[1] != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{name} の列数は 3 である必要があります (指定: {})",
            shape[1]
        )));
    }
    Ok(arr.as_array().rows().into_iter().map(|r| [r[0], r[1], r[2]]).collect())
}

fn quad_remesh_output_to_pydict<'py>(
    py: Python<'py>,
    output: CoreQuadRemeshOutput,
) -> PyResult<Bound<'py, PyDict>> {
    let out_dict = PyDict::new(py);

    // positions_3d: [M, 3]
    let m = output.positions_3d.len();
    let mut flat_pos = Vec::with_capacity(m * 3);
    for p in &output.positions_3d {
        flat_pos.push(p[0]);
        flat_pos.push(p[1]);
        flat_pos.push(p[2]);
    }
    let py_pos = PyArray1::from_vec(py, flat_pos).reshape([m, 3])?;
    out_dict.set_item("positions_3d", py_pos)?;

    // uvs_2d: [M, 2]
    let mut flat_uv = Vec::with_capacity(m * 2);
    for uv in &output.uvs_2d {
        flat_uv.push(uv[0]);
        flat_uv.push(uv[1]);
    }
    let py_uv = PyArray1::from_vec(py, flat_uv).reshape([m, 2])?;
    out_dict.set_item("uvs_2d", py_uv)?;

    // quads: [Q, 4]
    let q = output.quads.len();
    let mut flat_quads = Vec::with_capacity(q * 4);
    for quad in &output.quads {
        flat_quads.push(quad[0]);
        flat_quads.push(quad[1]);
        flat_quads.push(quad[2]);
        flat_quads.push(quad[3]);
    }
    let py_quads = PyArray1::from_vec(py, flat_quads).reshape([q, 4])?;
    out_dict.set_item("quads", py_quads)?;

    // triangles: [K, 3]
    let t = output.triangles.len();
    let mut flat_tris = Vec::with_capacity(t * 3);
    for tri in &output.triangles {
        flat_tris.push(tri[0]);
        flat_tris.push(tri[1]);
        flat_tris.push(tri[2]);
    }
    let py_tris = PyArray1::from_vec(py, flat_tris).reshape([t, 3])?;
    out_dict.set_item("triangles", py_tris)?;

    // boundary_vertex_indices: [B]
    let py_bnd = PyArray1::from_vec(py, output.boundary_vertex_indices);
    out_dict.set_item("boundary_vertex_indices", py_bnd)?;

    // internal_vertex_indices: [P]
    let py_int = PyArray1::from_vec(py, output.internal_vertex_indices);
    out_dict.set_item("internal_vertex_indices", py_int)?;

    Ok(out_dict)
}

/// シミュレーション済み布メッシュを UV 座標経由で Quad トポロジーにリメッシュし 3D 座標を再復元する
#[pyfunction]
#[pyo3(signature = (
    sim_positions_3d,
    sim_uvs_2d,
    sim_triangles,
    boundary_loop_2d,
    target_quad_size=0.010,
    boundary_belt_loops=1,
    smoothing_iterations=10
))]
fn remesh_cloth_to_quad_3d<'py>(
    py: Python<'py>,
    sim_positions_3d: PyReadonlyArray2<f32>,
    sim_uvs_2d: PyReadonlyArray2<f32>,
    sim_triangles: PyReadonlyArray2<u32>,
    boundary_loop_2d: PyReadonlyArray2<f32>,
    target_quad_size: f32,
    boundary_belt_loops: u32,
    smoothing_iterations: u32,
) -> PyResult<Bound<'py, PyDict>> {
    let pos_3d = parse_array_nx3_f32(&sim_positions_3d, "sim_positions_3d")?;
    let uvs_2d = parse_array_nx2_f32(&sim_uvs_2d, "sim_uvs_2d")?;
    let tris = parse_array_nx3_u32(&sim_triangles, "sim_triangles")?;
    let boundary = parse_array_nx2_f32(&boundary_loop_2d, "boundary_loop_2d")?;

    let output = core_remesh_cloth_to_quad_3d(
        &pos_3d,
        &uvs_2d,
        &tris,
        &boundary,
        target_quad_size,
        boundary_belt_loops,
        smoothing_iterations,
    )
    .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e))?;

    quad_remesh_output_to_pydict(py, output)
}

/// 穴・3Dスケール換算・構造化制御・内部拘束線に対応した拡張 Quad リメッシュ関数
#[pyfunction]
#[pyo3(signature = (
    sim_positions_3d,
    sim_uvs_2d,
    sim_triangles,
    boundary_loop_2d,
    hole_loops_2d=None,
    target_quad_size=0.010,
    boundary_belt_loops=1,
    smoothing_iterations=10,
    keep_structured_when_possible=true,
    target_size_in_3d=true,
    internal_points_2d=None,
    internal_segments_2d=None
))]
#[allow(clippy::too_many_arguments)]
fn remesh_cloth_to_quad_3d_ext<'py>(
    py: Python<'py>,
    sim_positions_3d: PyReadonlyArray2<f32>,
    sim_uvs_2d: PyReadonlyArray2<f32>,
    sim_triangles: PyReadonlyArray2<u32>,
    boundary_loop_2d: PyReadonlyArray2<f32>,
    hole_loops_2d: Option<Vec<PyReadonlyArray2<f32>>>,
    target_quad_size: f32,
    boundary_belt_loops: u32,
    smoothing_iterations: u32,
    keep_structured_when_possible: bool,
    target_size_in_3d: bool,
    internal_points_2d: Option<PyReadonlyArray2<f32>>,
    internal_segments_2d: Option<PyReadonlyArray2<u32>>,
) -> PyResult<Bound<'py, PyDict>> {
    let pos_3d = parse_array_nx3_f32(&sim_positions_3d, "sim_positions_3d")?;
    let uvs_2d = parse_array_nx2_f32(&sim_uvs_2d, "sim_uvs_2d")?;
    let tris = parse_array_nx3_u32(&sim_triangles, "sim_triangles")?;
    let boundary = parse_array_nx2_f32(&boundary_loop_2d, "boundary_loop_2d")?;

    let mut holes = Vec::new();
    if let Some(raw_holes) = hole_loops_2d {
        for (idx, h) in raw_holes.iter().enumerate() {
            holes.push(parse_array_nx2_f32(h, &format!("hole_loops_2d[{idx}]"))?);
        }
    }

    let int_pts = match internal_points_2d {
        Some(ref arr) => parse_array_nx2_f32(arr, "internal_points_2d")?,
        None => Vec::new(),
    };
    let int_segs = match internal_segments_2d {
        Some(ref arr) => parse_array_nx2_u32(arr, "internal_segments_2d")?,
        None => Vec::new(),
    };

    let output = core_remesh_cloth_to_quad_3d_with_internals(
        &pos_3d,
        &uvs_2d,
        &tris,
        &boundary,
        &holes,
        &int_pts,
        &int_segs,
        CoreQuadRemeshOptions {
            target_quad_size,
            boundary_belt_loops,
            smoothing_iterations,
            keep_structured_when_possible,
            target_size_in_3d,
        },
    )
    .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e))?;

    quad_remesh_output_to_pydict(py, output)
}

/// taremin_cloth_core Python モジュール
#[pymodule]
fn taremin_cloth_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(is_gpu_available, m)?)?;
    m.add_function(wrap_pyfunction!(get_gpu_device_name, m)?)?;
    m.add_function(wrap_pyfunction!(get_available_gpu_devices, m)?)?;
    m.add_function(wrap_pyfunction!(set_gpu_device, m)?)?;
    m.add_function(wrap_pyfunction!(get_current_gpu_device, m)?)?;
    m.add_function(wrap_pyfunction!(get_device_buffer_limits, m)?)?;
    m.add_function(wrap_pyfunction!(shared_pipeline_cache_info, m)?)?;
    m.add_function(wrap_pyfunction!(render_mesh_to_png, m)?)?;
    m.add_function(wrap_pyfunction!(render_scene_to_png, m)?)?;
    m.add_function(wrap_pyfunction!(render_scene_to_rgb, m)?)?;
    m.add_function(wrap_pyfunction!(bake_bone_sdf_gpu, m)?)?;
    m.add_function(wrap_pyfunction!(bake_mesh_sdf_gpu, m)?)?;
    m.add_function(wrap_pyfunction!(bake_mesh_sdf_hierarchical_gpu, m)?)?;
    m.add_function(wrap_pyfunction!(bake_mesh_sdf_coarse_gpu, m)?)?;
    m.add_function(wrap_pyfunction!(brush_build_adjacency_csr, m)?)?;
    m.add_function(wrap_pyfunction!(brush_smooth_targets, m)?)?;
    m.add_function(wrap_pyfunction!(brush_radial_expand_targets, m)?)?;
    m.add_function(wrap_pyfunction!(brush_falloff_weights, m)?)?;
    m.add_function(wrap_pyfunction!(brush_verts_in_brush, m)?)?;
    m.add_function(wrap_pyfunction!(brush_depth_keep_mask, m)?)?;
    m.add_function(wrap_pyfunction!(brush_select_grab_pins, m)?)?;
    m.add_function(wrap_pyfunction!(brush_radial_adjust, m)?)?;
    m.add_function(wrap_pyfunction!(brush_grab_drag_targets, m)?)?;
    m.add_function(wrap_pyfunction!(brush_ray_plane_hit, m)?)?;
    m.add_function(wrap_pyfunction!(compute_areal_inv_masses, m)?)?;
    m.add_function(wrap_pyfunction!(compute_combined_inv_masses, m)?)?;
    m.add_function(wrap_pyfunction!(color_edge_pairs, m)?)?;
    m.add_function(wrap_pyfunction!(tri_tri_intersect, m)?)?;
    m.add_function(wrap_pyfunction!(tri_tri_intersection_segment, m)?)?;
    m.add_function(wrap_pyfunction!(find_triangle_intersections, m)?)?;
    m.add_function(wrap_pyfunction!(find_triangle_intersection_segments, m)?)?;
    m.add_function(wrap_pyfunction!(find_mesh_collider_intersections, m)?)?;
    m.add_function(wrap_pyfunction!(find_proximity_violations, m)?)?;
    m.add_function(wrap_pyfunction!(audit_pairs, m)?)?;
    m.add_function(wrap_pyfunction!(remesh_pattern_2d, m)?)?;
    m.add_function(wrap_pyfunction!(remesh_cloth_to_quad_3d, m)?)?;
    m.add_function(wrap_pyfunction!(remesh_cloth_to_quad_3d_ext, m)?)?;
    m.add_function(wrap_pyfunction!(slice_debug_log, m)?)?;
    m.add_class::<ClothSimulator>()?;
    m.add_class::<PyReplaySession>()?;
    Ok(())
}

/// v4 デバッグログの指定フレーム区間を切り出して自己完結ログへ保存する
#[pyfunction]
fn slice_debug_log(src_path: &str, start_frame: u32, end_frame: u32, out_path: &str) -> PyResult<usize> {
    core_slice_debug_log(
        std::path::Path::new(src_path),
        start_frame,
        end_frame,
        std::path::Path::new(out_path),
    )
    .map_err(pyo3::exceptions::PyRuntimeError::new_err)
}

/// Rustコアで完結する v4 リプレイセッション
#[pyclass(name = "ReplaySession")]
pub struct PyReplaySession {
    session: CoreReplaySession,
}

#[pymethods]
impl PyReplaySession {
    #[new]
    fn new(log_path: &str) -> PyResult<Self> {
        let session = CoreReplaySession::from_file(std::path::Path::new(log_path))
            .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
        Ok(Self { session })
    }

    #[getter]
    fn frame_indices(&self) -> Vec<u32> {
        self.session
            .log
            .frames
            .iter()
            .map(|f| f.frame_index)
            .collect()
    }

    #[getter]
    fn full_frame_indices(&self) -> Vec<u32> {
        self.session.log.full_frame_indices()
    }

    #[getter]
    fn num_vertices(&self) -> u32 {
        self.session.log.init_spec.positions.len() as u32
    }

    fn nearest_full_frame(&self, frame_idx: u32) -> Option<u32> {
        self.session.log.nearest_full_frame(frame_idx)
    }

    fn count_full_frames(&self) -> usize {
        self.session.log.count_full_frames()
    }

    #[pyo3(signature = (frame_idx=None, force_pair_cache=None))]
    fn initialize_at_frame<'py>(
        &mut self,
        py: Python<'py>,
        frame_idx: Option<u32>,
        force_pair_cache: Option<bool>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let ctx = GpuContext::get_or_init().map_err(|e| {
            pyo3::exceptions::PyRuntimeError::new_err(format!("GPU初期化失敗: {e}"))
        })?;
        let overrides = ReplayOverrides { force_pair_cache };
        let cp = self
            .session
            .initialize_at_frame(ctx, frame_idx, overrides)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let rows: Vec<Vec<f32>> = cp.positions.iter().map(|p| p.to_vec()).collect();
        PyArray2::from_vec2(py, &rows)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("配列変換失敗: {e}")))
    }

    fn step_frame(&mut self, py: Python<'_>, target_frame_idx: u32) -> PyResult<()> {
        py.allow_threads(|| self.session.step_frame(target_frame_idx))
            .map_err(pyo3::exceptions::PyRuntimeError::new_err)
    }

    fn prepare_frame_before_step(
        &mut self,
        py: Python<'_>,
        target_frame_idx: u32,
    ) -> PyResult<(f32, u32)> {
        py.allow_threads(|| self.session.prepare_frame_before_step(target_frame_idx))
            .map_err(pyo3::exceptions::PyRuntimeError::new_err)
    }

    #[pyo3(signature = (dt_sub=0.0016666667))]
    fn step_single_substep(&mut self, py: Python<'_>, dt_sub: f32) -> PyResult<()> {
        py.allow_threads(|| self.session.step_single_substep(dt_sub))
            .map_err(pyo3::exceptions::PyRuntimeError::new_err)
    }

    fn get_positions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let sim = self.session.sim.as_ref().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("ReplaySession が未初期化です")
        })?;
        let verts = sim.read_vertices();
        let rows: Vec<Vec<f32>> = verts.into_iter().map(|v| v.position.to_vec()).collect();
        PyArray2::from_vec2(py, &rows)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("配列変換失敗: {e}")))
    }

    fn get_velocities<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let sim = self.session.sim.as_ref().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("ReplaySession が未初期化です")
        })?;
        let verts = sim.read_vertices();
        let rows: Vec<Vec<f32>> = verts.into_iter().map(|v| v.velocity.to_vec()).collect();
        PyArray2::from_vec2(py, &rows)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("配列変換失敗: {e}")))
    }

    fn get_active_pairs(&self) -> PyResult<(u32, u32, Vec<Vec<u32>>, Vec<Vec<u32>>)> {
        let sim = self.session.sim.as_ref().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("ReplaySession が未初期化です")
        })?;
        let (vt_count, ee_count, vt_pairs, ee_pairs) = sim.get_active_pairs();
        Ok((
            vt_count,
            ee_count,
            vt_pairs.iter().map(|p| p.to_vec()).collect(),
            ee_pairs.iter().map(|p| p.to_vec()).collect(),
        ))
    }

    fn get_config_json(&self) -> PyResult<String> {
        let sim = self.session.sim.as_ref().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("ReplaySession が未初期化です")
        })?;
        serde_json::to_string(&sim.export_config()).map_err(|e| {
            pyo3::exceptions::PyRuntimeError::new_err(format!("設定シリアライズ失敗: {e}"))
        })
    }

    fn get_config_hash(&self) -> PyResult<u64> {
        let sim = self.session.sim.as_ref().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("ReplaySession が未初期化です")
        })?;
        Ok(sim.config_hash_u64())
    }

    fn get_enable_pair_cache(&self) -> PyResult<bool> {
        let sim = self.session.sim.as_ref().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("ReplaySession が未初期化です")
        })?;
        Ok(sim.enable_pair_cache())
    }

    fn get_pair_cache_stats(&self) -> PyResult<(u32, u32, u32, u32)> {
        let sim = self.session.sim.as_ref().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("ReplaySession が未初期化です")
        })?;
        Ok(sim.get_pair_cache_stats())
    }

    fn get_sewing_priority_scale(&self) -> PyResult<f32> {
        let sim = self.session.sim.as_ref().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("ReplaySession が未初期化です")
        })?;
        Ok(sim.sewing_priority_scale())
    }

    fn get_edge_rest_length(&self, edge_idx: u32) -> PyResult<f32> {
        let sim = self.session.sim.as_ref().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("ReplaySession が未初期化です")
        })?;
        Ok(sim.get_edge_rest_length(edge_idx))
    }

    fn apply_config_json(&mut self, json_str: &str) -> PyResult<()> {
        let sim = self.session.sim.as_mut().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("ReplaySession が未初期化です")
        })?;
        let cfg: cloth_core::config::SimConfig = serde_json::from_str(json_str).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("設定JSONの解析に失敗: {e}"))
        })?;
        sim.apply_config(&cfg);
        Ok(())
    }

    fn effective_substeps(&self) -> PyResult<u32> {
        let sim = self.session.sim.as_ref().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("ReplaySession が未初期化です")
        })?;
        Ok(sim.effective_substeps())
    }

    fn effective_solver_iterations(&self) -> PyResult<u32> {
        let sim = self.session.sim.as_ref().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("ReplaySession が未初期化です")
        })?;
        Ok(sim.effective_solver_iterations())
    }

    fn set_profiling_enabled(&mut self, enable: bool) -> PyResult<bool> {
        let sim = self.session.sim.as_mut().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("ReplaySession が未初期化です")
        })?;
        Ok(sim.set_profiling_enabled(enable))
    }

    fn take_profile(&self) -> PyResult<Vec<(String, f32)>> {
        let sim = self.session.sim.as_ref().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("ReplaySession が未初期化です")
        })?;
        Ok(sim.take_profile())
    }

    fn save_profile_trace(&self, path: &str) -> PyResult<()> {
        let sim = self.session.sim.as_ref().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("ReplaySession が未初期化です")
        })?;
        sim.save_profile_trace(std::path::Path::new(path))
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("プロファイル保存失敗: {e}")))
    }

    fn set_solver_iterations(&mut self, iterations: u32) -> PyResult<()> {
        let sim = self.session.sim.as_mut().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("ReplaySession が未初期化です")
        })?;
        sim.set_solver_iterations(iterations);
        Ok(())
    }

    #[pyo3(signature = (relief_factor, max_displacement_ratio, exclude_neighbors=true, enable_normal_untangling=true, max_iterations=256))]
    fn set_self_collision_options(
        &mut self,
        relief_factor: f32,
        max_displacement_ratio: f32,
        exclude_neighbors: bool,
        enable_normal_untangling: bool,
        max_iterations: u32,
    ) -> PyResult<()> {
        let sim = self.session.sim.as_mut().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("ReplaySession が未初期化です")
        })?;
        sim.set_self_collision_options(
            relief_factor,
            max_displacement_ratio,
            exclude_neighbors,
            enable_normal_untangling,
            max_iterations,
        );
        Ok(())
    }
}
