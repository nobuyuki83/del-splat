use del_cudarc_sys::{cu, cu::CUstream, CuVec};

/// list of the points for each tile, sorted from back to front
///
/// * `workspace` - temporary memory. Use the same one for all the frames to avoid the allocation
///
/// # Returns
/// (tile2idx, idx2pnt)
pub fn tile2idx_idx2pnt(
    stream: CUstream,
    tile_shape: (u32, u32),
    tile_size: u32,
    pnt2pixxydepth: &CuVec<f32>,
    pnt2pixrad: &CuVec<f32>,
    workspace: &mut crate::tile_acceleration::Workspace,
) -> anyhow::Result<(CuVec<u32>, CuVec<u32>)> {
    crate::tile_acceleration::tile2idx_idx2pnt(
        stream,
        ("del_splat::splat_circle", "splat_circle"),
        &[pnt2pixxydepth, pnt2pixrad],
        pnt2pixxydepth,
        tile_shape,
        tile_size,
        workspace,
    )
}

/// project spheres to circles on the image
pub fn project(
    stream: cu::CUstream,
    pnt2xyz: &CuVec<f32>,
    pnt2pixxydepth: &CuVec<f32>,
    pnt2pixrad: &CuVec<f32>,
    transform_world2ndc: &CuVec<f32>,
    img_shape: (u32, u32),
    radius: f32,
) -> anyhow::Result<()> {
    let func = del_cudarc_sys::cache_func::get_function_cached(
        "del_splat::splat_circle",
        del_splat_cuda_kernels::get("splat_circle").unwrap(),
        "project",
    )
    .unwrap();
    let num_pnt = pnt2xyz.n / 3;
    {
        let mut builder = del_cudarc_sys::Builder::new(stream);
        let img_shape_0 = img_shape.0;
        let img_shape_1 = img_shape.1;
        builder.arg_u32(num_pnt as u32);
        builder.arg_dptr(pnt2xyz.dptr);
        builder.arg_dptr(pnt2pixxydepth.dptr);
        builder.arg_dptr(pnt2pixrad.dptr);
        builder.arg_dptr(transform_world2ndc.dptr);
        builder.arg_u32(img_shape_0);
        builder.arg_u32(img_shape_1);
        builder.arg_f32(radius);
        builder
            .launch_kernel(
                func,
                del_cudarc_sys::LaunchConfig::from_num_thread_for_max_occupancy(
                    num_pnt as u32,
                    func,
                    0,
                    0,
                )
                .unwrap(),
            )
            .unwrap();
    }
    Ok(())
}

/// rasterize circles
#[allow(clippy::too_many_arguments)]
pub fn rasterize_with_tile(
    stream: CUstream,
    img_shape: (u32, u32),
    pix2rgb_dev: &CuVec<f32>,
    pnt2pixxydepth_dev: &CuVec<f32>,
    pnt2pixrad_dev: &CuVec<f32>,
    pnt2rgb: &CuVec<f32>,
    tile_size: u32,
    tile2idx_dev: &CuVec<u32>,
    idx2pnt_dev: &CuVec<u32>,
) -> anyhow::Result<()> {
    let tile_shape = (
        img_shape.0 / tile_size
            + if img_shape.0.is_multiple_of(tile_size) {
                0
            } else {
                1
            },
        img_shape.1 / tile_size
            + if img_shape.1.is_multiple_of(tile_size) {
                0
            } else {
                1
            },
    );
    // gpu splat
    let cfg = del_cudarc_sys::LaunchConfig {
        grid_dim: (tile_shape.0, tile_shape.1, 1),
        block_dim: (tile_size, tile_size, 1),
        shared_mem_bytes: 0,
    };
    let fnc = del_cudarc_sys::cache_func::get_function_cached(
        "del_splat::splat_circle",
        del_splat_cuda_kernels::get("splat_circle").unwrap(),
        "rasterize_with_tile",
    )
    .unwrap();
    {
        let mut builder = del_cudarc_sys::Builder::new(stream);
        // the builder keeps the pointers to the elements of this vector
        builder.vec_u32.reserve(5);
        builder.arg_u32(img_shape.0);
        builder.arg_u32(img_shape.1);
        builder.arg_dptr(pix2rgb_dev.dptr);
        builder.arg_u32(tile_shape.0);
        builder.arg_u32(tile_shape.1);
        builder.arg_u32(tile_size);
        builder.arg_dptr(tile2idx_dev.dptr);
        builder.arg_dptr(idx2pnt_dev.dptr);
        builder.arg_dptr(pnt2pixxydepth_dev.dptr);
        builder.arg_dptr(pnt2pixrad_dev.dptr);
        builder.arg_dptr(pnt2rgb.dptr);
        builder.launch_kernel(fnc, cfg).unwrap();
    }
    Ok(())
}
