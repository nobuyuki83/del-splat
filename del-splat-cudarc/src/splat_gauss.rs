// ---------------------------------
// below: global funcs

use del_cudarc_sys::{cu::CUstream, CuVec};

/// project 3D Gaussians to 2D Gaussians on the image
#[allow(clippy::too_many_arguments)]
pub fn project(
    stream: CUstream,
    pnt2xyz: &CuVec<f32>,
    pnt2scale: &CuVec<f32>,
    pnt2quat: &CuVec<f32>,
    pnt2pixxydepth: &CuVec<f32>,
    pnt2pixconvinv: &CuVec<f32>,
    pnt2pixaabb: &CuVec<f32>,
    transform_world2ndc: &CuVec<f32>,
    img_shape: (u32, u32),
) -> anyhow::Result<()> {
    let num_pnt = pnt2xyz.n / 3;
    let fnc = del_cudarc_sys::cache_func::get_function_cached(
        "del_splat::splat_gauss",
        del_splat_cuda_kernels::get("splat_gauss").unwrap(),
        "project",
    )
    .unwrap();
    {
        let mut builder = del_cudarc_sys::Builder::new(stream);
        builder.arg_u32(num_pnt as u32);
        builder.arg_dptr(pnt2pixxydepth.dptr);
        builder.arg_dptr(pnt2pixconvinv.dptr);
        builder.arg_dptr(pnt2pixaabb.dptr);
        builder.arg_dptr(pnt2xyz.dptr);
        builder.arg_dptr(pnt2quat.dptr);
        builder.arg_dptr(pnt2scale.dptr);
        builder.arg_dptr(transform_world2ndc.dptr);
        builder.arg_u32(img_shape.0);
        builder.arg_u32(img_shape.1);
        builder
            .launch_kernel(
                fnc,
                del_cudarc_sys::LaunchConfig::from_num_thread_for_max_occupancy(
                    num_pnt as u32,
                    fnc,
                    0,
                    0,
                )
                .unwrap(),
            )
            .unwrap();
    }
    Ok(())
}

/// rasterize 2D Gaussians. `pix2rgb_dev` should be initialized, because the color is added to it
///
/// * `tile_size` - up to 32
#[allow(clippy::too_many_arguments)]
pub fn rasterize_with_tile(
    stream: CUstream,
    img_shape: (u32, u32),
    pix2rgb_dev: &CuVec<f32>,
    pnt2pixxydepth_dev: &CuVec<f32>,
    pnt2pixconvinv_dev: &CuVec<f32>,
    pnt2pixaabb_dev: &CuVec<f32>,
    pnt2opacity_dev: &CuVec<f32>,
    pnt2rgb: &CuVec<f32>,
    tile_size: u32,
    tile2idx_dev: &CuVec<u32>,
    idx2pnt_dev: &CuVec<u32>,
) -> anyhow::Result<()> {
    // one block draws one tile, and CUDA allows up to 1024 threads in a block
    anyhow::ensure!(
        (1..=32).contains(&tile_size),
        "tile_size should be from 1 to 32, but it is {tile_size}"
    );
    let tile_shape = (
        img_shape.0.div_ceil(tile_size),
        img_shape.1.div_ceil(tile_size),
    );
    assert_eq!(tile2idx_dev.n, (tile_shape.0 * tile_shape.1 + 1) as usize);
    // gpu splat
    let cfg = del_cudarc_sys::LaunchConfig {
        grid_dim: (tile_shape.0, tile_shape.1, 1),
        block_dim: (tile_size, tile_size, 1),
        // position, opacity, index (4), aabb (4), and inverse of covariance (3) for each thread
        shared_mem_bytes: tile_size * tile_size * 11 * 4,
    };
    let func = del_cudarc_sys::cache_func::get_function_cached(
        "del_splat::splat_gauss",
        del_splat_cuda_kernels::get("splat_gauss").unwrap(),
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
        builder.arg_dptr(pnt2pixxydepth_dev.dptr);
        builder.arg_dptr(pnt2pixconvinv_dev.dptr);
        builder.arg_dptr(pnt2pixaabb_dev.dptr);
        builder.arg_dptr(pnt2opacity_dev.dptr);
        builder.arg_dptr(pnt2rgb.dptr);
        builder.arg_u32(tile_shape.0);
        builder.arg_u32(tile_shape.1);
        builder.arg_u32(tile_size);
        builder.arg_dptr(tile2idx_dev.dptr);
        builder.arg_dptr(idx2pnt_dev.dptr);
        builder.launch_kernel(func, cfg).unwrap();
    }
    Ok(())
}

/// gradient of the loss with respect to the 2D Gaussians, which are the input of [`rasterize_with_tile`]
///
/// The gradients are **added** to `dw_*`. Initialize them with zero.
/// The order of the depth is assumed to be constant.
/// The last few digits may differ for each run, because the order of the summation is not fixed.
///
/// * `dw_pix2rgb` - gradient of the loss with respect to the image
/// * `tile_size`, `tile2idx`, `idx2pnt` - same as [`rasterize_with_tile`]
/// * `dw_pnt2pixxy` - 2 values for each point. The gradient with respect to the depth is zero
/// * `dw_pnt2pixconvinv` - 3 values for each point
/// * `dw_pnt2opacity` - 1 value for each point
/// * `dw_pnt2rgb` - 3 values for each point
#[allow(clippy::too_many_arguments)]
pub fn rasterize_with_tile_backward(
    stream: CUstream,
    img_shape: (u32, u32),
    dw_pix2rgb: &CuVec<f32>,
    pnt2pixxydepth: &CuVec<f32>,
    pnt2pixconvinv: &CuVec<f32>,
    pnt2pixaabb: &CuVec<f32>,
    pnt2opacity: &CuVec<f32>,
    pnt2rgb: &CuVec<f32>,
    tile_size: u32,
    tile2idx: &CuVec<u32>,
    idx2pnt: &CuVec<u32>,
    dw_pnt2pixxy: &CuVec<f32>,
    dw_pnt2pixconvinv: &CuVec<f32>,
    dw_pnt2opacity: &CuVec<f32>,
    dw_pnt2rgb: &CuVec<f32>,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        (1..=32).contains(&tile_size),
        "tile_size should be from 1 to 32, but it is {tile_size}"
    );
    let num_pnt = pnt2opacity.n;
    let tile_shape = (
        img_shape.0.div_ceil(tile_size),
        img_shape.1.div_ceil(tile_size),
    );
    assert_eq!(dw_pix2rgb.n, (img_shape.0 * img_shape.1 * 3) as usize);
    assert_eq!(tile2idx.n, (tile_shape.0 * tile_shape.1 + 1) as usize);
    assert_eq!(dw_pnt2pixxy.n, num_pnt * 2);
    assert_eq!(dw_pnt2pixconvinv.n, num_pnt * 3);
    assert_eq!(dw_pnt2opacity.n, num_pnt);
    assert_eq!(dw_pnt2rgb.n, num_pnt * 3);
    let cfg = del_cudarc_sys::LaunchConfig {
        grid_dim: (tile_shape.0, tile_shape.1, 1),
        block_dim: (tile_size, tile_size, 1),
        // position, opacity, index (4), aabb (4), and inverse of covariance (3) for each thread
        shared_mem_bytes: tile_size * tile_size * 11 * 4,
    };
    let func = del_cudarc_sys::cache_func::get_function_cached(
        "del_splat::splat_gauss",
        del_splat_cuda_kernels::get("splat_gauss").unwrap(),
        "rasterize_with_tile_backward",
    )
    .map_err(anyhow::Error::msg)?;
    let mut builder = del_cudarc_sys::Builder::new(stream);
    builder.arg_u32(img_shape.0);
    builder.arg_u32(img_shape.1);
    builder.arg_dptr(dw_pix2rgb.dptr);
    builder.arg_dptr(pnt2pixxydepth.dptr);
    builder.arg_dptr(pnt2pixconvinv.dptr);
    builder.arg_dptr(pnt2pixaabb.dptr);
    builder.arg_dptr(pnt2opacity.dptr);
    builder.arg_dptr(pnt2rgb.dptr);
    builder.arg_u32(tile_shape.0);
    builder.arg_dptr(tile2idx.dptr);
    builder.arg_dptr(idx2pnt.dptr);
    builder.arg_dptr(dw_pnt2pixxy.dptr);
    builder.arg_dptr(dw_pnt2pixconvinv.dptr);
    builder.arg_dptr(dw_pnt2opacity.dptr);
    builder.arg_dptr(dw_pnt2rgb.dptr);
    builder.launch_kernel(func, cfg).map_err(anyhow::Error::msg)
}

/// gradient of the loss with respect to the 3D Gaussians, which are the input of [`project`]
///
/// The gradients are **added** to `dw_pnt2xyz`, `dw_pnt2scale` and `dw_pnt2rot`.
/// Initialize them with zero.
///
/// * `pnt2pixconvinv` - output of [`project`]
/// * `dw_pnt2pixxy`, `dw_pnt2pixconvinv` - output of [`rasterize_with_tile_backward`] for this view only
/// * `dw_pnt2rot` - infinitesimal rotation vector in the world coordinate (not the quaternion).
///   This is the same as [`del_splat_cpu::splat_gaussian2::diff_point2gauss`]
#[allow(clippy::too_many_arguments)]
pub fn project_backward(
    stream: CUstream,
    pnt2xyz: &CuVec<f32>,
    pnt2scale: &CuVec<f32>,
    pnt2quat: &CuVec<f32>,
    pnt2pixconvinv: &CuVec<f32>,
    transform_world2ndc: &CuVec<f32>,
    img_shape: (u32, u32),
    dw_pnt2pixxy: &CuVec<f32>,
    dw_pnt2pixconvinv: &CuVec<f32>,
    dw_pnt2xyz: &CuVec<f32>,
    dw_pnt2scale: &CuVec<f32>,
    dw_pnt2rot: &CuVec<f32>,
) -> anyhow::Result<()> {
    let num_pnt = pnt2xyz.n / 3;
    assert_eq!(dw_pnt2pixxy.n, num_pnt * 2);
    for a in [dw_pnt2pixconvinv, dw_pnt2xyz, dw_pnt2scale, dw_pnt2rot] {
        assert_eq!(a.n, num_pnt * 3);
    }
    let func = del_cudarc_sys::cache_func::get_function_cached(
        "del_splat::splat_gauss",
        del_splat_cuda_kernels::get("splat_gauss").unwrap(),
        "project_backward",
    )
    .map_err(anyhow::Error::msg)?;
    let mut builder = del_cudarc_sys::Builder::new(stream);
    builder.arg_u32(num_pnt as u32);
    builder.arg_dptr(pnt2xyz.dptr);
    builder.arg_dptr(pnt2quat.dptr);
    builder.arg_dptr(pnt2scale.dptr);
    builder.arg_dptr(pnt2pixconvinv.dptr);
    builder.arg_dptr(transform_world2ndc.dptr);
    builder.arg_u32(img_shape.0);
    builder.arg_u32(img_shape.1);
    builder.arg_dptr(dw_pnt2pixxy.dptr);
    builder.arg_dptr(dw_pnt2pixconvinv.dptr);
    builder.arg_dptr(dw_pnt2xyz.dptr);
    builder.arg_dptr(dw_pnt2scale.dptr);
    builder.arg_dptr(dw_pnt2rot.dptr);
    let cfg =
        del_cudarc_sys::LaunchConfig::from_num_thread_for_max_occupancy(num_pnt as u32, func, 0, 0)
            .map_err(anyhow::Error::msg)?;
    builder.launch_kernel(func, cfg).map_err(anyhow::Error::msg)
}

/// list of the points for each tile, sorted from back to front
///
/// * `workspace` - temporary memory. Use the same one for all the frames to avoid the allocation
///
/// # Returns
/// (tile2idx, idx2pnt)
pub fn tile2idx_idx2pnt(
    stream: CUstream,
    img_shape: (u32, u32),
    tile_size: u32,
    pnt2pixxydepth: &CuVec<f32>,
    pnt2pixaabb: &CuVec<f32>,
    workspace: &mut crate::tile_acceleration::Workspace,
) -> anyhow::Result<(CuVec<u32>, CuVec<u32>)> {
    crate::tile_acceleration::tile2idx_idx2pnt(
        stream,
        ("del_splat::splat_gauss", "splat_gauss"),
        &[pnt2pixaabb],
        pnt2pixxydepth,
        (
            img_shape.0.div_ceil(tile_size),
            img_shape.1.div_ceil(tile_size),
        ),
        tile_size,
        workspace,
    )
}
