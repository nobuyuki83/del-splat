//! splatting of 3D Gaussians: `project` them to 2D Gaussians, list these for each tile, then rasterize

use crate::{kernels::SPLAT_GAUSS, MtlVec, MtlVecMut, Stream};
use del_objc2_metal::Groups;

/// Project 3D Gaussians to 2D Gaussians on the image.
/// See `del_splat_cpu::splat_gauss::project` for the arguments
#[allow(clippy::too_many_arguments)]
pub fn project(
    stream: &mut Stream,
    pnt2xyz: &MtlVec<f32>,
    pnt2scale: &MtlVec<f32>,
    pnt2quat: &MtlVec<f32>,
    pnt2pixxyndcz: &MtlVecMut<f32>,
    pnt2pixcovinv: &MtlVecMut<f32>,
    pnt2pixaabb: &MtlVecMut<f32>,
    transform_world2ndc: &[f32; 16],
    img_shape: (u32, u32),
) -> anyhow::Result<()> {
    let num_pnt = pnt2xyz.n / 3;
    assert_eq!(pnt2scale.n, num_pnt * 3);
    assert_eq!(pnt2quat.n, num_pnt * 4);
    assert_eq!(pnt2pixxyndcz.n, num_pnt * 3);
    assert_eq!(pnt2pixcovinv.n, num_pnt * 3);
    assert_eq!(pnt2pixaabb.n, num_pnt * 4);
    stream.launch(&SPLAT_GAUSS, "project", num_pnt, |b| {
        b.arg_vec(pnt2xyz);
        b.arg_vec(pnt2quat);
        b.arg_vec(pnt2scale);
        b.arg_array(transform_world2ndc);
        b.arg_array(&[img_shape.0, img_shape.1]);
        b.arg_vec(pnt2pixxyndcz);
        b.arg_vec(pnt2pixcovinv);
        b.arg_vec(pnt2pixaabb);
    })?;
    Ok(())
}

/// List of the points for each tile, sorted from back to front.
/// This waits for the kernels in `stream` once to know the size of the list.
///
/// * `workspace` - Use the same one for all the frames to avoid the allocation
///
/// # Returns
/// (tile2idx, idx2pnt), which are in the memory of `workspace`
pub fn tile2idx_idx2pnt<'a>(
    stream: &mut Stream,
    img_shape: (u32, u32),
    tile_size: u32,
    pnt2pixxyndcz: &MtlVec<f32>,
    pnt2pixaabb: &MtlVec<f32>,
    workspace: &'a mut crate::tile_acceleration::Workspace,
) -> anyhow::Result<(&'a MtlVec<u32>, &'a MtlVec<u32>)> {
    crate::tile_acceleration::tile2idx_idx2pnt(
        stream,
        pnt2pixaabb,
        pnt2pixxyndcz,
        (
            img_shape.0.div_ceil(tile_size),
            img_shape.1.div_ceil(tile_size),
        ),
        tile_size,
        workspace,
    )
}

/// Rasterize 2D Gaussians. `pix2rgb` should be initialized, because the color is added to it
///
/// A Gaussian is drawn inside the ellipse of three standard deviations.
///
/// * `tile_size` - up to 32
/// * `tile2idx`, `idx2pnt` - output of [`tile2idx_idx2pnt`]
#[allow(clippy::too_many_arguments)]
pub fn rasterize_with_tile(
    stream: &mut Stream,
    img_shape: (u32, u32),
    pix2rgb: &MtlVecMut<f32>,
    pnt2pixxyndcz: &MtlVec<f32>,
    pnt2pixcovinv: &MtlVec<f32>,
    pnt2opacity: &MtlVec<f32>,
    pnt2rgb: &MtlVec<f32>,
    tile_size: u32,
    tile2idx: &MtlVec<u32>,
    idx2pnt: &MtlVec<u32>,
) -> anyhow::Result<()> {
    // one thread group draws one tile, and Metal allows up to 1024 threads in a group
    anyhow::ensure!(
        (1..=32).contains(&tile_size),
        "tile_size should be from 1 to 32, but it is {tile_size}"
    );
    let num_pnt = pnt2opacity.n;
    let tile_shape = (
        img_shape.0.div_ceil(tile_size) as usize,
        img_shape.1.div_ceil(tile_size) as usize,
    );
    assert_eq!(pix2rgb.n, img_shape.0 as usize * img_shape.1 as usize * 3);
    assert_eq!(tile2idx.n, tile_shape.0 * tile_shape.1 + 1);
    for a in [pnt2pixxyndcz, pnt2pixcovinv, pnt2rgb] {
        assert_eq!(a.n, num_pnt * 3);
    }
    if idx2pnt.n == 0 {
        return Ok(());
    }
    let num_thread = (tile_size * tile_size) as usize;
    let groups = Groups {
        grid: tile_shape,
        size: (tile_size as usize, tile_size as usize),
        // (position, opacity, index), inverse of covariance, and number of the finished pixels.
        // The total for the largest tile is within the limit of 32KB
        memory: &[num_thread * 16, (num_thread * 12).next_multiple_of(16), 16],
    };
    stream.launch_groups(&SPLAT_GAUSS, "rasterize_with_tile", groups, |b| {
        b.arg_array(&[img_shape.0, img_shape.1, tile_shape.0 as u32, tile_size]);
        b.arg_vec(pix2rgb);
        b.arg_vec(pnt2pixxyndcz);
        b.arg_vec(pnt2pixcovinv);
        b.arg_vec(pnt2opacity);
        b.arg_vec(pnt2rgb);
        b.arg_vec(tile2idx);
        b.arg_vec(idx2pnt);
    })?;
    Ok(())
}
