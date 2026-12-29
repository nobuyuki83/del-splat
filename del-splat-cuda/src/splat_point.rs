use del_cudarc::{cu::CUstream, CuVec, CuVecMut};

/// rasterize points with the depth test. The nearest point overwrites the others
///
/// * `pix2unitdepth` - depth buffer, where 0 is the nearest and 1 is the farthest.
///   It is not cleared here, so fill it with 1 before drawing the first points
/// * `pix2color` - image with `num_channel` values for each pixel. The pixels without points are not changed
/// * `num_channel` - 3 (RGB) or 4 (RGBA)
#[allow(clippy::too_many_arguments)]
pub fn rasterize_zbuffer(
    stream: CUstream,
    pnt2pixxyndcz: &CuVec<f32>,
    pnt2rgb: &CuVec<f32>,
    pix2unitdepth: &CuVecMut<f32>,
    pix2color: &CuVecMut<f32>,
    img_shape: (u32, u32),
    num_channel: u32,
) -> anyhow::Result<()> {
    let num_pnt = pnt2pixxyndcz.n / 3;
    let num_pix = img_shape.0 as usize * img_shape.1 as usize;
    anyhow::ensure!(num_channel == 3 || num_channel == 4);
    anyhow::ensure!(pnt2pixxyndcz.n == num_pnt * 3);
    anyhow::ensure!(pnt2rgb.n == num_pnt * 3);
    anyhow::ensure!(pix2unitdepth.n == num_pix);
    anyhow::ensure!(pix2color.n == num_pix * num_channel as usize);
    let num_pnt = u32::try_from(num_pnt)?;
    // 1st pass resolves the nearest depth, 2nd pass writes the color of the nearest point
    for func_name in ["rasterize_zbuffer_depth", "rasterize_zbuffer_color"] {
        let func = del_cudarc::cache_func::get_function_cached(
            "del_splat::splat_point",
            crate::kernels::get("splat_point").unwrap(),
            func_name,
        )
        .map_err(anyhow::Error::msg)?;
        let mut builder = del_cudarc::Builder::new(stream);
        builder.arg_u32(num_pnt);
        builder.arg_dptr(pnt2pixxyndcz.dptr);
        builder.arg_dptr(pnt2rgb.dptr);
        builder.arg_dptr(pix2unitdepth.dptr);
        builder.arg_dptr(pix2color.dptr);
        builder.arg_u32(img_shape.0);
        builder.arg_u32(img_shape.1);
        builder.arg_u32(num_channel);
        let cfg = del_cudarc::LaunchConfig::from_num_thread_for_max_occupancy(num_pnt, func, 0, 0)
            .map_err(anyhow::Error::msg)?;
        builder
            .launch_kernel(func, cfg)
            .map_err(anyhow::Error::msg)?;
    }
    Ok(())
}
