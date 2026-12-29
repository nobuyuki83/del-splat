use del_cudarc::{cu::CUstream, CuVec, CuVecMut};

/// Compute the color of the points seen from the camera using the spherical harmonics.
/// See `del_splat_cpu::pnt2sh::to_rgb` for the arguments
pub fn to_rgb(
    stream: CUstream,
    pnt2xyz: &CuVec<f32>,
    pnt2rgbdc: &CuVec<f32>,
    pnt2sh: &CuVec<f32>,
    degree: u32,
    cam_pos: &[f32; 3],
    pnt2rgb: &CuVecMut<f32>,
) -> anyhow::Result<()> {
    launch(
        stream, pnt2xyz, pnt2rgbdc, pnt2sh, degree, cam_pos, None, pnt2rgb,
    )
}

/// Same as [`to_rgb`], but compute only the points on the image. The color of the other points is not changed.
///
/// * `pnt2pixaabb` - output of [`crate::splat_gauss::project`]
#[allow(clippy::too_many_arguments)]
pub fn to_rgb_visible(
    stream: CUstream,
    pnt2xyz: &CuVec<f32>,
    pnt2rgbdc: &CuVec<f32>,
    pnt2sh: &CuVec<f32>,
    degree: u32,
    cam_pos: &[f32; 3],
    pnt2pixaabb: &CuVec<f32>,
    img_shape: (u32, u32),
    pnt2rgb: &CuVecMut<f32>,
) -> anyhow::Result<()> {
    assert_eq!(pnt2pixaabb.n, pnt2xyz.n / 3 * 4);
    launch(
        stream,
        pnt2xyz,
        pnt2rgbdc,
        pnt2sh,
        degree,
        cam_pos,
        Some((pnt2pixaabb, img_shape)),
        pnt2rgb,
    )
}

#[allow(clippy::too_many_arguments)]
fn launch(
    stream: CUstream,
    pnt2xyz: &CuVec<f32>,
    pnt2rgbdc: &CuVec<f32>,
    pnt2sh: &CuVec<f32>,
    degree: u32,
    cam_pos: &[f32; 3],
    visible: Option<(&CuVec<f32>, (u32, u32))>,
    pnt2rgb: &CuVecMut<f32>,
) -> anyhow::Result<()> {
    let num_pnt = pnt2xyz.n / 3;
    assert!(degree <= 3, "SH degree should be 0, 1, 2 or 3");
    assert_eq!(pnt2rgbdc.n, num_pnt * 3);
    assert_eq!(pnt2sh.n, num_pnt * 45);
    assert_eq!(pnt2rgb.n, num_pnt * 3);
    let fnc = del_cudarc::cache_func::get_function_cached(
        "del_splat::pnt2sh",
        del_splat_cuda_kernels::get("pnt2sh").unwrap(),
        "to_rgb",
    )
    .unwrap();
    let mut builder = del_cudarc::Builder::new(stream);
    // the builder keeps the pointers to the elements of these vectors
    builder.vec_u32.reserve(2);
    builder.vec_f32.reserve(5);
    builder.arg_u32(num_pnt as u32);
    builder.arg_dptr(pnt2xyz.dptr);
    builder.arg_dptr(pnt2rgbdc.dptr);
    builder.arg_dptr(pnt2sh.dptr);
    builder.arg_u32(degree);
    builder.arg_f32(cam_pos[0]);
    builder.arg_f32(cam_pos[1]);
    builder.arg_f32(cam_pos[2]);
    let (dptr_aabb, img_shape) = visible.map_or((0, (0, 0)), |(a, shape)| (a.dptr, shape));
    builder.arg_dptr(dptr_aabb);
    builder.arg_f32(img_shape.0 as f32);
    builder.arg_f32(img_shape.1 as f32);
    builder.arg_dptr(pnt2rgb.dptr);
    let cfg =
        del_cudarc::LaunchConfig::from_num_thread_for_max_occupancy(num_pnt as u32, fnc, 0, 0)
            .unwrap();
    builder.launch_kernel(fnc, cfg).unwrap();
    Ok(())
}
