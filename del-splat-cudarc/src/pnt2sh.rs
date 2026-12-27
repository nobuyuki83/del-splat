use del_cudarc_sys::{cu::CUstream, CuVec};

/// Compute the color of the points seen from the camera using the spherical harmonics.
/// See `del_splat_cpu::pnt2sh::to_rgb` for the arguments
pub fn to_rgb(
    stream: CUstream,
    pnt2xyz: &CuVec<f32>,
    pnt2rgbdc: &CuVec<f32>,
    pnt2sh: &CuVec<f32>,
    degree: u32,
    cam_pos: &[f32; 3],
    pnt2rgb: &CuVec<f32>,
) -> anyhow::Result<()> {
    let num_pnt = pnt2xyz.n / 3;
    assert!(degree <= 3, "SH degree should be 0, 1, 2 or 3");
    assert_eq!(pnt2rgbdc.n, num_pnt * 3);
    assert_eq!(pnt2sh.n, num_pnt * 45);
    assert_eq!(pnt2rgb.n, num_pnt * 3);
    let fnc = del_cudarc_sys::cache_func::get_function_cached(
        "del_splat::pnt2sh",
        del_splat_cuda_kernels::get("pnt2sh").unwrap(),
        "to_rgb",
    )
    .unwrap();
    let mut builder = del_cudarc_sys::Builder::new(stream);
    builder.arg_u32(num_pnt as u32);
    builder.arg_dptr(pnt2xyz.dptr);
    builder.arg_dptr(pnt2rgbdc.dptr);
    builder.arg_dptr(pnt2sh.dptr);
    builder.arg_u32(degree);
    builder.arg_f32(cam_pos[0]);
    builder.arg_f32(cam_pos[1]);
    builder.arg_f32(cam_pos[2]);
    builder.arg_dptr(pnt2rgb.dptr);
    let cfg =
        del_cudarc_sys::LaunchConfig::from_num_thread_for_max_occupancy(num_pnt as u32, fnc, 0, 0)
            .unwrap();
    builder.launch_kernel(fnc, cfg).unwrap();
    Ok(())
}
