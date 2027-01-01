//! view-dependent color using the spherical harmonics (SH)

use crate::{kernels::PNT2SH, MtlVec, MtlVecMut, Stream};

/// Compute the color of the points seen from the camera.
/// See `del_splat_cpu::pnt2sh::to_rgb` for the arguments
pub fn to_rgb(
    stream: &mut Stream,
    pnt2xyz: &MtlVec<f32>,
    pnt2rgbdc: &MtlVec<f32>,
    pnt2sh: &MtlVec<f32>,
    degree: u32,
    cam_pos: &[f32; 3],
    pnt2rgb: &MtlVecMut<f32>,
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
    stream: &mut Stream,
    pnt2xyz: &MtlVec<f32>,
    pnt2rgbdc: &MtlVec<f32>,
    pnt2sh: &MtlVec<f32>,
    degree: u32,
    cam_pos: &[f32; 3],
    pnt2pixaabb: &MtlVec<f32>,
    img_shape: (u32, u32),
    pnt2rgb: &MtlVecMut<f32>,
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
    stream: &mut Stream,
    pnt2xyz: &MtlVec<f32>,
    pnt2rgbdc: &MtlVec<f32>,
    pnt2sh: &MtlVec<f32>,
    degree: u32,
    cam_pos: &[f32; 3],
    visible: Option<(&MtlVec<f32>, (u32, u32))>,
    pnt2rgb: &MtlVecMut<f32>,
) -> anyhow::Result<()> {
    let num_pnt = pnt2xyz.n / 3;
    assert!(degree <= 3, "SH degree should be 0, 1, 2 or 3");
    assert_eq!(pnt2rgbdc.n, num_pnt * 3);
    assert_eq!(pnt2sh.n, num_pnt * 45);
    assert_eq!(pnt2rgb.n, num_pnt * 3);
    // the kernel does not read the box if the image shape is negative
    let (aabb, img_w, img_h) = visible.map_or((pnt2xyz, -1., -1.), |(a, shape)| {
        (a, shape.0 as f32, shape.1 as f32)
    });
    stream.launch(&PNT2SH, "to_rgb", num_pnt, |b| {
        b.arg_vec(pnt2xyz);
        b.arg_vec(pnt2rgbdc);
        b.arg_vec(pnt2sh);
        b.arg_u32(degree);
        b.arg_array(&[cam_pos[0], cam_pos[1], cam_pos[2], img_w, img_h]);
        b.arg_vec(aabb);
        b.arg_vec(pnt2rgb);
    })?;
    Ok(())
}
