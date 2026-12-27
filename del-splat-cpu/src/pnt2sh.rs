//! view-dependent color using the spherical harmonics (SH)

/// number of the coefficients for each color channel, excluding the DC component
pub const NUM_COEFF: usize = 15;

/// value of the constant (i.e., degree 0) basis: `0.5 / sqrt(pi)`
pub const SH_C0: f32 = 0.282_094_8;

/// Values of the real SH basis of degree 0 to 3 for the unit direction `dir`.
/// The order and the sign are the same as the original 3D Gaussian Splatting
pub fn basis(dir: &[f32; 3], degree: usize) -> [f32; NUM_COEFF + 1] {
    assert!(degree <= 3, "SH degree should be 0, 1, 2 or 3");
    let buffer = del_geo_core::spherical_harmonics::sph_coeff_buffer(
        degree as i8,
        dir[0] as f64,
        dir[1] as f64,
        dir[2] as f64,
    );
    let mut res = [0f32; NUM_COEFF + 1];
    for l in 0..=degree {
        for i in l * l..(l + 1) * (l + 1) {
            // `sph_coeff_buffer` returns the real/imaginary part of the *complex* SH.
            // The orthonormal *real* SH is sqrt(2) times larger except for m = 0
            let is_m_zero = i == l * l + l;
            let scale = if is_m_zero {
                1f64
            } else {
                std::f64::consts::SQRT_2
            };
            res[i] = (buffer[i] * scale) as f32;
        }
    }
    res
}

/// Compute the color of the points seen from the camera
/// * `pnt2rgbdc` - color of the DC component, i.e., `0.5 + SH_C0 * f_dc`
/// * `pnt2sh` - coefficients of degree 1 to 3. 45 values for each point in the order of
///   `[R1,..,R15, G1,..,G15, B1,..,B15]`, which is the same as `f_rest_*` in the PLY file
/// * `degree` - maximum degree to evaluate (0, 1, 2 or 3)
/// * `cam_pos` - position of the camera in the coordinate where the SH is defined
/// * `pnt2rgb` - output color. negative value is clamped to zero
pub fn to_rgb(
    pnt2xyz: &[f32],
    pnt2rgbdc: &[f32],
    pnt2sh: &[f32],
    degree: usize,
    cam_pos: &[f32; 3],
    pnt2rgb: &mut [f32],
) {
    let num_pnt = pnt2xyz.len() / 3;
    assert_eq!(pnt2rgbdc.len(), num_pnt * 3);
    assert_eq!(pnt2sh.len(), num_pnt * 3 * NUM_COEFF);
    assert_eq!(pnt2rgb.len(), num_pnt * 3);
    let num_coeff = (degree + 1) * (degree + 1) - 1;
    for i_pnt in 0..num_pnt {
        let xyz = arrayref::array_ref![pnt2xyz, i_pnt * 3, 3];
        // direction from the camera to the point
        let dir = del_geo_core::vec3::normalize(&del_geo_core::vec3::sub(xyz, cam_pos));
        let basis = basis(&dir, degree);
        for i_rgb in 0..3 {
            let coeff = &pnt2sh[(i_pnt * 3 + i_rgb) * NUM_COEFF..][..num_coeff];
            let v: f32 = coeff.iter().zip(&basis[1..]).map(|(a, b)| a * b).sum();
            pnt2rgb[i_pnt * 3 + i_rgb] = (pnt2rgbdc[i_pnt * 3 + i_rgb] + v).max(0f32);
        }
    }
}
