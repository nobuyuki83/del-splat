//! splatting of 3D Gaussians: `project` them to 2D Gaussians, then `rasterize` these

fn world2pix(
    pos_world: &[f32; 3],
    transform_world2ndc: &[f32; 16],
    img_shape: (usize, usize),
) -> [f32; 6] {
    let mvp_grad = del_geo_core::mat4_col_major::jacobian_transform(transform_world2ndc, pos_world);
    let mut ndc2pix = del_geo_core::mat2x3_col_major::transform_ndc2pix(img_shape);
    // the translation does not contribute to the derivative
    ndc2pix[4] = 0f32;
    ndc2pix[5] = 0f32;

    del_geo_core::mat2x3_col_major::mult_mat3_col_major(&ndc2pix, &mvp_grad)
}

/// box (min_x, min_y, max_x, max_y) that does not include any pixel and does not overlap with any tile
pub const EMPTY_AABB: [f32; 4] = [1f32, 1f32, -1f32, -1f32];

/// A Gaussian is drawn inside the ellipse of three standard deviations. This is the squared distance
/// from the center in the unit of the standard deviation. The bounding box encloses this ellipse
pub const DIST2_MAX: f32 = 9f32;

/// project 3D Gaussians to 2D Gaussians on the image
/// * `pnt2scale` - standard deviation along the principal axes
/// * `pnt2pixcovinv` - inverse of the 2D covariance matrix
/// * `pnt2pixaabb` - bounding box of three standard deviations.
///   It is empty ([`EMPTY_AABB`]) if the center is not between the near and far planes (-1 < ndc_z < 1),
///   or if the box is NaN because the Gaussian is degenerated
#[allow(clippy::too_many_arguments)]
pub fn project(
    pnt2xyz: &[f32],
    pnt2quat: &[f32],
    pnt2scale: &[f32],
    img_shape: (usize, usize),
    transform_world2ndc: &[f32; 16],
    pnt2pixxyndcz: &mut [f32],
    pnt2pixcovinv: &mut [f32],
    pnt2pixaabb: &mut [f32],
) {
    let num_pnt = pnt2xyz.len() / 3;
    assert_eq!(pnt2scale.len(), num_pnt * 3);
    assert_eq!(pnt2quat.len(), num_pnt * 4);
    assert_eq!(pnt2pixxyndcz.len(), num_pnt * 3);
    assert_eq!(pnt2pixcovinv.len(), num_pnt * 3);
    assert_eq!(pnt2pixaabb.len(), num_pnt * 4);
    let transform_ndc2pix = del_geo_core::mat2x3_col_major::transform_ndc2pix(img_shape);
    for i_pnt in 0..num_pnt {
        let xyz = arrayref::array_ref![&pnt2xyz, i_pnt * 3, 3];
        let quaternion = arrayref::array_ref![&pnt2quat, i_pnt * 4, 4];
        let scale = arrayref::array_ref![&pnt2scale, i_pnt * 3, 3];
        let (ndc0, _w) =
            del_geo_core::mat4_col_major::transform_homogeneous(transform_world2ndc, xyz).unwrap();
        let pos_pix =
            del_geo_core::mat2x3_col_major::mult_vec3(&transform_ndc2pix, &[ndc0[0], ndc0[1], 1.0]);
        let transform_world2pix = world2pix(xyz, transform_world2ndc, img_shape);
        let (abc, _dabcdt) =
            del_geo_core::mat2_sym::wdw_projected_spd_mat3(&transform_world2pix, quaternion, scale);
        let pixcovinv = del_geo_core::mat2_sym::safe_inverse_preserve_positive_definiteness::<f32>(
            &abc, 1.0e-5f32,
        );
        let aabb = del_geo_core::mat2_sym::aabb2(&pixcovinv);
        let aabb = del_geo_core::aabb2::scale(&aabb, 3.0);
        let aabb = del_geo_core::aabb2::translate(&aabb, &pos_pix);
        let is_visible =
            ndc0[2] > -1f32 && ndc0[2] < 1f32 && aabb[0] <= aabb[2] && aabb[1] <= aabb[3];
        let aabb = if is_visible { aabb } else { EMPTY_AABB };
        pnt2pixxyndcz[i_pnt * 3] = pos_pix[0];
        pnt2pixxyndcz[i_pnt * 3 + 1] = pos_pix[1];
        pnt2pixxyndcz[i_pnt * 3 + 2] = ndc0[2];
        pnt2pixcovinv[i_pnt * 3] = pixcovinv[0];
        pnt2pixcovinv[i_pnt * 3 + 1] = pixcovinv[1];
        pnt2pixcovinv[i_pnt * 3 + 2] = pixcovinv[2];
        pnt2pixaabb[i_pnt * 4] = aabb[0];
        pnt2pixaabb[i_pnt * 4 + 1] = aabb[1];
        pnt2pixaabb[i_pnt * 4 + 2] = aabb[2];
        pnt2pixaabb[i_pnt * 4 + 3] = aabb[3];
    }
}

/// 2D Gaussians on the image
struct Splats<'a> {
    pnt2pixxyndcz: &'a [f32],
    pnt2pixcovinv: &'a [f32],
    pnt2pixaabb: &'a [f32],
    pnt2opacity: &'a [f32],
    pnt2rgb: &'a [f32],
}

impl Splats<'_> {
    /// composite the color at the position `t`. `pnts` should be sorted from front to back
    fn composite(&self, t: &[f32; 2], pnts: impl Iterator<Item = usize>) -> [f32; 3] {
        let mut out = [0f32; 3];
        let mut alpha_sum = 0f32;
        let mut alpha_occu = 1f32;
        for i_pnt in pnts {
            let ndcz = self.pnt2pixxyndcz[i_pnt * 3 + 2];
            if ndcz <= -1f32 || ndcz >= 1f32 {
                continue;
            }
            let aabb = arrayref::array_ref![self.pnt2pixaabb, i_pnt * 4, 4];
            if !del_geo_core::aabb2::is_include_point2(aabb, t) {
                continue;
            }
            let pixxy = arrayref::array_ref![self.pnt2pixxyndcz, i_pnt * 3, 2];
            let pixcovinv = arrayref::array_ref![self.pnt2pixcovinv, i_pnt * 3, 3];
            let rgb = arrayref::array_ref![self.pnt2rgb, i_pnt * 3, 3];
            let t0 = [t[0] - pixxy[0], t[1] - pixxy[1]];
            let e = del_geo_core::mat2_sym::mult_vec_from_both_sides(pixcovinv, &t0, &t0);
            if e > DIST2_MAX {
                continue;
            }
            let e = (-0.5 * e).exp() * self.pnt2opacity[i_pnt];
            let e_out = alpha_occu * e;
            out[0] += rgb[0] * e_out;
            out[1] += rgb[1] * e_out;
            out[2] += rgb[2] * e_out;
            alpha_occu *= 1f32 - e;
            alpha_sum += e_out;
            if alpha_sum > 0.999 {
                break;
            }
        }
        out
    }
}

/// rasterize 2D Gaussians by checking all the Gaussians for each pixel (slow, for reference)
/// * `pix2rgb` - the color is added to this image
#[allow(clippy::too_many_arguments)]
pub fn rasterize(
    pnt2pixxyndcz: &[f32],
    pnt2pixcovinv: &[f32],
    pnt2pixaabb: &[f32],
    pnt2opacity: &[f32],
    pnt2rgb: &[f32],
    img_width: usize,
    pix2rgb: &mut [[f32; 3]],
) {
    let splats = Splats {
        pnt2pixxyndcz,
        pnt2pixcovinv,
        pnt2pixaabb,
        pnt2opacity,
        pnt2rgb,
    };
    let num_pnt = pnt2pixxyndcz.len() / 3;
    let mut idx2pnt: Vec<usize> = (0..num_pnt).collect();
    idx2pnt.sort_by(|&i, &j| {
        let zi = pnt2pixxyndcz[i * 3 + 2] + 1f32;
        let zj = pnt2pixxyndcz[j * 3 + 2] + 1f32;
        zi.partial_cmp(&zj).unwrap()
    });
    for (i_pix, rgb) in pix2rgb.iter_mut().enumerate() {
        let (iw, ih) = (i_pix % img_width, i_pix / img_width);
        let t = [iw as f32 + 0.5, ih as f32 + 0.5];
        let c = splats.composite(&t, idx2pnt.iter().rev().copied());
        (0..3).for_each(|k| rgb[k] += c[k]);
    }
}

/// rasterize 2D Gaussians by checking the Gaussians in the tile for each pixel
/// * `tile2idx`, `idx2pnt` - output of [`crate::tile_acceleration::tile2pnt_gauss`]
/// * `pix2rgb` - the color is added to this image
#[allow(clippy::too_many_arguments)]
pub fn rasterize_with_tile(
    pnt2pixxyndcz: &[f32],
    pnt2pixcovinv: &[f32],
    pnt2pixaabb: &[f32],
    pnt2opacity: &[f32],
    pnt2rgb: &[f32],
    tile_size: usize,
    tile2idx: &[usize],
    idx2pnt: &[usize],
    img_width: usize,
    pix2rgb: &mut [[f32; 3]],
) {
    let splats = Splats {
        pnt2pixxyndcz,
        pnt2pixcovinv,
        pnt2pixaabb,
        pnt2opacity,
        pnt2rgb,
    };
    let tile_width = img_width.div_ceil(tile_size);
    let tile_height = (pix2rgb.len() / img_width).div_ceil(tile_size);
    assert_eq!(tile2idx.len(), tile_width * tile_height + 1);
    for (i_pix, rgb) in pix2rgb.iter_mut().enumerate() {
        let (iw, ih) = (i_pix % img_width, i_pix / img_width);
        let i_tile = (ih / tile_size) * tile_width + iw / tile_size;
        let pnts = &idx2pnt[tile2idx[i_tile]..tile2idx[i_tile + 1]];
        let t = [iw as f32 + 0.5, ih as f32 + 0.5];
        let c = splats.composite(&t, pnts.iter().rev().copied());
        (0..3).for_each(|k| rgb[k] += c[k]);
    }
}
