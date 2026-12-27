//! splatting of points: `project` them to the image, then `rasterize` these as pixels

/// project points to the image
pub fn project(
    pnt2xyz: &[f32],
    transform_world2ndc: &[f32; 16],
    img_shape: (usize, usize),
    pnt2pixxyndcz: &mut [f32],
) {
    assert_eq!(pnt2xyz.len(), pnt2pixxyndcz.len());
    let transform_ndc2pix = del_geo_core::mat2x3_col_major::transform_ndc2pix(img_shape);
    for (xyz, pixxyndcz) in pnt2xyz.chunks(3).zip(pnt2pixxyndcz.chunks_mut(3)) {
        let xyz = arrayref::array_ref![xyz, 0, 3];
        let (ndc, _w) =
            del_geo_core::mat4_col_major::transform_homogeneous(transform_world2ndc, xyz).unwrap();
        let pixxy =
            del_geo_core::mat2x3_col_major::mult_vec3(&transform_ndc2pix, &[ndc[0], ndc[1], 1f32]);
        pixxyndcz.copy_from_slice(&[pixxy[0], pixxy[1], ndc[2]]);
    }
}

/// rasterize points in the order of the depth. The nearest point overwrites the others
pub fn rasterize<const D: usize>(
    pnt2pixxyndcz: &[f32],
    pnt2rgb: &[f32],
    img_width: usize,
    pix2rgb: &mut [[f32; D]],
) {
    assert!(D == 3 || D == 4);
    let img_height = pix2rgb.len() / img_width;
    let num_pnt = pnt2pixxyndcz.len() / 3;
    // make index of point sorting
    let idx2pnt = {
        let mut idx2pnt: Vec<usize> = (0..num_pnt).collect();
        idx2pnt.sort_by(|&idx0, &idx1| {
            let z0 = pnt2pixxyndcz[idx0 * 3 + 2] + 1f32;
            let z1 = pnt2pixxyndcz[idx1 * 3 + 2] + 1f32;
            z0.partial_cmp(&z1).unwrap()
        });
        idx2pnt
    };
    for &i_pnt in idx2pnt.iter() {
        let ndcz = pnt2pixxyndcz[i_pnt * 3 + 2];
        if ndcz <= -1f32 || ndcz >= 1f32 {
            continue;
        } // clipping
        let pixxy = arrayref::array_ref![pnt2pixxyndcz, i_pnt * 3, 2];
        let rgb = arrayref::array_ref![pnt2rgb, i_pnt * 3, 3];
        if pixxy[0] < 0f32 || pixxy[1] < 0f32 {
            continue; // casting a negative float to usize gives 0
        }
        let ix = pixxy[0] as usize;
        let iy = pixxy[1] as usize;
        if ix >= img_width {
            continue;
        }
        if iy >= img_height {
            continue;
        }
        let ipix = iy * img_width + ix;
        pix2rgb[ipix][0] = rgb[0];
        pix2rgb[ipix][1] = rgb[1];
        pix2rgb[ipix][2] = rgb[2];
        if D == 4 {
            pix2rgb[ipix][3] = 1.0;
        }
    }
}
