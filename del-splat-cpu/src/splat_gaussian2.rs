/// the image width and height should be multiples of the tile size
pub const TILE_SIZE: usize = 16;
/// parameters of a 3D Gaussian: xyz(3), rgb(3), opacity(1), scale(3), quaternion(4)
pub const NDOF_GAUSS: usize = 14;
/// parameters of a 2D Gaussian: pos_pix(2), inverse of covariance(3), aabb(4), ndc_z(1)
pub const NDOF_SPLAT: usize = 10;

/// project 3D Gaussians to 2D Gaussians
pub fn project(point2gauss: &[f32], mvp: &[f32; 16], img_shape: (usize, usize)) -> Vec<f32> {
    let mut point2splat = Vec::with_capacity(point2gauss.len() / NDOF_GAUSS * NDOF_SPLAT);
    for gauss in point2gauss.chunks(NDOF_GAUSS) {
        let gauss = Gauss::new(arrayref::array_ref![gauss, 0, NDOF_GAUSS]);
        let mut xyndcz = [0f32; 3];
        crate::splat_point::project(gauss.pos_world(), mvp, img_shape, &mut xyndcz);
        let sigma2inv = gauss.sigma2inv(mvp, &img_shape);
        let aabb = del_geo_core::aabb2::scale(&del_geo_core::mat2_sym::aabb2(&sigma2inv), 3.0);
        let aabb = del_geo_core::aabb2::translate(&aabb, &[xyndcz[0], xyndcz[1]]);
        point2splat.extend([xyndcz[0], xyndcz[1]]);
        point2splat.extend(sigma2inv);
        point2splat.extend(aabb);
        point2splat.push(xyndcz[2]);
    }
    point2splat
}

/// list the 2D Gaussians in each tile from front to back
///
/// return `(tile2idx, idx2point)`, which is the input of [`rasterize`]
pub fn tile2point_front_to_back(
    point2splat: &[f32],
    img_shape: (usize, usize),
) -> (Vec<usize>, Vec<usize>) {
    let (tile2jdx, jdx2idx, idx2point) = tile2point(
        |i_point| {
            let splat = &point2splat[i_point * NDOF_SPLAT..(i_point + 1) * NDOF_SPLAT];
            (*arrayref::array_ref![splat, 5, 4], -splat[9])
        },
        img_shape,
        point2splat.len() / NDOF_SPLAT,
    );
    let jdx2point = jdx2idx.iter().map(|&idx| idx2point[idx]).collect();
    (tile2jdx, jdx2point)
}

/// add `delta` to the parameters of a 3D Gaussian
/// * `delta` - same layout as the output of [`diff_point2gauss`]: `10..13` is the rotation vector
pub fn update(gauss: &mut [f32], delta: &[f32]) {
    (0..10).for_each(|i| gauss[i] += delta[i]);
    let dq = [delta[10] * 0.5, delta[11] * 0.5, delta[12] * 0.5, 1f32];
    let q = del_geo_core::quaternion::mult_quaternion(&dq, arrayref::array_ref![gauss, 10, 4]);
    gauss[10..14].copy_from_slice(&del_geo_core::quaternion::normalized(&q));
}

/// * `pnt2aabbdepth` - smaller depth comes first in the tile
pub fn tile2point<F>(
    pnt2aabbdepth: F,
    img_shape: (usize, usize),
    num_point: usize,
) -> (Vec<usize>, Vec<usize>, Vec<usize>)
where
    F: Fn(usize) -> ([f32; 4], f32),
{
    let mut idx2tilegauss: Vec<(u32, f32)> = vec![];
    let mut idx2point: Vec<usize> = vec![];
    let tile_shape: (usize, usize) = (img_shape.0 / TILE_SIZE, img_shape.1 / TILE_SIZE);
    for i_point in 0..num_point {
        let (aabb, depth) = pnt2aabbdepth(i_point);
        let ix0 = (aabb[0] / TILE_SIZE as f32).floor() as i32;
        let iy0 = (aabb[1] / TILE_SIZE as f32).floor() as i32;
        let ix1 = (aabb[2] / TILE_SIZE as f32).floor() as i32 + 1;
        let iy1 = (aabb[3] / TILE_SIZE as f32).floor() as i32 + 1;
        let mut tiles = std::collections::BTreeSet::<usize>::new();
        for ix in ix0..ix1 {
            assert_ne!(ix, ix1);
            if ix < 0 || ix >= (tile_shape.0 as i32) {
                continue;
            }
            let ix = ix as usize;
            for iy in iy0..iy1 {
                assert_ne!(iy, iy1);
                if iy < 0 || iy >= (tile_shape.1 as i32) {
                    continue;
                }
                let iy = iy as usize;
                let i_tile = iy * tile_shape.0 + ix;
                tiles.insert(i_tile);
            }
        }
        for i_tile in tiles {
            idx2tilegauss.push((i_tile as u32, depth));
            idx2point.push(i_point);
        }
    }
    let num_idx = idx2tilegauss.len();
    let mut jdx2idx: Vec<usize> = (0..num_idx).collect();
    jdx2idx.sort_by(|&idx0, &idx1| {
        let itile0 = idx2tilegauss[idx0].0;
        let itile1 = idx2tilegauss[idx1].0;
        if itile0 != itile1 {
            itile0.cmp(&itile1)
        } else {
            let depth0 = idx2tilegauss[idx0].1;
            let depth1 = idx2tilegauss[idx1].1;
            depth0.partial_cmp(&depth1).unwrap()
        }
    });
    let num_tile = tile_shape.0 * tile_shape.1;
    let mut tile2jdx = vec![0usize; num_tile + 1];
    {
        for &idx0 in &jdx2idx {
            let i_tile = idx2tilegauss[idx0].0 as usize;
            tile2jdx[i_tile + 1] += 1;
        }
        for i_tile in 0..num_tile {
            tile2jdx[i_tile + 1] += tile2jdx[i_tile];
        }
    }
    (tile2jdx, jdx2idx, idx2point)
}

struct Splat<'a> {
    data: &'a [f32; 10],
}

impl<'a> Splat<'a> {
    fn new(data: &[f32; 10]) -> Splat<'_> {
        Splat { data }
    }

    fn pos_pix(&self) -> &'a [f32; 2] {
        arrayref::array_ref!(self.data, 0, 2)
    }

    fn sigma_inv(&self) -> &'a [f32; 3] {
        arrayref::array_ref!(self.data, 2, 3)
    }

    fn is_include_point(&self, p: &[f32; 2]) -> bool {
        let aabb = arrayref::array_ref![self.data, 5, 4];
        del_geo_core::aabb2::is_include_point2(aabb, p)
    }

    /// squared distance from the center to `t` in the unit of the standard deviation
    fn dist2(&self, t: &[f32; 2]) -> f32 {
        let t0 = del_geo_core::vec2::sub(t, self.pos_pix());
        del_geo_core::mat2_sym::mult_vec_from_both_sides(self.sigma_inv(), &t0, &t0)
    }

    /// value of the Gaussian at `t` without the opacity. The peak is one
    fn weight(&self, t: &[f32; 2]) -> f32 {
        let e = self.dist2(t);
        assert!(e >= 0f32);
        (-0.5 * e).exp()
    }
}

pub struct Gauss<'a> {
    // xyz, rgba, s0,s1,s2, q0,q1,q2,q3
    pub data: &'a [f32; 14],
}

impl<'a> Gauss<'a> {
    pub fn new(data: &[f32; 14]) -> Gauss<'_> {
        Gauss { data }
    }

    fn color(&self) -> [f32; 3] {
        [self.data[3], self.data[4], self.data[5]]
    }

    fn opacity(&self) -> f32 {
        self.data[6]
    }

    pub fn pos_world(&self) -> &[f32; 3] {
        arrayref::array_ref![self.data, 0, 3]
    }

    fn wdw_sigma2inv(&self, world2pix: &[f32; 6]) -> ([f32; 3], [[f32; 6]; 3]) {
        let dia = arrayref::array_ref![&self.data, 7, 3];
        let quat = arrayref::array_ref![&self.data, 10, 4];
        let (abc, dabcdt) = del_geo_core::mat2_sym::wdw_projected_spd_mat3(world2pix, quat, dia);
        let xyz = del_geo_core::mat2_sym::safe_inverse_preserve_positive_definiteness::<f32>(
            &abc, 1.0e-5f32,
        );
        let dxyz = del_geo_core::mat2_sym::wdw_inverse(&dabcdt, &xyz);
        (xyz, dxyz)
    }

    fn diagonal(&self) -> &'a [f32; 3] {
        //let dia = arrayref::array_ref![&self.data, 7, 3];
        //[dia[0], dia[1], dia[2]]
        arrayref::array_ref![self.data, 7, 3]
    }

    fn quaternion(&self) -> &'a [f32; 4] {
        arrayref::array_ref![self.data, 10, 4]
    }

    fn world2pix(&self, mvp: &[f32; 16], img_shape: &(usize, usize)) -> [f32; 6] {
        let mvp_grad = del_geo_core::mat4_col_major::jacobian_transform(mvp, self.pos_world());
        // the translation of NDC -> pixel does not contribute to the derivative
        let ndc2pix = [
            0.5 * (img_shape.0 as f32),
            0.,
            0.,
            -0.5 * (img_shape.1 as f32),
            0.,
            0.,
        ];
        del_geo_core::mat2x3_col_major::mult_mat3_col_major(&ndc2pix, &mvp_grad)
    }

    pub fn sigma2inv(&self, mvp: &[f32; 16], img_shape: &(usize, usize)) -> [f32; 3] {
        let world2pix = self.world2pix(mvp, img_shape);
        let w0 = {
            let dia = self.diagonal();
            let quat = self.quaternion();
            let (abc, _dabcdt) =
                del_geo_core::mat2_sym::wdw_projected_spd_mat3(&world2pix, quat, dia);
            del_geo_core::mat2_sym::safe_inverse_preserve_positive_definiteness::<f32>(
                &abc, 1.0e-5f32,
            )
        };
        w0
    }

    fn dw_sigma2inv(&self, mvp: &[f32; 16], img_shape: &(usize, usize)) -> [[f32; 6]; 3] {
        let world2pix = self.world2pix(mvp, img_shape);
        let (_sigma2inv, d_sigma2inv) = self.wdw_sigma2inv(&world2pix);
        d_sigma2inv
    }

    /// Gradient with respect to the 3D position, given the gradient with respect to the 2D Gaussian
    /// * `sigma2inv` - inverse of the 2D covariance `S2 = J * S3 * J^T`
    /// * `dw_pos_pix` - gradient with respect to the center of the 2D Gaussian
    /// * `dw_sigma2inv` - gradient with respect to `sigma2inv`
    ///
    /// The 2D Gaussian depends on the position in two ways.
    /// 1. the center moves by `J * dp`
    /// 2. the Jacobian `J` of the perspective projection changes, thus `S2` changes.
    ///    The i-th row of `J` changes as `dJ_i = -e * ((J_i * dp) * c + (c * dp) * J_i)`,
    ///    where `c` is the last row of `mvp` and `e` is the inverse of the homogeneous coordinate.
    ///
    /// Let `G` be the symmetric matrix of `dw_sigma2inv`. The change of the loss by `S2` is
    /// `tr(G * dS2^-1) = tr(H * dS2)`, where `H = -S2^-1 * G * S2^-1`.
    /// With `L = S3 * J^T * H`, this gives `-2e * (J^T * (L^T * c) + tr(L * J) * c)`
    fn dw_pos(
        &self,
        mvp: &[f32; 16],
        img_shape: &(usize, usize),
        sigma2inv: &[f32; 3],
        dw_pos_pix: &[f32; 2],
        dw_sigma2inv: &[f32; 3],
    ) -> [f32; 3] {
        use del_geo_core::{mat2_sym, mat3_col_major, quaternion, vec3};
        let j = self.world2pix(mvp, img_shape);
        // rows of J
        let j = [[j[0], j[2], j[4]], [j[1], j[3], j[5]]];
        // columns of H
        let h: [[f32; 2]; 2] = {
            let g = [dw_sigma2inv[0], 0.5 * dw_sigma2inv[1], dw_sigma2inv[2]];
            [[-1f32, 0.], [0., -1.]].map(|e| {
                let pe = mat2_sym::mult_vec(sigma2inv, &e);
                mat2_sym::mult_vec(sigma2inv, &mat2_sym::mult_vec(&g, &pe))
            })
        };
        // columns of L
        let l: [[f32; 3]; 2] = {
            // S3 = R * diag(scale^2) * R^T
            let r = quaternion::to_mat3_col_major(self.quaternion());
            let scale = self.diagonal();
            h.map(|h| {
                let u: [f32; 3] = std::array::from_fn(|i| j[0][i] * h[0] + j[1][i] * h[1]);
                let rtu: [f32; 3] =
                    std::array::from_fn(|i| vec3::dot(&[r[i * 3], r[i * 3 + 1], r[i * 3 + 2]], &u));
                mat3_col_major::mult_vec(&r, &std::array::from_fn(|i| scale[i] * scale[i] * rtu[i]))
            })
        };
        let c = [mvp[3], mvp[7], mvp[11]];
        let e = 1f32 / (vec3::dot(&c, self.pos_world()) + mvp[15]);
        let coeff_j: [f32; 2] =
            std::array::from_fn(|i| dw_pos_pix[i] - 2. * e * vec3::dot(&c, &l[i]));
        let coeff_c = -2. * e * (vec3::dot(&l[0], &j[0]) + vec3::dot(&l[1], &j[1]));
        std::array::from_fn(|i| coeff_j[0] * j[0][i] + coeff_j[1] * j[1][i] + coeff_c * c[i])
    }
}

/// thresholds to skip the computation that hardly changes the image
#[derive(Clone, Copy)]
pub struct Cutoff {
    /// ignore the Gaussian if its alpha at the pixel is smaller than this value
    pub alpha: f32,
    /// ignore the Gaussians behind if the transmittance is smaller than this value
    pub transfer: f32,
    /// Ignore the Gaussian if the squared distance from its center to the pixel is larger than this
    /// value. The unit is the standard deviation
    pub dist2: f32,
}

const CUTOFF: Cutoff = Cutoff {
    alpha: 1.0e-3,
    transfer: 0.01,
    dist2: crate::splat_gauss::DIST2_MAX,
};

/// rasterize 2D Gaussians. `idx2point` should be sorted from front to back in each tile
pub fn rasterize(
    point2gauss: &[f32],
    point2splat: &[f32],
    tile2idx: &[usize],
    idx2point: &[usize],
    img_shape: (usize, usize),
    tile_size: usize,
) -> Vec<f32> {
    rasterize_with_cutoff(
        point2gauss,
        point2splat,
        tile2idx,
        idx2point,
        img_shape,
        tile_size,
        CUTOFF,
    )
}

fn rasterize_with_cutoff(
    point2gauss: &[f32],
    point2splat: &[f32],
    tile2idx: &[usize],
    idx2point: &[usize],
    img_shape: (usize, usize),
    tile_size: usize,
    cutoff: Cutoff,
) -> Vec<f32> {
    assert_eq!(point2gauss.len() % NDOF_GAUSS, 0);
    assert_eq!(point2splat.len() % NDOF_SPLAT, 0);
    assert_eq!(
        point2gauss.len() / NDOF_GAUSS,
        point2splat.len() / NDOF_SPLAT
    );
    let mut img_data = vec![0f32; img_shape.1 * img_shape.0 * 3];
    let tile_shape: (usize, usize) = (img_shape.0 / tile_size, img_shape.1 / tile_size);
    assert_eq!(tile_shape.0 * tile_shape.1 + 1, tile2idx.len());
    for (ih, iw) in itertools::iproduct!(0..img_shape.1, 0..img_shape.0) {
        let i_tile = (ih / tile_size) * tile_shape.0 + (iw / tile_size);
        let pos_pix = [iw as f32 + 0.5, ih as f32 + 0.5];
        let mut transfer = 1f32;
        for &i_point in &idx2point[tile2idx[i_tile]..tile2idx[i_tile + 1]] {
            let splat = Splat::new(arrayref::array_ref![
                point2splat,
                i_point * NDOF_SPLAT,
                NDOF_SPLAT
            ]);
            let gauss = Gauss::new(arrayref::array_ref![
                point2gauss,
                i_point * NDOF_GAUSS,
                NDOF_GAUSS
            ]);
            if !splat.is_include_point(&pos_pix) || splat.dist2(&pos_pix) > cutoff.dist2 {
                continue;
            }
            let alpha = gauss.opacity() * splat.weight(&pos_pix);
            if alpha < cutoff.alpha {
                continue;
            }
            let color = gauss.color();
            img_data[(ih * img_shape.0 + iw) * 3] += color[0] * (transfer * alpha);
            img_data[(ih * img_shape.0 + iw) * 3 + 1] += color[1] * (transfer * alpha);
            img_data[(ih * img_shape.0 + iw) * 3 + 2] += color[2] * (transfer * alpha);
            transfer *= 1f32 - alpha;
            if transfer < cutoff.transfer {
                break;
            }
        }
    }
    img_data
}

/// gradient of the loss with respect to the parameters of the 3D Gaussians
/// * `dw_pix2rgb` - gradient of the loss with respect to the image of [`rasterize`]
///
/// return 14 values for each Gaussian
/// * `0..3` - position
/// * `3..6` - color
/// * `6` - opacity
/// * `7..10` - scale
/// * `10..13` - infinitesimal rotation vector in the world coordinate (not the quaternion)
/// * `13` - always zero
///
/// The order of the depth is assumed to be constant.
#[allow(clippy::too_many_arguments)]
pub fn diff_point2gauss(
    point2gauss: &[f32],
    point2splat: &[f32],
    tile2idx: &[usize],
    idx2point: &[usize],
    img_shape: (usize, usize),
    tile_size: usize,
    mvp: &[f32; 16],
    dw_pix2rgb: &[f32],
) -> Vec<f32> {
    diff_point2gauss_with_cutoff(
        point2gauss,
        point2splat,
        tile2idx,
        idx2point,
        img_shape,
        tile_size,
        mvp,
        dw_pix2rgb,
        CUTOFF,
    )
}

/// [`diff_point2gauss`] with the specified thresholds
#[allow(clippy::too_many_arguments)]
pub fn diff_point2gauss_with_cutoff(
    point2gauss: &[f32],
    point2splat: &[f32],
    tile2idx: &[usize],
    idx2point: &[usize],
    img_shape: (usize, usize),
    tile_size: usize,
    mvp: &[f32; 16],
    dw_pix2rgb: &[f32],
    cutoff: Cutoff,
) -> Vec<f32> {
    let mut dw_point2splat = vec![0f32; point2splat.len()];
    let mut dw_point2gauss = vec![0f32; point2gauss.len()];
    rasterize_backward_with_cutoff(
        point2gauss,
        point2splat,
        tile2idx,
        idx2point,
        img_shape,
        tile_size,
        dw_pix2rgb,
        &mut dw_point2splat,
        &mut dw_point2gauss,
        cutoff,
    );
    project_backward(
        point2gauss,
        point2splat,
        mvp,
        img_shape,
        &dw_point2splat,
        &mut dw_point2gauss,
    );
    dw_point2gauss
}

/// gradient of the loss with respect to the input of [`rasterize`]
///
/// The gradients are **added** to `dw_point2splat` and `dw_point2gauss`. Initialize them with zero.
///
/// * `dw_pix2rgb` - gradient of the loss with respect to the image
/// * `dw_point2splat` - same layout as `point2splat`. Only the position in the pixel coordinate (`0..2`)
///   and the inverse of the covariance (`2..5`) are written. This is the input of [`project_backward`]
/// * `dw_point2gauss` - same layout as the output of [`diff_point2gauss`].
///   Only the color (`3..6`) and the opacity (`6`) are written
///
/// The order of the depth is assumed to be constant.
#[allow(clippy::too_many_arguments)]
pub fn rasterize_backward(
    point2gauss: &[f32],
    point2splat: &[f32],
    tile2idx: &[usize],
    idx2point: &[usize],
    img_shape: (usize, usize),
    tile_size: usize,
    dw_pix2rgb: &[f32],
    dw_point2splat: &mut [f32],
    dw_point2gauss: &mut [f32],
) {
    rasterize_backward_with_cutoff(
        point2gauss,
        point2splat,
        tile2idx,
        idx2point,
        img_shape,
        tile_size,
        dw_pix2rgb,
        dw_point2splat,
        dw_point2gauss,
        CUTOFF,
    )
}

/// [`rasterize_backward`] with the specified thresholds
#[allow(clippy::too_many_arguments)]
pub fn rasterize_backward_with_cutoff(
    point2gauss: &[f32],
    point2splat: &[f32],
    tile2idx: &[usize],
    idx2point: &[usize],
    img_shape: (usize, usize),
    tile_size: usize,
    dw_pix2rgb: &[f32],
    dw_point2splat: &mut [f32],
    dw_point2gauss: &mut [f32],
    cutoff: Cutoff,
) {
    assert_eq!(point2gauss.len() % NDOF_GAUSS, 0);
    assert_eq!(point2splat.len() % NDOF_SPLAT, 0);
    assert_eq!(
        point2gauss.len() / NDOF_GAUSS,
        point2splat.len() / NDOF_SPLAT
    );
    assert_eq!(dw_pix2rgb.len(), img_shape.1 * img_shape.0 * 3);
    assert_eq!(dw_point2splat.len(), point2splat.len());
    assert_eq!(dw_point2gauss.len(), point2gauss.len());
    for (ih, iw) in itertools::iproduct!(0..img_shape.1, 0..img_shape.0) {
        let dw_rgb = arrayref::array_ref!(dw_pix2rgb, (ih * img_shape.0 + iw) * 3, 3);
        let tile_shape: (usize, usize) = (img_shape.0 / tile_size, img_shape.1 / tile_size);
        let i_tile = (ih / tile_size) * tile_shape.0 + (iw / tile_size);
        let pix_center = [iw as f32 + 0.5, ih as f32 + 0.5];
        let splats = {
            let mut splats = Vec::<(usize, f32, [f32; 3])>::with_capacity(8);
            let mut transfer = 1f32;
            for &i_point in &idx2point[tile2idx[i_tile]..tile2idx[i_tile + 1]] {
                let splat = Splat::new(arrayref::array_ref![
                    point2splat,
                    i_point * NDOF_SPLAT,
                    NDOF_SPLAT
                ]);
                let gauss = Gauss::new(arrayref::array_ref![
                    point2gauss,
                    i_point * NDOF_GAUSS,
                    NDOF_GAUSS
                ]);
                if !splat.is_include_point(&pix_center) || splat.dist2(&pix_center) > cutoff.dist2 {
                    continue;
                }
                let alpha = gauss.opacity() * splat.weight(&pix_center);
                if alpha < cutoff.alpha {
                    continue;
                }
                let color = gauss.color();
                splats.push((i_point, alpha, color));
                transfer *= 1f32 - alpha;
                if transfer < cutoff.transfer {
                    break;
                }
            }
            splats
        };
        // how much of `j_splat` is seen through the splats in front of it
        let mut transfer = 1f32;
        let splat2transfer: Vec<f32> = splats
            .iter()
            .map(|&(_, alpha, _)| {
                let t = transfer;
                transfer *= 1f32 - alpha;
                t
            })
            .collect();
        // color composited from the splats behind `j_splat`
        let mut behind = [0f32; 3];
        for j_splat in (0..splats.len()).rev() {
            // compute derivative w.r.t parameters of j_splat
            let (j_point, alpha, color) = splats[j_splat];
            let transfer = splat2transfer[j_splat];
            for i in 0..3 {
                // color derivative
                dw_point2gauss[j_point * NDOF_GAUSS + 3 + i] += dw_rgb[i] * transfer * alpha;
            }
            // d(image)/d(alpha) = transfer * (color - behind)
            let dcdaj = transfer
                * del_geo_core::vec3::dot(&del_geo_core::vec3::sub(&color, &behind), dw_rgb);
            behind = std::array::from_fn(|i| color[i] * alpha + behind[i] * (1f32 - alpha));
            let splat = Splat::new(arrayref::array_ref![
                point2splat,
                j_point * NDOF_SPLAT,
                NDOF_SPLAT
            ]);
            let d = del_geo_core::vec2::sub(&pix_center, splat.pos_pix());
            // opacity derivative
            dw_point2gauss[j_point * NDOF_GAUSS + 6] += dcdaj * splat.weight(&pix_center);
            // log(alpha) = -0.5 * d^T * sigma_inv * d + const.
            let dw_logalpha = dcdaj * alpha;
            let dw_splat = &mut dw_point2splat[j_point * NDOF_SPLAT..(j_point + 1) * NDOF_SPLAT];
            let sigma_inv_d = del_geo_core::mat2_sym::mult_vec(splat.sigma_inv(), &d);
            dw_splat[0] += dw_logalpha * sigma_inv_d[0];
            dw_splat[1] += dw_logalpha * sigma_inv_d[1];
            dw_splat[2] += dw_logalpha * -0.5 * d[0] * d[0];
            dw_splat[3] -= dw_logalpha * d[0] * d[1];
            dw_splat[4] += dw_logalpha * -0.5 * d[1] * d[1];
        }
    }
}

/// gradient of the loss with respect to the input of [`project`]
///
/// The gradient is **added** to `dw_point2gauss`.
///
/// * `point2splat` - output of [`project`]
/// * `dw_point2splat` - output of [`rasterize_backward`] for this view only
/// * `dw_point2gauss` - same layout as the output of [`diff_point2gauss`].
///   Only the position (`0..3`), the scale (`7..10`), and the rotation (`10..13`) are written
pub fn project_backward(
    point2gauss: &[f32],
    point2splat: &[f32],
    mvp: &[f32; 16],
    img_shape: (usize, usize),
    dw_point2splat: &[f32],
    dw_point2gauss: &mut [f32],
) {
    assert_eq!(point2gauss.len() % NDOF_GAUSS, 0);
    let num_point = point2gauss.len() / NDOF_GAUSS;
    assert_eq!(point2splat.len(), num_point * NDOF_SPLAT);
    assert_eq!(dw_point2splat.len(), num_point * NDOF_SPLAT);
    assert_eq!(dw_point2gauss.len(), point2gauss.len());
    for (i_point, dw_gauss) in dw_point2gauss.chunks_mut(NDOF_GAUSS).enumerate() {
        let dw_splat = arrayref::array_ref![dw_point2splat, i_point * NDOF_SPLAT, NDOF_SPLAT];
        let (dw_pos_pix, dw_sigma2inv) =
            arrayref::array_refs![arrayref::array_ref![dw_splat, 0, 5], 2, 3];
        // the projection of the point that is not drawn may be infinite
        if dw_splat[..5].iter().all(|&v| v == 0.) {
            continue;
        }
        let gauss = Gauss::new(arrayref::array_ref![
            point2gauss,
            i_point * NDOF_GAUSS,
            NDOF_GAUSS
        ]);
        let splat = Splat::new(arrayref::array_ref![
            point2splat,
            i_point * NDOF_SPLAT,
            NDOF_SPLAT
        ]);
        let dw_pos = gauss.dw_pos(mvp, &img_shape, splat.sigma_inv(), dw_pos_pix, dw_sigma2inv);
        for i_dim in 0..3 {
            dw_gauss[i_dim] += dw_pos[i_dim];
        }
        // scale and rotation
        let d_sigma2inv = gauss.dw_sigma2inv(mvp, &img_shape);
        for i in 0..6 {
            dw_gauss[7 + i] += (0..3)
                .map(|k| dw_sigma2inv[k] * d_sigma2inv[k][i])
                .sum::<f32>();
        }
    }
}

pub trait Splat2 {
    fn ndc_z(&self) -> f32;
    fn aabb(&self) -> &[f32; 4];
    fn property(&self) -> (&[f32; 2], &[f32; 3], &[f32; 3], f32);
}

/// rasterize 2D Gaussian splats without any acceleration for debugging
pub fn rasterize_naive<S, Path>(
    pnt2splat2: &[S],
    img_shape: (usize, usize),
    path: Path,
) -> anyhow::Result<()>
where
    S: Splat2,
    Path: AsRef<std::path::Path>,
{
    let idx2pnt = {
        let num_pnt = pnt2splat2.len();
        let mut idx2pnt: Vec<usize> = (0..num_pnt).collect();
        idx2pnt.sort_by(|&i, &j| {
            let zi = pnt2splat2[i].ndc_z() + 1f32;
            let zj = pnt2splat2[j].ndc_z() + 1f32;
            zi.partial_cmp(&zj).unwrap()
        });
        // idx2pnt.iter().enumerate().for_each(|(idx, &i_pnt)| println!("{} {}", idx, pnt2gs2[i_pnt].ndc_z));
        idx2pnt
    };
    // visualize as Gaussian without tile acceleration
    let mut img_data = vec![0f32; img_shape.1 * img_shape.0 * 3];
    for (ih, iw) in itertools::iproduct!(0..img_shape.1, 0..img_shape.0) {
        let t = [iw as f32 + 0.5, ih as f32 + 0.5];
        let mut alpha_sum = 0f32;
        let mut alpha_occu = 1f32;
        // draw front to back
        for idx in (0..idx2pnt.len()).rev() {
            let i_pnt = idx2pnt[idx];
            let splat2 = &pnt2splat2[i_pnt];
            if splat2.ndc_z() <= -1f32 || splat2.ndc_z() >= 1f32 {
                continue;
            }
            if !del_geo_core::aabb2::is_include_point2(splat2.aabb(), &[t[0], t[1]]) {
                continue;
            }
            let (pos_pix, sig_inv, rgb, alpha) = splat2.property();
            let t0 = [t[0] - pos_pix[0], t[1] - pos_pix[1]];
            let e = del_geo_core::mat2_sym::mult_vec_from_both_sides(sig_inv, &t0, &t0);
            if e > crate::splat_gauss::DIST2_MAX {
                continue;
            }
            let e = (-0.5 * e).exp() * alpha;
            let e_out = alpha_occu * e;
            img_data[(ih * img_shape.0 + iw) * 3] += rgb[0] * e_out;
            img_data[(ih * img_shape.0 + iw) * 3 + 1] += rgb[1] * e_out;
            img_data[(ih * img_shape.0 + iw) * 3 + 2] += rgb[2] * e_out;
            alpha_occu *= 1f32 - e;
            alpha_sum += e_out;
            if alpha_sum > 0.999 {
                break;
            }
        }
    }
    del_canvas::write_png_from_float_image(path, img_shape, 3, &img_data)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const IMG_SHAPE: (usize, usize) = (TILE_SIZE * 3, TILE_SIZE * 2);

    /// perspective camera close to the Gaussians
    fn world2ndc() -> [f32; 16] {
        let asp = IMG_SHAPE.0 as f32 / IMG_SHAPE.1 as f32;
        let proj =
            del_geo_core::mat4_col_major::camera_perspective_blender(asp, 30f32, 0.1, 5.0, true);
        let modelview =
            del_geo_core::mat4_col_major::camera_external_blender(&[0., 0., 1.2], 5., 10., 0.);
        del_geo_core::mat4_col_major::mult_mat_col_major(&proj, &modelview)
    }

    /// three Gaussians overlapping each other
    #[rustfmt::skip]
    fn scene() -> Vec<f32> {
        let mut point2gauss = vec![
            // xyz, rgb, opacity, scale, quaternion
            0.05, 0.02, 0.1, 0.9, 0.2, 0.3, 0.7, 0.15, 0.08, 0.1, 0.1, 0.3, -0.2, 0.9,
            -0.1, 0.05, 0.0, 0.1, 0.8, 0.4, 0.9, 0.1, 0.2, 0.07, -0.3, 0.1, 0.4, 0.8,
            0.1, -0.1, -0.1, 0.3, 0.4, 0.9, 0.5, 0.12, 0.1, 0.2, 0.5, -0.2, 0.1, 0.7f32,
        ];
        for gauss in point2gauss.chunks_mut(NDOF_GAUSS) {
            let q = del_geo_core::quaternion::normalized(arrayref::array_ref![gauss, 10, 4]);
            gauss[10..14].copy_from_slice(&q);
        }
        point2gauss
    }

    /// the bounding box is large to avoid the discontinuity
    fn project(point2gauss: &[f32], mvp: &[f32; 16]) -> Vec<f32> {
        let mut point2splat = super::project(point2gauss, mvp, IMG_SHAPE);
        for splat in point2splat.chunks_mut(NDOF_SPLAT) {
            splat[5..9].copy_from_slice(&[-1000f32, -1000., 1000., 1000.]);
        }
        point2splat
    }

    /// check the gradient of all the parameters against the finite difference of `rasterize`
    #[test]
    fn gradient_matches_finite_difference() {
        // the default cutoff makes the image discontinuous, which the analytic gradient ignores
        let cutoff = Cutoff {
            alpha: 1.0e-7,
            transfer: 1.0e-6,
            dist2: f32::INFINITY,
        };
        let mvp = world2ndc();
        let point2gauss = scene();
        let point2splat = project(&point2gauss, &mvp);
        let (tile2idx, idx2point) = tile2point_front_to_back(&point2splat, IMG_SHAPE);
        // loss = sum(weight * image)
        let weight: Vec<f32> = (0..IMG_SHAPE.0 * IMG_SHAPE.1 * 3)
            .map(|i| (i as f32 * 0.037).sin() + (i as f32 * 0.0021).cos())
            .collect();
        let loss = |point2gauss: &[f32]| -> f64 {
            let point2splat = project(point2gauss, &mvp);
            let img = rasterize_with_cutoff(
                point2gauss,
                &point2splat,
                &tile2idx,
                &idx2point,
                IMG_SHAPE,
                TILE_SIZE,
                cutoff,
            );
            img.iter()
                .zip(&weight)
                .map(|(&a, &b)| a as f64 * b as f64)
                .sum()
        };
        let grad = diff_point2gauss_with_cutoff(
            &point2gauss,
            &point2splat,
            &tile2idx,
            &idx2point,
            IMG_SHAPE,
            TILE_SIZE,
            &mvp,
            &weight,
            cutoff,
        );
        for (i_point, i_dof) in itertools::iproduct!(0..3, 0..13) {
            let eps = 1.0e-3f32;
            let perturbed = |eps: f32| {
                let mut delta = [0f32; NDOF_GAUSS];
                delta[i_dof] = eps;
                let mut p = point2gauss.clone();
                update(
                    &mut p[i_point * NDOF_GAUSS..(i_point + 1) * NDOF_GAUSS],
                    &delta,
                );
                loss(&p)
            };
            let diff = (perturbed(eps) - perturbed(-eps)) / (2. * eps as f64);
            let ana = grad[i_point * NDOF_GAUSS + i_dof] as f64;
            assert!(
                (diff - ana).abs() < 1.0e-3 * diff.abs() + 0.02,
                "point {i_point} dof {i_dof}: {diff} vs {ana}"
            );
        }
    }

    /// check the gradient of the 2D Gaussians against the finite difference of `rasterize`
    #[test]
    fn rasterize_backward_matches_finite_difference() {
        let cutoff = Cutoff {
            alpha: 1.0e-7,
            transfer: 1.0e-6,
            dist2: f32::INFINITY,
        };
        let point2gauss = scene();
        let point2splat = project(&point2gauss, &world2ndc());
        let (tile2idx, idx2point) = tile2point_front_to_back(&point2splat, IMG_SHAPE);
        let weight: Vec<f32> = (0..IMG_SHAPE.0 * IMG_SHAPE.1 * 3)
            .map(|i| (i as f32 * 0.037).sin() + (i as f32 * 0.0021).cos())
            .collect();
        let loss = |point2splat: &[f32]| -> f64 {
            let img = rasterize_with_cutoff(
                &point2gauss,
                point2splat,
                &tile2idx,
                &idx2point,
                IMG_SHAPE,
                TILE_SIZE,
                cutoff,
            );
            img.iter()
                .zip(&weight)
                .map(|(&a, &b)| a as f64 * b as f64)
                .sum()
        };
        let mut dw_point2splat = vec![0f32; point2splat.len()];
        let mut dw_point2gauss = vec![0f32; point2gauss.len()];
        rasterize_backward_with_cutoff(
            &point2gauss,
            &point2splat,
            &tile2idx,
            &idx2point,
            IMG_SHAPE,
            TILE_SIZE,
            &weight,
            &mut dw_point2splat,
            &mut dw_point2gauss,
            cutoff,
        );
        for (i_point, i_dof) in itertools::iproduct!(0..3, 0..5) {
            let i = i_point * NDOF_SPLAT + i_dof;
            // the position is in pixels, while the inverse of the covariance is much smaller
            let eps = if i_dof < 2 { 1.0e-2f32 } else { 1.0e-5 };
            let perturbed = |eps: f32| {
                let mut p = point2splat.clone();
                p[i] += eps;
                (loss(&p), p[i] as f64)
            };
            let ((l1, x1), (l0, x0)) = (perturbed(eps), perturbed(-eps));
            let diff = (l1 - l0) / (x1 - x0);
            let ana = dw_point2splat[i] as f64;
            assert!(
                (diff - ana).abs() < 5.0e-3 * diff.abs() + 0.02,
                "point {i_point} dof {i_dof}: {diff} vs {ana}"
            );
        }
    }

    /// the gradients are added to the output, and the point without the gradient is skipped
    #[test]
    fn project_backward_adds_gradient() {
        let mvp = world2ndc();
        let point2gauss = scene();
        let mut point2splat = project(&point2gauss, &mvp);
        let mut dw_point2splat = vec![0f32; point2splat.len()];
        // the first point is not drawn and its projection is broken
        point2splat[..NDOF_SPLAT].fill(f32::NAN);
        for dw_splat in dw_point2splat.chunks_mut(NDOF_SPLAT).skip(1) {
            dw_splat[..5].copy_from_slice(&[0.3, -0.2, 5., -3., 4.]);
        }
        let run = |init: f32| {
            let mut dw_point2gauss = vec![init; point2gauss.len()];
            project_backward(
                &point2gauss,
                &point2splat,
                &mvp,
                IMG_SHAPE,
                &dw_point2splat,
                &mut dw_point2gauss,
            );
            dw_point2gauss
        };
        let (from_zero, from_one) = (run(0.), run(1.));
        assert!(from_zero[..NDOF_GAUSS].iter().all(|&v| v == 0.));
        assert!(from_zero[NDOF_GAUSS..].iter().any(|&v| v != 0.));
        for (a, b) in from_zero.iter().zip(&from_one) {
            assert!((a + 1. - b).abs() < 1.0e-5 * (1. + a.abs()), "{a} {b}");
        }
    }

    /// recover the Gaussians from an image by minimizing the squared difference with Adam
    #[test]
    fn optimization_reproduces_target_image() {
        let mvp = world2ndc();
        let render = |point2gauss: &[f32]| {
            let point2splat = project(point2gauss, &mvp);
            let (tile2idx, idx2point) = tile2point_front_to_back(&point2splat, IMG_SHAPE);
            let img = rasterize(
                point2gauss,
                &point2splat,
                &tile2idx,
                &idx2point,
                IMG_SHAPE,
                TILE_SIZE,
            );
            (img, point2splat, tile2idx, idx2point)
        };
        let target = render(&scene()).0;
        let mut point2gauss = scene();
        for (i, gauss) in point2gauss.chunks_mut(NDOF_GAUSS).enumerate() {
            let delta: [f32; NDOF_GAUSS] =
                std::array::from_fn(|j| 0.05 * ((i * NDOF_GAUSS + j) as f32 * 1.7).sin());
            update(gauss, &delta);
        }
        let num_dof = point2gauss.len();
        let (mut m, mut v) = (vec![0f32; num_dof], vec![0f32; num_dof]);
        let mut losses = vec![];
        for iter in 1..=300 {
            let (img, point2splat, tile2idx, idx2point) = render(&point2gauss);
            let residual: Vec<f32> = img.iter().zip(&target).map(|(a, b)| a - b).collect();
            losses.push(residual.iter().map(|r| 0.5 * r * r).sum::<f32>());
            let grad = diff_point2gauss(
                &point2gauss,
                &point2splat,
                &tile2idx,
                &idx2point,
                IMG_SHAPE,
                TILE_SIZE,
                &mvp,
                &residual,
            );
            let delta: Vec<f32> = (0..num_dof)
                .map(|i| {
                    m[i] = 0.9 * m[i] + 0.1 * grad[i];
                    v[i] = 0.99 * v[i] + 0.01 * grad[i] * grad[i];
                    let mhat = m[i] / (1. - 0.9f32.powi(iter));
                    let vhat = v[i] / (1. - 0.99f32.powi(iter));
                    -0.002 * mhat / (vhat.sqrt() + 1.0e-8)
                })
                .collect();
            for (gauss, delta) in point2gauss
                .chunks_mut(NDOF_GAUSS)
                .zip(delta.chunks(NDOF_GAUSS))
            {
                update(gauss, delta);
                gauss[6] = gauss[6].clamp(0.01, 0.99);
            }
        }
        let (first, last) = (losses[0], losses[losses.len() - 1]);
        println!("loss {first} -> {last}");
        assert!(last < first * 1.0e-2, "loss {first} -> {last}");
    }
}
