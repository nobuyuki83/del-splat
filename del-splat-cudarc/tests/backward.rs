//! check the gradient of the CUDA implementation
#![cfg(feature = "cuda")]

use del_cudarc::{cu::CUstream, CuVec, CuVecMut};
use del_splat_cpu::splat_gaussian2 as cpu;
use del_splat_cpu::splat_gaussian2::{NDOF_GAUSS, NDOF_SPLAT};
use del_splat_cudarc::{splat_gauss, tile_acceleration::Workspace};
use rand::{Rng, SeedableRng};

/// multiple of all the tile sizes in the tests, because the CPU code needs it
const IMG_SHAPE: (usize, usize) = (160, 160);
const IMG_SHAPE_U32: (u32, u32) = (IMG_SHAPE.0 as u32, IMG_SHAPE.1 as u32);

fn stream() -> CUstream {
    del_cudarc::init_cuda_and_make_context(0).unwrap();
    del_cudarc::create_stream_in_current_context().unwrap()
}

fn dev(v: &[f32]) -> CuVec<f32> {
    CuVec::from_slice(v).unwrap()
}

/// array of `n` values that can be written
fn dev_mut(n: usize, init: f32) -> CuVecMut<f32> {
    CuVecMut::from_slice(&vec![init; n]).unwrap()
}

/// take the columns of the array whose row has `ndof` values
fn columns(a: &[f32], ndof: usize, cols: std::ops::Range<usize>) -> Vec<f32> {
    a.chunks(ndof)
        .flat_map(|v| v[cols.clone()].to_vec())
        .collect()
}

fn world2ndc() -> [f32; 16] {
    use del_geo_core::mat4_col_major as mat4;
    let proj = mat4::camera_perspective_blender(1f32, 50f32, 0.1, 5.0, true);
    let modelview = mat4::camera_external_blender(&[0.1, -0.05, 2.0], 10f32, 20f32, 5f32);
    mat4::mult_mat_col_major(&proj, &modelview)
}

/// Gaussians in the box of [-0.8, 0.8]. See [`cpu::Gauss`] for the layout
fn random_gaussians(num: usize, scale: std::ops::Range<f32>) -> Vec<f32> {
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0);
    (0..num)
        .flat_map(|_| {
            let mut g = [0f32; NDOF_GAUSS];
            g[0..3].fill_with(|| rng.random_range(-0.8..0.8));
            g[3..6].fill_with(|| rng.random_range(0.0..1.0));
            g[6] = rng.random_range(0.05..0.95);
            g[7..10].fill_with(|| rng.random_range(scale.clone()));
            let q: [f32; 4] = std::array::from_fn(|_| rng.random_range(-1.0..1.0));
            g[10..14].copy_from_slice(&del_geo_core::quaternion::normalized(&q));
            g
        })
        .collect()
}

/// gradient with respect to the image. Some of the pixels do not have the gradient
fn dw_pix2rgb() -> Vec<f32> {
    (0..IMG_SHAPE.0 * IMG_SHAPE.1 * 3)
        .map(|i| {
            let i_pix = i / 3;
            let is_zero = i_pix % 7 == 0 || i_pix / IMG_SHAPE.0 < 20;
            let v = (i as f32 * 0.037).sin() + (i as f32 * 0.0021).cos();
            if is_zero {
                0.
            } else {
                v
            }
        })
        .collect()
}

/// gradient in the layout of [`cpu::diff_point2gauss`]. The gradient is added to `init`
fn backward(
    stream: CUstream,
    gauss: &[f32],
    splat: &[f32],
    mvp: &[f32; 16],
    dw_pix2rgb: &[f32],
    tile_size: u32,
    init: f32,
) -> Vec<f32> {
    let n = gauss.len() / NDOF_GAUSS;
    let xyndcz = dev(&splat
        .chunks(NDOF_SPLAT)
        .flat_map(|s| [s[0], s[1], s[9]])
        .collect::<Vec<_>>());
    let covinv = dev(&columns(splat, NDOF_SPLAT, 2..5));
    let aabb = dev(&columns(splat, NDOF_SPLAT, 5..9));
    let (tile2idx, idx2pnt) = splat_gauss::tile2idx_idx2pnt(
        stream,
        IMG_SHAPE_U32,
        tile_size,
        &xyndcz,
        &aabb,
        &mut Workspace::new(),
    )
    .unwrap();
    let (dw_xy, dw_covinv) = (dev_mut(n * 2, 0.), dev_mut(n * 3, 0.));
    let [dw_opacity, dw_rgb, dw_xyz, dw_scale, dw_rot] =
        [1, 3, 3, 3, 3].map(|k| dev_mut(n * k, init));
    splat_gauss::rasterize_with_tile_backward(
        stream,
        IMG_SHAPE_U32,
        &dev(dw_pix2rgb),
        &xyndcz,
        &covinv,
        &dev(&columns(gauss, NDOF_GAUSS, 6..7)),
        &dev(&columns(gauss, NDOF_GAUSS, 3..6)),
        tile_size,
        &tile2idx,
        &idx2pnt,
        &dw_xy,
        &dw_covinv,
        &dw_opacity,
        &dw_rgb,
    )
    .unwrap();
    splat_gauss::project_backward(
        stream,
        &dev(&columns(gauss, NDOF_GAUSS, 0..3)),
        &dev(&columns(gauss, NDOF_GAUSS, 7..10)),
        &dev(&columns(gauss, NDOF_GAUSS, 10..14)),
        &covinv,
        &dev(mvp),
        IMG_SHAPE_U32,
        &dw_xy,
        &dw_covinv,
        &dw_xyz,
        &dw_scale,
        &dw_rot,
    )
    .unwrap();
    let [xyz, rgb, opacity, scale, rot] =
        [&dw_xyz, &dw_rgb, &dw_opacity, &dw_scale, &dw_rot].map(|a| a.copy_to_host().unwrap());
    (0..n)
        .flat_map(|i| {
            let mut g = [0f32; NDOF_GAUSS];
            g[0..3].copy_from_slice(&xyz[i * 3..][..3]);
            g[3..6].copy_from_slice(&rgb[i * 3..][..3]);
            g[6] = opacity[i];
            g[7..10].copy_from_slice(&scale[i * 3..][..3]);
            g[10..13].copy_from_slice(&rot[i * 3..][..3]);
            g[..13].iter_mut().for_each(|v| *v -= init);
            g
        })
        .collect()
}

/// The difference for each kind of the parameters, relative to the root mean square of the gradient
fn assert_same_gradient(a: &[f32], b: &[f32], tol: f32, msg: &str) {
    assert_eq!(a.len(), b.len());
    for (name, cols) in [
        ("position", 0..3),
        ("color", 3..6),
        ("opacity", 6..7),
        ("scale", 7..10),
        ("rotation", 10..13),
    ] {
        let a = columns(a, NDOF_GAUSS, cols.clone());
        let b = columns(b, NDOF_GAUSS, cols);
        let rms = (b.iter().map(|v| v * v).sum::<f32>() / b.len() as f32).sqrt();
        assert!(rms > 0. && a.iter().all(|v| v.is_finite()), "{msg} {name}");
        let max = a
            .iter()
            .zip(&b)
            .map(|(a, b)| (a - b).abs() / (rms + b.abs()));
        let max = max.fold(0f32, f32::max);
        println!("{msg} {name}: rms {rms:.3e}, max relative difference {max:.2e}");
        assert!(max < tol, "{msg} {name}: {max}");
    }
}

/// The same gradient as the CPU for many Gaussians. There are more splats than the threads in a tile
#[test]
fn gradient_matches_cpu() {
    let stream = stream();
    let mvp = world2ndc();
    let mut gauss = random_gaussians(8000, 0.01..0.05);
    // almost transparent, so that many splats are drawn for a pixel
    gauss.chunks_mut(NDOF_GAUSS).for_each(|g| g[6] *= 0.1);
    // a few opaque Gaussians
    gauss.chunks_mut(NDOF_GAUSS * 40).for_each(|g| g[6] = 1.);
    let mut splat = cpu::project(&gauss, &mvp, IMG_SHAPE);
    // the alpha is exactly one at the center of a pixel
    for s in splat.chunks_mut(NDOF_SPLAT * 40) {
        for i in 0..2 {
            let shift = s[i].floor() + 0.5 - s[i];
            [i, i + 5, i + 7].iter().for_each(|&j| s[j] += shift);
        }
    }
    let dw_pix2rgb = dw_pix2rgb();
    let (tile2idx, idx2pnt) = cpu::tile2point_front_to_back(&splat, IMG_SHAPE);
    let num_max = tile2idx.windows(2).map(|w| w[1] - w[0]).max().unwrap();
    assert!(num_max > 256, "{num_max}");
    let expected = cpu::diff_point2gauss_with_cutoff(
        &gauss,
        &splat,
        &tile2idx,
        &idx2pnt,
        IMG_SHAPE,
        cpu::TILE_SIZE,
        &mvp,
        &dw_pix2rgb,
        // same as the condition to finish the pixel on GPU
        cpu::Cutoff {
            alpha: 0.,
            transfer: 1.0e-3,
            dist2: del_splat_cpu::splat_gauss::DIST2_MAX,
        },
    );
    // a block has 25 and 100 threads for the size of 5 and 10. The last warp is not full
    for tile_size in [5, 8, 10, 16, 32] {
        let grad = backward(stream, &gauss, &splat, &mvp, &dw_pix2rgb, tile_size, 0.);
        assert_same_gradient(&grad, &expected, 5.0e-3, &format!("tile {tile_size}"));
    }
    // the gradient is added
    let grad = backward(stream, &gauss, &splat, &mvp, &dw_pix2rgb, 16, 1.);
    assert_same_gradient(&grad, &expected, 5.0e-3, "added");
}

/// projection and rasterization on GPU
fn render(stream: CUstream, gauss: &[f32], mvp: &[f32; 16]) -> (Vec<f32>, Vec<f32>) {
    let n = gauss.len() / NDOF_GAUSS;
    let [xyndcz, covinv, aabb] = [3, 3, 4].map(|k| CuVecMut::<f32>::with_capacity(n * k).unwrap());
    splat_gauss::project(
        stream,
        &dev(&columns(gauss, NDOF_GAUSS, 0..3)),
        &dev(&columns(gauss, NDOF_GAUSS, 7..10)),
        &dev(&columns(gauss, NDOF_GAUSS, 10..14)),
        &xyndcz,
        &covinv,
        &aabb,
        &dev(mvp),
        IMG_SHAPE_U32,
    )
    .unwrap();
    let (tile2idx, idx2pnt) = splat_gauss::tile2idx_idx2pnt(
        stream,
        IMG_SHAPE_U32,
        16,
        &xyndcz,
        &aabb,
        &mut Workspace::new(),
    )
    .unwrap();
    let pix2rgb = dev_mut(IMG_SHAPE.0 * IMG_SHAPE.1 * 3, 0.);
    splat_gauss::rasterize_with_tile(
        stream,
        IMG_SHAPE_U32,
        &pix2rgb,
        &xyndcz,
        &covinv,
        &dev(&columns(gauss, NDOF_GAUSS, 6..7)),
        &dev(&columns(gauss, NDOF_GAUSS, 3..6)),
        16,
        &tile2idx,
        &idx2pnt,
    )
    .unwrap();
    let [xyndcz, covinv, aabb] = [xyndcz, covinv, aabb].map(|a| a.copy_to_host().unwrap());
    let splat = (0..n)
        .flat_map(|i| {
            let mut s = [0f32; NDOF_SPLAT];
            s[0..2].copy_from_slice(&xyndcz[i * 3..][..2]);
            s[2..5].copy_from_slice(&covinv[i * 3..][..3]);
            s[5..9].copy_from_slice(&aabb[i * 4..][..4]);
            s[9] = xyndcz[i * 3 + 2];
            s
        })
        .collect();
    (pix2rgb.copy_to_host().unwrap(), splat)
}

/// the gradient of all the parameters against the finite difference of the image rendered on GPU
#[test]
fn gradient_matches_finite_difference() {
    let stream = stream();
    let mvp = world2ndc();
    // The Gaussians are so large that all the pixels are inside the ellipse of three standard deviations.
    // This avoids the discontinuity at the boundary. They are not opaque to avoid the discontinuity
    // where the pixel is finished
    let mut gauss = random_gaussians(4, 0.5..0.8);
    for g in gauss.chunks_mut(NDOF_GAUSS) {
        g[0..3].iter_mut().for_each(|x| *x *= 0.3);
        g[6] = g[6].min(0.7);
    }
    let weight = dw_pix2rgb();
    let loss = |gauss: &[f32]| -> f64 {
        let img = render(stream, gauss, &mvp).0;
        img.iter()
            .zip(&weight)
            .map(|(&a, &b)| a as f64 * b as f64)
            .sum()
    };
    let splat = render(stream, &gauss, &mvp).1;
    for s in splat.chunks(NDOF_SPLAT) {
        for (x, y) in [(0., 0.), (160., 0.), (0., 160.), (160., 160.)] {
            let (x, y) = (x - s[0], y - s[1]);
            let dist2 = s[2] * x * x + 2. * s[3] * x * y + s[4] * y * y;
            assert!(dist2 < 8., "{dist2}");
        }
    }
    let grad = backward(stream, &gauss, &splat, &mvp, &weight, 16, 0.);
    let diff: Vec<f32> = (0..gauss.len())
        .map(|i| {
            if i % NDOF_GAUSS == 13 {
                return 0.;
            }
            let perturbed = |eps: f32| {
                let mut delta = [0f32; NDOF_GAUSS];
                delta[i % NDOF_GAUSS] = eps;
                let mut p = gauss.clone();
                let g = &mut p[i / NDOF_GAUSS * NDOF_GAUSS..][..NDOF_GAUSS];
                cpu::update(g, &delta);
                loss(&p)
            };
            let eps = 2.0e-3f32;
            ((perturbed(eps) - perturbed(-eps)) / (2. * eps as f64)) as f32
        })
        .collect();
    assert_same_gradient(&grad, &diff, 1.0e-2, "finite difference");
}

/// the points that are not on the image do not have the gradient, even if the projection is infinite
#[test]
fn gradient_of_invisible_points() {
    let stream = stream();
    // the camera is among the points
    let mvp = {
        use del_geo_core::mat4_col_major as mat4;
        let proj = mat4::camera_perspective_blender(1f32, 50f32, 0.1, 5.0, true);
        let modelview = mat4::camera_external_blender(&[0., 0., 0.], 0f32, 0f32, 0f32);
        mat4::mult_mat_col_major(&proj, &modelview)
    };
    let mut gauss = random_gaussians(1000, 0.01..0.05);
    gauss[0..3].fill(0.); // exactly at the camera
    let splat = render(stream, &gauss, &mvp).1;
    let grad = backward(stream, &gauss, &splat, &mvp, &dw_pix2rgb(), 16, 0.);
    assert!(grad.iter().all(|v| v.is_finite()));
    let is_empty = |i: usize| splat[i * NDOF_SPLAT + 5] > splat[i * NDOF_SPLAT + 7];
    let num_empty = (0..1000).filter(|&i| is_empty(i)).count();
    assert!(is_empty(0) && num_empty > 300, "{num_empty}");
    for (i, g) in grad.chunks(NDOF_GAUSS).enumerate() {
        assert!(!is_empty(i) || g.iter().all(|&v| v == 0.), "{i}: {g:?}");
    }
    assert!(grad.iter().any(|&v| v != 0.));
}

/// nothing happens if there is no splat on the image
#[test]
fn gradient_without_splat() {
    let stream = stream();
    let gauss = random_gaussians(1, 0.01..0.05);
    let splat = [-50., -50., 1., 0., 1., -60., -60., -40., -40., 0.];
    let grad = backward(stream, &gauss, &splat, &world2ndc(), &dw_pix2rgb(), 16, 0.);
    assert!(grad.iter().all(|&v| v == 0.));
}
