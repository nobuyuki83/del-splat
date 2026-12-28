//! compare the CPU implementation against independent reference computations

use rand::{Rng, SeedableRng};

const IMG_SHAPE: (usize, usize) = (201, 121); // not multiple of the tile size

fn perspective_world2ndc() -> [f32; 16] {
    let proj = del_geo_core::mat4_col_major::camera_perspective_blender(
        IMG_SHAPE.0 as f32 / IMG_SHAPE.1 as f32,
        50f32,
        0.1,
        5.0,
        true,
    );
    let modelview = del_geo_core::mat4_col_major::camera_external_blender(
        &[0.1f32, -0.05, 2.0],
        10f32,
        20f32,
        5f32,
    );
    del_geo_core::mat4_col_major::mult_mat_col_major(&proj, &modelview)
}

/// reference projection to `(pix_x, pix_y, ndc_z)` in f64
fn project_ref(m: &[f32; 16], p: &[f64; 3]) -> [f64; 3] {
    let row = |i: usize| {
        m[i] as f64 * p[0] + m[i + 4] as f64 * p[1] + m[i + 8] as f64 * p[2] + m[i + 12] as f64
    };
    let w = row(3);
    [
        (row(0) / w + 1.0) * 0.5 * IMG_SHAPE.0 as f64,
        (1.0 - row(1) / w) * 0.5 * IMG_SHAPE.1 as f64,
        row(2) / w,
    ]
}

fn rotate_ref(q: &[f64; 4], v: &[f64; 3]) -> [f64; 3] {
    // v + 2 * u x (u x v + w * v), where q = (u, w)
    let cross = |a: &[f64; 3], b: &[f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let u = [q[0], q[1], q[2]];
    let c = cross(&u, v);
    let d = cross(&u, &std::array::from_fn(|i| c[i] + q[3] * v[i]));
    std::array::from_fn(|i| v[i] + 2.0 * d[i])
}

fn assert_close(a: f64, b: f64, tol: f64, msg: &str) {
    assert!((a - b).abs() <= tol, "{msg}: {a} vs {b} (tol {tol})");
}

#[test]
fn circle_projection_matches_hand_computation() {
    #[rustfmt::skip]
    let world2ndc = [
        2., 0., 0., 0.,
        0., 2., 0., 0.,
        0., 0., 0.5, 0.,
        0., 0., 0., 1f32];
    let (mut xyndcz, mut rad) = ([0f32; 3], [0f32; 1]);
    del_splat_cpu::splat_circle::project(
        &[0.25, -0.1, 0.3],
        0.1,
        &world2ndc,
        (200, 100),
        &mut xyndcz,
        &mut rad,
    );
    // ndc = (0.5, -0.2, 0.15), and y is flipped in the image
    for (a, b) in xyndcz.iter().zip([150., 60., 0.15]) {
        assert_close(*a as f64, b, 1.0e-4, "position");
    }
    // average of 0.1*2*100 (x) and 0.1*2*50 (y)
    assert_close(rad[0] as f64, 15.0, 1.0e-4, "radius");
}

#[test]
fn gauss_projection_matches_finite_difference() {
    let world2ndc = perspective_world2ndc();
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0);
    let num_pnt = 200;
    let xyz: Vec<f32> = (0..num_pnt * 3)
        .map(|_| rng.random_range(-0.3..0.3))
        .collect();
    let scale: Vec<f32> = (0..num_pnt * 3)
        .map(|_| rng.random_range(0.02..0.1))
        .collect();
    let quat: Vec<f32> = (0..num_pnt)
        .flat_map(|_| {
            let q: [f32; 4] = std::array::from_fn(|_| rng.random_range(-1.0..1.0));
            let l = q.iter().map(|v| v * v).sum::<f32>().sqrt();
            q.map(|v| v / l)
        })
        .collect();
    let mut xyndcz = vec![0f32; num_pnt * 3];
    let mut covinv = vec![0f32; num_pnt * 3];
    let mut aabb = vec![0f32; num_pnt * 4];
    del_splat_cpu::splat_gauss::project(
        &xyz,
        &quat,
        &scale,
        IMG_SHAPE,
        &world2ndc,
        &mut xyndcz,
        &mut covinv,
        &mut aabb,
    );
    for i in 0..num_pnt {
        let p: [f64; 3] = std::array::from_fn(|k| xyz[i * 3 + k] as f64);
        let q: [f64; 4] = std::array::from_fn(|k| quat[i * 4 + k] as f64);
        let r = project_ref(&world2ndc, &p);
        for k in 0..3 {
            assert_close(xyndcz[i * 3 + k] as f64, r[k], 1.0e-3, "position");
        }
        // covariance is the sum of outer products of the projected principal axes
        let mut cov = [0f64; 3];
        for k in 0..3 {
            let mut axis = [0f64; 3];
            axis[k] = scale[i * 3 + k] as f64;
            let axis = rotate_ref(&q, &axis);
            let eps = 1.0e-4;
            let r1 = project_ref(&world2ndc, &std::array::from_fn(|j| p[j] + eps * axis[j]));
            let r0 = project_ref(&world2ndc, &std::array::from_fn(|j| p[j] - eps * axis[j]));
            let d = [(r1[0] - r0[0]) / (2. * eps), (r1[1] - r0[1]) / (2. * eps)];
            cov[0] += d[0] * d[0];
            cov[1] += d[0] * d[1];
            cov[2] += d[1] * d[1];
        }
        // covinv * cov should be identity
        let ci: [f64; 3] = std::array::from_fn(|k| covinv[i * 3 + k] as f64);
        assert_close(ci[0] * cov[0] + ci[1] * cov[1], 1.0, 1.0e-2, "identity 00");
        assert_close(ci[1] * cov[1] + ci[2] * cov[2], 1.0, 1.0e-2, "identity 11");
        // three-sigma bounding box
        let (hx, hy) = (3.0 * cov[0].sqrt(), 3.0 * cov[2].sqrt());
        let expected = [r[0] - hx, r[1] - hy, r[0] + hx, r[1] + hy];
        for k in 0..4 {
            assert_close(
                aabb[i * 4 + k] as f64,
                expected[k],
                1.0e-2 * hx.max(hy),
                "aabb",
            );
        }
    }
}

#[test]
fn point_rendering_occludes_and_clips() {
    #[rustfmt::skip]
    let xyndcz = [
        1.5, 2.5, 0.5f32, // near: visible
        1.2, 2.2, -0.5,   // far: hidden
        3.5, 0.5, 1.5,    // outside of the depth range
        3.5, 0.5, -1.5,
        -0.5, 1.5, 0.0,   // outside of the image: left, right, top, bottom
        4.0, 1.5, 0.0,
        2.5, -0.5, 0.0,
        2.5, 3.0, 0.0,
    ];
    let mut rgb = vec![1f32; 8 * 3];
    rgb[0..3].copy_from_slice(&[0.2, 0.4, 0.6]);
    let mut img = [[0f32; 4]; 4 * 3];
    del_splat_cpu::splat_point::rasterize(&xyndcz, &rgb, 4, &mut img);
    let mut expected = [[0f32; 4]; 4 * 3];
    expected[2 * 4 + 1] = [0.2, 0.4, 0.6, 1.0];
    assert_eq!(img, expected);
}

#[test]
fn tiles_list_overlapping_points_in_depth_order() {
    const TILE_SIZE: usize = 16;
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(1);
    let num_pnt = 500;
    let mut xyndcz = vec![];
    let mut rad = vec![];
    for _ in 0..num_pnt {
        // some points are outside of the image
        xyndcz.push(rng.random_range(-30.0..IMG_SHAPE.0 as f32 + 30.0));
        xyndcz.push(rng.random_range(-30.0..IMG_SHAPE.1 as f32 + 30.0));
        xyndcz.push(rng.random_range(-0.9..0.9f32));
        rad.push(rng.random_range(0.5..25.0f32));
    }
    let (tile2idx, idx2pnt) = del_splat_cpu::tile_acceleration::tile2pnt_circle::<usize>(
        &xyndcz, &rad, IMG_SHAPE, TILE_SIZE,
    );
    let (nw, nh) = (
        IMG_SHAPE.0.div_ceil(TILE_SIZE),
        IMG_SHAPE.1.div_ceil(TILE_SIZE),
    );
    assert_eq!(tile2idx.len(), nw * nh + 1);
    assert_eq!(tile2idx[nw * nh], idx2pnt.len());
    for (ih, iw) in itertools::iproduct!(0..nh, 0..nw) {
        let i_tile = ih * nw + iw;
        let ts = TILE_SIZE as f32;
        let (x0, y0) = (iw as f32 * ts, ih as f32 * ts);
        let mut expected: Vec<usize> = (0..num_pnt)
            .filter(|&i| {
                let (x, y, r) = (xyndcz[i * 3], xyndcz[i * 3 + 1], rad[i]);
                x + r >= x0 && x - r < x0 + ts && y + r >= y0 && y - r < y0 + ts
            })
            .collect();
        expected.sort_by(|&i, &j| xyndcz[i * 3 + 2].total_cmp(&xyndcz[j * 3 + 2]));
        assert_eq!(
            &idx2pnt[tile2idx[i_tile]..tile2idx[i_tile + 1]],
            &expected[..]
        );
    }
}

#[test]
fn gauss_rendering_composites_front_to_back() {
    // two isotropic Gaussians (sigma=2) whose centers are on the center of the pixel (10, 8)
    let img_shape = (21, 17);
    let xyndcz = [10.5, 8.5, -0.5, 10.5, 8.5, 0.5f32]; // the second is in front
    let covinv = [0.25, 0., 0.25, 0.25, 0., 0.25f32];
    let aabb = [4.5, 2.5, 16.5, 14.5, 4.5, 2.5, 16.5, 14.5f32];
    let opacity = [0.8, 0.5f32];
    let rgb = [1., 0., 0., 0., 1., 0f32];
    let mut img = vec![[0f32; 3]; img_shape.0 * img_shape.1];
    del_splat_cpu::splat_gauss::rasterize(
        &xyndcz,
        &covinv,
        &aabb,
        &opacity,
        &rgb,
        img_shape.0,
        &mut img,
    );
    for (ih, iw) in itertools::iproduct!(0..img_shape.1, 0..img_shape.0) {
        let (dx, dy) = (iw as f64 - 10., ih as f64 - 8.);
        // inside the circle of three standard deviations, not the bounding box
        let inside = dx * dx + dy * dy <= 36.;
        let g = if inside {
            (-(dx * dx + dy * dy) / 8.).exp()
        } else {
            0.
        };
        let expected = [(1. - 0.5 * g) * 0.8 * g, 0.5 * g, 0.];
        for k in 0..3 {
            let v = img[ih * img_shape.0 + iw][k] as f64;
            assert_close(v, expected[k], 1.0e-6, "pixel");
        }
    }
}

#[test]
fn ply_files_are_loaded() {
    let asset = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../asset");
    let (xyz, rgb) = del_splat_cpu::io_ply::read_xyzrgb(asset.join("juice_box.ply")).unwrap();
    assert!(!xyz.is_empty() && xyz.len() % 3 == 0 && xyz.len() == rgb.len());
    assert!(xyz.iter().all(|v| v.is_finite()));
    assert!(rgb.iter().all(|v| (0.0..=1.0).contains(v)));

    let (xyz, rgb, sh, opacity, scale, quat) =
        del_splat_cpu::io_ply::read_3d_gauss_splat(asset.join("dog.ply")).unwrap();
    let n = xyz.len() / 3;
    assert!(n > 0);
    assert_eq!((rgb.len(), opacity.len()), (n * 3, n));
    assert_eq!((scale.len(), quat.len()), (n * 3, n * 4));
    // the DC coefficients of this file were made from the color in the range of [0, 1]
    assert!(rgb.iter().all(|v| (-1.0e-5..=1.0 + 1.0e-5).contains(v)));
    assert_eq!(sh.len(), n * 45);
    assert!(opacity.iter().all(|v| (0.0..=1.0).contains(v)));
    assert!(scale.iter().all(|&v| v > 0.0));
    for q in quat.chunks(4) {
        assert_close(
            q.iter().map(|v| (v * v) as f64).sum(),
            1.0,
            1.0e-4,
            "quaternion norm",
        );
    }
}

/// formula in the original 3D Gaussian Splatting (excluding degree 0)
fn sh_basis_ref([x, y, z]: [f64; 3]) -> [f64; 15] {
    [
        -0.4886025119029199 * y,
        0.4886025119029199 * z,
        -0.4886025119029199 * x,
        1.0925484305920792 * x * y,
        -1.0925484305920792 * y * z,
        0.31539156525252005 * (2. * z * z - x * x - y * y),
        -1.0925484305920792 * x * z,
        0.5462742152960396 * (x * x - y * y),
        -0.5900435899266435 * y * (3. * x * x - y * y),
        2.890611442640554 * x * y * z,
        -0.4570457994644658 * y * (4. * z * z - x * x - y * y),
        0.3731763325901154 * z * (2. * z * z - 3. * x * x - 3. * y * y),
        -0.4570457994644658 * x * (4. * z * z - x * x - y * y),
        1.445305721320277 * z * (x * x - y * y),
        -0.5900435899266435 * x * (x * x - 3. * y * y),
    ]
}

#[test]
fn sh_basis_is_orthonormal() {
    // midpoint rule in z = cos(theta) and phi
    let (nz, nphi) = (400, 16);
    let weight = 4. * std::f64::consts::PI / (nz * nphi) as f64;
    let mut gram = [[0f64; 16]; 16];
    for (iz, iphi) in itertools::iproduct!(0..nz, 0..nphi) {
        let z = (iz as f64 + 0.5) / nz as f64 * 2. - 1.;
        let phi = iphi as f64 / nphi as f64 * 2. * std::f64::consts::PI;
        let r = (1. - z * z).sqrt();
        let dir = [r * phi.cos(), r * phi.sin(), z].map(|v| v as f32);
        let b = del_splat_cpu::pnt2sh::basis(&dir, 3);
        for (i, j) in itertools::iproduct!(0..16, 0..16) {
            gram[i][j] += b[i] as f64 * b[j] as f64 * weight;
        }
    }
    for (i, j) in itertools::iproduct!(0..16, 0..16) {
        let expected = if i == j { 1. } else { 0. };
        assert_close(gram[i][j], expected, 1.0e-3, &format!("gram {i} {j}"));
    }
}

#[test]
fn sh_color_matches_original_formula() {
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(2);
    let num_pnt = 100;
    let mut random = |n: usize, lo: f32, hi: f32| -> Vec<f32> {
        (0..n).map(|_| rng.random_range(lo..hi)).collect()
    };
    let xyz = random(num_pnt * 3, -1., 1.);
    let rgbdc = random(num_pnt * 3, 0., 1.);
    let sh = random(num_pnt * 45, -0.5, 0.5); // large enough to cause negative color
    let cam_pos = [0.2f32, -0.3, 1.5];
    let mut num_clamped = 0;
    for degree in 0..=3 {
        let mut rgb = vec![0f32; num_pnt * 3];
        del_splat_cpu::pnt2sh::to_rgb(&xyz, &rgbdc, &sh, degree, &cam_pos, &mut rgb);
        for i in 0..num_pnt {
            let d: [f64; 3] = std::array::from_fn(|k| (xyz[i * 3 + k] - cam_pos[k]) as f64);
            let len = d.iter().map(|v| v * v).sum::<f64>().sqrt();
            let basis = sh_basis_ref(d.map(|v| v / len));
            for c in 0..3 {
                let mut v = rgbdc[i * 3 + c] as f64;
                for k in 0..(degree + 1) * (degree + 1) - 1 {
                    v += basis[k] * sh[i * 45 + c * 15 + k] as f64; // RRR..GGG..BBB..
                }
                num_clamped += (v < 0.) as usize;
                assert_close(rgb[i * 3 + c] as f64, v.max(0.), 1.0e-5, "rgb");
            }
        }
    }
    assert!(num_clamped > 0);
}

/// the images rasterized with and without the tiles should be the same
#[test]
fn rasterization_with_tile_matches_without_tile() {
    const TILE_SIZE: usize = 16;
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(3);
    let num_pnt = 1000;
    let (mut xyndcz, mut rad, mut covinv, mut aabb) = (vec![], vec![], vec![], vec![]);
    for _ in 0..num_pnt {
        let x = rng.random_range(-20.0..IMG_SHAPE.0 as f32 + 20.0);
        let y = rng.random_range(-20.0..IMG_SHAPE.1 as f32 + 20.0);
        xyndcz.extend([x, y, rng.random_range(-1.2..1.2f32)]); // some are clipped
        rad.push(rng.random_range(0.5..10.0f32));
        let ci = [
            rng.random_range(0.1..1.0f32),
            rng.random_range(-0.05..0.05),
            rng.random_range(0.1..1.0),
        ];
        let b = del_geo_core::aabb2::scale(&del_geo_core::mat2_sym::aabb2(&ci), 3.0);
        aabb.extend(del_geo_core::aabb2::translate(&b, &[x, y]));
        covinv.extend(ci);
    }
    let opacity: Vec<f32> = (0..num_pnt).map(|_| rng.random_range(0.1..1.0)).collect();
    let rgb: Vec<f32> = (0..num_pnt * 3)
        .map(|_| rng.random_range(0.1..1.0))
        .collect();
    let black = vec![[0f32; 3]; IMG_SHAPE.0 * IMG_SHAPE.1];
    let w = IMG_SHAPE.0;
    {
        let (mut img0, mut img1) = (black.clone(), black.clone());
        del_splat_cpu::splat_gauss::rasterize(
            &xyndcz, &covinv, &aabb, &opacity, &rgb, w, &mut img0,
        );
        let (tile2idx, idx2pnt) = del_splat_cpu::tile_acceleration::tile2pnt_gauss::<usize>(
            &xyndcz, &aabb, IMG_SHAPE, TILE_SIZE,
        );
        del_splat_cpu::splat_gauss::rasterize_with_tile(
            &xyndcz, &covinv, &aabb, &opacity, &rgb, TILE_SIZE, &tile2idx, &idx2pnt, w, &mut img1,
        );
        assert!(img0 != black);
        assert!(img0 == img1);
    }
    {
        let (mut img0, mut img1) = (black.clone(), black.clone());
        del_splat_cpu::splat_circle::rasterize(&xyndcz, &rad, &rgb, w, &mut img0);
        let (tile2idx, idx2pnt) = del_splat_cpu::tile_acceleration::tile2pnt_circle::<usize>(
            &xyndcz, &rad, IMG_SHAPE, TILE_SIZE,
        );
        del_splat_cpu::splat_circle::rasterize_with_tile(
            &xyndcz, &rad, &rgb, TILE_SIZE, &tile2idx, &idx2pnt, w, &mut img1,
        );
        assert!(img0 != black);
        // a pixel exactly on the circle boundary may differ by the rounding error
        let num_diff = img0.iter().zip(&img1).filter(|(a, b)| a != b).count();
        assert!(num_diff <= 2, "{num_diff} pixels are different");
    }
}

#[test]
fn point_and_circle_have_the_same_center() {
    let xyz = [0.1f32, -0.2, 0.3, -0.3, 0.2, -0.1];
    let (mut a, mut b, mut rad) = ([0f32; 6], [0f32; 6], [0f32; 2]);
    let m = perspective_world2ndc();
    del_splat_cpu::splat_point::project(&xyz, &m, IMG_SHAPE, &mut a);
    del_splat_cpu::splat_circle::project(&xyz, 0.01, &m, IMG_SHAPE, &mut b, &mut rad);
    assert_eq!(a, b);
}
