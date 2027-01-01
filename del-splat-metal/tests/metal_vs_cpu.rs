#![cfg(target_os = "macos")]

//! check that the Metal implementation gives the same result as the CPU implementation

use del_splat_metal::{
    pnt2sh, scan, sort, splat_gauss, tile_acceleration::Workspace, MtlVec, MtlVecMut, Stream,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

const IMG_SHAPE: (usize, usize) = (201, 121); // not multiple of the tile size
const IMG_SHAPE_U32: (u32, u32) = (IMG_SHAPE.0 as u32, IMG_SHAPE.1 as u32);
const NUM_PNT: usize = 3000;

struct Scene {
    world2ndc: [f32; 16],
    xyz: Vec<f32>,
    rgb: Vec<f32>,
    quat: Vec<f32>,
    scale: Vec<f32>,
    opacity: Vec<f32>,
}

/// random points in the box of [-0.8, 0.8], some of which are outside of the image
fn scene(cam_pos: [f32; 3], opacity: std::ops::Range<f32>) -> Scene {
    let proj = del_geo_core::mat4_col_major::camera_perspective_blender(
        IMG_SHAPE.0 as f32 / IMG_SHAPE.1 as f32,
        50f32,
        0.1,
        5.0,
        true,
    );
    let modelview =
        del_geo_core::mat4_col_major::camera_external_blender(&cam_pos, 10f32, 20f32, 5f32);
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    let mut random = |n: usize, lo: f32, hi: f32| -> Vec<f32> {
        (0..n).map(|_| rng.random_range(lo..hi)).collect()
    };
    let mut quat = random(NUM_PNT * 4, -1., 1.);
    for q in quat.chunks_mut(4) {
        let l = q.iter().map(|v| v * v).sum::<f32>().sqrt();
        q.iter_mut().for_each(|v| *v /= l);
    }
    Scene {
        world2ndc: del_geo_core::mat4_col_major::mult_mat_col_major(&proj, &modelview),
        xyz: random(NUM_PNT * 3, -0.8, 0.8),
        rgb: random(NUM_PNT * 3, 0., 1.),
        quat,
        scale: random(NUM_PNT * 3, 0.005, 0.03),
        opacity: random(NUM_PNT, opacity.start, opacity.end),
    }
}

fn assert_close(a: &[f32], b: &[f32], rel: f32, abs: f32, msg: &str) {
    assert_eq!(a.len(), b.len());
    for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
        assert!(
            (a - b).abs() <= abs + rel * b.abs(),
            "{msg}[{i}]: {a} vs {b}"
        );
    }
}

/// (xyndcz, covinv, aabb)
fn project_cpu(s: &Scene) -> [Vec<f32>; 3] {
    let n = s.opacity.len();
    let [mut xyndcz, mut covinv, mut aabb] = [3, 3, 4].map(|k| vec![0f32; n * k]);
    del_splat_cpu::splat_gauss::project(
        &s.xyz,
        &s.quat,
        &s.scale,
        IMG_SHAPE,
        &s.world2ndc,
        &mut xyndcz,
        &mut covinv,
        &mut aabb,
    );
    [xyndcz, covinv, aabb]
}

fn project_metal(stream: &mut Stream, s: &Scene) -> [MtlVecMut<f32>; 3] {
    let n = s.opacity.len();
    let out = [3, 3, 4].map(|k| MtlVecMut::<f32>::zeros(stream, n * k).unwrap());
    let [xyz, scale, quat] =
        [&s.xyz, &s.scale, &s.quat].map(|v| MtlVec::from_slice(stream, v).unwrap());
    splat_gauss::project(
        stream,
        &xyz,
        &scale,
        &quat,
        &out[0],
        &out[1],
        &out[2],
        &s.world2ndc,
        IMG_SHAPE_U32,
    )
    .unwrap();
    out
}

/// compare the projection, the tile list and the image with the CPU. Returns the bounding boxes
fn check_gauss(s: &Scene) -> Vec<f32> {
    let stream = &mut Stream::new().unwrap();
    let [xyndcz_dev, covinv_dev, aabb_dev] = project_metal(stream, s);
    let xyndcz = xyndcz_dev.copy_to_host(stream).unwrap();
    let covinv = covinv_dev.copy_to_host(stream).unwrap();
    let aabb = aabb_dev.copy_to_host(stream).unwrap();
    let [xyndcz_cpu, covinv_cpu, aabb_cpu] = project_cpu(s);
    assert_close(&xyndcz, &xyndcz_cpu, 1.0e-4, 1.0e-3, "xyndcz");
    assert_close(&covinv, &covinv_cpu, 1.0e-2, 1.0e-3, "covinv");
    assert_close(&aabb, &aabb_cpu, 1.0e-3, 1.0e-2, "aabb");
    // rasterization without the tile
    let num_pix = IMG_SHAPE.0 * IMG_SHAPE.1;
    let mut expected = vec![[0.25f32; 3]; num_pix];
    del_splat_cpu::splat_gauss::rasterize(
        &xyndcz,
        &covinv,
        &aabb,
        &s.opacity,
        &s.rgb,
        IMG_SHAPE.0,
        &mut expected,
    );
    let expected = expected.concat();
    assert!(expected.iter().any(|&v| v > 0.35));
    let opacity = MtlVec::from_slice(stream, &s.opacity).unwrap();
    let rgb = MtlVec::from_slice(stream, &s.rgb).unwrap();
    let mut ws = Workspace::new();
    // the size of the batch of the splats depends on the tile size
    for tile_size in [1usize, 5, 8, 16, 32] {
        let (tile2idx_dev, idx2pnt_dev) = splat_gauss::tile2idx_idx2pnt(
            stream,
            IMG_SHAPE_U32,
            tile_size as u32,
            &xyndcz_dev,
            &aabb_dev,
            &mut ws,
        )
        .unwrap();
        let (tile2idx, idx2pnt) = del_splat_cpu::tile_acceleration::tile2pnt_gauss::<u32>(
            &xyndcz, &aabb, IMG_SHAPE, tile_size,
        );
        assert_eq!(tile2idx_dev.copy_to_host(stream).unwrap(), tile2idx);
        assert_eq!(idx2pnt_dev.copy_to_host(stream).unwrap(), idx2pnt);
        // the color is added to the initial value
        let pix2rgb = MtlVecMut::<f32>::zeros(stream, num_pix * 3).unwrap();
        pix2rgb.fill(stream, 0.25).unwrap();
        splat_gauss::rasterize_with_tile(
            stream,
            IMG_SHAPE_U32,
            &pix2rgb,
            &xyndcz_dev,
            &covinv_dev,
            &opacity,
            &rgb,
            tile_size as u32,
            tile2idx_dev,
            idx2pnt_dev,
        )
        .unwrap();
        let pix2rgb = pix2rgb.copy_to_host(stream).unwrap();
        // the edge of the ellipse and the end of the accumulation may differ by the rounding error,
        // but the scenes of this test do not have such pixels with a large difference
        assert_close(&pix2rgb, &expected, 0., 2.0e-3, "pix2rgb");
    }
    aabb
}

#[test]
fn gauss() {
    check_gauss(&scene([0.1, -0.05, 2.0], 0.1..0.9));
}

/// the pixels are finished before all the splats in the tile are processed
#[test]
fn gauss_opaque() {
    let mut s = scene([0.1, -0.05, 2.0], 0.95..1.0);
    s.scale.iter_mut().for_each(|v| *v *= 4.);
    check_gauss(&s);
}

/// many points are behind the camera. These should not be drawn
#[test]
fn gauss_camera_inside_points() {
    let aabb = check_gauss(&scene([0.1, -0.05, 0.1], 0.1..0.9));
    let is_empty = |b: &[f32]| b == del_splat_cpu::splat_gauss::EMPTY_AABB;
    let num_empty = aabb.chunks(4).filter(|b| is_empty(b)).count();
    assert!(num_empty > NUM_PNT / 4 && num_empty < NUM_PNT * 3 / 4);
}

/// the covariance on the image is nearly singular
#[test]
fn project_needle() {
    let mut s = scene([0.1, -0.05, 2.0], 0.1..0.9);
    for scale in s.scale.chunks_mut(3) {
        scale.copy_from_slice(&[0.01, 1.0e-6, 1.0e-6]);
    }
    let stream = &mut Stream::new().unwrap();
    let covinv = project_metal(stream, &s)[1].copy_to_host(stream).unwrap();
    let covinv_cpu = &project_cpu(&s)[1];
    // The small eigenvalue has a large rounding error, so compare the direction of the needle
    let axis = |c: &[f32]| 0.5 * (2. * c[1]).atan2(c[0] - c[2]);
    for (a, b) in covinv.chunks(3).zip(covinv_cpu.chunks(3)) {
        assert!(a.iter().all(|v| v.is_finite()));
        let d = (axis(a) - axis(b)).sin().abs();
        assert!(d < 1.0e-2, "{a:?} {b:?}");
        let ratio = (a[0] + a[2]) / (b[0] + b[2]);
        assert!((0.3..3.).contains(&ratio), "{a:?} {b:?}");
    }
}

/// NaN and infinity should not be drawn
#[test]
fn project_degenerated() {
    let mut s = scene([0.1, -0.05, 2.0], 0.1..0.9);
    s.scale[0] = f32::NAN;
    s.xyz[3] = f32::NAN;
    s.xyz[6] = f32::INFINITY;
    s.quat[12] = f32::NAN;
    let stream = &mut Stream::new().unwrap();
    let [xyndcz, _, aabb_dev] = project_metal(stream, &s);
    let aabb = aabb_dev.copy_to_host(stream).unwrap();
    for b in aabb.chunks(4).take(4) {
        assert_eq!(b, del_splat_cpu::splat_gauss::EMPTY_AABB);
    }
    let ws = &mut Workspace::new();
    let (_, idx2pnt) =
        splat_gauss::tile2idx_idx2pnt(stream, IMG_SHAPE_U32, 16, &xyndcz, &aabb_dev, ws).unwrap();
    let idx2pnt = idx2pnt.copy_to_host(stream).unwrap();
    assert!(!idx2pnt.is_empty() && idx2pnt.iter().all(|&i| i >= 4));
}

/// the list should be the same as the CPU for any tile size, number of points and depth order,
/// even if the temporary memory is shared
#[test]
fn tile_list() {
    let stream = &mut Stream::new().unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(2);
    let ws = &mut Workspace::new();
    for (num_pnt, tile_size) in [
        (3000, 16),
        (50000, 8),
        (1, 16),
        (0, 16),
        (700, 32),
        (3000, 256),
    ] {
        let (w, h) = (IMG_SHAPE.0 as f32, IMG_SHAPE.1 as f32);
        let (mut xyndcz, mut aabb) = (vec![], vec![]);
        for i in 0..num_pnt {
            // the first point is always on the image. Some of the others are outside
            let m = if i == 0 { 0. } else { 30. };
            let x: f32 = rng.random_range(-m..w + m);
            let y: f32 = rng.random_range(-m..h + m);
            let r: f32 = rng.random_range(0.1..20.);
            // many points have the same depth
            let z = rng.random_range(-9..10) as f32 * 0.1;
            xyndcz.extend([x, y, z]);
            aabb.extend([x - r, y - r, x + r, y + r]);
        }
        let (tile2idx, idx2pnt) = del_splat_cpu::tile_acceleration::tile2pnt_gauss::<u32>(
            &xyndcz, &aabb, IMG_SHAPE, tile_size,
        );
        let xyndcz = MtlVec::from_slice(stream, &xyndcz).unwrap();
        let aabb = MtlVec::from_slice(stream, &aabb).unwrap();
        let (tile2idx_dev, idx2pnt_dev) = splat_gauss::tile2idx_idx2pnt(
            stream,
            IMG_SHAPE_U32,
            tile_size as u32,
            &xyndcz,
            &aabb,
            ws,
        )
        .unwrap();
        assert_eq!(tile2idx_dev.copy_to_host(stream).unwrap(), tile2idx);
        assert_eq!(idx2pnt_dev.copy_to_host(stream).unwrap(), idx2pnt);
    }
}

/// the image should not change if there is no splat on it
#[test]
fn no_visible_point() {
    let stream = &mut Stream::new().unwrap();
    let [xyndcz, covinv, rgb] = [[0f32; 3]; 3].map(|v| MtlVec::from_slice(stream, &v).unwrap());
    let opacity = MtlVec::from_slice(stream, &[1f32]).unwrap();
    let aabb = MtlVec::from_slice(stream, &del_splat_cpu::splat_gauss::EMPTY_AABB).unwrap();
    let ws = &mut Workspace::new();
    let (tile2idx, idx2pnt) =
        splat_gauss::tile2idx_idx2pnt(stream, (20, 10), 16, &xyndcz, &aabb, ws).unwrap();
    assert_eq!(idx2pnt.n, 0);
    let img = MtlVecMut::from_slice(stream, &[0.5f32; 600]).unwrap();
    splat_gauss::rasterize_with_tile(
        stream,
        (20, 10),
        &img,
        &xyndcz,
        &covinv,
        &opacity,
        &rgb,
        16,
        tile2idx,
        idx2pnt,
    )
    .unwrap();
    assert_eq!(img.copy_to_host(stream).unwrap(), [0.5; 600]);
}

#[test]
fn sh_color() {
    let s = scene([0.1, -0.05, 2.0], 0.1..0.9);
    let mut rng = ChaCha8Rng::seed_from_u64(1);
    let sh: Vec<f32> = (0..NUM_PNT * 45)
        .map(|_| rng.random_range(-0.3..0.3))
        .collect();
    let cam_pos = [0.1f32, -0.05, 2.0];
    // only the first is on the image, and the others are
    // on the right, below, on the left, above, and behind the camera
    let (w, h) = (IMG_SHAPE.0 as f32, IMG_SHAPE.1 as f32);
    let boxes = [
        [-1., -1., 1., 1.],
        [w + 1., 1., w + 2., 2.],
        [1., h + 1., 2., h + 2.],
        [-2., 1., -1., 2.],
        [1., -2., 2., -1.],
        del_splat_cpu::splat_gauss::EMPTY_AABB,
    ];
    let aabb: Vec<f32> = (0..NUM_PNT).flat_map(|i| boxes[i % 6]).collect();
    let stream = &mut Stream::new().unwrap();
    let [xyz, rgbdc, sh_dev, aabb] =
        [&s.xyz, &s.rgb, &sh, &aabb].map(|v| MtlVec::from_slice(stream, v).unwrap());
    for degree in 0..=3 {
        let mut expected = vec![0f32; NUM_PNT * 3];
        del_splat_cpu::pnt2sh::to_rgb(
            &s.xyz,
            &s.rgb,
            &sh,
            degree as usize,
            &cam_pos,
            &mut expected,
        );
        let rgb = MtlVecMut::<f32>::zeros(stream, NUM_PNT * 3).unwrap();
        pnt2sh::to_rgb(stream, &xyz, &rgbdc, &sh_dev, degree, &cam_pos, &rgb).unwrap();
        let actual = rgb.copy_to_host(stream).unwrap();
        assert_close(&actual, &expected, 0., 1.0e-5, "rgb");
        // the color of the points outside the image is not changed
        rgb.fill(stream, -1.).unwrap();
        pnt2sh::to_rgb_visible(
            stream,
            &xyz,
            &rgbdc,
            &sh_dev,
            degree,
            &cam_pos,
            &aabb,
            IMG_SHAPE_U32,
            &rgb,
        )
        .unwrap();
        for (i, v) in expected.chunks_mut(3).enumerate() {
            if i % 6 != 0 {
                v.fill(-1.);
            }
        }
        let actual = rgb.copy_to_host(stream).unwrap();
        assert_close(&actual, &expected, 0., 1.0e-5, "rgb");
    }
}

/// around the size of the group (256) and its square, where the number of the levels changes
const SIZES: [usize; 11] = [0, 1, 31, 255, 256, 257, 5000, 65535, 65536, 65537, 300_000];

#[test]
fn exclusive_scan() {
    let stream = &mut Stream::new().unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(3);
    let ws = &mut scan::Workspace::default();
    for n in SIZES {
        let input: Vec<u32> = (0..n).map(|_| rng.random_range(0..100)).collect();
        let expected: Vec<u32> = input
            .iter()
            .scan(0, |sum, v| {
                *sum += v;
                Some(*sum - v)
            })
            .collect();
        let a = MtlVecMut::from_slice(stream, &input).unwrap();
        let b = MtlVecMut::zeros(stream, n).unwrap();
        scan::exclusive_scan(stream, &a, &b, ws).unwrap();
        scan::exclusive_scan(stream, &a, &a, ws).unwrap();
        assert!(b.copy_to_host(stream).unwrap() == expected, "n={n}");
        assert!(
            a.copy_to_host(stream).unwrap() == expected,
            "in place, n={n}"
        );
    }
}

#[test]
fn sort_by_key() {
    let stream = &mut Stream::new().unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(4);
    let ws = &mut sort::Workspace::default();
    for n in SIZES {
        // the last one has many pairs with the same key, whose order should be kept
        for (num_bit, max) in [(32, u32::MAX), (13, (1 << 13) - 1), (3, 7), (32, 2)] {
            let keys: Vec<u32> = (0..n).map(|_| rng.random_range(0..=max)).collect();
            let mut expected: Vec<(u32, u32)> = keys.iter().copied().zip(0..).collect();
            expected.sort_by_key(|a| a.0);
            let vals: Vec<u32> = (0..n as u32).collect();
            let k = [&keys, &keys].map(|v| MtlVecMut::from_slice(stream, v).unwrap());
            let v = [&vals, &vals].map(|v| MtlVecMut::from_slice(stream, v).unwrap());
            let i = sort::sort_by_key_u32_u32(stream, [&k[0], &k[1]], [&v[0], &v[1]], num_bit, ws)
                .unwrap();
            let actual: Vec<(u32, u32)> = k[i]
                .copy_to_host(stream)
                .unwrap()
                .into_iter()
                .zip(v[i].copy_to_host(stream).unwrap())
                .collect();
            assert!(actual == expected, "n={n}, num_bit={num_bit}");
        }
    }
}
