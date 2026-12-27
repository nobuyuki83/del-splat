//! check that the CUDA implementation gives the same result as the CPU implementation
#![cfg(feature = "cuda")]

use del_cudarc_sys::CuVec;
use rand::{Rng, SeedableRng};

const IMG_SHAPE: (usize, usize) = (201, 121); // not multiple of the tile size
const IMG_SHAPE_U32: (u32, u32) = (IMG_SHAPE.0 as u32, IMG_SHAPE.1 as u32);
const TILE_SIZE: usize = 16;
const NUM_PNT: usize = 3000;

struct Scene {
    world2ndc: [f32; 16],
    xyz: Vec<f32>,
    rgb: Vec<f32>,
    quat: Vec<f32>,
    scale: Vec<f32>,
    opacity: Vec<f32>,
}

/// random points, some of which are outside of the image
fn scene() -> Scene {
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
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0);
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
        opacity: random(NUM_PNT, 0.1, 0.9),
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

/// call `shade` for each pixel with the points sorted from back to front
fn render_ref(xyndcz: &[f32], shade: impl Fn([f32; 2], &[usize]) -> [f32; 3]) -> Vec<f32> {
    let mut order: Vec<usize> = (0..NUM_PNT).collect();
    order.sort_by(|&i, &j| xyndcz[i * 3 + 2].total_cmp(&xyndcz[j * 3 + 2]));
    itertools::iproduct!(0..IMG_SHAPE.1, 0..IMG_SHAPE.0)
        .flat_map(|(ih, iw)| shade([iw as f32 + 0.5, ih as f32 + 0.5], &order))
        .collect()
}

#[test]
fn gauss() {
    let s = scene();
    del_cudarc_sys::init_cuda_and_make_context(0).unwrap();
    let stream = del_cudarc_sys::create_stream_in_current_context().unwrap();
    let dev = |v: &[f32]| CuVec::<f32>::from_slice(v).unwrap();
    // projection
    let xyndcz_dev = CuVec::<f32>::with_capacity(NUM_PNT * 3).unwrap();
    let covinv_dev = CuVec::<f32>::with_capacity(NUM_PNT * 3).unwrap();
    let aabb_dev = CuVec::<f32>::with_capacity(NUM_PNT * 4).unwrap();
    del_splat_cudarc::splat_gauss::project(
        stream,
        &dev(&s.xyz),
        &dev(&s.scale),
        &dev(&s.quat),
        &xyndcz_dev,
        &covinv_dev,
        &aabb_dev,
        &dev(&s.world2ndc),
        IMG_SHAPE_U32,
    )
    .unwrap();
    let xyndcz = xyndcz_dev.copy_to_host().unwrap();
    let covinv = covinv_dev.copy_to_host().unwrap();
    let aabb = aabb_dev.copy_to_host().unwrap();
    {
        let mut xyndcz_cpu = vec![0f32; NUM_PNT * 3];
        let mut covinv_cpu = vec![0f32; NUM_PNT * 3];
        let mut aabb_cpu = vec![0f32; NUM_PNT * 4];
        del_splat_cpu::splat_gauss::project(
            &s.xyz,
            &s.quat,
            &s.scale,
            IMG_SHAPE,
            &s.world2ndc,
            &mut xyndcz_cpu,
            &mut covinv_cpu,
            &mut aabb_cpu,
        );
        assert_close(&xyndcz, &xyndcz_cpu, 1.0e-4, 1.0e-3, "xyndcz");
        assert_close(&covinv, &covinv_cpu, 1.0e-2, 1.0e-3, "covinv");
        assert_close(&aabb, &aabb_cpu, 1.0e-3, 1.0e-2, "aabb");
    }
    // tile
    let (tile2idx_dev, idx2pnt_dev) = del_splat_cudarc::splat_gauss::tile2idx_idx2pnt(
        stream,
        IMG_SHAPE_U32,
        TILE_SIZE as u32,
        &xyndcz_dev,
        &aabb_dev,
    )
    .unwrap();
    let (tile2idx, idx2pnt) = del_splat_cpu::tile_acceleration::tile2pnt_gauss::<u32>(
        &xyndcz, &aabb, IMG_SHAPE, TILE_SIZE,
    );
    assert_eq!(tile2idx_dev.copy_to_host().unwrap(), tile2idx);
    assert_eq!(idx2pnt_dev.copy_to_host().unwrap(), idx2pnt);
    // rasterization
    let pix2rgb_dev = CuVec::<f32>::alloc_zeros(IMG_SHAPE.0 * IMG_SHAPE.1 * 3, stream).unwrap();
    del_splat_cudarc::splat_gauss::rasterize_with_tile(
        stream,
        IMG_SHAPE_U32,
        &pix2rgb_dev,
        &xyndcz_dev,
        &covinv_dev,
        &aabb_dev,
        &dev(&s.opacity),
        &dev(&s.rgb),
        TILE_SIZE as u32,
        &tile2idx_dev,
        &idx2pnt_dev,
    )
    .unwrap();
    let expected = render_ref(&xyndcz, |t, order| {
        let mut out = [0f32; 3];
        for &i in order {
            let b = &aabb[i * 4..i * 4 + 4];
            if t[0] < b[0] || t[0] > b[2] || t[1] < b[1] || t[1] > b[3] {
                continue;
            }
            let (dx, dy) = (t[0] - xyndcz[i * 3], t[1] - xyndcz[i * 3 + 1]);
            let c = &covinv[i * 3..i * 3 + 3];
            let e = c[0] * dx * dx + 2. * c[1] * dx * dy + c[2] * dy * dy;
            let a = (-0.5 * e).exp() * s.opacity[i];
            // back to front "over" compositing
            out = std::array::from_fn(|k| a * s.rgb[i * 3 + k] + (1. - a) * out[k]);
        }
        out
    });
    assert!(expected.iter().any(|&v| v > 0.1));
    // the GPU code stops when the accumulated alpha is over 0.999
    assert_close(
        &pix2rgb_dev.copy_to_host().unwrap(),
        &expected,
        0.,
        2.0e-3,
        "pix2rgb",
    );
}

#[test]
fn sh_color() {
    let s = scene();
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(1);
    let sh: Vec<f32> = (0..NUM_PNT * 45)
        .map(|_| rng.random_range(-0.3..0.3))
        .collect();
    let cam_pos = [0.1f32, -0.05, 2.0];
    del_cudarc_sys::init_cuda_and_make_context(0).unwrap();
    let stream = del_cudarc_sys::create_stream_in_current_context().unwrap();
    let dev = |v: &[f32]| CuVec::<f32>::from_slice(v).unwrap();
    for degree in 0..=3 {
        let rgb_dev = CuVec::<f32>::with_capacity(NUM_PNT * 3).unwrap();
        del_splat_cudarc::pnt2sh::to_rgb(
            stream,
            &dev(&s.xyz),
            &dev(&s.rgb),
            &dev(&sh),
            degree,
            &cam_pos,
            &rgb_dev,
        )
        .unwrap();
        let mut rgb = vec![0f32; NUM_PNT * 3];
        del_splat_cpu::pnt2sh::to_rgb(&s.xyz, &s.rgb, &sh, degree as usize, &cam_pos, &mut rgb);
        assert_close(&rgb_dev.copy_to_host().unwrap(), &rgb, 0., 1.0e-5, "rgb");
    }
}

#[test]
fn circle() {
    let s = scene();
    let radius = 0.02f32;
    del_cudarc_sys::init_cuda_and_make_context(0).unwrap();
    let stream = del_cudarc_sys::create_stream_in_current_context().unwrap();
    let dev = |v: &[f32]| CuVec::<f32>::from_slice(v).unwrap();
    // projection
    let xyndcz_dev = CuVec::<f32>::with_capacity(NUM_PNT * 3).unwrap();
    let rad_dev = CuVec::<f32>::with_capacity(NUM_PNT).unwrap();
    del_splat_cudarc::splat_circle::project(
        stream,
        &dev(&s.xyz),
        &xyndcz_dev,
        &rad_dev,
        &dev(&s.world2ndc),
        IMG_SHAPE_U32,
        radius,
    )
    .unwrap();
    let xyndcz = xyndcz_dev.copy_to_host().unwrap();
    let rad = rad_dev.copy_to_host().unwrap();
    {
        let mut xyndcz_cpu = vec![0f32; NUM_PNT * 3];
        let mut rad_cpu = vec![0f32; NUM_PNT];
        del_splat_cpu::splat_circle::project(
            &s.xyz,
            radius,
            &s.world2ndc,
            IMG_SHAPE,
            &mut xyndcz_cpu,
            &mut rad_cpu,
        );
        assert_close(&xyndcz, &xyndcz_cpu, 1.0e-4, 1.0e-3, "xyndcz");
        assert_close(&rad, &rad_cpu, 1.0e-3, 1.0e-3, "rad");
    }
    // tile
    let tile_shape = (
        IMG_SHAPE.0.div_ceil(TILE_SIZE),
        IMG_SHAPE.1.div_ceil(TILE_SIZE),
    );
    let (tile2idx_dev, idx2pnt_dev) = del_splat_cudarc::splat_circle::tile2idx_idx2pnt(
        stream,
        (tile_shape.0 as u32, tile_shape.1 as u32),
        &xyndcz_dev,
        &rad_dev,
    )
    .unwrap();
    let (tile2idx, idx2pnt) = del_splat_cpu::tile_acceleration::tile2pnt_circle::<u32>(
        &xyndcz, &rad, IMG_SHAPE, TILE_SIZE,
    );
    assert_eq!(tile2idx_dev.copy_to_host().unwrap(), tile2idx);
    assert_eq!(idx2pnt_dev.copy_to_host().unwrap(), idx2pnt);
    // rasterization
    let pix2rgb_dev = CuVec::<f32>::alloc_zeros(IMG_SHAPE.0 * IMG_SHAPE.1 * 3, stream).unwrap();
    del_splat_cudarc::splat_circle::rasterize_with_tile(
        stream,
        IMG_SHAPE_U32,
        &pix2rgb_dev,
        &xyndcz_dev,
        &rad_dev,
        &dev(&s.rgb),
        TILE_SIZE as u32,
        &tile2idx_dev,
        &idx2pnt_dev,
    )
    .unwrap();
    let expected = render_ref(&xyndcz, |t, order| {
        let nearest = order.iter().rev().find(|&&i| {
            let (dx, dy) = (t[0] - xyndcz[i * 3], t[1] - xyndcz[i * 3 + 1]);
            (dx * dx + dy * dy).sqrt() <= rad[i]
        });
        nearest.map_or([0f32; 3], |&i| std::array::from_fn(|k| s.rgb[i * 3 + k]))
    });
    assert!(expected.iter().any(|&v| v > 0.1));
    // a pixel exactly on the circle boundary may differ by the rounding error
    let actual = pix2rgb_dev.copy_to_host().unwrap();
    let num_diff = (0..IMG_SHAPE.0 * IMG_SHAPE.1)
        .filter(|i| actual[i * 3..i * 3 + 3] != expected[i * 3..i * 3 + 3])
        .count();
    assert!(num_diff <= 2, "{num_diff} pixels are different");
}
