//! check that the CUDA implementation gives the same result as the CPU implementation

use del_cudarc::{CuVec, CuVecMut};
use del_splat_cuda::tile_acceleration::Workspace;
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
    scene_from([0.1, -0.05, 2.0])
}

/// The points are in the box of [-0.8, 0.8]
fn scene_from(cam_pos: [f32; 3]) -> Scene {
    let proj = del_geo_core::mat4_col_major::camera_perspective_blender(
        IMG_SHAPE.0 as f32 / IMG_SHAPE.1 as f32,
        50f32,
        0.1,
        5.0,
        true,
    );
    let modelview =
        del_geo_core::mat4_col_major::camera_external_blender(&cam_pos, 10f32, 20f32, 5f32);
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
    check_gauss(&scene());
}

/// many points are behind the camera. These should not be drawn
#[test]
fn gauss_camera_inside_points() {
    let s = scene_from([0.1, -0.05, 0.1]);
    let aabb = check_gauss(&s);
    let is_empty = |b: &[f32]| b == del_splat_cpu::splat_gauss::EMPTY_AABB;
    let num_empty = aabb.chunks(4).filter(|b| is_empty(b)).count();
    assert!(num_empty > NUM_PNT / 4 && num_empty < NUM_PNT * 3 / 4);
}

/// compare the projection, the tile list and the image with the CPU. Returns the bounding boxes
fn check_gauss(s: &Scene) -> Vec<f32> {
    del_cudarc::init_cuda_and_make_context(0).unwrap();
    let stream = del_cudarc::create_stream_in_current_context().unwrap();
    let dev = |v: &[f32]| CuVec::<f32>::from_slice(v).unwrap();
    // projection
    let xyndcz_dev = CuVecMut::<f32>::with_capacity(NUM_PNT * 3).unwrap();
    let covinv_dev = CuVecMut::<f32>::with_capacity(NUM_PNT * 3).unwrap();
    let aabb_dev = CuVecMut::<f32>::with_capacity(NUM_PNT * 4).unwrap();
    del_splat_cuda::splat_gauss::project(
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
            if e > del_splat_cpu::splat_gauss::DIST2_MAX {
                continue;
            }
            let a = (-0.5 * e).exp() * s.opacity[i];
            // back to front "over" compositing
            out = std::array::from_fn(|k| a * s.rgb[i * 3 + k] + (1. - a) * out[k]);
        }
        out
    });
    assert!(expected.iter().any(|&v| v > 0.1));
    // the size of the batch of the splats depends on the tile size
    for tile_size in [8usize, TILE_SIZE, 32] {
        // tile
        let (tile2idx_dev, idx2pnt_dev) = del_splat_cuda::splat_gauss::tile2idx_idx2pnt(
            stream,
            IMG_SHAPE_U32,
            tile_size as u32,
            &xyndcz_dev,
            &aabb_dev,
            &mut Workspace::new(),
        )
        .unwrap();
        let (tile2idx, idx2pnt) = del_splat_cpu::tile_acceleration::tile2pnt_gauss::<u32>(
            &xyndcz, &aabb, IMG_SHAPE, tile_size,
        );
        assert_eq!(tile2idx_dev.copy_to_host().unwrap(), tile2idx);
        assert_eq!(idx2pnt_dev.copy_to_host().unwrap(), idx2pnt);
        // rasterization
        let pix2rgb_dev =
            CuVecMut::<f32>::from_slice(&vec![0.25f32; IMG_SHAPE.0 * IMG_SHAPE.1 * 3]).unwrap();
        del_splat_cuda::splat_gauss::rasterize_with_tile(
            stream,
            IMG_SHAPE_U32,
            &pix2rgb_dev,
            &xyndcz_dev,
            &covinv_dev,
            &dev(&s.opacity),
            &dev(&s.rgb),
            tile_size as u32,
            &tile2idx_dev,
            &idx2pnt_dev,
        )
        .unwrap();
        // the color is added to the initial value
        let pix2rgb: Vec<f32> = pix2rgb_dev
            .copy_to_host()
            .unwrap()
            .iter()
            .map(|v| v - 0.25)
            .collect();
        // the GPU code stops when the accumulated alpha is over 0.999
        assert_close(&pix2rgb, &expected, 0., 2.0e-3, "pix2rgb");
    }
    check_gauss_stochastic(stream, s, &xyndcz_dev, &covinv_dev, &aabb_dev, &expected);
    aabb
}

/// The average of the stochastic rasterization should converge to the `expected` image of the sorted one
fn check_gauss_stochastic(
    stream: del_cudarc::cu::CUstream,
    s: &Scene,
    xyndcz: &CuVec<f32>,
    covinv: &CuVec<f32>,
    aabb: &CuVec<f32>,
    expected: &[f32],
) {
    let opacity = CuVec::from_slice(&s.opacity).unwrap();
    let rgb = CuVec::from_slice(&s.rgb).unwrap();
    let render = |num_sample: u32, seed: u32| -> Vec<f32> {
        let pix2rgb = CuVecMut::from_slice(&vec![0.25f32; expected.len()]).unwrap();
        del_splat_cuda::splat_gauss_stochastic::rasterize(
            stream,
            IMG_SHAPE_U32,
            &pix2rgb,
            xyndcz,
            covinv,
            aabb,
            &opacity,
            &rgb,
            num_sample,
            seed,
        )
        .unwrap();
        // the color is added to the initial value
        let pix2rgb = pix2rgb.copy_to_host().unwrap();
        pix2rgb.iter().map(|v| v - 0.25).collect()
    };
    let diff = |img: &[f32]| -> (f32, f32) {
        let n = img.len() as f32;
        let d = img.iter().zip(expected).map(|(a, b)| a - b);
        let mean = d.clone().sum::<f32>() / n;
        (mean, d.map(|v| v * v).sum::<f32>() / n)
    };
    let (_, mse16) = diff(&render(16, 0));
    let (mean, mse1024) = diff(&render(1024, 0));
    // the error of the independent samples is inversely proportional to their number
    let ratio = mse16 / mse1024;
    assert!((50f32..80f32).contains(&ratio), "{mse16} / {mse1024}");
    assert!(mean.abs() < 1.0e-3, "bias: {mean}");
    // the result depends only on the seed
    assert_eq!(render(2, 0), render(2, 0));
    assert_ne!(render(2, 0), render(2, 1));
}

#[test]
fn sh_color() {
    let s = scene();
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(1);
    let sh: Vec<f32> = (0..NUM_PNT * 45)
        .map(|_| rng.random_range(-0.3..0.3))
        .collect();
    let cam_pos = [0.1f32, -0.05, 2.0];
    del_cudarc::init_cuda_and_make_context(0).unwrap();
    let stream = del_cudarc::create_stream_in_current_context().unwrap();
    let dev = |v: &[f32]| CuVec::<f32>::from_slice(v).unwrap();
    for degree in 0..=3 {
        let rgb_dev = CuVecMut::<f32>::with_capacity(NUM_PNT * 3).unwrap();
        del_splat_cuda::pnt2sh::to_rgb(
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
        // only the points on the image. The first is on the image, and the others are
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
        let rgb_dev = CuVecMut::from_slice(&vec![-1f32; NUM_PNT * 3]).unwrap();
        del_splat_cuda::pnt2sh::to_rgb_visible(
            stream,
            &dev(&s.xyz),
            &dev(&s.rgb),
            &dev(&sh),
            degree,
            &cam_pos,
            &dev(&aabb),
            IMG_SHAPE_U32,
            &rgb_dev,
        )
        .unwrap();
        for (i, v) in rgb.chunks_mut(3).enumerate() {
            if i % 6 != 0 {
                v.fill(-1.);
            }
        }
        assert_close(&rgb_dev.copy_to_host().unwrap(), &rgb, 0., 1.0e-5, "rgb");
    }
}

#[test]
fn circle() {
    let s = scene();
    let radius = 0.02f32;
    del_cudarc::init_cuda_and_make_context(0).unwrap();
    let stream = del_cudarc::create_stream_in_current_context().unwrap();
    let dev = |v: &[f32]| CuVec::<f32>::from_slice(v).unwrap();
    // projection
    let xyndcz_dev = CuVecMut::<f32>::with_capacity(NUM_PNT * 3).unwrap();
    let rad_dev = CuVecMut::<f32>::with_capacity(NUM_PNT).unwrap();
    del_splat_cuda::splat_circle::project(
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
    let (tile2idx_dev, idx2pnt_dev) = del_splat_cuda::splat_circle::tile2idx_idx2pnt(
        stream,
        (tile_shape.0 as u32, tile_shape.1 as u32),
        TILE_SIZE as u32,
        &xyndcz_dev,
        &rad_dev,
        &mut Workspace::new(),
    )
    .unwrap();
    let (tile2idx, idx2pnt) = del_splat_cpu::tile_acceleration::tile2pnt_circle::<u32>(
        &xyndcz, &rad, IMG_SHAPE, TILE_SIZE,
    );
    assert_eq!(tile2idx_dev.copy_to_host().unwrap(), tile2idx);
    assert_eq!(idx2pnt_dev.copy_to_host().unwrap(), idx2pnt);
    // rasterization
    let pix2rgb_dev = CuVecMut::<f32>::alloc_zeros(IMG_SHAPE.0 * IMG_SHAPE.1 * 3, stream).unwrap();
    del_splat_cuda::splat_circle::rasterize_with_tile(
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

/// the list should be the same as the CPU for any tile size, number of points and depth order,
/// even if the temporary memory is shared
#[test]
fn tile_list() {
    del_cudarc::init_cuda_and_make_context(0).unwrap();
    let stream = del_cudarc::create_stream_in_current_context().unwrap();
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(2);
    let mut ws = Workspace::new();
    for (num_pnt, tile_size) in [(3000, 16), (50000, 8), (1, 16), (700, 32), (3000, 256)] {
        let (w, h) = (IMG_SHAPE.0 as f32, IMG_SHAPE.1 as f32);
        let mut xyndcz = vec![];
        let mut rad = vec![];
        let mut aabb = vec![];
        for _ in 0..num_pnt {
            // the first point is always on the image. Some of the others are outside
            let m = if rad.is_empty() { 0. } else { 30. };
            let x: f32 = rng.random_range(-m..w + m);
            let y: f32 = rng.random_range(-m..h + m);
            let r: f32 = rng.random_range(0.1..20.);
            // many points have the same depth
            let z = rng.random_range(-9..10) as f32 * 0.1;
            xyndcz.extend([x, y, z]);
            rad.push(r);
            aabb.extend([x - r, y - r, x + r, y + r]);
        }
        let dev = |v: &[f32]| CuVec::<f32>::from_slice(v).unwrap();
        let (xyndcz_dev, rad_dev, aabb_dev) = (dev(&xyndcz), dev(&rad), dev(&aabb));
        let (tile2idx, idx2pnt) = del_splat_cpu::tile_acceleration::tile2pnt_gauss::<u32>(
            &xyndcz, &aabb, IMG_SHAPE, tile_size,
        );
        let gauss = del_splat_cuda::splat_gauss::tile2idx_idx2pnt(
            stream,
            IMG_SHAPE_U32,
            tile_size as u32,
            &xyndcz_dev,
            &aabb_dev,
            &mut ws,
        )
        .unwrap();
        let circle = del_splat_cuda::splat_circle::tile2idx_idx2pnt(
            stream,
            (
                IMG_SHAPE_U32.0.div_ceil(tile_size as u32),
                IMG_SHAPE_U32.1.div_ceil(tile_size as u32),
            ),
            tile_size as u32,
            &xyndcz_dev,
            &rad_dev,
            &mut ws,
        )
        .unwrap();
        for (tile2idx_dev, idx2pnt_dev) in [gauss, circle] {
            assert_eq!(tile2idx_dev.copy_to_host().unwrap(), tile2idx);
            let idx2pnt_gpu = idx2pnt_dev.copy_to_host().unwrap();
            assert_eq!(idx2pnt_gpu.len(), idx2pnt.len());
            for w in tile2idx.windows(2) {
                let (i0, i1) = (w[0] as usize, w[1] as usize);
                // back to front. The points of the same depth are in the order of the index
                let mut expected = idx2pnt[i0..i1].to_vec();
                expected.sort_by(|&a, &b| {
                    let z = |i: u32| xyndcz[i as usize * 3 + 2];
                    z(a).total_cmp(&z(b)).then(a.cmp(&b))
                });
                assert_eq!(idx2pnt_gpu[i0..i1], expected);
            }
        }
    }
}

/// all the points are outside of the image
#[test]
fn tile_list_empty() {
    del_cudarc::init_cuda_and_make_context(0).unwrap();
    let stream = del_cudarc::create_stream_in_current_context().unwrap();
    let dev = |v: &[f32]| CuVec::<f32>::from_slice(v).unwrap();
    let xyndcz_dev = dev(&[-50., -50., 0.]);
    let aabb_dev = dev(&[-60., -60., -40., -40.]);
    let (tile2idx_dev, idx2pnt_dev) = del_splat_cuda::splat_gauss::tile2idx_idx2pnt(
        stream,
        IMG_SHAPE_U32,
        TILE_SIZE as u32,
        &xyndcz_dev,
        &aabb_dev,
        &mut Workspace::new(),
    )
    .unwrap();
    assert!(tile2idx_dev.copy_to_host().unwrap().iter().all(|&i| i == 0));
    assert_eq!(idx2pnt_dev.n, 0);
    let pix2rgb_dev = CuVecMut::<f32>::alloc_zeros(IMG_SHAPE.0 * IMG_SHAPE.1 * 3, stream).unwrap();
    del_splat_cuda::splat_gauss::rasterize_with_tile(
        stream,
        IMG_SHAPE_U32,
        &pix2rgb_dev,
        &xyndcz_dev,
        &dev(&[1., 0., 1.]),
        &dev(&[1.]),
        &dev(&[1., 1., 1.]),
        TILE_SIZE as u32,
        &tile2idx_dev,
        &idx2pnt_dev,
    )
    .unwrap();
    assert!(pix2rgb_dev.copy_to_host().unwrap().iter().all(|&v| v == 0.));
}

/// The box of a splat near the camera can be much larger than the image. This should not take time
#[test]
fn tile_list_huge_splat() {
    del_cudarc::init_cuda_and_make_context(0).unwrap();
    let stream = del_cudarc::create_stream_in_current_context().unwrap();
    let dev = |v: &[f32]| CuVec::<f32>::from_slice(v).unwrap();
    let (tile2idx_dev, idx2pnt_dev) = del_splat_cuda::splat_gauss::tile2idx_idx2pnt(
        stream,
        IMG_SHAPE_U32,
        TILE_SIZE as u32,
        &dev(&[0., 0., 0.5, 0., 0., 0.1, 0., 0., 0.]),
        // the last one is NaN, and should be ignored
        &dev(&[
            -1e9,
            -1e9,
            1e9,
            1e9,
            -1e30,
            -1e30,
            1e30,
            1e30,
            f32::NAN,
            f32::NAN,
            f32::NAN,
            f32::NAN,
        ]),
        &mut Workspace::new(),
    )
    .unwrap();
    let num_tile = IMG_SHAPE.0.div_ceil(TILE_SIZE) * IMG_SHAPE.1.div_ceil(TILE_SIZE);
    let tile2idx: Vec<u32> = (0..=num_tile as u32).map(|i| i * 2).collect();
    assert_eq!(tile2idx_dev.copy_to_host().unwrap(), tile2idx);
    // back to front
    assert_eq!(idx2pnt_dev.copy_to_host().unwrap(), [1, 0].repeat(num_tile));
}

#[test]
fn point() {
    let s = scene();
    let mut xyndcz = vec![0f32; NUM_PNT * 3];
    del_splat_cpu::splat_point::project(&s.xyz, &s.world2ndc, IMG_SHAPE, &mut xyndcz);
    point_with_channel::<3>(&xyndcz, &s.rgb);
    point_with_channel::<4>(&xyndcz, &s.rgb);
}

fn point_with_channel<const D: usize>(xyndcz: &[f32], rgb: &[f32]) {
    const NUM_PIX: usize = IMG_SHAPE.0 * IMG_SHAPE.1;
    del_cudarc::init_cuda_and_make_context(0).unwrap();
    let stream = del_cudarc::create_stream_in_current_context().unwrap();
    let dev = |v: &[f32]| CuVec::<f32>::from_slice(v).unwrap();
    let unitdepth_dev = CuVecMut::<f32>::from_slice(&[1f32; NUM_PIX]).unwrap();
    // the background is not zero to check that the pixels without points are kept
    let color_dev = CuVecMut::<f32>::from_slice(&vec![0.25f32; NUM_PIX * D]).unwrap();
    del_splat_cuda::splat_point::rasterize_zbuffer(
        stream,
        &dev(xyndcz),
        &dev(rgb),
        &unitdepth_dev,
        &color_dev,
        IMG_SHAPE_U32,
        D as u32,
    )
    .unwrap();
    let mut color_cpu = vec![[0.25f32; D]; NUM_PIX];
    del_splat_cpu::splat_point::rasterize(xyndcz, rgb, IMG_SHAPE.0, &mut color_cpu);
    assert!(color_cpu.iter().any(|c| c[0] != 0.25));
    assert_eq!(color_dev.copy_to_host().unwrap(), color_cpu.concat());
    // depth
    let mut unitdepth_cpu = vec![1f32; NUM_PIX];
    for p in xyndcz.chunks(3) {
        let is_inside =
            p[0] >= 0. && p[0] < IMG_SHAPE.0 as f32 && p[1] >= 0. && p[1] < IMG_SHAPE.1 as f32;
        if is_inside && p[2] > -1. && p[2] < 1. {
            let d = &mut unitdepth_cpu[p[1] as usize * IMG_SHAPE.0 + p[0] as usize];
            *d = d.min(1. - (p[2] + 1.) * 0.5);
        }
    }
    let unitdepth = unitdepth_dev.copy_to_host().unwrap();
    assert_close(&unitdepth, &unitdepth_cpu, 0., 1.0e-6, "unitdepth");
}
