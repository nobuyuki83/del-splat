//! Draw the 3D Gaussians in a PLY file on the GPU of Mac, and measure the time for each frame.
//! `cargo run --release -p del-splat-metal --example 01_splat_gauss -- [path of the PLY file] [scale of the image]`

#[cfg(not(target_os = "macos"))]
fn main() {
    println!("This example works only on macOS");
}

#[cfg(target_os = "macos")]
fn main() -> anyhow::Result<()> {
    use del_splat_metal::{
        pnt2sh, splat_gauss, tile_acceleration::Workspace, MtlVec, MtlVecMut, Stream,
    };
    use slice_of_array::SliceNestExt;
    const TILE_SIZE: u32 = 16;
    const NUM_FRAME: usize = 100;
    let mut args = std::env::args().skip(1);
    let path = args.next().unwrap_or("asset/dog.ply".into());
    let img_scale: u32 = args.next().map_or(Ok(1), |v| v.parse())?;
    let (mut xyz, rgbdc, sh, opacity, mut scale, quat) =
        del_splat_cpu::io_ply::read_3d_gauss_splat(&path)?;
    {
        // fit to the unit cube
        let aabb3 = del_msh_cpu::vtx2xyz::aabb3(xyz.nest(), 0f32);
        let s = 1.0 / del_geo_core::aabb3::max_edge_size(&aabb3);
        let center = del_geo_core::aabb3::center(&aabb3);
        for p in xyz.chunks_mut(3) {
            (0..3).for_each(|k| p[k] = (p[k] - center[k]) * s);
        }
        scale.iter_mut().for_each(|v| *v *= s);
    }
    let num_pnt = opacity.len();
    let img_shape = (600 * img_scale + 1, 1000 * img_scale + 1);
    let cam_pos = [0f32, 0f32, 2f32];
    let world2ndc = {
        use del_geo_core::mat4_col_major::*;
        let aspect = img_shape.0 as f32 / img_shape.1 as f32;
        let cam_proj = camera_perspective_blender(aspect, 50f32, 0.1, 2.0, true);
        let cam_modelview = camera_external_blender(&cam_pos, 0f32, 0f32, 0f32);
        mult_mat_col_major(&cam_proj, &cam_modelview)
    };
    let stream = &mut Stream::new()?;
    let xyz = MtlVec::from_slice(stream, &xyz)?;
    let rgbdc = MtlVec::from_slice(stream, &rgbdc)?;
    let sh = MtlVec::from_slice(stream, &sh)?;
    let opacity = MtlVec::from_slice(stream, &opacity)?;
    let scale = MtlVec::from_slice(stream, &scale)?;
    let quat = MtlVec::from_slice(stream, &quat)?;
    let rgb = MtlVecMut::<f32>::zeros(stream, num_pnt * 3)?;
    let xyndcz = MtlVecMut::<f32>::zeros(stream, num_pnt * 3)?;
    let covinv = MtlVecMut::<f32>::zeros(stream, num_pnt * 3)?;
    let aabb = MtlVecMut::<f32>::zeros(stream, num_pnt * 4)?;
    let pix2rgb = MtlVecMut::<f32>::zeros(stream, (img_shape.0 * img_shape.1 * 3) as usize)?;
    let mut workspace = Workspace::new();
    let mut times = vec![];
    // The steps are [projection and color, tile list, rasterization]. If `is_step` is true, wait for
    // the GPU after each step to measure its time. This is slower than waiting only at the end of the frame
    for is_step in [false, true] {
        for i_frame in 0..NUM_FRAME + 10 {
            let mut time = [std::time::Instant::now(); 4];
            splat_gauss::project(
                stream, &xyz, &scale, &quat, &xyndcz, &covinv, &aabb, &world2ndc, img_shape,
            )?;
            pnt2sh::to_rgb_visible(
                stream, &xyz, &rgbdc, &sh, 3, &cam_pos, &aabb, img_shape, &rgb,
            )?;
            if is_step {
                stream.synchronize()?;
            }
            time[1] = std::time::Instant::now();
            let (tile2idx, idx2pnt) = splat_gauss::tile2idx_idx2pnt(
                stream,
                img_shape,
                TILE_SIZE,
                &xyndcz,
                &aabb,
                &mut workspace,
            )?;
            if is_step {
                stream.synchronize()?;
            }
            time[2] = std::time::Instant::now();
            pix2rgb.fill(stream, 0.)?;
            splat_gauss::rasterize_with_tile(
                stream, img_shape, &pix2rgb, &xyndcz, &covinv, &opacity, &rgb, TILE_SIZE, tile2idx,
                idx2pnt,
            )?;
            stream.synchronize()?;
            time[3] = std::time::Instant::now();
            // the first frames include the compilation of the kernels
            if i_frame >= 10 {
                let ms = |i: usize, j: usize| (time[j] - time[i]).as_secs_f64() * 1e3;
                times.push([ms(0, 3), ms(0, 1), ms(1, 2), ms(2, 3)]);
            }
        }
    }
    let median = |times: &[[f64; 4]], k: usize| {
        let mut v: Vec<f64> = times.iter().map(|t| t[k]).collect();
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let (frame, step) = times.split_at(NUM_FRAME);
    println!(
        "{path}: {num_pnt} points, {} x {} pixels",
        img_shape.0, img_shape.1
    );
    println!("   frame: {:.2} ms (median)", median(frame, 0));
    println!(
        "   steps: projection and color {:.2} ms, tile list {:.2} ms, rasterization {:.2} ms",
        median(step, 1),
        median(step, 2),
        median(step, 3)
    );
    let path_out = "target/del_splat_metal__01_splat_gauss.png";
    std::fs::create_dir_all("target")?;
    del_canvas::write_png_from_float_image(
        path_out,
        (img_shape.0 as usize, img_shape.1 as usize),
        3,
        &pix2rgb.copy_to_host(stream)?,
    )?;
    println!("   image: {path_out}");
    Ok(())
}
