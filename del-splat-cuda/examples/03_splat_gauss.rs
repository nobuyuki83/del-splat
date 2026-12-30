use del_cudarc::{cu, CuVec, CuVecMut};

/// number of the samples to average for each pixel, if it is not in the command line
const NUM_SAMPLE_DEFAULT: u32 = 16;

/// The argument is the number of the samples of the stochastic rendering, e.g.,
/// `cargo run --release --manifest-path del-splat-cuda/Cargo.toml --example 03_splat_gauss -- 64`
fn main() -> anyhow::Result<()> {
    let num_sample = match std::env::args().nth(1) {
        Some(arg) => arg
            .parse::<u32>()
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| anyhow::anyhow!("not a positive number of samples: {arg}"))?,
        None => NUM_SAMPLE_DEFAULT,
    };
    let file_path = "asset/dog.ply";
    let pnt2gauss = del_splat_cpu::io_ply::read_3d_gauss_splat::<_>(file_path)?;
    let pnt2xyz = pnt2gauss.0;
    let pnt2rgbdc = pnt2gauss.1;
    let pnt2sh = pnt2gauss.2;
    let pnt2opacity = pnt2gauss.3;
    let pnt2scale = pnt2gauss.4;
    let pnt2quat = pnt2gauss.5;
    // pnt2gs3.iter().enumerate().for_each(|(i_pnt, a)| { dbg!(i_pnt, a.xyz); } );
    use slice_of_array::SliceNestExt; // for nest
    let aabb3 = del_msh_cpu::vtx2xyz::aabb3(pnt2xyz.nest(), 0f32);
    let img_shape = (800usize + 1, 1200usize + 1);
    let cam_pos = [
        (aabb3[0] + aabb3[3]) * 0.5f32,
        (aabb3[1] + aabb3[4]) * 0.5f32,
        (aabb3[2] + aabb3[5]) * 0.5f32 + 1.4f32,
    ];
    let transform_world2ndc = {
        let cam_proj = del_geo_core::mat4_col_major::camera_perspective_blender(
            img_shape.0 as f32 / img_shape.1 as f32,
            50f32,
            0.1,
            2.0,
            true,
        );
        let cam_modelview =
            del_geo_core::mat4_col_major::camera_external_blender(&cam_pos, 0f32, 0f32, 0f32);
        del_geo_core::mat4_col_major::mult_mat_col_major(&cam_proj, &cam_modelview)
    };
    // --------------------------
    // below: cuda code from here
    del_cudarc::cache_func::clear();
    let (dev, _ctx) = del_cudarc::init_cuda_and_make_context(0).unwrap();
    {
        let stream = del_cudarc::create_stream_in_current_context().unwrap();
        //
        let transform_world2ndc_dev = CuVec::<f32>::from_slice(&transform_world2ndc).unwrap();
        let pnt2xyz_dev = CuVec::<f32>::from_slice(&pnt2xyz).unwrap();
        let pnt2scale_dev = CuVec::<f32>::from_slice(&pnt2scale).unwrap();
        let pnt2quat_dev = CuVec::<f32>::from_slice(&pnt2quat).unwrap();
        let pnt2opacity_dev = CuVec::<f32>::from_slice(&pnt2opacity).unwrap();
        let num_pnt = pnt2xyz.len() / 3;
        // view-dependent color
        let pnt2rgb_dev = CuVecMut::<f32>::with_capacity(num_pnt * 3).unwrap();
        del_splat_cuda::pnt2sh::to_rgb(
            stream,
            &pnt2xyz_dev,
            &CuVec::<f32>::from_slice(&pnt2rgbdc).unwrap(),
            &CuVec::<f32>::from_slice(&pnt2sh).unwrap(),
            3,
            &cam_pos,
            &pnt2rgb_dev,
        )?;
        let pnt2rgb = pnt2rgb_dev.copy_to_host().unwrap();
        //
        let pnt2pixxydepth_dev = CuVecMut::<f32>::with_capacity(num_pnt * 3).unwrap();
        let pnt2pixconvinv_dev = CuVecMut::<f32>::with_capacity(num_pnt * 3).unwrap();
        let pnt2pixaabb_dev = CuVecMut::<f32>::with_capacity(num_pnt * 4).unwrap();
        del_splat_cuda::splat_gauss::project(
            stream,
            &pnt2xyz_dev,
            &pnt2scale_dev,
            &pnt2quat_dev,
            &pnt2pixxydepth_dev,
            &pnt2pixconvinv_dev,
            &pnt2pixaabb_dev,
            &transform_world2ndc_dev,
            (img_shape.0 as u32, img_shape.1 as u32),
        )?;

        let now = std::time::Instant::now();
        let tile_size = 16usize;
        let mut workspace = del_splat_cuda::tile_acceleration::Workspace::new();
        let (_tile2idx_dev, _idx2pnt_dev) = del_splat_cuda::splat_gauss::tile2idx_idx2pnt(
            stream,
            (img_shape.0 as u32, img_shape.1 as u32),
            tile_size as u32,
            &pnt2pixxydepth_dev,
            &pnt2pixaabb_dev,
            &mut workspace,
        )
        .unwrap();
        println!(
            "   Elapsed rasterize on GPU with tile: {:.2?}",
            now.elapsed()
        );
        let (tile2idx_dev, idx2pnt_dev) = del_splat_cuda::splat_gauss::tile2idx_idx2pnt(
            stream,
            (img_shape.0 as u32, img_shape.1 as u32),
            tile_size as u32,
            &pnt2pixxydepth_dev,
            &pnt2pixaabb_dev,
            &mut workspace,
        )
        .unwrap();
        println!(
            "   Elapsed rasterize on GPU with tile: {:.2?}",
            now.elapsed()
        );

        {
            let now = std::time::Instant::now();
            let pix2rgb_dev =
                CuVecMut::<f32>::alloc_zeros(img_shape.0 * img_shape.1 * 3, stream).unwrap();
            del_splat_cuda::splat_gauss::rasterize_with_tile(
                stream,
                (img_shape.0 as u32, img_shape.1 as u32),
                &pix2rgb_dev,
                &pnt2pixxydepth_dev,
                &pnt2pixconvinv_dev,
                &pnt2opacity_dev,
                &pnt2rgb_dev,
                tile_size as u32,
                &tile2idx_dev,
                &idx2pnt_dev,
            )?;
            println!(
                "   Elapsed rasterize on GPU with tile: {:.2?}",
                now.elapsed()
            );
            let pix2rgb = pix2rgb_dev.copy_to_host().unwrap();
            del_canvas::write_png_from_float_image(
                "target/del_canvas_cuda__03_splat_gauss.png",
                img_shape,
                3,
                &pix2rgb,
            )?;

            // stochastic rendering without sorting and tiles
            let now = std::time::Instant::now();
            let pix2rgb_dev =
                CuVecMut::<f32>::alloc_zeros(img_shape.0 * img_shape.1 * 3, stream).unwrap();
            del_splat_cuda::splat_gauss_stochastic::rasterize(
                stream,
                (img_shape.0 as u32, img_shape.1 as u32),
                &pix2rgb_dev,
                &pnt2pixxydepth_dev,
                &pnt2pixconvinv_dev,
                &pnt2pixaabb_dev,
                &pnt2opacity_dev,
                &pnt2rgb_dev,
                num_sample,
                0,
            )?;
            let elapsed = now.elapsed();
            let pix2rgb_stochastic = pix2rgb_dev.copy_to_host().unwrap();
            let mse = pix2rgb
                .iter()
                .zip(&pix2rgb_stochastic)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f32>()
                / pix2rgb.len() as f32;
            println!(
                "   Elapsed stochastic rasterize on GPU with {num_sample} samples: {elapsed:.2?}, PSNR to the sorted one: {:.2} dB",
                -10f32 * mse.log10()
            );
            del_canvas::write_png_from_float_image(
                "target/del_canvas_cuda__03_splat_gauss__stochastic.png",
                img_shape,
                3,
                &pix2rgb_stochastic,
            )?;
        }

        {
            // check tile2pnt
            let pnt2pixaabb = pnt2pixaabb_dev.copy_to_host().unwrap();
            let pnt2pixxydepth = pnt2pixxydepth_dev.copy_to_host().unwrap();
            let (tile2idx_cpu, idx2pnt_cpu) = del_splat_cpu::tile_acceleration::tile2pnt_gauss(
                &pnt2pixxydepth,
                &pnt2pixaabb,
                img_shape,
                tile_size,
            );
            {
                // assert tile2idx
                let tile2idx_gpu = tile2idx_dev.copy_to_host().unwrap();
                tile2idx_gpu
                    .iter()
                    .zip(tile2idx_cpu.iter())
                    .for_each(|(&a, &b)| {
                        // println!("{} {}", a,b);
                        assert_eq!(a, b);
                    });
            }
            {
                // assert idx2pnt
                let idx2pnt_gpu = idx2pnt_dev.copy_to_host().unwrap();
                idx2pnt_gpu
                    .iter()
                    .zip(idx2pnt_cpu.iter())
                    .for_each(|(&a, &b)| {
                        // println!("{} {} {} {}", a,b, pnt2splat2[a as usize].ndc_z, pnt2splat2[b as usize].ndc_z);
                        assert_eq!(a, b);
                    });
            }
        }

        {
            // cpu rendering from Vec<Splat2>
            let pnt2pixxydepth = pnt2pixxydepth_dev.copy_to_host().unwrap();
            let pnt2pixconvinv = pnt2pixconvinv_dev.copy_to_host().unwrap();
            let pnt2pixaabb = pnt2pixaabb_dev.copy_to_host().unwrap();
            println!("gaussian_naive without tile acceleration");
            let now = std::time::Instant::now();
            let mut pix2rgb = vec![[0f32; 3]; img_shape.0 * img_shape.1];
            del_splat_cpu::splat_gauss::rasterize(
                &pnt2pixxydepth,
                &pnt2pixconvinv,
                &pnt2pixaabb,
                &pnt2opacity,
                &pnt2rgb,
                img_shape.0,
                &mut pix2rgb,
            );
            use slice_of_array::SliceFlatExt; // for flat
            del_canvas::write_png_from_float_image(
                "target/del_canvas_cuda__03_splat_gauss__cpu.png",
                img_shape,
                3,
                pix2rgb.flat(),
            )?;
            println!(
                "   Elapsed gaussian_naive from Vec<Splat2>: {:.2?}",
                now.elapsed()
            );
        }
        del_cudarc::cuda_check!(cu::cuStreamDestroy_v2(stream)).unwrap();
    }
    del_cudarc::cuda_check!(cu::cuDevicePrimaryCtxRelease_v2(dev)).unwrap();
    Ok(())
}
