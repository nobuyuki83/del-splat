fn main() -> anyhow::Result<()> {
    // let file_path = "C:/Users/nobuy/Downloads/ChilliPepperPlant.ply"; //"asset/dog.ply";
    let file_path = "asset/dog.ply";
    let (pnt2xyz, pnt2rgbdc, pnt2sh, pnt2op, pnt2scale, pnt2quat) = {
        let (mut pnt2xyz, pnt2rgbdc, pnt2sh, pnt2op, mut pnt2scale, pnt2quat) =
            del_splat_cpu::io_ply::read_3d_gauss_splat(file_path)?;
        use slice_of_array::SliceNestExt; // for nest
        let aabb3 = del_msh_cpu::vtx2xyz::aabb3(pnt2xyz.nest(), 0f32);
        let longest_edge = del_geo_core::aabb3::max_edge_size(&aabb3);
        let scale = 1.0 / longest_edge;
        let center = del_geo_core::aabb3::center(&aabb3);
        let num_pnt = pnt2xyz.len() / 3;
        for i_pnt in 0..num_pnt {
            pnt2xyz[i_pnt * 3] -= center[0];
            pnt2xyz[i_pnt * 3 + 1] -= center[1];
            pnt2xyz[i_pnt * 3 + 2] -= center[2];
            pnt2xyz[i_pnt * 3] *= scale;
            pnt2xyz[i_pnt * 3 + 1] *= scale;
            pnt2xyz[i_pnt * 3 + 2] *= scale;
            pnt2scale[i_pnt * 3] *= scale; // standard deviation
            pnt2scale[i_pnt * 3 + 1] *= scale; // standard deviation
            pnt2scale[i_pnt * 3 + 2] *= scale; // standard deviation
        }
        (pnt2xyz, pnt2rgbdc, pnt2sh, pnt2op, pnt2scale, pnt2quat)
    };
    let cam_pos = [0f32, 0f32, 2.0f32];
    // view-dependent color
    let mut pnt2rgb = vec![0f32; pnt2xyz.len()];
    del_splat_cpu::pnt2sh::to_rgb(&pnt2xyz, &pnt2rgbdc, &pnt2sh, 3, &cam_pos, &mut pnt2rgb);
    let img_shape = (600usize + 1, 1000usize + 1);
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

    use slice_of_array::SliceFlatExt; // for flat
    let num_pnt = pnt2xyz.len() / 3;
    let mut pnt2pixxyndcz = vec![0f32; num_pnt * 3];
    {
        // draw the centers of the Gaussians as points
        del_splat_cpu::splat_point::project(
            &pnt2xyz,
            &transform_world2ndc,
            img_shape,
            &mut pnt2pixxyndcz,
        );
        let mut pix2rgb = vec![[0f32; 3]; img_shape.0 * img_shape.1];
        del_splat_cpu::splat_point::rasterize(&pnt2pixxyndcz, &pnt2rgb, img_shape.0, &mut pix2rgb);
        del_canvas::write_png_from_float_image(
            "target/del_canvas_cpu__splat_gauss__pix.png",
            img_shape,
            3,
            pix2rgb.flat(),
        )?;
    }

    let mut pnt2pixcovinv = vec![0f32; num_pnt * 3];
    let mut pnt2pixaabb = vec![0f32; num_pnt * 4];
    del_splat_cpu::splat_gauss::project(
        &pnt2xyz,
        &pnt2quat,
        &pnt2scale,
        img_shape,
        &transform_world2ndc,
        &mut pnt2pixxyndcz,
        &mut pnt2pixcovinv,
        &mut pnt2pixaabb,
    );

    {
        let now = std::time::Instant::now();
        const TILE_SIZE: usize = 16;
        let (tile2idx, idx2pnt) = del_splat_cpu::tile_acceleration::tile2pnt_gauss::<usize>(
            &pnt2pixxyndcz,
            &pnt2pixaabb,
            img_shape,
            TILE_SIZE,
        );
        let mut pix2rgb = vec![[0f32; 3]; img_shape.0 * img_shape.1];
        del_splat_cpu::splat_gauss::rasterize_with_tile(
            &pnt2pixxyndcz,
            &pnt2pixcovinv,
            &pnt2pixaabb,
            &pnt2op,
            &pnt2rgb,
            TILE_SIZE,
            &tile2idx,
            &idx2pnt,
            img_shape.0,
            &mut pix2rgb,
        );
        println!("   Elapsed gaussian_tile: {:.2?}", now.elapsed());
        del_canvas::write_png_from_float_image(
            "target/del_canvas_cpu__splat_gauss_ply__tile.png",
            img_shape,
            3,
            pix2rgb.flat(),
        )?;
    }

    {
        println!("gaussian_naive");
        let now = std::time::Instant::now();
        let mut pix2rgb = vec![[0f32; 3]; img_shape.0 * img_shape.1];
        del_splat_cpu::splat_gauss::rasterize(
            &pnt2pixxyndcz,
            &pnt2pixcovinv,
            &pnt2pixaabb,
            &pnt2op,
            &pnt2rgb,
            img_shape.0,
            &mut pix2rgb,
        );
        println!("   Elapsed gaussian_naive: {:.2?}", now.elapsed());
        del_canvas::write_png_from_float_image(
            "target/del_canvas_cpu__splat_gauss_ply__naive.png",
            img_shape,
            3,
            pix2rgb.flat(),
        )?;
    }

    Ok(())
}
