use num_traits::cast::AsPrimitive;

fn main() -> anyhow::Result<()> {
    // let path = "/Users/nobuyuki/project/juice_box1.ply";
    let file_path = "asset/juice_box.ply";
    let (pnt2xyz, pnt2rgb) = del_splat_cpu::io_ply::read_xyzrgb::<_>(file_path)?;
    use slice_of_array::SliceNestExt; // for nest
    let aabb3 = del_msh_cpu::vtx2xyz::aabb3(pnt2xyz.nest(), 0f32);
    let aabb3: [f32; 6] = aabb3.map(|v| v.as_());
    let img_shape = (1600usize + 1, 960usize + 1);
    let transform_world2ndc = {
        let cam_proj = del_geo_core::mat4_col_major::camera_perspective_blender(
            img_shape.0 as f32 / img_shape.1 as f32,
            50f32,
            0.1,
            3.0,
            true,
        );
        let cam_modelview = del_geo_core::mat4_col_major::camera_external_blender(
            &[
                (aabb3[0] + aabb3[3]) * 0.5f32,
                (aabb3[1] + aabb3[4]) * 0.5f32,
                (aabb3[2] + aabb3[5]) * 0.5f32 + 1.4f32,
            ],
            0f32,
            0f32,
            0f32,
        );
        del_geo_core::mat4_col_major::mult_mat_col_major(&cam_proj, &cam_modelview)
    };
    let radius = 0.0015;
    let (pnt2pixxyndcz, pnt2pixrad) = {
        let num_pnt = pnt2xyz.len() / 3;
        let mut pnt2pixxyndcz = vec![0f32; num_pnt * 3];
        let mut pnt2pixrad = vec![0f32; num_pnt];
        del_splat_cpu::splat_circle::project(
            &pnt2xyz,
            radius,
            &transform_world2ndc,
            img_shape,
            &mut pnt2pixxyndcz,
            &mut pnt2pixrad,
        );
        (pnt2pixxyndcz, pnt2pixrad)
    };
    dbg!(&pnt2pixxyndcz[0..100]);
    dbg!(&pnt2pixrad[0..100]);
    {
        let mut pix2rgb = vec![[0f32; 4]; img_shape.0 * img_shape.1];
        del_splat_cpu::splat_point::rasterize(&pnt2pixxyndcz, &pnt2rgb, img_shape.0, &mut pix2rgb);
        use ::slice_of_array::SliceFlatExt; // for flat
        del_canvas::write_png_from_float_image(
            "target/del_canvas_cpu__splat_sphere__pix_sort_z.png",
            img_shape,
            pix2rgb[0].len(),
            pix2rgb.flat(),
        )?;
    }
    {
        let now = std::time::Instant::now();
        let mut pix2rgb = vec![[0f32; 3]; img_shape.0 * img_shape.1];
        del_splat_cpu::splat_circle::rasterize(
            &pnt2pixxyndcz,
            &pnt2pixrad,
            &pnt2rgb,
            img_shape.0,
            &mut pix2rgb,
        );
        use ::slice_of_array::SliceFlatExt; // for flat
        del_canvas::write_png_from_float_image(
            "target/del_canvas_cpu__splat_sphere__sort_z.png",
            img_shape,
            3,
            pix2rgb.flat(),
        )?;
        println!(
            "   Elapsed splat circles without acceleration: {:.2?}",
            now.elapsed()
        );
    }

    // draw circles with tiles
    let now = std::time::Instant::now();
    const TILE_SIZE: usize = 16;
    let (tile2ind, ind2pnt) = del_splat_cpu::tile_acceleration::tile2pnt_circle(
        &pnt2pixxyndcz,
        &pnt2pixrad,
        img_shape,
        TILE_SIZE,
    );
    //
    println!("   Elapsed tile2pnt: {:.2?}", now.elapsed());
    let now = std::time::Instant::now();
    let mut img_data = vec![[0f32, 0f32, 0f32]; img_shape.0 * img_shape.1];
    del_canvas::rasterize::aabb3::wireframe_dda(
        &mut img_data,
        img_shape,
        &transform_world2ndc,
        &aabb3,
        [1.0, 1.0, 1.0],
    );
    del_splat_cpu::splat_circle::rasterize_with_tile(
        &pnt2pixxyndcz,
        &pnt2pixrad,
        &pnt2rgb,
        TILE_SIZE,
        &tile2ind,
        &ind2pnt,
        img_shape.0,
        &mut img_data,
    );
    use ::slice_of_array::SliceFlatExt; // for flat
    del_canvas::write_png_from_float_image(
        "target/del_canvas_cpu__splat_sphere__tile.png",
        img_shape,
        3,
        img_data.flat(),
    )?;
    println!("   Elapsed gaussian_tile: {:.2?}", now.elapsed());
    Ok(())
}
