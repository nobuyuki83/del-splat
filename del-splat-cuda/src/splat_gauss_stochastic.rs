//! Rasterization of 2D Gaussians with stochastic transparency, which needs neither sorting nor tiles.
//! "StochasticSplats: Stochastic Rasterization for Sorting-Free 3D Gaussian Splatting"
//! (Kheradmand et al., ICCV 2025)

use del_cudarc::{cu::CUstream, CuVec, CuVecMut};

/// rasterize 2D Gaussians, which are the output of [`crate::splat_gauss::project`].
/// `pix2rgb` should be initialized, because the color is added to it
///
/// For each sample, a Gaussian covers a pixel as an opaque one with the probability of its alpha,
/// and the nearest one is drawn. The average of the samples converges to the image of
/// [`crate::splat_gauss::rasterize_with_tile`], and the noise is proportional to `1/sqrt(num_sample)`.
/// The depth of a Gaussian is that of its center, which is the same as the sorted rasterization.
///
/// * `num_sample` - number of the samples to average for each pixel. The time is proportional to it
/// * `seed` - change this for each frame to have different noise
#[allow(clippy::too_many_arguments)]
pub fn rasterize(
    stream: CUstream,
    img_shape: (u32, u32),
    pix2rgb: &CuVecMut<f32>,
    pnt2pixxydepth: &CuVec<f32>,
    pnt2pixconvinv: &CuVec<f32>,
    pnt2pixaabb: &CuVec<f32>,
    pnt2opacity: &CuVec<f32>,
    pnt2rgb: &CuVec<f32>,
    num_sample: u32,
    seed: u32,
) -> anyhow::Result<()> {
    let msg = anyhow::Error::msg::<String>;
    let num_pnt = pnt2opacity.n;
    let num_pix = img_shape.0 as usize * img_shape.1 as usize;
    anyhow::ensure!(num_sample > 0, "num_sample should be larger than 0");
    anyhow::ensure!(pix2rgb.n == num_pix * 3);
    anyhow::ensure!(pnt2pixxydepth.n == num_pnt * 3);
    anyhow::ensure!(pnt2pixconvinv.n == num_pnt * 3);
    anyhow::ensure!(pnt2pixaabb.n == num_pnt * 4);
    anyhow::ensure!(pnt2rgb.n == num_pnt * 3);
    if num_pnt == 0 || num_pix == 0 {
        return Ok(());
    }
    let num_pnt = u32::try_from(num_pnt)?;
    let num_pix = u32::try_from(num_pix)?;
    let get_function = |name: &'static str| {
        del_cudarc::cache_func::get_function_cached(
            "del_splat::splat_gauss_stochastic",
            crate::kernels::get("splat_gauss_stochastic").unwrap(),
            name,
        )
        .map_err(msg)
    };
    let fnc_splat = get_function("splat_sample")?;
    let fnc_resolve = get_function("resolve_sample")?;
    let config = |num_thread, fnc| {
        del_cudarc::LaunchConfig::from_num_thread_for_max_occupancy(num_thread, fnc, 0, 0)
            .map_err(msg)
    };
    // the first row of each splat in the list of the rows of all the splats
    let pnt2row = {
        let pnt2cnt = CuVecMut::<u32>::alloc_zeros(num_pnt as usize + 1, stream).map_err(msg)?;
        let fnc_count = get_function("count_row")?;
        let mut builder = del_cudarc::Builder::new(stream);
        builder.arg_u32(num_pnt);
        builder.arg_dptr(pnt2pixaabb.dptr);
        builder.arg_u32(img_shape.0);
        builder.arg_u32(img_shape.1);
        builder.arg_dptr(pnt2cnt.dptr);
        builder
            .launch_kernel(fnc_count, config(num_pnt, fnc_count)?)
            .map_err(msg)?;
        let pnt2row = CuVecMut::<u32>::with_capacity(num_pnt as usize + 1).map_err(msg)?;
        del_cudarc::cumsum::exclusive_scan(stream, &pnt2cnt, &pnt2row);
        pnt2row
    };
    let num_row = pnt2row.last().map_err(msg)?;
    if num_row == 0 {
        return Ok(());
    }
    let pix2key = CuVecMut::<u64>::alloc_zeros(num_pix as usize, stream).map_err(msg)?;
    for i_sample in 0..num_sample {
        {
            let mut builder = del_cudarc::Builder::new(stream);
            builder.arg_u32(num_row);
            builder.arg_u32(num_pnt);
            builder.arg_dptr(pnt2row.dptr);
            builder.arg_dptr(pnt2pixxydepth.dptr);
            builder.arg_dptr(pnt2pixconvinv.dptr);
            builder.arg_dptr(pnt2pixaabb.dptr);
            builder.arg_dptr(pnt2opacity.dptr);
            builder.arg_u32(img_shape.0);
            builder.arg_u32(img_shape.1);
            builder.arg_u32(i_sample);
            builder.arg_u32(seed);
            builder.arg_dptr(pix2key.dptr);
            builder
                .launch_kernel(fnc_splat, config(num_row, fnc_splat)?)
                .map_err(msg)?;
        }
        {
            let mut builder = del_cudarc::Builder::new(stream);
            builder.arg_u32(num_pix);
            builder.arg_dptr(pix2key.dptr);
            builder.arg_dptr(pnt2rgb.dptr);
            builder.arg_f32(1f32 / num_sample as f32);
            builder.arg_dptr(pix2rgb.dptr);
            builder
                .launch_kernel(fnc_resolve, config(num_pix, fnc_resolve)?)
                .map_err(msg)?;
        }
    }
    Ok(())
}
