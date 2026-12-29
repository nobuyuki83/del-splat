use del_dlpack::dlpack;
use pyo3::{types::PyModule, Bound, PyAny, PyResult, Python};

pub fn add_functions(_py: Python, m: &Bound<PyModule>) -> PyResult<()> {
    use pyo3::prelude::PyModuleMethods;
    m.add_function(pyo3::wrap_pyfunction!(splat_point_rasterize, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(splat_point_rasterize_zbuffer, m)?)?;
    Ok(())
}

#[pyo3::pyfunction]
pub fn splat_point_rasterize(
    _py: Python<'_>,
    pnt2pixxyndcz: &Bound<'_, PyAny>,
    pnt2rgb: &Bound<'_, PyAny>,
    pix2rgb: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let pnt2pixxyndcz = del_dlpack::get_managed_tensor_from_pyany(pnt2pixxyndcz)?;
    let pnt2rgb = del_dlpack::get_managed_tensor_from_pyany(pnt2rgb)?;
    let pix2rgb = del_dlpack::get_managed_tensor_from_pyany(pix2rgb)?;
    let num_pnt = del_dlpack::get_shape_tensor(pnt2pixxyndcz, 0).unwrap();
    let device = pnt2pixxyndcz.ctx.device_type;
    let img_width = del_dlpack::get_shape_tensor(pix2rgb, 1).unwrap();
    //
    del_dlpack::check_2d_tensor::<f32>(pnt2pixxyndcz, num_pnt, 3, device).unwrap();
    del_dlpack::check_2d_tensor::<f32>(pnt2rgb, num_pnt, 3, device).unwrap();
    del_dlpack::check_3d_tensor::<f32>(pix2rgb, -1, -1, 3, device).unwrap();
    //
    match device {
        dlpack::device_type_codes::CPU => {
            let pnt2pixxyndcz =
                unsafe { del_dlpack::slice_from_tensor_mut::<f32>(pnt2pixxyndcz) }.unwrap();
            let pnt2rgb = unsafe { del_dlpack::slice_from_tensor::<f32>(pnt2rgb) }.unwrap();
            let pix2rgb = unsafe { del_dlpack::slice_from_tensor_mut::<f32>(pix2rgb) }.unwrap();
            use slice_of_array::SliceNestExt;
            let pix2rgb: &mut [[f32; 3]] = pix2rgb.nest_mut();
            del_splat_cpu::splat_point::rasterize(
                pnt2pixxyndcz,
                pnt2rgb,
                img_width as usize,
                pix2rgb,
            );
        }
        _ => {
            todo!()
        }
    }
    Ok(())
}

#[pyo3::pyfunction]
pub fn splat_point_rasterize_zbuffer(
    _py: Python<'_>,
    pnt2pixxyndcz: &Bound<'_, PyAny>,
    pnt2rgb: &Bound<'_, PyAny>,
    pix2color: &Bound<'_, PyAny>,
    pix2unitdepth: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let pnt2pixxyndcz = del_dlpack::get_managed_tensor_from_pyany(pnt2pixxyndcz)?;
    let pnt2rgb = del_dlpack::get_managed_tensor_from_pyany(pnt2rgb)?;
    let pix2color = del_dlpack::get_managed_tensor_from_pyany(pix2color)?;
    let pix2unitdepth = del_dlpack::get_managed_tensor_from_pyany(pix2unitdepth)?;
    let num_pnt = del_dlpack::get_shape_tensor(pnt2pixxyndcz, 0).unwrap();
    let device = pnt2pixxyndcz.ctx.device_type;
    let img_width = del_dlpack::get_shape_tensor(pix2color, 1).unwrap();
    let img_height = del_dlpack::get_shape_tensor(pix2color, 0).unwrap();
    let num_channel = del_dlpack::get_shape_tensor(pix2color, 2).unwrap();
    //
    del_dlpack::check_2d_tensor::<f32>(pnt2pixxyndcz, num_pnt, 3, device).unwrap();
    del_dlpack::check_2d_tensor::<f32>(pnt2rgb, num_pnt, 3, device).unwrap();
    del_dlpack::check_3d_tensor::<f32>(pix2color, img_height, img_width, num_channel, device)
        .unwrap();
    del_dlpack::check_2d_tensor::<f32>(pix2unitdepth, img_height, img_width, device).unwrap();
    //
    match device {
        dlpack::device_type_codes::CPU => {
            let pnt2pixxyndcz =
                unsafe { del_dlpack::slice_from_tensor_mut::<f32>(pnt2pixxyndcz) }.unwrap();
            let pnt2rgb = unsafe { del_dlpack::slice_from_tensor::<f32>(pnt2rgb) }.unwrap();
            let pix2color = unsafe { del_dlpack::slice_from_tensor_mut::<f32>(pix2color) }.unwrap();
            use slice_of_array::SliceNestExt;
            match num_channel {
                3 => {
                    let pix2color: &mut [[f32; 3]] = pix2color.nest_mut();
                    del_splat_cpu::splat_point::rasterize(
                        pnt2pixxyndcz,
                        pnt2rgb,
                        img_width as usize,
                        pix2color,
                    );
                }
                4 => {
                    let pix2color: &mut [[f32; 4]] = pix2color.nest_mut();
                    del_splat_cpu::splat_point::rasterize(
                        pnt2pixxyndcz,
                        pnt2rgb,
                        img_width as usize,
                        pix2color,
                    );
                }
                _ => {
                    unreachable!()
                }
            }
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, cuvec_mut, stream};
            del_splat_cuda::splat_point::rasterize_zbuffer(
                stream(stream_ptr),
                &cuvec(pnt2pixxyndcz),
                &cuvec(pnt2rgb),
                &cuvec_mut(pix2unitdepth),
                &cuvec_mut(pix2color),
                (img_width as u32, img_height as u32),
                num_channel as u32,
            )
            .unwrap();
        }
        _ => {
            todo!()
        }
    }
    Ok(())
}
