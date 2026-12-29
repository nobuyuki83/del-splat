use del_dlpack::dlpack;
use pyo3::{types::PyModule, Bound, PyAny, PyResult, Python};

pub fn add_functions(_py: Python, m: &Bound<PyModule>) -> PyResult<()> {
    use pyo3::prelude::PyModuleMethods;
    m.add_function(pyo3::wrap_pyfunction!(splat_circle_project, m)?)?;
    Ok(())
}

#[pyo3::pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn splat_circle_project(
    _py: Python<'_>,
    pnt2xyz: &Bound<'_, PyAny>,
    radius: f32,
    transform_world2ndc: &Bound<'_, PyAny>,
    img_shape: (usize, usize),
    pnt2pixxyndcz: &Bound<'_, PyAny>,
    pnt2pixrad: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let pnt2xyz = del_dlpack::get_managed_tensor_from_pyany(pnt2xyz)?;
    let transform_world2ndc = del_dlpack::get_managed_tensor_from_pyany(transform_world2ndc)?;
    let pnt2pixxyndcz = del_dlpack::get_managed_tensor_from_pyany(pnt2pixxyndcz)?;
    let pnt2pixrad = del_dlpack::get_managed_tensor_from_pyany(pnt2pixrad)?;
    let num_pnt = del_dlpack::get_shape_tensor(pnt2xyz, 0).unwrap();
    let device = pnt2xyz.ctx.device_type;
    //
    del_dlpack::check_2d_tensor::<f32>(pnt2xyz, num_pnt, 3, device).unwrap();
    del_dlpack::check_1d_tensor::<f32>(transform_world2ndc, 16, device).unwrap();
    del_dlpack::check_2d_tensor::<f32>(pnt2pixxyndcz, num_pnt, 3, device).unwrap();
    del_dlpack::check_1d_tensor::<f32>(pnt2pixrad, num_pnt, device).unwrap();
    //
    match device {
        dlpack::device_type_codes::CPU => {
            let pnt2xyz = unsafe { del_dlpack::slice_from_tensor::<f32>(pnt2xyz) }.unwrap();
            let transform_world2ndc =
                unsafe { del_dlpack::slice_from_tensor::<f32>(transform_world2ndc) }.unwrap();
            let transform_world2ndc = arrayref::array_ref![transform_world2ndc, 0, 16];
            let pnt2pixxyndcz =
                unsafe { del_dlpack::slice_from_tensor_mut::<f32>(pnt2pixxyndcz) }.unwrap();
            let pnt2pixrad =
                unsafe { del_dlpack::slice_from_tensor_mut::<f32>(pnt2pixrad) }.unwrap();
            del_splat_cpu::splat_circle::project(
                pnt2xyz,
                radius,
                transform_world2ndc,
                img_shape,
                pnt2pixxyndcz,
                pnt2pixrad,
            );
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, cuvec_mut, stream};
            del_splat_cuda::splat_circle::project(
                stream(stream_ptr),
                &cuvec(pnt2xyz),
                &cuvec_mut(pnt2pixxyndcz),
                &cuvec_mut(pnt2pixrad),
                &cuvec(transform_world2ndc),
                (img_shape.0 as u32, img_shape.1 as u32),
                radius,
            )
            .unwrap();
        }
        _ => {
            todo!()
        }
    }
    Ok(())
}
