//! Source code of the kernels, which are compiled at run time so that Xcode is not necessary for the build

/// * `module` - name of the file in the `metal` directory
pub(crate) fn get(module: &str) -> Option<&'static str> {
    match module {
        "array1d" => Some(include_str!("../metal/array1d.metal")),
        "pnt2sh" => Some(include_str!("../metal/pnt2sh.metal")),
        "splat_gauss" => Some(include_str!("../metal/splat_gauss.metal")),
        "tile_acceleration" => Some(include_str!("../metal/tile_acceleration.metal")),
        _ => None,
    }
}
