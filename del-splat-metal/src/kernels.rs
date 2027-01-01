//! Source code of the kernels, which are compiled at run time so that Xcode is not necessary for the build

use del_objc2_metal::Module;

pub(crate) const PNT2SH: Module = Module {
    name: "pnt2sh",
    source: include_str!("../metal/pnt2sh.metal"),
};

pub(crate) const SPLAT_GAUSS: Module = Module {
    name: "splat_gauss",
    source: include_str!("../metal/splat_gauss.metal"),
};

pub(crate) const TILE_ACCELERATION: Module = Module {
    name: "tile_acceleration",
    source: include_str!("../metal/tile_acceleration.metal"),
};
