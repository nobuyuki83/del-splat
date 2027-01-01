#![cfg(target_os = "macos")]

//! Metal implementation of the splatting. The modules and the functions have the same names as `del_splat_cuda`.
//!
//! * The functions only put the kernels in the [`Stream`]. [`MtlVec::copy_to_host`] waits for them
//! * The size of the arrays is checked, but the indices in them are not

mod kernels;
pub mod pnt2sh;
pub mod splat_gauss;
pub mod tile_acceleration;

pub use del_objc2_metal;
pub use del_objc2_metal::{MtlVec, MtlVecMut, Stream};
