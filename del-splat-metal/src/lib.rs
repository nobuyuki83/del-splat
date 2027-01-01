#![cfg(target_os = "macos")]

//! Metal implementation of the splatting. The modules and the functions have the same names as `del_splat_cuda`.
//!
//! * The functions only put the kernels in the [`Stream`]. [`MtlVec::copy_to_host`] waits for them
//! * The size of the arrays is checked, but the indices in them are not

mod kernels;
mod mtlvec;
pub mod pnt2sh;
pub mod scan;
pub mod sort;
pub mod splat_gauss;
mod stream;
pub mod tile_acceleration;

pub use mtlvec::{MtlVec, MtlVecMut};
pub use stream::Stream;
