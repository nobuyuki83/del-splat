//! CUDA implementation of the splatting, callable from Rust.
//!
//! * `kernels` has the fatbins compiled from `cuda/*.cu` by `build.rs`
//! * The other modules launch these kernels. The first argument `stream` is a stream in the current CUDA context

pub use del_cudarc;

pub mod kernels;
pub mod pnt2sh;
pub mod splat_circle;
pub mod splat_gauss;
pub mod splat_gauss_stochastic;
pub mod splat_point;
pub mod tile_acceleration;
