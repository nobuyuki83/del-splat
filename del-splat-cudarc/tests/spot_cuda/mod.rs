//! Train 3D Gaussians on GPU to reproduce the images of Spot the cow.
//! This is shared by `tests/train_spot.rs` and `examples/04_train_spot.rs`

#[allow(dead_code)]
#[path = "../../../del-splat-cpu/tests/spot/mod.rs"]
pub mod spot;

use del_cudarc_sys::{cu::CUstream, CuVec};
use del_splat_cpu::splat_gaussian2::NDOF_GAUSS;
use del_splat_cudarc::{splat_gauss, tile_acceleration::Workspace};

const TILE_SIZE: u32 = 16;

pub struct Renderer {
    stream: CUstream,
    workspace: Workspace,
    img_size: usize,
}

impl Renderer {
    pub fn new(img_size: usize) -> Self {
        del_cudarc_sys::init_cuda_and_make_context(0).unwrap();
        Self {
            stream: del_cudarc_sys::create_stream_in_current_context().unwrap(),
            workspace: Workspace::new(),
            img_size,
        }
    }

    /// gradient of the mean squared error averaged over the views.
    /// The layout is the same as `del_splat_cpu::splat_gaussian2::diff_point2gauss`
    pub fn gradient(&mut self, point2gauss: &[f32], views: &[&spot::View]) -> Vec<f32> {
        let stream = self.stream;
        let n = point2gauss.len() / NDOF_GAUSS;
        let img_shape = (self.img_size as u32, self.img_size as u32);
        let num_val = self.img_size * self.img_size * 3;
        let columns = |cols: std::ops::Range<usize>| -> CuVec<f32> {
            let v: Vec<f32> = point2gauss
                .chunks(NDOF_GAUSS)
                .flat_map(|g| &g[cols.clone()])
                .copied()
                .collect();
            CuVec::from_slice(&v).unwrap()
        };
        let zeros = |n: usize| CuVec::<f32>::alloc_zeros(n, stream).unwrap();
        let (xyz, rgb, opacity) = (columns(0..3), columns(3..6), columns(6..7));
        let (scale, quat) = (columns(7..10), columns(10..14));
        let [xyndcz, covinv, aabb] = [3, 3, 4].map(|k| CuVec::<f32>::with_capacity(n * k).unwrap());
        // summed over the views
        let [dw_xyz, dw_rgb, dw_opacity, dw_scale, dw_rot] = [3, 3, 1, 3, 3].map(|k| zeros(n * k));
        for view in views {
            let world2ndc = CuVec::from_slice(&view.world2ndc).unwrap();
            splat_gauss::project(
                stream, &xyz, &scale, &quat, &xyndcz, &covinv, &aabb, &world2ndc, img_shape,
            )
            .unwrap();
            let (tile2idx, idx2pnt) = splat_gauss::tile2idx_idx2pnt(
                stream,
                img_shape,
                TILE_SIZE,
                &xyndcz,
                &aabb,
                &mut self.workspace,
            )
            .unwrap();
            let img = zeros(num_val);
            splat_gauss::rasterize_with_tile(
                stream, img_shape, &img, &xyndcz, &covinv, &aabb, &opacity, &rgb, TILE_SIZE,
                &tile2idx, &idx2pnt,
            )
            .unwrap();
            let coeff = 2. / (num_val * views.len()) as f32;
            let dw_img: Vec<f32> = img
                .copy_to_host()
                .unwrap()
                .iter()
                .zip(&view.target)
                .map(|(a, b)| coeff * (a - b))
                .collect();
            let (dw_xy, dw_covinv) = (zeros(n * 2), zeros(n * 3));
            splat_gauss::rasterize_with_tile_backward(
                stream,
                img_shape,
                &CuVec::from_slice(&dw_img).unwrap(),
                &xyndcz,
                &covinv,
                &aabb,
                &opacity,
                &rgb,
                TILE_SIZE,
                &tile2idx,
                &idx2pnt,
                &dw_xy,
                &dw_covinv,
                &dw_opacity,
                &dw_rgb,
            )
            .unwrap();
            splat_gauss::project_backward(
                stream, &xyz, &scale, &quat, &covinv, &world2ndc, img_shape, &dw_xy, &dw_covinv,
                &dw_xyz, &dw_scale, &dw_rot,
            )
            .unwrap();
        }
        let grads = [
            (&dw_xyz, 3),
            (&dw_rgb, 3),
            (&dw_opacity, 1),
            (&dw_scale, 3),
            (&dw_rot, 3),
        ]
        .map(|(a, k)| (a.copy_to_host().unwrap(), k));
        let mut out = Vec::with_capacity(point2gauss.len());
        for i in 0..n {
            grads
                .iter()
                .for_each(|(a, k)| out.extend(&a[i * k..(i + 1) * k]));
            out.push(0.);
        }
        out
    }
}
