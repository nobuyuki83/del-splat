//! Train 3D Gaussians to reproduce the images of a triangle mesh (Spot the cow by Keenan Crane).
//! This is shared by `tests/train_spot.rs` and `examples/cpu_train_spot.rs`,
//! and also by `del-splat-cudarc/tests/spot_cuda/mod.rs`

use del_splat_cpu::splat_gaussian2 as gs;
use del_splat_cpu::splat_gaussian2::NDOF_GAUSS;
use rand::Rng;

type Image = Vec<f32>;

pub struct View {
    pub world2ndc: [f32; 16],
    pub target: Image,
}

/// camera orbiting around the origin
fn camera(azimuth_deg: f32, elevation_deg: f32) -> [f32; 16] {
    use del_geo_core::mat4_col_major as mat4;
    let deg2rad = std::f32::consts::PI / 180.;
    let projection = mat4::camera_perspective_blender(1f32, 30f32, 0.5, 6.0, true);
    let rot = mat4::mult_mat_col_major(
        &mat4::from_rot_x(elevation_deg * deg2rad),
        &mat4::from_rot_y(-azimuth_deg * deg2rad),
    );
    let modelview = mat4::mult_mat_col_major(&mat4::from_translate(&[0., 0., -2.8]), &rot);
    mat4::mult_mat_col_major(&projection, &modelview)
}

pub struct Spot {
    tri2vtx: Vec<[usize; 3]>,
    vtx2xyz: Vec<[f32; 3]>,
    vtx2uv: Vec<[f32; 2]>,
    node2tri_btree: Vec<[usize; 3]>,
    node2aabb: Vec<[f32; 6]>,
    tex_data: Vec<f32>,
    tex_shape: (usize, usize),
}

impl Spot {
    pub fn load() -> anyhow::Result<Self> {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../asset/spot/");
        let mut obj = del_msh_cpu::io_wavefront_obj::WavefrontObj::<usize, f32>::new();
        obj.load(dir.to_string() + "spot_triangulated.obj")?;
        let (tri2vtx, vtx2xyz, vtx2uv) = obj.unified_xyz_uv_as_trimesh();
        let node2tri_btree = del_msh_cpu::bvhnodes_morton::from_triangle_mesh(&tri2vtx, &vtx2xyz);
        let node2aabb = del_msh_cpu::bvhnode2aabb3::from_uniform_mesh_with_bvh(
            0,
            &node2tri_btree,
            &tri2vtx,
            &vtx2xyz,
            None,
        );
        let (tex_data, tex_shape, depth) =
            del_canvas::load_image_as_float_array(dir.to_string() + "spot_texture.png")?;
        anyhow::ensure!(depth == 3);
        Ok(Self {
            tri2vtx,
            vtx2xyz,
            vtx2uv,
            node2tri_btree,
            node2aabb,
            tex_data,
            tex_shape,
        })
    }

    /// render the textured mesh on the black background by ray casting with 2x2 supersampling
    fn render(&self, world2ndc: &[f32; 16], img_size: usize) -> Image {
        let ndc2world = del_geo_core::mat4_col_major::try_inverse(world2ndc).unwrap();
        let size2 = img_size * 2;
        let mut pix2tri = vec![usize::MAX; size2 * size2];
        del_msh_cpu::pix2tri::pix2tri_by_raycast(
            &mut pix2tri,
            &self.tri2vtx,
            &self.vtx2xyz,
            &self.node2tri_btree,
            &self.node2aabb,
            (size2, size2),
            &ndc2world,
        );
        let img2 = del_msh_cpu::pix2tex::render_texture_from_pix2tri(
            (size2, size2),
            &ndc2world,
            &self.tri2vtx,
            &self.vtx2xyz,
            &self.vtx2uv,
            &pix2tri,
            self.tex_shape,
            &self.tex_data,
            &del_msh_cpu::grid2::Interpolation::Bilinear,
        );
        let mut img = vec![0f32; img_size * img_size * 3];
        for (ih, iw, k) in itertools::iproduct!(0..size2, 0..size2, 0..3) {
            img[(ih / 2 * img_size + iw / 2) * 3 + k] += 0.25 * img2[(ih * size2 + iw) * 3 + k];
        }
        img
    }

    pub fn view(&self, azimuth_deg: f32, elevation_deg: f32, img_size: usize) -> View {
        let world2ndc = camera(azimuth_deg, elevation_deg);
        let target = self.render(&world2ndc, img_size);
        View { world2ndc, target }
    }

    /// gray spherical Gaussians around the surface. Only the rough shape is given
    pub fn initial_gaussians(&self, num_point: usize, noise: f32, scale: f32) -> Vec<f32> {
        use rand::SeedableRng;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0);
        let cumsumarea =
            del_msh_cpu::trimesh::tri2cumsumarea(&self.tri2vtx, self.vtx2xyz.as_flattened(), 3);
        let mut point2gauss = Vec::with_capacity(num_point * NDOF_GAUSS);
        for _ in 0..num_point {
            let point =
                del_msh_cpu::trimesh::sample_uniformly(&cumsumarea, rng.random(), rng.random());
            let tri = del_msh_cpu::trimesh3::to_tri3(&self.tri2vtx, &self.vtx2xyz, point.i_tri);
            let p: [f32; 3] = tri.position_from_barycentric_coordinates(point.bc[0], point.bc[1]);
            point2gauss.extend(p.map(|x| x + rng.random_range(-noise..noise)));
            point2gauss.extend([0.5f32, 0.5, 0.5, 0.5]); // color, opacity
            point2gauss.extend([scale; 3]);
            point2gauss.extend([0f32, 0., 0., 1.]);
        }
        point2gauss
    }
}

pub fn render(point2gauss: &[f32], world2ndc: &[f32; 16], img_size: usize) -> Image {
    let shape = (img_size, img_size);
    let point2splat = gs::project(point2gauss, world2ndc, shape);
    let (tile2idx, idx2point) = gs::tile2point_front_to_back(&point2splat, shape);
    gs::rasterize(
        point2gauss,
        &point2splat,
        &tile2idx,
        &idx2point,
        shape,
        gs::TILE_SIZE,
    )
}

/// peak signal-to-noise ratio averaged over the views. Higher is better
pub fn psnr(point2gauss: &[f32], views: &[View], img_size: usize) -> f32 {
    let sum: f32 = views
        .iter()
        .map(|view| {
            let img = render(point2gauss, &view.world2ndc, img_size);
            let mse = img
                .iter()
                .zip(&view.target)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                / img.len() as f32;
            -10. * mse.log10()
        })
        .sum();
    sum / views.len() as f32
}

/// gradient of the mean squared error of a view
fn gradient(point2gauss: &[f32], view: &View, img_size: usize) -> Vec<f32> {
    let shape = (img_size, img_size);
    let point2splat = gs::project(point2gauss, &view.world2ndc, shape);
    let (tile2idx, idx2point) = gs::tile2point_front_to_back(&point2splat, shape);
    let img = gs::rasterize(
        point2gauss,
        &point2splat,
        &tile2idx,
        &idx2point,
        shape,
        gs::TILE_SIZE,
    );
    let coeff = 2. / img.len() as f32;
    let dw_pix2rgb: Vec<f32> = img
        .iter()
        .zip(&view.target)
        .map(|(a, b)| coeff * (a - b))
        .collect();
    gs::diff_point2gauss(
        point2gauss,
        &point2splat,
        &tile2idx,
        &idx2point,
        shape,
        gs::TILE_SIZE,
        &view.world2ndc,
        &dw_pix2rgb,
    )
}

/// learning rate of each parameter. Zero means that the parameter is fixed
#[derive(Clone, Copy)]
pub struct LearningRate {
    pub position: f32,
    pub color: f32,
    /// for the logit of the opacity
    pub opacity: f32,
    /// for the logarithm of the scale
    pub scale: f32,
    pub rotation: f32,
}

impl Default for LearningRate {
    fn default() -> Self {
        Self {
            position: 0.002,
            color: 0.02,
            opacity: 0.05,
            scale: 0.02,
            rotation: 0.02,
        }
    }
}

/// minimize the mean squared error with Adam
pub struct Trainer {
    pub point2gauss: Vec<f32>,
    lr: LearningRate,
    m: Vec<f32>,
    v: Vec<f32>,
    iter: i32,
}

impl Trainer {
    pub fn new(point2gauss: Vec<f32>, lr: LearningRate) -> Self {
        let n = point2gauss.len();
        Self {
            point2gauss,
            lr,
            m: vec![0f32; n],
            v: vec![0f32; n],
            iter: 0,
        }
    }

    /// * `lr_scale` - multiplied to all the learning rates
    pub fn step(&mut self, views: &[&View], img_size: usize, lr_scale: f32) {
        // each view in its own thread. The sum is in the order of the views to be deterministic
        let point2gauss = &self.point2gauss;
        let grads: Vec<Vec<f32>> = std::thread::scope(|s| {
            let handles: Vec<_> = views
                .iter()
                .map(|view| s.spawn(|| gradient(point2gauss, view, img_size)))
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let grad: Vec<f32> = (0..self.point2gauss.len())
            .map(|i| grads.iter().map(|g| g[i]).sum::<f32>() / views.len() as f32)
            .collect();
        self.update(&grad, lr_scale);
    }

    /// * `grad` - gradient averaged over the views
    pub fn update(&mut self, grad: &[f32], lr_scale: f32) {
        self.iter += 1;
        let bias_m = 1. - 0.9f32.powi(self.iter);
        let bias_v = 1. - 0.999f32.powi(self.iter);
        for (i_point, gauss) in self.point2gauss.chunks_mut(NDOF_GAUSS).enumerate() {
            let opacity = gauss[6];
            let mut delta = [0f32; NDOF_GAUSS];
            for (i_dof, delta) in delta.iter_mut().enumerate().take(13) {
                // the chain rule for the logit of the opacity and the logarithm of the scale
                let (lr, chain) = match i_dof {
                    0..=2 => (self.lr.position, 1.),
                    3..=5 => (self.lr.color, 1.),
                    6 => (self.lr.opacity, opacity * (1. - opacity)),
                    7..=9 => (self.lr.scale, gauss[i_dof]),
                    _ => (self.lr.rotation, 1.),
                };
                let i = i_point * NDOF_GAUSS + i_dof;
                let g = chain * grad[i];
                self.m[i] = 0.9 * self.m[i] + 0.1 * g;
                self.v[i] = 0.999 * self.v[i] + 0.001 * g * g;
                let (m, v) = (self.m[i] / bias_m, self.v[i] / bias_v);
                *delta = -lr * lr_scale * m / (v.sqrt() + 1.0e-12);
            }
            // change of the logit / logarithm -> change of the value
            let logit = (opacity / (1. - opacity)).ln() + delta[6];
            delta[6] = (1. / (1. + (-logit).exp())).clamp(0.005, 0.995) - opacity;
            for i in 7..10 {
                delta[i] = (gauss[i] * delta[i].exp()).clamp(0.002, 0.3) - gauss[i];
            }
            gs::update(gauss, &delta);
            gauss[3..6].iter_mut().for_each(|c| *c = c.clamp(0., 1.));
        }
    }
}
