//! Train 3D Gaussians to reproduce the images of Spot the cow with the gradient computed on GPU.
//! The settings are the same as `del-splat-cpu/examples/cpu_train_spot.rs`.
//! The optimizer and the evaluation still run on CPU
//!
//! `cargo run --release -p del-splat-cudarc --features cuda --example 04_train_spot`
#![cfg_attr(not(feature = "cuda"), allow(unused))]

#[cfg(feature = "cuda")]
#[path = "../tests/spot_cuda/mod.rs"]
mod spot_cuda;
#[cfg(feature = "cuda")]
use spot_cuda::spot;

const IMG_SIZE: usize = 256;
const NUM_VIEW: usize = 100;
const NUM_ITER: usize = 600;
const NUM_VIEW_PER_ITER: usize = 8;

#[cfg(feature = "cuda")]
/// save the images of the unseen views. top: target, bottom: Gaussians
fn save(point2gauss: &[f32], views: &[spot::View], path: &str) -> anyhow::Result<()> {
    let width = views.len() * IMG_SIZE;
    let mut img = vec![0f32; width * IMG_SIZE * 2 * 3];
    for (i_view, view) in views.iter().enumerate() {
        let pred = spot::render(point2gauss, &view.world2ndc, IMG_SIZE);
        for (i_row, src) in [&view.target, &pred].into_iter().enumerate() {
            for ih in 0..IMG_SIZE {
                let i = ((i_row * IMG_SIZE + ih) * width + i_view * IMG_SIZE) * 3;
                img[i..i + IMG_SIZE * 3].copy_from_slice(&src[ih * IMG_SIZE * 3..][..IMG_SIZE * 3]);
            }
        }
    }
    del_canvas::write_png_from_float_image(path, (width, IMG_SIZE * 2), 3, &img)
}

#[cfg(not(feature = "cuda"))]
fn main() {}

#[cfg(feature = "cuda")]
fn main() -> anyhow::Result<()> {
    use rand::{seq::IndexedRandom, SeedableRng};
    let cow = spot::Spot::load()?;
    // the golden angle distributes the azimuth evenly. If the views share the same azimuths, the
    // Gaussians overfit to these directions and the unseen views get noisy
    let train: Vec<_> = (0..NUM_VIEW)
        .map(|i| {
            let elevation = -30. + 80. * (i as f32 + 0.5) / NUM_VIEW as f32;
            cow.view(i as f32 * 137.508, elevation, IMG_SIZE)
        })
        .collect();
    // these views are never used for the training
    let unseen: Vec<_> = (0..4)
        .map(|i| cow.view(i as f32 * 90. + 45., 20., IMG_SIZE))
        .collect();
    let init = cow.initial_gaussians(5000, 0.05, 0.02);
    let mut renderer = spot_cuda::Renderer::new(IMG_SIZE);
    let mut trainer = spot::Trainer::new(init, spot::LearningRate::default());
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0);
    let train: Vec<&spot::View> = train.iter().collect();
    let now = std::time::Instant::now();
    for iter in 0..=NUM_ITER {
        if iter % 100 == 0 {
            let psnr = spot::psnr(&trainer.point2gauss, &unseen, IMG_SIZE);
            println!(
                "iter {iter:4}  PSNR of unseen views {psnr:.2} dB  {:.1?}",
                now.elapsed()
            );
            let path = format!("target/04_train_spot__{iter:04}.png");
            save(&trainer.point2gauss, &unseen, &path)?;
        }
        let views: Vec<_> = train
            .choose_multiple(&mut rng, NUM_VIEW_PER_ITER)
            .copied()
            .collect();
        // decrease the learning rate exponentially to 1/10
        let lr_scale = 0.1f32.powf(iter as f32 / NUM_ITER as f32);
        let grad = renderer.gradient(&trainer.point2gauss, &views);
        trainer.update(&grad, lr_scale);
    }
    Ok(())
}
