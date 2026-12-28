//! same as `del-splat-cpu/tests/train_spot.rs`, but the gradient is computed on GPU
#![cfg(feature = "cuda")]

mod spot_cuda;
use spot_cuda::spot;

#[test]
fn gaussians_learn_cow_from_images_on_gpu() {
    const IMG_SIZE: usize = 64;
    const NUM_ITER: usize = 80;
    let cow = spot::Spot::load().unwrap();
    let view = |az, el| cow.view(az, el, IMG_SIZE);
    let train: Vec<_> = (0..12)
        .map(|i| view(i as f32 * 30., [0., 35., -20.][i % 3]))
        .collect();
    let unseen: Vec<_> = (0..4).map(|i| view(i as f32 * 90. + 45., 15.)).collect();
    let init = cow.initial_gaussians(600, 0.05, 0.04);
    let psnr_init = spot::psnr(&init, &unseen, IMG_SIZE);
    let mut renderer = spot_cuda::Renderer::new(IMG_SIZE);
    let mut trainer = spot::Trainer::new(init, spot::LearningRate::default());
    for iter in 0..NUM_ITER {
        let views: Vec<_> = (0..4).map(|i| &train[(iter + i * 3) % 12]).collect();
        let grad = renderer.gradient(&trainer.point2gauss, &views);
        trainer.update(&grad, 1.0);
    }
    let psnr = spot::psnr(&trainer.point2gauss, &unseen, IMG_SIZE);
    println!("PSNR of unseen views: init {psnr_init:.2}, trained {psnr:.2}");
    assert!(psnr > psnr_init + 8., "{psnr_init} -> {psnr}");
}
