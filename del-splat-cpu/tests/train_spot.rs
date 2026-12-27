mod spot;

/// Train Gaussians with the images of the cow, then compare the images from unseen directions.
/// The error for the unseen views does not decrease if the depth is wrong
#[test]
fn gaussians_learn_cow_from_images() {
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
    let run = |lr: spot::LearningRate| {
        let mut trainer = spot::Trainer::new(init.clone(), lr);
        for iter in 0..NUM_ITER {
            // four views for each iteration
            let views: Vec<_> = (0..4).map(|i| &train[(iter + i * 3) % 12]).collect();
            trainer.step(&views, IMG_SIZE, 1.0);
        }
        spot::psnr(&trainer.point2gauss, &unseen, IMG_SIZE)
    };
    let lr = spot::LearningRate::default();
    let psnr_all = run(lr);
    // without the gradients of the position and the opacity
    let psnr_fixed = run(spot::LearningRate {
        position: 0.,
        opacity: 0.,
        ..lr
    });
    println!("PSNR of unseen views: init {psnr_init:.2}, fixed {psnr_fixed:.2}, all {psnr_all:.2}");
    assert!(psnr_all > psnr_init + 8., "{psnr_init} -> {psnr_all}");
    assert!(psnr_all > psnr_fixed + 0.5, "{psnr_fixed} vs {psnr_all}");
}
