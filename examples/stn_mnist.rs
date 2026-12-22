//! Train a Spatial Transformer Network on rotated MNIST digits.
//!
//! Two classifiers see the same randomly rotated digits. One of them starts with a spatial
//! transformer: a small network that picks an affine matrix for each digit, and a
//! `warp_affine` that applies it. Nobody tells it which way is up. It learns to turn the
//! digits because that makes them easier to classify, from gradients that flow back through
//! the warp.
//!
//! Prints the test accuracy of both and writes digits before (top) and after (bottom) the
//! learned warp. The first run downloads MNIST (11 MB) to the user's cache directory.
//!
//! ```bash
//! cargo run --release --example stn_mnist -- stn_mnist.png
//! BURN_KORNIA_BACKEND=wgpu cargo run --release --features wgpu --example stn_mnist
//! ```
//!
//! The number of passes over the training images is the second argument (default 3). The
//! networks follow the PyTorch tutorial:
//! <https://docs.pytorch.org/tutorials/intermediate/spatial_transformer_tutorial.html>

mod common;

use burn::module::{Initializer, Module, Param};
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::loss::CrossEntropyLossConfig;
use burn::nn::pool::{MaxPool2d, MaxPool2dConfig};
use burn::nn::{Dropout, DropoutConfig, Linear, LinearConfig};
use burn::optim::{AdamConfig, GradientsParams};
use burn::tensor::activation::relu;
use burn::tensor::{Device, Int, Tensor, TensorData};
use burn_dataset::vision::MnistDataset;
use burn_dataset::Dataset;
use burn_kornia::{random_affine, warp_affine, RandomAffineConfig, WarpOptions};
use common::select_base_device;
use std::time::Instant;

const SIZE: usize = 28;
const BATCH: usize = 64;
const LEARNING_RATE: f64 = 1e-3;
/// Digits are rotated by up to this many degrees either way.
const MAX_ROTATION: f32 = 60.0;
/// Digits in the saved picture.
const SHOWN: usize = 12;

/// Picks an affine matrix for each image and applies it.
#[derive(Module, Debug)]
struct SpatialTransformer {
    conv1: Conv2d,
    conv2: Conv2d,
    pool: MaxPool2d,
    hidden: Linear,
    matrix: Linear,
}

impl SpatialTransformer {
    fn new(device: &Device) -> Self {
        // Start from the identity: zero weights, and a bias that is the matrix "do nothing".
        let mut matrix = LinearConfig::new(32, 6)
            .with_initializer(Initializer::Zeros)
            .init(device);
        let identity = Tensor::from_floats([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], device);
        matrix.bias = Some(Param::from_tensor(identity));
        Self {
            conv1: Conv2dConfig::new([1, 8], [7, 7]).init(device),
            conv2: Conv2dConfig::new([8, 10], [5, 5]).init(device),
            pool: pool(),
            hidden: LinearConfig::new(10 * 3 * 3, 32).init(device),
            matrix,
        }
    }

    fn forward(&self, images: Tensor<4>) -> Tensor<4> {
        let x = relu(self.pool.forward(self.conv1.forward(images.clone())));
        let x = relu(self.pool.forward(self.conv2.forward(x)));
        let x = relu(self.hidden.forward(x.flatten::<2>(1, 3)));
        let n = images.dims()[0];
        let matrix = self.matrix.forward(x).reshape([n, 2, 3]);
        warp_affine(images, matrix, (SIZE, SIZE), WarpOptions::default())
    }
}

/// A small convolutional classifier, with or without a transformer in front.
#[derive(Module, Debug)]
struct Classifier {
    transformer: Option<SpatialTransformer>,
    conv1: Conv2d,
    conv2: Conv2d,
    pool: MaxPool2d,
    dropout: Dropout,
    hidden: Linear,
    digits: Linear,
}

impl Classifier {
    fn new(with_transformer: bool, device: &Device) -> Self {
        Self {
            conv1: Conv2dConfig::new([1, 10], [5, 5]).init(device),
            conv2: Conv2dConfig::new([10, 20], [5, 5]).init(device),
            pool: pool(),
            dropout: DropoutConfig::new(0.5).init(),
            hidden: LinearConfig::new(20 * 4 * 4, 50).init(device),
            digits: LinearConfig::new(50, 10).init(device),
            transformer: with_transformer.then(|| SpatialTransformer::new(device)),
        }
    }

    fn forward(&self, images: Tensor<4>) -> Tensor<2> {
        let images = match &self.transformer {
            Some(transformer) => transformer.forward(images),
            None => images,
        };
        let x = relu(self.pool.forward(self.conv1.forward(images)));
        let x = relu(self.pool.forward(self.conv2.forward(x)));
        let x = relu(self.hidden.forward(x.flatten::<2>(1, 3)));
        self.digits.forward(self.dropout.forward(x))
    }
}

fn pool() -> MaxPool2d {
    MaxPool2dConfig::new([2, 2]).with_strides([2, 2]).init()
}

/// Images as pixels in `[0, 1]`, and their labels.
struct Digits {
    pixels: Vec<[f32; SIZE * SIZE]>,
    labels: Vec<i32>,
}

impl Digits {
    fn load(dataset: MnistDataset) -> Self {
        let (mut pixels, mut labels) = (Vec::new(), Vec::new());
        for i in 0..dataset.len() {
            let item = dataset.get(i).expect("MNIST item");
            let flat = item.image.as_flattened();
            pixels.push(std::array::from_fn(|p| flat[p] / 255.0));
            labels.push(item.label as i32);
        }
        Self { pixels, labels }
    }

    /// The images at `indices`, each rotated by its own random angle.
    fn rotated(
        &self,
        indices: &[usize],
        seed: u64,
        device: &Device,
    ) -> (Tensor<4>, Tensor<1, Int>) {
        let n = indices.len();
        let pixels: Vec<f32> = indices.iter().flat_map(|&i| self.pixels[i]).collect();
        let labels: Vec<i32> = indices.iter().map(|&i| self.labels[i]).collect();
        let images = Tensor::from_data(TensorData::new(pixels, [n, 1, SIZE, SIZE]), device);
        let config = RandomAffineConfig {
            degrees: (-MAX_ROTATION, MAX_ROTATION),
            translate: (0.0, 0.0),
            scale: (1.0, 1.0),
            ..Default::default()
        };
        let (images, _) = random_affine(images, config, seed);
        let labels = Tensor::from_data(TensorData::new(labels, [n]), device);
        (images, labels)
    }
}

/// Every index once, in an order that depends on the seed.
fn shuffled(len: usize, seed: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..len).collect();
    order.sort_by_cached_key(|&i| {
        let mut z = (i as u64 ^ (seed << 32)).wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    });
    order
}

/// Percentage of the rotated test digits that the model recognizes.
fn accuracy(model: &Classifier, test: &Digits, device: &Device) -> f32 {
    let all: Vec<usize> = (0..test.labels.len()).collect();
    let mut correct = 0;
    for (b, batch) in all.chunks(500).enumerate() {
        let (images, labels) = test.rotated(batch, 1_000_000 + b as u64, device);
        let guess = model.forward(images).argmax(1).flatten::<1>(0, 1);
        correct += guess.equal(labels).int().sum().into_scalar::<i64>();
    }
    100.0 * correct as f32 / all.len() as f32
}

fn train(
    with_transformer: bool,
    epochs: usize,
    digits: &Digits,
    test: &Digits,
    device: &Device,
) -> Classifier {
    // Both models start from the same seed and see the same digits at the same angles.
    device.seed(0);
    let mut model = Classifier::new(with_transformer, device);
    let mut optimizer = AdamConfig::new().init();
    let loss_fn = CrossEntropyLossConfig::new().init(device);
    let start = Instant::now();
    for epoch in 0..epochs {
        let order = shuffled(digits.labels.len(), epoch as u64);
        let mut last_loss = None;
        for (b, batch) in order.chunks(BATCH).enumerate() {
            let seed = (epoch * digits.labels.len() + b) as u64;
            let (images, labels) = digits.rotated(batch, seed, device);
            let loss = loss_fn.forward(model.forward(images), labels);
            let grads = GradientsParams::from_grads(loss.backward(), &model);
            model = optimizer.step(LEARNING_RATE, model, grads);
            last_loss = Some(loss);
        }
        println!(
            "  epoch {}: loss {:.3}, test accuracy {:.2}% ({:.0} s)",
            epoch + 1,
            last_loss.expect("a batch").into_scalar::<f32>(),
            accuracy(&model.valid(), test, &device.clone().inner()),
            start.elapsed().as_secs_f32()
        );
    }
    model.valid()
}

/// Save two rows of digits, enlarged.
fn save(path: &str, rows: [Tensor<4>; 2]) {
    const ZOOM: usize = 3;
    const CELL: usize = (SIZE + 1) * ZOOM;
    let mut picture = image::GrayImage::from_pixel(
        (SHOWN * CELL) as u32,
        (rows.len() * CELL) as u32,
        image::Luma([90]),
    );
    for (r, row) in rows.into_iter().enumerate() {
        let pixels = row.into_data().try_to_vec::<f32>().expect("f32 pixels");
        for (d, digit) in pixels.chunks(SIZE * SIZE).enumerate() {
            for y in 0..SIZE * ZOOM {
                for x in 0..SIZE * ZOOM {
                    let value = digit[y / ZOOM * SIZE + x / ZOOM].clamp(0.0, 1.0);
                    let pixel = image::Luma([(value * 255.0).round() as u8]);
                    picture.put_pixel((d * CELL + x) as u32, (r * CELL + y) as u32, pixel);
                }
            }
        }
    }
    picture.save(path).expect("save the picture");
}

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().unwrap_or_else(|| "stn_mnist.png".to_string());
    let epochs = args
        .next()
        .map_or(3, |a| a.parse().expect("number of epochs"));

    let base = select_base_device();
    let device = base.clone().autodiff();
    let digits = Digits::load(MnistDataset::train());
    let test = Digits::load(MnistDataset::test());

    println!("without the transformer");
    let plain = train(false, epochs, &digits, &test, &device);
    println!("with the transformer");
    let transformed = train(true, epochs, &digits, &test, &device);

    println!("\nTest accuracy on digits rotated by up to {MAX_ROTATION} degrees");
    println!("  without: {:.2}%", accuracy(&plain, &test, &base));
    println!("  with:    {:.2}%", accuracy(&transformed, &test, &base));

    let shown: Vec<usize> = (0..SHOWN).collect();
    let (before, _) = test.rotated(&shown, 1_000_000, &base);
    let transformer = transformed.transformer.expect("built with a transformer");
    save(&path, [before.clone(), transformer.forward(before)]);
    println!("wrote {path}");
}
