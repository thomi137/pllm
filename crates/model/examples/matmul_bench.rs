// Measures candle's raw matmul throughput on this machine, to separate
// "candle is slow here" from "the model composes its ops badly".
//
//   cargo run --release -p pllm-model --example matmul_bench
//
// Four shapes: one large square product (what a CPU BLAS is built for); the
// attention-sized product [B*heads, T, d_k] x [B*heads, d_k, T] at B=32,
// 4 heads, T=64, d_k=64, issued once batched and once per head; and one
// [B*T, C] x [C, C] projection at C=256.
//
// Measured 2026-12 on the 2019 i9-9880H: 479 / 58 / 64 / 265 GFLOP/s.
// candle itself is fast; a 2.5 s/step model at ~46 GFLOP/step is losing
// its time outside the matmuls.
use candle_core::{Device, Tensor};

fn bench(
    name: &str,
    a: &Tensor,
    b: &Tensor,
    flops_per_call: f64,
    reps: usize,
) -> candle_core::Result<()> {
    let _ = a.matmul(b)?; // warm-up: thread pool, allocation
    let t0 = std::time::Instant::now();
    for _ in 0..reps {
        let _ = a.matmul(b)?;
    }
    let secs = t0.elapsed().as_secs_f64() / reps as f64;
    println!(
        "{name:<40} {:>8.3} ms/call  {:>7.1} GFLOP/s",
        secs * 1e3,
        flops_per_call / secs / 1e9
    );
    Ok(())
}

fn main() -> candle_core::Result<()> {
    let dev = Device::Cpu;

    // [2048, 2048] x [2048, 2048]: 2 n^3 FLOPs
    let n = 2048;
    let a = Tensor::randn(0f32, 1.0, (n, n), &dev)?;
    let b = Tensor::randn(0f32, 1.0, (n, n), &dev)?;
    bench("square 2048 x 2048", &a, &b, 2.0 * (n as f64).powi(3), 10)?;

    // Q K^T for one attention layer: [128, 64, 64] x [128, 64, 64]
    let (bh, t, dk) = (128, 64, 64);
    let q = Tensor::randn(0f32, 1.0, (bh, t, dk), &dev)?;
    let kt = Tensor::randn(0f32, 1.0, (bh, dk, t), &dev)?;
    bench(
        "batched [128,64,64] x [128,64,64]",
        &q,
        &kt,
        2.0 * (bh * t * t * dk) as f64,
        200,
    )?;

    // Same work issued as one [B, T, d_k] product per head, as a per-head loop would.
    let q4 = Tensor::randn(0f32, 1.0, (32, t, dk), &dev)?;
    let kt4 = Tensor::randn(0f32, 1.0, (32, dk, t), &dev)?;
    bench(
        "per-head [32,64,64] x [32,64,64]",
        &q4,
        &kt4,
        2.0 * (32 * t * t * dk) as f64,
        800,
    )?;

    // A projection: [B*T, C] x [C, C] at B=32, T=64, C=256
    let x = Tensor::randn(0f32, 1.0, (2048, 256), &dev)?;
    let w = Tensor::randn(0f32, 1.0, (256, 256), &dev)?;
    bench(
        "projection [2048,256] x [256,256]",
        &x,
        &w,
        2.0 * (2048 * 256 * 256) as f64,
        200,
    )?;

    Ok(())
}
