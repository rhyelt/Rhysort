use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use std::hint::black_box;

// Deterministic xorshift so every run sorts the same data.
fn random_vec(n: usize) -> Vec<u64> {
    let mut x = 0x9E3779B97F4A7C15u64;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        })
        .collect()
}

fn bench(c: &mut Criterion) {
    for &n in &[100_000usize, 1_000_000, 10_000_000] {
        let data = random_vec(n);
        let mut g = c.benchmark_group(format!("random_u64_{n}"));
        g.bench_function("rhysort", |b| {
            b.iter_batched(|| data.clone(), |mut v| rhysort::sort(black_box(&mut v)), BatchSize::LargeInput)
        });
        g.bench_function("std_sort", |b| {
            b.iter_batched(|| data.clone(), |mut v| black_box(&mut v).sort(), BatchSize::LargeInput)
        });
        g.bench_function("radsort", |b| {
            b.iter_batched(|| data.clone(), |mut v| radsort::sort(black_box(&mut v)), BatchSize::LargeInput)
        });
        g.bench_function("std_sort_unstable", |b| {
            b.iter_batched(|| data.clone(), |mut v| black_box(&mut v).sort_unstable(), BatchSize::LargeInput)
        });
        g.finish();
    }
}

criterion_group!(benches, bench);
criterion_main!(benches);
