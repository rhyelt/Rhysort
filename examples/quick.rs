use std::time::Instant;

fn rng(seed: u64) -> impl FnMut() -> u64 {
    let mut x = seed;
    move || { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x }
}

fn med(mut t: Vec<f64>) -> f64 { t.sort_by(|a, b| a.partial_cmp(b).unwrap()); t[t.len() / 2] }

fn time<T: Copy>(data: &[T], reps: usize, f: impl Fn(&mut [T])) -> f64 {
    let mut ts = vec![];
    for _ in 0..reps {
        let mut v = data.to_vec();
        let t = Instant::now();
        f(&mut v);
        ts.push(t.elapsed().as_secs_f64());
        std::hint::black_box(&v);
    }
    med(ts)
}

fn run<T: rhysort::RadixKey + Ord + radsort::Key>(label: &str, mk: impl Fn(usize) -> Vec<T>) {
    let sizes: Vec<usize> = std::env::var("SIZES").ok().map(|v| v.split(',').map(|x| x.parse().unwrap()).collect()).unwrap_or(vec![1_000, 10_000, 100_000, 1_000_000, 10_000_000]);
    for &n in &sizes {
        let d = mk(n);
        let reps = if n >= 10_000_000 { 5 } else { 21 };
        let r = time(&d, reps, |v| rhysort::sort(v));
        let u = time(&d, reps, |v| v.sort_unstable());
        let q = time(&d, reps, |v| radsort::sort(v));
        println!("{label:<10} n={n:>9}  rhysort {:>9.1}us  unstable {:>9.1}us  radsort {:>9.1}us  vs unstable {:.2}x  vs radsort {:.2}x", r * 1e6, u * 1e6, q * 1e6, u / r, q / r);
    }
}

fn main() {
    let which = std::env::args().nth(1).unwrap_or_default();
    let on = |k: &str| which.is_empty() || which == k;
    let mk = |f: fn(&mut dyn FnMut() -> u64, usize) -> Vec<u64>| move |n: usize| { let mut r = rng(88172645463325252); f(&mut r, n) };
    if on("random") { run("random", mk(|r, n| (0..n).map(|_| r()).collect())); }
    if on("i64") { run("i64", |n| { let mut r = rng(88172645463325252); (0..n).map(|_| r() as i64).collect() }); }
    if on("u32") { run("u32", |n| { let mut r = rng(88172645463325252); (0..n).map(|_| r() as u32).collect() }); }
    if on("u16") { run("u16", |n| { let mut r = rng(88172645463325252); (0..n).map(|_| r() as u16).collect() }); }
    if on("20bit") { run("20bit", mk(|r, n| (0..n).map(|_| r() & 0xFFFFF).collect())); }
    if on("clustered") { run("clustered", mk(|r, n| (0..n).map(|_| (r() % 1000) << 40 | (r() & 0xFFFFF)).collect())); }
    if on("fewvals") { run("fewvals", mk(|r, n| (0..n).map(|_| (r() % 7) * 0x1234567890ABCDEF).collect())); }
    if on("mod1000") { run("mod1000", mk(|r, n| (0..n).map(|_| r() % 1000).collect())); }
    if on("skewed") { run("skewed", mk(|r, n| (0..n).map(|_| { let s = r() % 60; r() >> s }).collect())); }
    if on("sorted") { run("sorted", mk(|_, n| (0..n as u64).map(|i| i * 3).collect())); }
    if on("reversed") { run("reversed", mk(|_, n| (0..n as u64).rev().map(|i| i * 3).collect())); }
}
