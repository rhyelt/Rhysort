// Precise small-n timing: sorts a batch of distinct arrays per measurement. ns per key, min of rounds.
use std::time::Instant;
use voracious_radix_sort::RadixSort as VRadix;

fn main() {
    let sizes: Vec<usize> = std::env::var("SIZES").ok().map(|v| v.split(',').map(|x| x.parse().unwrap()).collect()).unwrap_or(vec![200, 500, 1000, 2000, 5000, 10000, 30000]);
    let names = ["rhysort", "unstable", "voracious"];
    println!("ns per key (min over rounds), random u64");
    println!("{:>8} {}", "n", names.iter().map(|n| format!("{n:>11}")).collect::<String>());
    let mut x = 88172645463325252u64;
    for &n in &sizes {
        let batch = (400_000 / n).max(8);
        let data: Vec<Vec<u64>> = (0..batch).map(|_| (0..n).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x }).collect()).collect();
        let mut work = data.clone();
        let mut best = vec![f64::MAX; names.len()];
        let rounds: usize = std::env::var("ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(150);
        for round in 0..rounds {
            for j in 0..names.len() {
                let k = (j + round) % names.len();
                for (w, d) in work.iter_mut().zip(&data) { w.copy_from_slice(d); }
                let t = Instant::now();
                for w in work.iter_mut() {
                    match k { 0 => rhysort::sort(w), 1 => w.sort_unstable(), _ => w.voracious_sort() }
                }
                let ns = t.elapsed().as_secs_f64() * 1e9 / (batch * n) as f64;
                if ns < best[k] { best[k] = ns; }
                std::hint::black_box(&work);
            }
        }
        println!("{n:>8} {}   vs voracious {:.2}x", best.iter().map(|b| format!("{b:>11.2}")).collect::<String>(), best[2] / best[0]);
    }
}
