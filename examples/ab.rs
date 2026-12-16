// Interleaved A/B: every sorter runs once per round on a fresh copy; medians reported.
// SORTERS=comma list to select, SIZES=comma list, DIST=random|... (random default)
use rayon::slice::ParallelSliceMut;
use rdst::RadixSort;
use std::time::Instant;
use voracious_radix_sort::RadixSort as VRadix;

fn main() {
    let sizes: Vec<usize> = std::env::var("SIZES").ok().map(|v| v.split(',').map(|x| x.parse().unwrap()).collect()).unwrap_or(vec![100_000, 1_000_000, 10_000_000]);
    let all = ["rhysort", "unstable", "radsort", "rdst", "voracious", "rhy_par", "rayon_par", "vor_mt"];
    let sel: Vec<String> = std::env::var("SORTERS").ok().map(|v| v.split(',').map(String::from).collect()).unwrap_or(all.iter().map(|s| s.to_string()).collect());
    let names: Vec<&str> = all.iter().copied().filter(|a| sel.iter().any(|s| s == a)).collect();
    let threads = std::thread::available_parallelism().map_or(1, |p| p.get());
    println!("random u64, median ms, interleaved rounds, {threads} threads available (lower is better)");
    println!("{:>10} {}", "n", names.iter().map(|n| format!("{n:>10}")).collect::<String>());
    for &n in &sizes {
        let mut x = 88172645463325252u64;
        let d: Vec<u64> = (0..n).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x }).collect();
        let reps = if n >= 10_000_000 { 15 } else { 51 };
        let mut ts = vec![vec![]; names.len()];
        let mut v = vec![0u64; n];
        let mut check = d.clone();
        check.sort_unstable();
        for rep in 0..reps {
            for j in 0..names.len() {
                let k = (j + rep) % names.len();
                let name = &names[k];
                v.copy_from_slice(&d);
                let t = Instant::now();
                match *name {
                    "rhysort" => rhysort::sort(&mut v),
                    "unstable" => v.sort_unstable(),
                    "radsort" => radsort::sort(&mut v),
                    "rdst" => v.radix_sort_unstable(),
                    "voracious" => v.voracious_sort(),
                    "rhy_par" => rhysort::par_sort(&mut v),
                    "rayon_par" => v.par_sort_unstable(),
                    _ => v.voracious_mt_sort(threads),
                }
                ts[k].push(t.elapsed().as_secs_f64() * 1e3);
                if rep == 0 { assert!(v == check, "{name} wrong at n={n}"); }
                std::hint::black_box(&v);
            }
        }
        let meds: Vec<f64> = ts.iter().map(|t| { let mut t = t.clone(); t.sort_by(|a, b| a.partial_cmp(b).unwrap()); t[t.len() / 2] }).collect();
        println!("{n:>10} {}", meds.iter().map(|m| format!("{m:>10.3}")).collect::<String>());
    }
}
