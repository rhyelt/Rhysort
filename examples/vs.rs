use rdst::RadixSort;
use voracious_radix_sort::RadixSort as VRadix;
use std::time::Instant;


fn med(mut t: Vec<f64>) -> f64 { t.sort_by(|a, b| a.partial_cmp(b).unwrap()); t[t.len() / 2] }
fn time(d: &[u64], reps: usize, f: impl Fn(&mut Vec<u64>)) -> f64 {
    let mut ts = vec![];
    for _ in 0..reps {
        let mut v = d.to_vec();
        let t = Instant::now();
        f(&mut v);
        ts.push(t.elapsed().as_secs_f64() * 1e3);
        std::hint::black_box(&v);
    }
    med(ts)
}

fn main() {
    let sizes = [100_000usize, 1_000_000, 10_000_000];
    println!("random u64, median ms (lower is better)");
    println!("{:>10} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9}", "n", "rhysort", "unstable", "stable", "radsort", "rdst", "voracious", "");
    for &n in &sizes {
        let mut x = 88172645463325252u64;
        let d: Vec<u64> = (0..n).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x }).collect();
        let reps = if n >= 10_000_000 { 5 } else { 21 };
        let mut e = d.clone(); e.sort();
        let chk = |name: &str, f: &dyn Fn(&mut Vec<u64>)| { let mut v = d.clone(); f(&mut v); assert!(v == e, "{name} wrong"); };
        chk("rhysort", &|v| rhysort::sort(v));
        chk("rdst", &|v| v.radix_sort_unstable());
        chk("voracious", &|v| v.voracious_sort());
        let r = time(&d, reps, |v| rhysort::sort(v));
        let u = time(&d, reps, |v| v.sort_unstable());
        let s = time(&d, reps, |v| v.sort());
        let q = time(&d, reps, |v| radsort::sort(v));
        let rd = time(&d, reps, |v| v.radix_sort_unstable());
        let vo = time(&d, reps, |v| v.voracious_sort());
        println!("{n:>10} {r:>9.2} {u:>9.2} {s:>9.2} {q:>9.2} {rd:>9.2} {vo:>9.2}");
    }
}
