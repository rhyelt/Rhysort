// rhysort vs voracious across key types and ranges, single thread. Median ms, order alternated.
use std::time::Instant;
use voracious_radix_sort::RadixSort as VRadix;
fn run<T: rhysort::RadixKey + Ord + std::fmt::Debug>(name: &str, d: Vec<T>, vor: impl Fn(&mut [T])) {
    let n = d.len();
    let reps = if n >= 1_000_000 { 41 } else { 201 };
    let mut check = d.clone();
    check.sort_unstable();
    let mut v = d.clone();
    let mut ts = [vec![], vec![]];
    for rep in 0..reps {
        for j in 0..2 {
            let s = (j + rep) % 2;
            v.copy_from_slice(&d);
            let t = Instant::now();
            if s == 0 { rhysort::sort(&mut v) } else { vor(&mut v) }
            ts[s].push(t.elapsed().as_secs_f64() * 1e3);
            if rep == 0 { assert!(v == check, "{name} wrong"); }
        }
    }
    let med = |t: &mut Vec<f64>| { t.sort_by(|a, b| a.partial_cmp(b).unwrap()); t[t.len() / 2] };
    let (a, b) = (med(&mut ts[0]), med(&mut ts[1]));
    println!("{name:<16} n={n:<8} rhysort {a:8.3}  voracious {b:8.3}  {:.2}x", b / a);
}
fn main() {
    for n in [100_000usize, 1_000_000] {
        let mut x = 88172645463325252u64;
        let mut r = || { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x };
        let base: Vec<u64> = (0..n).map(|_| r()).collect();
        let m = |f: &dyn Fn(u64) -> u64| base.iter().map(|&k| f(k)).collect::<Vec<u64>>();
        let v64 = |a: &mut [u64]| a.voracious_sort();
        run("u64", base.clone(), v64);
        run("i64", base.iter().map(|&k| k as i64).collect(), |a: &mut [i64]| a.voracious_sort());
        run("u32", base.iter().map(|&k| k as u32).collect(), |a: &mut [u32]| a.voracious_sort());
        run("i32", base.iter().map(|&k| k as i32).collect(), |a: &mut [i32]| a.voracious_sort());
        run("u16", base.iter().map(|&k| k as u16).collect(), |a: &mut [u16]| a.voracious_sort());
        run("u8", base.iter().map(|&k| k as u8).collect(), |a: &mut [u8]| a.voracious_sort());
        run("u64 <1000", m(&|k| k % 1000), v64);
        run("u64 <65536", m(&|k| k & 0xffff), v64);
        run("u64 <2^20", m(&|k| k & 0xfffff), v64);
        run("u64 <2^32", m(&|k| k & 0xffff_ffff), v64);
        let mut near = base.clone();
        near.sort_unstable();
        for _ in 0..n / 100 { let (i, j) = (r() as usize % n, r() as usize % n); near.swap(i, j); }
        run("u64 1% swapped", near, v64);
        let mut tail = base.clone();
        tail[..n - n / 100].sort_unstable();
        run("u64 1% appended", tail, v64);
    }
}
