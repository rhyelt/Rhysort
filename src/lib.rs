//! Rhysort: radix sort for primitive integers.
//!
//! Comparison sorts cannot beat O(n log n). Integer keys can, so Rhysort
//! sorts by key bytes instead of comparing. Passes where every key shares
//! the same byte are skipped.

/// Integer types Rhysort can sort. `key` maps a value to an unsigned key
/// whose natural order equals the value's order.
/// Sealed: the unsafe code relies on the implementors being primitive
/// integers of at most 8 bytes with a pure `key`.
pub trait RadixKey: Copy + Ord + private::Sealed {
    const BYTES: usize;
    fn key(self) -> u64;
}

mod private {
    pub trait Sealed {
        const SIGNED: bool;
        /// The unsigned integer of the same size.
        type Bits: super::RadixKey;
        /// Inverse of `RadixKey::key`.
        fn from_key(k: u64) -> Self;
    }
}

macro_rules! unsigned {
    ($($t:ty),*) => {$(
        impl private::Sealed for $t {
            const SIGNED: bool = false;
            type Bits = $t;
            #[inline(always)]
            fn from_key(k: u64) -> Self { k as $t }
        }
        impl RadixKey for $t {
            const BYTES: usize = std::mem::size_of::<$t>();
            #[inline(always)]
            fn key(self) -> u64 { self as u64 }
        }
    )*};
}
macro_rules! signed {
    ($($t:ty => $u:ty),*) => {$(
        impl private::Sealed for $t {
            const SIGNED: bool = true;
            type Bits = $u;
            #[inline(always)]
            fn from_key(k: u64) -> Self { ((k as $u) ^ (1 << (<$u>::BITS - 1))) as $t }
        }
        impl RadixKey for $t {
            const BYTES: usize = std::mem::size_of::<$t>();
            #[inline(always)]
            fn key(self) -> u64 { ((self as $u) ^ (1 << (<$u>::BITS - 1))) as u64 }
        }
    )*};
}
unsigned!(u8, u16, u32, u64, usize);
signed!(i8 => u8, i16 => u16, i32 => u32, i64 => u64, isize => usize);

const SMALL: usize = 32;

/// Defines `$name`, which runs `$imp` (an `#[inline(always)]` function)
/// compiled for AVX2 + BMI2 when the CPU has them, else compiled baseline.
macro_rules! dispatch {
    (fn $name:ident = $imp:ident [$($gen:tt)*] [$($inst:tt)*] ($($a:ident: $ty:ty),*) -> $ret:ty) => {
        fn $name<$($gen)*>($($a: $ty),*) -> $ret {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
                fn fast_cpu<$($gen)*>($($a: $ty),*) -> $ret {
                    $imp::<$($inst)*>($($a),*)
                }
                if std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("bmi1")
                    && std::arch::is_x86_feature_detected!("bmi2")
                    && std::arch::is_x86_feature_detected!("lzcnt")
                    && std::arch::is_x86_feature_detected!("popcnt")
                {
                    // SAFETY: every enabled feature was just detected.
                    return unsafe { fast_cpu::<$($inst)*>($($a),*) };
                }
            }
            $imp::<$($inst)*>($($a),*)
        }
    };
}

include!("networks.rs");
/// Keys wider than 32 bits: below this length the std unstable sort wins.
const WIDE_MIN: usize = 512;
/// Slices up to this length are finished in cache by `hot`.
const HOT: usize = 262_144;
/// Widest LSD digit in `hot`; histograms hold 1 << 10 entries.
const LSD_BITS: usize = 10;
/// Scratch buffers up to this many bytes stay cached per thread.
const KEEP_BYTES: usize = 64 << 20;

/// Sorts `v` in ascending order.
pub fn sort<T: RadixKey>(v: &mut [T]) {
    // Small inputs are decided here: at this size even a function call and a
    // CPU feature check show up.
    let n = v.len();
    if n <= SMALL {
        if n >= 8 && v[0] <= v[1] && v[1] <= v[2] && v[n - 2] <= v[n - 1] {
            let descents: usize = v.windows(2).map(|w| (w[0] > w[1]) as usize).sum();
            if descents == 0 {
                return;
            }
            if descents <= 4 {
                // Nearly sorted: insertion moves only the few keys out of place.
                for i in 1..n {
                    let x = v[i];
                    let mut j = i;
                    while j > 0 && v[j - 1] > x {
                        v[j] = v[j - 1];
                        j -= 1;
                    }
                    v[j] = x;
                }
                return;
            }
        }
        if n >= 8 && v[0] <= v[1] && v[n - 2] > v[n - 1] {
            // Up, then down to keys no smaller than the peak: one reversal.
            let mut p = 2;
            while p < n && v[p - 1] <= v[p] {
                p += 1;
            }
            if v[p - 2] <= v[n - 1] && v[p - 1..].windows(2).fold(true, |ok, w| ok & (w[0] >= w[1])) {
                v[p - 1..].reverse();
                return;
            }
        }
        if n < 8 || !small_runs(v) {
            network_sort(v);
        }
        return;
    }
    if T::BYTES > 1 && n <= MID_MAX {
        return mid_sort(v);
    }
    match prelude(v) {
        Plan::Done => {}
        Plan::Count(bits) => {
            counting_sort(v, bits);
        }
        Plan::Std => v.sort_unstable(),
        Plan::Merge => block_merge_sort(v),
        Plan::Small(bits) => small_radix(v, bits),
        Plan::Narrow(bits) => match bits {
            0..=8 => {
                lsd::<T, 1, 256>(v, bits);
            }
            9..=16 => {
                lsd::<T, 2, 256>(v, bits);
            }
            17..=20 if v.len() >= 32_768 => {
                lsd::<T, 2, 1024>(v, bits);
            }
            _ => {
                lsd::<T, 3, 256>(v, bits);
            }
        },
        Plan::Wide(bits) => wide_sort(v, bits),
    }
}

enum Plan {
    /// Already sorted (or made sorted by the pre-scan).
    Done,
    /// Small or many equal keys: the std unstable sort is best.
    Std,
    /// 48..=64 keys: network blocks and branch-free merges.
    Merge,
    /// 65..=SMALL_RADIX_MAX keys: one stack-only radix engine.
    Small(usize),
    /// So few differing bits that the keys can be counted and written back.
    Count(usize),
    /// At most 24 differing bits: plain LSD radix.
    Narrow(usize),
    /// Wider keys: MSD scatter plus cache-sized finishing.
    Wide(usize),
}

/// Largest length sorted by networks and merges alone.
const MID_MAX: usize = 128;

/// True if `v` (at most MID_MAX keys) needed only a scan to sort: it was
/// ascending, descending, or ascending then descending (organ pipe).
/// Otherwise returns false with `v` untouched.
#[inline(always)]
fn sorted_by_runs<T: RadixKey>(v: &mut [T]) -> bool {
    let n = v.len();
    let mut p = 1;
    let mut q;
    if v[0] > v[1] {
        // Only fully descending input can qualify now.
        q = 2;
    } else {
        // Up, down, up again is neither a run nor an up-then-down sequence,
        // and random input shows it within a few keys.
        if n >= 4 && v[1] > v[2] && v[2] < v[3] {
            return false;
        }
        p = 2;
        while p + 8 <= n {
            let w = &v[p - 1..p + 8];
            if !((w[0] <= w[1]) & (w[1] <= w[2]) & (w[2] <= w[3]) & (w[3] <= w[4])
                & (w[4] <= w[5]) & (w[5] <= w[6]) & (w[6] <= w[7]) & (w[7] <= w[8]))
            {
                break;
            }
            p += 8;
        }
        while p < n && v[p - 1] <= v[p] {
            p += 1;
        }
        if p == n {
            return true;
        }
        q = p + 1;
    }
    while q + 8 <= n {
        let w = &v[q - 1..q + 8];
        if !((w[0] >= w[1]) & (w[1] >= w[2]) & (w[2] >= w[3]) & (w[3] >= w[4])
            & (w[4] >= w[5]) & (w[5] >= w[6]) & (w[6] >= w[7]) & (w[7] >= w[8]))
        {
            break;
        }
        q += 8;
    }
    while q < n && v[q - 1] >= v[q] {
        q += 1;
    }
    if q != n {
        return false;
    }
    if p == 1 {
        v.reverse();
        return true;
    }
    if v[p - 2] <= v[n - 1] {
        // Every key from the peak onward is at least as large as those before it.
        v[p - 1..].reverse();
        return true;
    }
    let mut space = [std::mem::MaybeUninit::<T>::uninit(); MID_MAX];
    // SAFETY: the first n slots are written here, before any is read.
    let buf = unsafe {
        std::ptr::copy_nonoverlapping(v.as_ptr(), space.as_mut_ptr() as *mut T, n);
        std::slice::from_raw_parts_mut(space.as_mut_ptr() as *mut T, n)
    };
    let half = n / 2;
    if p == half || p == half + 1 {
        // The peak is in the middle: turn the second half round and the
        // two-ended merge applies.
        buf[half..].reverse();
        merge_halves(buf, v);
        return true;
    }
    // An up-then-down sequence merges from the outside in: the smallest
    // remaining key is always at one of the two ends.
    let (mut i, mut j) = (0usize, n - 1);
    for out in v.iter_mut() {
        // SAFETY: i <= j < n until the last key is taken.
        let (a, b) = unsafe { (*buf.get_unchecked(i), *buf.get_unchecked(j)) };
        let left = a <= b;
        *out = if left { a } else { b };
        i += left as usize;
        j = j.wrapping_sub(!left as usize);
    }
    true
}

dispatch!(fn small_runs = sorted_by_runs [T: RadixKey] [T] (v: &mut [T]) -> bool);

/// Merges the sorted halves `src[..n / 2]` and `src[n / 2..]` into `dst`,
/// working from both ends at once: two independent chains, no branches.
#[inline(always)]
fn merge_halves<T: RadixKey>(src: &[T], dst: &mut [T]) {
    let n = src.len();
    assert!(dst.len() == n);
    let half = n / 2;
    let (mut l, mut r) = (0usize, half);
    let (mut lb, mut rb) = (half as isize - 1, n as isize - 1);
    for k in 0..half {
        // SAFETY: after k < half steps in each direction, neither direction
        // can have used up a run, since both runs hold at least `half` keys.
        unsafe {
            let (a, b) = (*src.get_unchecked(l), *src.get_unchecked(r));
            let right = b < a;
            *dst.get_unchecked_mut(k) = if right { b } else { a };
            l += !right as usize;
            r += right as usize;
            let (a, b) = (*src.get_unchecked(lb as usize), *src.get_unchecked(rb as usize));
            let left = a > b;
            *dst.get_unchecked_mut(n - 1 - k) = if left { a } else { b };
            lb -= left as isize;
            rb -= !left as isize;
        }
    }
    if n % 2 == 1 {
        dst[half] = if l as isize <= lb { src[l] } else { src[r] };
    }
}

/// 33..=MID_MAX keys without structure: networks on two or four parts, then
/// two-ended merges.
#[inline(always)]
fn network_merge<T: RadixKey>(v: &mut [T]) {
    let n = v.len();
    let mut buf = [v[0]; MID_MAX];
    let buf = &mut buf[..n];
    let half = n / 2;
    if n <= 48 {
        // Above this, four short networks beat two long ones.
        buf.copy_from_slice(v);
        network_sort(&mut buf[..half]);
        network_sort(&mut buf[half..]);
    } else {
        let (a, b) = v.split_at_mut(half);
        let (x, y) = buf.split_at_mut(half);
        for (part, out) in [(a, x), (b, y)] {
            let q = part.len() / 2;
            network_sort(&mut part[..q]);
            network_sort(&mut part[q..]);
            merge_halves(part, out);
        }
    }
    merge_halves(buf, v);
}

/// Sorts input made of exactly two distinct values by counting them.
/// Returns false, with `v` untouched, for anything else.
#[inline(always)]
fn two_values<T: RadixKey>(v: &mut [T]) -> bool {
    let a = v[0];
    let Some(&b) = v.iter().find(|&&x| x != a) else { return true };
    let (mut ca, mut cb) = (0usize, 0usize);
    for &x in v.iter() {
        ca += (x == a) as usize;
        cb += (x == b) as usize;
    }
    if ca + cb != v.len() {
        return false;
    }
    let (lo, hi, c) = if a < b { (a, b, ca) } else { (b, a, cb) };
    v[..c].fill(lo);
    v[c..].fill(hi);
    true
}

dispatch!(fn mid_sort = mid_sort_impl [T: RadixKey] [T] (v: &mut [T]) -> ());

// 33..=MID_MAX keys.
#[inline(always)]
fn mid_sort_impl<T: RadixKey>(v: &mut [T]) {
    if sorted_by_runs(v) {
        return;
    }
    if T::BYTES > 1 && value_sort(v) {
        return;
    }
    let n = v.len();
    let s = n / 8;
    let sample = [v[0], v[s], v[2 * s], v[3 * s], v[4 * s], v[5 * s], v[6 * s], v[7 * s]];
    let mut repeats = 0;
    let mut others = 0;
    for i in 1..8 {
        repeats += sample[..i].contains(&sample[i]) as usize;
        others += (sample[i] != sample[0]) as usize;
    }
    if repeats >= 6 && others > 0 && two_values(v) {
        return;
    }
    if n > 64 && repeats >= 2 && count_values(v) {
        return;
    }
    network_merge(v);
}

/// Sorts 33..=MID_MAX keys by their values instead of by comparing them, if a
/// sample of eight keys says that will work. Returns false, with `v`
/// untouched, otherwise.
#[inline(always)]
fn value_sort<T: RadixKey>(v: &mut [T]) -> bool {
    let n = v.len();
    let s = n / 8;
    let (mut min, mut max) = (u64::MAX, 0u64);
    let mut sample = [0u64; 8];
    let (mut last, mut rising) = (0u64, 0usize);
    for i in 0..8 {
        let k = v[i * s].key();
        rising += (i > 0 && k > last) as usize;
        last = k;
        sample[i] = k;
        min = min.min(k);
        max = max.max(k);
    }
    if max - min < 256 && dense_sort(v, min, max) {
        return true;
    }
    if rising >= 6 && insert_nearly(v) {
        return true;
    }
    if n < 44 {
        return false;
    }
    // Repeated values are better counted: don't spend a pass finding that out.
    // So are tight clusters and very different magnitudes, by the networks.
    let range = max - min;
    let near = range >> 24;
    let mut repeats = 0;
    for i in 1..8 {
        repeats += sample[..i].iter().fold(false, |hit, &k| hit | (k.abs_diff(sample[i]) <= near)) as usize;
    }
    let wide = range >= 1 << 40;
    repeats < if wide { 1 } else { 2 } && bucket_sort(v, min, max)
}

/// Insertion sort that gives up once it has moved more keys than nearly
/// sorted input would need. `v` is left as some permutation of itself.
#[inline(always)]
fn insert_nearly<T: RadixKey>(v: &mut [T]) -> bool {
    let n = v.len();
    let mut budget = 7 * n;
    for i in 1..n {
        // SAFETY: 0 < j <= i < n == v.len() wherever v is indexed.
        unsafe {
            let x = *v.get_unchecked(i);
            let mut j = i;
            while j > 0 && *v.get_unchecked(j - 1) > x {
                *v.get_unchecked_mut(j) = *v.get_unchecked(j - 1);
                j -= 1;
            }
            *v.get_unchecked_mut(j) = x;
            match budget.checked_sub(i - j) {
                Some(left) => budget = left,
                None => return false,
            }
        }
    }
    true
}

/// Sorts spread-out keys by dropping each into a bucket by value. Only keys
/// that share a bucket are ever compared. Returns false, with `v` untouched,
/// if the keys pile into few buckets (duplicates, clusters, skew).
#[inline(always)]
fn bucket_sort<T: RadixKey>(v: &mut [T], min: u64, max: u64) -> bool {
    let n = v.len();
    let m = if n <= 64 { 128 } else { 256 };
    // The bucket range is the sampled range, widened. Keys outside it join
    // the end buckets, so no full min / max pass is needed.
    let pad = (max - min) / 3;
    let (lo, hi) = (min.saturating_sub(pad), max.saturating_add(pad));
    let shift = (64 - (hi - lo).leading_zeros() as usize).saturating_sub(8);
    let scale = (m << 16) / (((hi - lo) >> shift) as usize + 1);
    let mut digit = [0u8; MID_MAX];
    let mut ends = [0u8; 256];
    // Pairs of keys sharing a bucket: the work left for the insertion pass.
    let mut shared = 0usize;
    macro_rules! count {
        ($range:expr) => {
            for (x, slot) in v[$range].iter().zip(digit[$range].iter_mut()) {
                let d = ((((x.key().clamp(lo, hi) - lo) >> shift) as usize * scale) >> 16) & (m - 1);
                *slot = d as u8;
                // SAFETY: d is masked below m <= 256.
                let c = unsafe { ends.get_unchecked_mut(d) };
                shared += *c as usize;
                *c += 1;
            }
        };
    }
    count!(..32);
    if shared > 24 {
        return false; // clearly uneven: give up before reading the rest
    }
    count!(32..n);
    // At small sizes the networks beat a bucket pass with much left to insert.
    if shared > if n <= 54 { n * 3 / 4 } else { 2 * n } {
        return false;
    }
    let mut sum = 0u8;
    for c in ends[..m].iter_mut() {
        let t = *c;
        *c = sum;
        sum = sum.wrapping_add(t);
    }
    let mut raw = [std::mem::MaybeUninit::<T>::uninit(); MID_MAX];
    // The bucket of the key at each position after the scatter.
    let mut placed = [0u8; MID_MAX + 1];
    for (&x, &d) in v.iter().zip(digit.iter()) {
        // SAFETY: d < 256, and prefix sums keep every offset below n.
        unsafe {
            let p = ends.get_unchecked_mut(d as usize);
            *placed.get_unchecked_mut(*p as usize + 1) = d;
            raw.get_unchecked_mut(*p as usize).write(x);
            *p += 1;
        }
    }
    // SAFETY: the scatter wrote every one of the first n slots.
    v.copy_from_slice(unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const T, n) });
    // Insertion sort, visiting only the positions that don't begin a bucket.
    // Eight positions at a time: a zero byte in the XOR of neighbouring bucket
    // numbers marks a key that shares its bucket with the key before it.
    let mut same = 0u128;
    for at in (0..n).step_by(8) {
        // SAFETY: at + 9 <= MID_MAX + 1 == placed.len().
        let (a, b) = unsafe {
            let p = placed.as_ptr().add(at) as *const u64;
            (p.read_unaligned(), (placed.as_ptr().add(at + 1) as *const u64).read_unaligned())
        };
        let x = u64::from_le(a ^ b);
        let low = 0x7F7F_7F7F_7F7F_7F7Fu64;
        let zero = !(((x & low) + low) | x | low);
        let bits = (zero >> 7).wrapping_mul(0x0102_0408_1020_4080) >> 56;
        same |= (bits as u128) << at;
    }
    let mut rest = same & (u128::MAX >> (128 - n)) & !1;
    let starts = !rest;
    while rest != 0 {
        let i = rest.trailing_zeros() as usize;
        rest &= rest - 1;
        let first = 127 - (starts & ((1u128 << i) - 1)).leading_zeros() as usize;
        // SAFETY: first < i < n == v.len(), and first <= j <= i throughout.
        unsafe {
            let x = *v.get_unchecked(i);
            let mut j = i;
            while j > first && *v.get_unchecked(j - 1) > x {
                *v.get_unchecked_mut(j) = *v.get_unchecked(j - 1);
                j -= 1;
            }
            *v.get_unchecked_mut(j) = x;
        }
    }
    true
}

/// Sorts up to MID_MAX keys that all lie within 256 of each other by counting
/// them: no comparisons between keys and one write per key. Returns false,
/// with `v` untouched, for wider input.
#[inline(always)]
fn dense_sort<T: RadixKey>(v: &mut [T], min: u64, max: u64) -> bool {
    // Count into a window of 256 values centred on the sample: one pass, and
    // nothing has been changed if a key turns out to lie outside it.
    // Clamped so that the window cannot wrap around past u64::MAX.
    let base = min.saturating_sub((255 - (max - min)) / 2).min(u64::MAX - 255);
    let mut cnt = [0u8; 256];
    let (mut first, mut last) = (255usize, 0usize);
    for x in v.iter() {
        let d = x.key().wrapping_sub(base);
        if d >= 256 {
            return false;
        }
        let d = d as usize;
        cnt[d] += 1;
        first = first.min(d);
        last = last.max(d);
    }
    let mut at = 0;
    for (d, &c) in cnt.iter().enumerate().take(last + 1).skip(first) {
        if c != 0 {
            v[at..at + c as usize].fill(T::from_key(base + d as u64));
            at += c as usize;
        }
    }
    true
}

dispatch!(fn prelude = prelude_impl [T: RadixKey] [T] (v: &mut [T]) -> Plan);

#[inline(always)]
fn prelude_impl<T: RadixKey>(v: &mut [T]) -> Plan {
    let n = v.len();
    if n <= SMALL {
        if n < 8 || !v.windows(2).all(|w| w[0].key() <= w[1].key()) {
            network_sort(v);
        }
        return Plan::Done;
    }
    if T::BYTES > 1 && n < MERGE_MIN {
        return Plan::Std;
    }
    let prefix = sorted_prefix(v);
    if T::BYTES == 1 && prefix < n && n >= 128 && n <= u32::MAX as usize {
        counting_sort(v, 8);
        return Plan::Done;
    }
    if prefix == n || (n > SMALL_RADIX_MAX && nearly_sorted(v, prefix)) {
        return Plan::Done;
    }
    if T::BYTES > 1 && n >= 512 && n <= SMALL_RADIX_MAX {
        let s = n / 8;
        let (a, mut b, mut two) = (v[0], v[0], true);
        for i in 1..8 {
            let x = v[i * s];
            if x != a {
                two &= b == a || x == b;
                b = x;
            }
        }
        if two && b != a && two_values(v) {
            return Plan::Done;
        }
    }
    if T::BYTES > 1 && n >= 512 && n <= u32::MAX as usize && few_values_sort(v) {
        return Plan::Done;
    }
    if T::BYTES > 1 && n > MERGE_MAX && n <= SMALL_RADIX_MAX && piled_up(v) {
        piled_sort(v);
        return Plan::Done;
    }
    if T::BYTES > 1 && n >= 4096 && n <= u32::MAX as usize {
        // A sample suggests a narrow range: count right away and check the
        // range in the same pass, instead of reading everything twice.
        let k0 = v[0].key();
        let stride = n / 256;
        let seen = (0..256).fold(0u64, |d, i| d | (v[i * stride].key() ^ k0));
        let bits = 64 - seen.leading_zeros() as usize;
        if bits > 0 && bits <= COUNT_BITS && n >= (1 << bits) / 4 && counting_sort(v, bits) {
            return Plan::Done;
        }
        if n >= 32_768 && bits > COUNT_BITS && bits <= 20 && lsd::<T, 2, 1024>(v, bits) {
            return Plan::Done;
        }
    }
    // Bits above the highest differing bit are identical: skip them.
    let k0 = v[0].key();
    // If a few keys already differ in the type's top bit, no full pass is needed.
    let mut diff = v[..SMALL].iter().fold(0u64, |d, &x| d | (x.key() ^ k0));
    if diff >> (T::BYTES * 8 - 1) == 0 {
        diff = v.iter().fold(diff, |d, &x| d | (x.key() ^ k0));
    }
    if diff == 0 {
        return Plan::Done;
    }
    let bits = 64 - diff.leading_zeros() as usize;
    if bits <= COUNT_BITS && n >= 128 && n >= (1 << bits) / 4 && n <= u32::MAX as usize {
        return Plan::Count(bits);
    }
    if n > SMALL_RADIX_MAX && bits <= 24 {
        return Plan::Narrow(bits);
    }
    if n <= MERGE_MAX {
        return if n >= MERGE_MIN { Plan::Merge } else { Plan::Std };
    }
    if n <= SMALL_RADIX_MAX {
        return Plan::Small(bits);
    }
    if n < WIDE_MIN {
        return Plan::Std;
    }
    if n >= 8192 && n <= u32::MAX as usize && bits > 32 && log_sort(v, bits) {
        return Plan::Done;
    }
    if n >= 4096 && few_distinct(v) {
        return Plan::Std;
    }
    Plan::Wide(bits)
}

thread_local! {
    static SCRATCH: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Runs `f` with a scratch slice of `n` keys. The buffer is cached per
/// thread (up to KEEP_BYTES) so repeated sorts skip the page faults.
#[inline(always)]
fn with_scratch_inline<T: RadixKey, R>(n: usize, f: impl FnOnce(&mut [T]) -> R) -> R {
    const { assert!(std::mem::size_of::<T>() <= 8 && std::mem::align_of::<T>() <= 8) };
    let words = (n * std::mem::size_of::<T>()).div_ceil(8);
    let mut v = SCRATCH.with(|c| std::mem::take(&mut *c.borrow_mut()));
    if v.len() < words {
        v = vec![0u64; words];
    }
    // SAFETY: v holds >= n * size_of::<T>() initialised bytes, 8-aligned,
    // and T is a primitive integer, so any bit pattern is valid.
    let buf = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut T, n) };
    let r = f(buf);
    if v.len() * 8 <= KEEP_BYTES {
        SCRATCH.with(|c| *c.borrow_mut() = v);
    }
    r
}

fn with_scratch<T: RadixKey, R>(n: usize, f: impl FnOnce(&mut [T]) -> R) -> R {
    with_scratch_inline(n, f)
}

/// Smallest slice that `par_sort` splits across threads.
const PAR_MIN: usize = 90_000;
/// Minimum keys per thread in `par_sort`.
const PAR_CHUNK: usize = 16_384;

#[derive(Clone, Copy)]
struct Raw<T>(*mut T);
// SAFETY: threads only touch disjoint ranges through these pointers.
unsafe impl<T> Send for Raw<T> {}
unsafe impl<T> Sync for Raw<T> {}

type Job = Box<dyn FnOnce() + Send>;

/// How long idle workers and a waiting caller spin before parking.
const SPIN: std::time::Duration = std::time::Duration::from_micros(200);

struct Pool {
    tx: std::sync::Mutex<std::sync::mpsc::Sender<Job>>,
    cpus: usize,
}

/// Persistent workers: spawning threads per call costs more than the work
/// saved on mid-sized inputs.
fn pool() -> &'static Pool {
    static POOL: std::sync::OnceLock<Pool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let cpus = std::thread::available_parallelism().map_or(1, |p| p.get()).min(16);
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let rx = std::sync::Arc::new(std::sync::Mutex::new(rx));
        for _ in 1..cpus {
            let rx = rx.clone();
            std::thread::spawn(move || loop {
                // Spin briefly: back-to-back phases arrive within microseconds
                // and a parked thread takes tens of microseconds to wake.
                let t0 = std::time::Instant::now();
                let mut job = None;
                while t0.elapsed() < SPIN {
                    if let Ok(g) = rx.try_lock() {
                        if let Ok(j) = g.try_recv() {
                            job = Some(j);
                            break;
                        }
                    }
                    std::hint::spin_loop();
                }
                let job = match job {
                    Some(j) => j,
                    None => match rx.lock().unwrap().recv() {
                        Ok(j) => j,
                        Err(_) => break,
                    },
                };
                job();
            });
        }
        Pool { tx: std::sync::Mutex::new(tx), cpus }
    })
}

/// Runs `f(0..threads)`: index 0 on the calling thread, the rest on pool
/// workers. Returns once every call has finished.
fn run_parallel(threads: usize, f: &(dyn Fn(usize) + Sync)) {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};
    struct Latch {
        left: AtomicUsize,
        panicked: AtomicBool,
        m: std::sync::Mutex<()>,
        cv: std::sync::Condvar,
    }
    let latch = std::sync::Arc::new(Latch {
        left: AtomicUsize::new(threads - 1),
        panicked: AtomicBool::new(false),
        m: std::sync::Mutex::new(()),
        cv: std::sync::Condvar::new(),
    });
    // SAFETY: this function does not return until every job has finished
    // (the latch below), so the borrow of `f` outlives all uses.
    let f_static: &'static (dyn Fn(usize) + Sync) = unsafe { std::mem::transmute(f) };
    {
        let tx = pool().tx.lock().unwrap();
        for i in 1..threads {
            let latch = latch.clone();
            tx.send(Box::new(move || {
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f_static(i))).is_err() {
                    latch.panicked.store(true, Relaxed);
                }
                latch.left.fetch_sub(1, AcqRel);
                drop(latch.m.lock().unwrap());
                latch.cv.notify_all();
            }))
            .unwrap();
        }
    }
    let mine = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(0)));
    let t0 = std::time::Instant::now();
    while latch.left.load(Acquire) > 0 && t0.elapsed() < SPIN {
        std::hint::spin_loop();
    }
    let mut g = latch.m.lock().unwrap();
    while latch.left.load(Acquire) > 0 {
        g = latch.cv.wait(g).unwrap();
    }
    drop(g);
    if latch.panicked.load(Relaxed) || mine.is_err() {
        panic!("par_sort worker panicked");
    }
}

dispatch!(fn count_digits = count_digits_impl [T: RadixKey] [T] (src: &[T], h: &mut [u32], shift: usize, mask: u64) -> ());

#[inline(always)]
fn count_digits_impl<T: RadixKey>(src: &[T], h: &mut [u32], shift: usize, mask: u64) {
    assert!(h.len() as u64 > mask);
    for &x in src {
        // SAFETY: digit <= mask < h.len().
        unsafe { *h.get_unchecked_mut(((x.key() >> shift) & mask) as usize) += 1 };
    }
}

/// # Safety
/// `h` must hold, for every digit of `src`, a write offset into `dst` with
/// room for all of that digit's keys.
unsafe fn scatter_digits<T: RadixKey>(src: &[T], dst: *mut T, h: &mut [u32], shift: usize, mask: u64) {
    dispatch!(fn run = scatter_digits_impl [T: RadixKey] [T] (src: &[T], dst: Raw<T>, h: &mut [u32], shift: usize, mask: u64) -> ());
    run(src, Raw(dst), h, shift, mask);
}

#[inline(always)]
fn scatter_digits_impl<T: RadixKey>(src: &[T], dst: Raw<T>, h: &mut [u32], shift: usize, mask: u64) {
    assert!(h.len() as u64 > mask);
    for &x in src {
        let d = ((x.key() >> shift) & mask) as usize;
        // SAFETY: guaranteed by the caller of `scatter_digits`.
        unsafe {
            let p = h.get_unchecked_mut(d);
            *dst.0.add(*p as usize) = x;
            *p += 1;
        }
    }
}

/// Sorts `v` in ascending order using several threads for large inputs.
///
/// Same result as [`sort`]. Small inputs, skewed inputs and single-core
/// machines fall back to the sequential sort.
pub fn par_sort<T: RadixKey + Send + Sync>(v: &mut [T]) {
    let n = v.len();
    if n < PAR_MIN {
        return sort(v);
    }
    let threads = pool().cpus.min(n / PAR_CHUNK);
    if threads < 2 {
        return sort(v);
    }
    if presorted(v) {
        return;
    }
    // More chunks than threads, handed out on demand, so a thread that is
    // descheduled or shares a core does not hold up the phase.
    let chunks = threads * 4;
    let chunk = n.div_ceil(chunks);
    let part = |c: usize| (c * chunk).min(n)..((c + 1) * chunk).min(n);
    let each_chunk = |f: &(dyn Fn(usize) + Sync)| {
        let next = std::sync::atomic::AtomicUsize::new(0);
        run_parallel(threads, &|_| loop {
            let c = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if c >= chunks {
                break;
            }
            f(c);
        });
    };
    // OR of key differences: the highest set bit bounds the digits. If the
    // first keys already differ in the type's top bit, no full pass is needed.
    let k0 = v[0].key();
    let or_of = |keys: &[T]| keys.iter().fold(0u64, |d, &x| d | (x.key() ^ k0));
    let mut diff = or_of(&v[..SMALL]);
    if diff >> (T::BYTES * 8 - 1) == 0 {
        if n < 500_000 {
            // Cheaper than waking the workers for one extra phase.
            diff = or_of(v);
        } else {
            let all = std::sync::atomic::AtomicU64::new(diff);
            let vs: &[T] = v;
            each_chunk(&|c| {
                all.fetch_or(or_of(&vs[part(c)]), std::sync::atomic::Ordering::Relaxed);
            });
            diff = all.into_inner();
        }
    }
    if diff == 0 {
        return;
    }
    let bits = 64 - diff.leading_zeros() as usize;
    if few_distinct(v) {
        return v.sort_unstable();
    }
    let w = clog2(n / 4096).clamp(1, 8).min(bits);
    let m = 1usize << w;
    let shift = bits - w;
    let mask = (m - 1) as u64;

    // Per-chunk histograms of the top digit (flat: chunk c owns c*m..).
    let mut hists = vec![0u32; chunks * m];
    {
        let vs: &[T] = v;
        let hp = Raw(hists.as_mut_ptr());
        each_chunk(&|c| {
            let hp = hp;
            // SAFETY: each chunk is handed out once and owns its m counters.
            let h = unsafe { std::slice::from_raw_parts_mut(hp.0.add(c * m), m) };
            count_digits(&vs[part(c)], h, shift, mask);
        });
    }
    let mut start = vec![0usize; m + 1];
    for d in 0..m {
        start[d + 1] = start[d] + (0..chunks).map(|c| hists[c * m + d] as usize).sum::<usize>();
    }
    let biggest = (0..m).map(|d| start[d + 1] - start[d]).max().unwrap_or(0);
    if biggest * 2 > n {
        return sort(v); // skewed: the sequential path has the fallbacks
    }
    // Turn the histograms into per-chunk write offsets.
    for d in 0..m {
        let mut off = start[d] as u32;
        for c in 0..chunks {
            let k = hists[c * m + d];
            hists[c * m + d] = off;
            off += k;
        }
    }
    with_scratch(n, |buf: &mut [T]| {
        let bp = Raw(buf.as_mut_ptr());
        {
            let vs: &[T] = v;
            let hp = Raw(hists.as_mut_ptr());
            each_chunk(&|c| {
                let (bp, hp) = (bp, hp);
                // SAFETY: each chunk is handed out once and owns its offsets;
                // the offsets of different chunks and buckets are disjoint.
                unsafe {
                    let h = std::slice::from_raw_parts_mut(hp.0.add(c * m), m);
                    scatter_digits(&vs[part(c)], bp.0, h, shift, mask);
                }
            });
        }
        // Data is in `buf`, grouped by digit. Sort every bucket back into `v`.
        let vp = Raw(v.as_mut_ptr());
        let next = std::sync::atomic::AtomicUsize::new(0);
        let start = &start;
        run_parallel(threads, &|_| {
            let (bp, vp) = (bp, vp);
            let mut arena: Vec<u32> = Vec::new();
            loop {
                let d = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if d >= m {
                    break;
                }
                let (lo, hi) = (start[d], start[d + 1]);
                let k = hi - lo;
                // SAFETY: bucket ranges are disjoint, and each bucket is taken once.
                let (src, dst) = unsafe {
                    (std::slice::from_raw_parts_mut(bp.0.add(lo), k), std::slice::from_raw_parts_mut(vp.0.add(lo), k))
                };
                if shift == 0 {
                    dst.copy_from_slice(src);
                } else if k > SMALL {
                    fast(src, dst, shift, false, &mut arena);
                } else {
                    leaf(src, dst, false);
                }
            }
        });
    });
}

/// Wide keys: one MSD scatter into cache-sized buckets, each finished by
/// LSD passes plus insertion while hot in cache.
fn wide_sort<T: RadixKey>(v: &mut [T], bits: usize) {
    // Counters for the MSD levels; small inputs rarely need them (they fall
    // back to a heap buffer if they do).
    let mut arena = if v.len() > HOT { vec![0u32; 12 * 1024] } else { Vec::new() };
    with_scratch(v.len(), |buf| fast(v, buf, bits, true, &mut arena));
}

/// Probes 16 keys: true if they share few values of their top differing byte
/// (duplicates, clusters, skew), where a comparison sort beats radix passes.
#[inline(always)]
fn piled_up<T: RadixKey>(v: &[T]) -> bool {
    let stride = v.len() / 16;
    let k0 = v[0].key();
    let diff = (1..16).fold(0u64, |d, i| d | (v[i * stride].key() ^ k0));
    let shift = (64 - diff.leading_zeros() as usize).saturating_sub(8);
    let mut seen = [0u64; 4];
    for i in 0..16 {
        let d = (v[i * stride].key() >> shift) as u8;
        seen[(d >> 6) as usize] |= 1 << (d & 63);
    }
    seen.iter().map(|w| w.count_ones()).sum::<u32>() <= 13
}

dispatch!(fn piled_sort = piled_sort_impl [T: RadixKey] [T] (v: &mut [T]) -> ());

// Mid-sized input with duplicates, clusters or skew.
#[inline(always)]
fn piled_sort_impl<T: RadixKey>(v: &mut [T]) {
    let n = v.len();
    let stride = n / 32;
    let mut sample = [v[0]; 32];
    for (i, s) in sample.iter_mut().enumerate() {
        *s = v[i * stride];
    }
    network_sort(&mut sample);
    let distinct = 1 + sample.windows(2).filter(|w| w[0] != w[1]).count();
    let buckets = if n >= 512 { 256 } else { 128 };
    if distinct == 2 && two_values(v) {
        return;
    }
    if distinct <= 10 && count_values(v) {
        return;
    }
    // Buckets over the sampled range; keys outside it join the end buckets,
    // which keeps the digit monotonic without a min / max pass.
    let (lo, hi) = (sample[0].key(), sample[31].key());
    let shift = (64 - (hi - lo).leading_zeros() as usize).saturating_sub(clog2(buckets));
    let ranged = move |k: u64| ((k.clamp(lo, hi) - lo) >> shift) as usize & 255;
    // Keys of very different magnitudes would all land in the first ranged bucket.
    let skewed = lo < hi / 4096;
    if !skewed && scatter_once(v, ranged) {
        return;
    }
    let done = if n >= 512 { scatter_once(v, |k| log_digit(k, 2)) } else { scatter_once(v, |k| log_digit(k, 1)) };
    if !done && !(skewed && scatter_once(v, ranged)) {
        v.sort_unstable();
    }
}

/// Sorts input with at most 12 distinct values, one vectorisable pass per
/// value: each pass counts the current value and finds the next one up.
/// Returns false, with `v` untouched, if there are more.
#[inline(always)]
fn count_values<T: RadixKey>(v: &mut [T]) -> bool {
    let mut vals = [0u64; 12];
    let mut counts = [0usize; 12];
    let mut cur = v.iter().fold(u64::MAX, |m, x| m.min(x.key()));
    let mut len = 0;
    let mut seen = 0;
    while seen < v.len() {
        if len == vals.len() {
            return false;
        }
        let (mut c, mut next) = (0usize, u64::MAX);
        for x in v.iter() {
            let k = x.key();
            c += (k == cur) as usize;
            next = next.min(if k > cur { k } else { u64::MAX });
        }
        vals[len] = cur;
        counts[len] = c;
        len += 1;
        seen += c;
        cur = next;
    }
    let mut at = 0;
    for (&k, &c) in vals[..len].iter().zip(&counts) {
        v[at..at + c].fill(T::from_key(k));
        at += c;
    }
    true
}

/// One scatter of `v` by a monotonic digit below 256, then each bucket is
/// sorted on its own. Returns false, with `v` untouched, if one bucket would
/// hold more than a third of the keys.
#[inline(always)]
fn scatter_once<T: RadixKey>(v: &mut [T], digit: impl Fn(u64) -> usize) -> bool {
    let n = v.len();
    let mut ends = [0u16; 256];
    for x in v.iter() {
        // SAFETY: both digit functions return less than 256.
        unsafe { *ends.get_unchecked_mut(digit(x.key())) += 1 };
    }
    let (mut sum, mut biggest) = (0u16, 0u16);
    for c in ends.iter_mut() {
        let t = *c;
        biggest = biggest.max(t);
        *c = sum;
        sum += t;
    }
    if biggest as usize * 3 > n {
        return false;
    }
    let mut raw = [std::mem::MaybeUninit::<T>::uninit(); SMALL_RADIX_MAX];
    for &x in v.iter() {
        // SAFETY: prefix sums keep every offset below n <= SMALL_RADIX_MAX.
        unsafe {
            let p = ends.get_unchecked_mut(digit(x.key()));
            raw.get_unchecked_mut(*p as usize).write(x);
            *p += 1;
        }
    }
    // SAFETY: the scatter wrote every one of the first n slots.
    v.copy_from_slice(unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const T, n) });
    let mut lo = 0usize;
    for &end in ends.iter() {
        let hi = end as usize;
        match hi - lo {
            0 | 1 => {}
            2..=SMALL => {
                let b = &mut v[lo..hi];
                if !b.windows(2).all(|w| w[0] <= w[1]) {
                    network_sort(b);
                }
            }
            33..=MID_MAX => {
                // A bucket is rarely in order already: try it by value first.
                let b = &mut v[lo..hi];
                if !value_sort(b) {
                    mid_sort_impl(b);
                }
            }
            k if k <= 2 * MID_MAX => {
                // Often two clusters that shared a bucket.
                let b = &mut v[lo..hi];
                mid_sort_impl(&mut b[..k / 2]);
                mid_sort_impl(&mut b[k / 2..]);
                let mut buf = [b[0]; 2 * MID_MAX];
                buf[..k].copy_from_slice(b);
                merge_halves(&buf[..k], b);
            }
            _ => v[lo..hi].sort_unstable(),
        }
        lo = hi;
    }
    true
}

/// Most distinct values handled by `few_values_sort`.
const FEW_MAX: usize = 16;

dispatch!(fn few_values_sort = few_values_impl [T: RadixKey] [T] (v: &mut [T]) -> bool);

// Input made of a handful of distinct values, however far apart: a perfect
// hash of those values turns the sort into one counting pass. Returns false,
// with `v` untouched, if there are too many values or an unsampled one shows up.
#[inline(always)]
fn few_values_impl<T: RadixKey>(v: &mut [T]) -> bool {
    let n = v.len();
    let mut vals = [0u64; FEW_MAX];
    let mut len = 0;
    let stride = n / 128;
    for i in 0..128 {
        let k = v[i * stride].key();
        if !vals[..len].contains(&k) {
            if len == FEW_MAX {
                return false;
            }
            vals[len] = k;
            len += 1;
        }
    }
    let vals = &mut vals[..len];
    vals.sort_unstable();
    let slot = |k: u64, mul: u64| (k.wrapping_mul(mul) >> 56) as usize;
    let mut mul = 0x9E37_79B9_7F4A_7C15u64;
    let mut table = [0u64; 256];
    let mut tries = 0;
    'search: loop {
        let mut used = [false; 256];
        for &k in vals.iter() {
            let h = slot(k, mul);
            if used[h] {
                tries += 1;
                if tries > 256 {
                    return false;
                }
                mul = mul.wrapping_mul(0xD129_0E5B_6F3A_1C4D) | 1;
                continue 'search;
            }
            used[h] = true;
            table[h] = k;
        }
        // Empty slots hold a key that hashes elsewhere, so they never match.
        for h in 0..256 {
            if !used[h] {
                table[h] = *vals.iter().find(|&&k| slot(k, mul) != h).unwrap_or(&vals[0]);
            }
        }
        break;
    }
    let mut cnt = [[0u32; 256]; 4];
    let mut at = 0;
    while at < n {
        let end = (at + 1024).min(n);
        let mut miss = 0u64;
        let (quads, tail) = v[at..end].as_chunks::<4>();
        for q in quads {
            let k = [q[0].key(), q[1].key(), q[2].key(), q[3].key()];
            let h = [slot(k[0], mul), slot(k[1], mul), slot(k[2], mul), slot(k[3], mul)];
            miss |= (table[h[0]] ^ k[0]) | (table[h[1]] ^ k[1]) | (table[h[2]] ^ k[2]) | (table[h[3]] ^ k[3]);
            cnt[0][h[0]] += 1;
            cnt[1][h[1]] += 1;
            cnt[2][h[2]] += 1;
            cnt[3][h[3]] += 1;
        }
        for x in tail {
            let k = x.key();
            let h = slot(k, mul);
            miss |= table[h] ^ k;
            cnt[0][h] += 1;
        }
        if miss != 0 {
            return false;
        }
        at = end;
    }
    let mut out = 0;
    for &k in vals.iter() {
        let h = slot(k, mul);
        let c = (cnt[0][h] + cnt[1][h] + cnt[2][h] + cnt[3][h]) as usize;
        v[out..out + c].fill(T::from_key(k));
        out += c;
    }
    true
}

/// Bucket of `k` by magnitude: its bit length and the `mb` bits below the
/// leading one. Monotonic in `k`.
#[inline(always)]
fn log_digit(k: u64, mb: usize) -> usize {
    let e = 64 - k.leading_zeros() as usize;
    if e <= mb + 1 { k as usize } else { ((e - mb) << mb) + ((k >> (e - mb - 1)) as usize & ((1 << mb) - 1)) }
}

dispatch!(fn log_sort = log_sort_impl [T: RadixKey] [T] (v: &mut [T], bits: usize) -> bool);

// Keys spread over many orders of magnitude pile into one bucket of an
// ordinary top digit but split evenly by `log_digit`. Returns false, with
// `v` untouched, if a sample says the input is not like that.
#[inline(always)]
fn log_sort_impl<T: RadixKey>(v: &mut [T], bits: usize) -> bool {
    const M: usize = 2048;
    let n = v.len();
    // Fewer, larger buckets when there are fewer keys.
    let mb = if n < 400_000 { 2 } else { 5 };
    let stride = n / 256;
    let mut top = [0u16; 256];
    let mut log = [0u16; M];
    let (mut top_max, mut log_max) = (0, 0);
    for i in 0..256 {
        let k = v[i * stride].key();
        let t = &mut top[(k >> (bits - 8)) as usize & 255];
        *t += 1;
        top_max = top_max.max(*t);
        let l = &mut log[log_digit(k, mb)];
        *l += 1;
        log_max = log_max.max(*l);
    }
    if top_max < 96 || log_max > 40 {
        return false;
    }
    let mut ends = [0u32; M];
    for x in v.iter() {
        // SAFETY: log_digit is below 60 * 32 < M.
        unsafe { *ends.get_unchecked_mut(log_digit(x.key(), mb)) += 1 };
    }
    let mut sum = 0u32;
    for c in ends.iter_mut() {
        let t = *c;
        *c = sum;
        sum += t;
    }
    let mut arena: Vec<u32> = Vec::new();
    with_scratch(n, |buf: &mut [T]| {
        for &x in v.iter() {
            // SAFETY: prefix sums keep every offset below n.
            unsafe {
                let p = ends.get_unchecked_mut(log_digit(x.key(), mb));
                *buf.get_unchecked_mut(*p as usize) = x;
                *p += 1;
            }
        }
        let mut lo = 0usize;
        for (d, &end) in ends.iter().enumerate() {
            let hi = end as usize;
            // Bits below the ones the digit fixed.
            let rest = if d < 2 << mb { 0 } else { (d >> mb) - 1 };
            let (b, a) = (&mut buf[lo..hi], &mut v[lo..hi]);
            if b.len() <= SMALL || rest == 0 {
                a.copy_from_slice(b);
                if rest != 0 && a.len() > 1 {
                    network_sort(a);
                }
            } else {
                fast(b, a, rest, false, &mut arena);
            }
            lo = hi;
        }
    });
    true
}

/// Most differing bits handled by `counting_sort`.
const COUNT_BITS: usize = 16;

#[inline(always)]
fn is_signed<T: RadixKey>() -> bool {
    <T as private::Sealed>::SIGNED
}

dispatch!(fn counting_sort = counting_sort_impl [T: RadixKey] [T] (v: &mut [T], bits: usize) -> bool);

// Keys carry no payload, so when few bits differ the sorted output can be
// written straight from the counts: one read, one sequential write. Returns
// false, with `v` untouched, if some key differs above the low `bits` bits.
#[inline(always)]
fn counting_sort_impl<T: RadixKey>(v: &mut [T], bits: usize) -> bool {
    let m = 1usize << bits;
    let mask = (m - 1) as u64;
    let k0 = v[0].key();
    let prefix = k0 & !mask;
    let mut diff = 0u64;
    let mut stack = [0u32; 4 * 1024];
    let mut heap: Vec<u32>;
    // Several tables for small ranges: repeated keys would otherwise wait on
    // the previous increment of the same counter.
    let ways = if bits <= 10 { 4 } else { 1 };
    let narrow_counters = T::BYTES > 1 && bits > 12 && v.len() < 1 << 28;
    if narrow_counters {
        // 16-bit counters keep a 64K-entry table inside L2; the rare counter
        // that wraps carries into a wide table.
        let mut low = vec![0u16; m];
        let mut high: Vec<u32> = Vec::new();
        // A macro, not a closure: it must compile into the AVX2 copy of this loop.
        macro_rules! bump {
            ($d:expr) => {{
                let d: usize = $d;
                // SAFETY: every use passes d <= mask < m == low.len().
                unsafe {
                    let c = low.get_unchecked_mut(d);
                    *c = c.wrapping_add(1);
                    if *c == 0 {
                        wrapped(&mut high, m, d);
                    }
                }
            }};
        }
        let mut i = 0;
        if T::BYTES == 2 && bits == 16 {
            // Four keys per load; the whole type is the digit.
            let flip = if is_signed::<T>() { 0x8000_8000_8000_8000u64 } else { 0 };
            while i + 4 <= v.len() {
                // SAFETY: T is two bytes and keys i..i + 4 are in bounds.
                let word = unsafe { (v.as_ptr().add(i) as *const u64).read_unaligned() } ^ flip;
                bump!(word as u16 as usize);
                bump!((word >> 16) as u16 as usize);
                bump!((word >> 32) as u16 as usize);
                bump!((word >> 48) as usize);
                i += 4;
            }
        }
        for x in &v[i..] {
            let k = x.key();
            diff |= k ^ k0;
            bump!((k & mask) as usize);
        }
        if diff & !mask != 0 {
            return false;
        }
        if high.is_empty() {
            write_counts(v, prefix, m, low.iter().map(|&c| c as u32));
        } else {
            write_counts(v, prefix, m, low.iter().zip(&high).map(|(&c, &h)| c as u32 + h));
        }
        return true;
    }
    let cnt: &mut [u32] = if m * ways <= stack.len() {
        &mut stack[..m * ways]
    } else {
        heap = vec![0u32; m];
        &mut heap
    };
    if T::BYTES == 1 {
        // Eight keys per load; the digits come out of the register. Signed
        // bytes get their sign bits flipped, which is what `key` does.
        let flip = if is_signed::<T>() {
            0x8080_8080_8080_8080u64
        } else {
            0
        };
        let mut tab = [[0u32; 256]; 4];
        let mut i = 0;
        macro_rules! count_word {
            ($word:expr) => {{
                let word: u64 = $word ^ flip;
                // SAFETY: a byte indexes a 256-entry table.
                unsafe {
                    *tab[0].get_unchecked_mut(word as u8 as usize) += 1;
                    *tab[1].get_unchecked_mut((word >> 8) as u8 as usize) += 1;
                    *tab[2].get_unchecked_mut((word >> 16) as u8 as usize) += 1;
                    *tab[3].get_unchecked_mut((word >> 24) as u8 as usize) += 1;
                    *tab[0].get_unchecked_mut((word >> 32) as u8 as usize) += 1;
                    *tab[1].get_unchecked_mut((word >> 40) as u8 as usize) += 1;
                    *tab[2].get_unchecked_mut((word >> 48) as u8 as usize) += 1;
                    *tab[3].get_unchecked_mut((word >> 56) as usize) += 1;
                }
            }};
        }
        while i + 32 <= v.len() {
            // SAFETY: T is one byte and keys i..i + 32 are in bounds.
            let w = unsafe { (v.as_ptr().add(i) as *const [u64; 4]).read_unaligned() };
            count_word!(w[0]);
            count_word!(w[1]);
            count_word!(w[2]);
            count_word!(w[3]);
            i += 32;
        }
        while i + 8 <= v.len() {
            // SAFETY: T is one byte and keys i..i + 8 are in bounds.
            count_word!(unsafe { (v.as_ptr().add(i) as *const u64).read_unaligned() });
            i += 8;
        }
        for x in &v[i..] {
            tab[0][x.key() as usize] += 1;
        }
        for d in 0..256 {
            let c: u32 = tab.iter().map(|h| h[d]).sum();
            if c != 0 {
                diff |= d as u64 ^ k0;
                cnt[d & (m - 1)] += c;
            }
        }
        if diff & !mask != 0 {
            return false;
        }
        for c in cnt[m..].iter_mut() {
            *c = 0;
        }
    } else if ways == 4 {
        let (c0, rest) = cnt.split_at_mut(m);
        let (c1, rest) = rest.split_at_mut(m);
        let (c2, c3) = rest.split_at_mut(m);
        let (octs, tail) = v.as_chunks::<8>();
        for q in octs {
            let k: [u64; 8] = std::array::from_fn(|t| q[t].key());
            diff |= ((k[0] ^ k0) | (k[1] ^ k0) | (k[2] ^ k0) | (k[3] ^ k0))
                | ((k[4] ^ k0) | (k[5] ^ k0) | (k[6] ^ k0) | (k[7] ^ k0));
            // SAFETY: every digit is <= mask < m, the length of each table.
            unsafe {
                *c0.get_unchecked_mut((k[0] & mask) as usize) += 1;
                *c1.get_unchecked_mut((k[1] & mask) as usize) += 1;
                *c2.get_unchecked_mut((k[2] & mask) as usize) += 1;
                *c3.get_unchecked_mut((k[3] & mask) as usize) += 1;
                *c0.get_unchecked_mut((k[4] & mask) as usize) += 1;
                *c1.get_unchecked_mut((k[5] & mask) as usize) += 1;
                *c2.get_unchecked_mut((k[6] & mask) as usize) += 1;
                *c3.get_unchecked_mut((k[7] & mask) as usize) += 1;
            }
        }
        for x in tail {
            diff |= x.key() ^ k0;
            cnt[(x.key() & mask) as usize] += 1;
        }
    } else {
        for x in v.iter() {
            let k = x.key();
            diff |= k ^ k0;
            // SAFETY: the digit is <= mask < m <= cnt.len().
            unsafe { *cnt.get_unchecked_mut((k & mask) as usize) += 1 };
        }
    }
    if diff & !mask != 0 {
        return false;
    }
    if ways == 4 {
        for d in 0..m {
            cnt[d] += cnt[m + d] + cnt[2 * m + d] + cnt[3 * m + d];
        }
    }
    write_counts(v, prefix, m, cnt[..m].iter().copied());
    true
}

#[cold]
#[inline(never)]
fn wrapped(high: &mut Vec<u32>, m: usize, d: usize) {
    if high.is_empty() {
        *high = vec![0u32; m];
    }
    high[d] += 1 << 16;
}

#[inline(always)]
fn write_counts<T: RadixKey>(v: &mut [T], prefix: u64, m: usize, counts: impl Iterator<Item = u32>) {
    if v.len() < 8 * m {
        write_runs::<T, 8>(v, prefix, counts);
    } else {
        write_runs::<T, 32>(v, prefix, counts);
    }
}

#[inline(always)]
fn write_runs<T: RadixKey, const W: usize>(v: &mut [T], prefix: u64, counts: impl Iterator<Item = u32>) {
    let n = v.len();
    let mut at = 0usize;
    for (d, c) in counts.enumerate() {
        let x = T::from_key(prefix | d as u64);
        let end = at + c as usize;
        if c as usize <= W && at + W <= n {
            // Short run: one fixed-width store; later runs overwrite the excess.
            v[at..at + W].fill(x);
        } else {
            v[at..end].fill(x);
        }
        at = end;
    }
}

/// Input that is sorted except for a small share of keys: those are pulled
/// out, sorted on their own and merged back. Returns false if the input does
/// not look like that; `v` is then still a permutation of the input.
fn nearly_sorted<T: RadixKey>(v: &mut [T], prefix: usize) -> bool {
    let n = v.len();
    let stride = (n - 1) / 256;
    let mut descents = 0;
    for i in 0..256 {
        descents += (v[i * stride].key() > v[i * stride + 1].key()) as usize;
        if descents > 16 {
            return false;
        }
    }
    let limit = n / 16;
    let mut out: Vec<T> = Vec::new();
    // The sorted prefix is kept as it is.
    let mut kept = prefix;
    let mut in_a_row = 0;
    for i in kept..n {
        let x = v[i];
        let k = x.key();
        if k >= v[kept - 1].key() {
            if !out.is_empty() {
                v[kept] = x;
            }
            kept += 1;
            in_a_row = 0;
            continue;
        }
        if out.len() >= limit {
            // Too many. The gap v[kept..i] is exactly as long as `out`.
            v[kept..i].copy_from_slice(&out);
            return false;
        }
        if kept >= 2 && k >= v[kept - 2].key() {
            // The previous key was the one out of place.
            out.push(v[kept - 1]);
            v[kept - 1] = x;
            in_a_row = 0;
            continue;
        }
        out.push(x);
        in_a_row += 1;
        if in_a_row == 8 {
            // A long run of rejects means a few too-large keys were kept.
            // Take those back out and look at the run again.
            in_a_row = 0;
            let mut run = [x; 8];
            run.copy_from_slice(&out[out.len() - 8..]);
            let mut low = run.map(|y| y.key());
            low.sort_unstable();
            let mut pop = 0;
            while pop < 16 && pop < kept - 1 && v[kept - 1 - pop].key() > low[1] {
                pop += 1;
            }
            if pop < 16 {
                out.truncate(out.len() - 8);
                out.extend_from_slice(&v[kept - pop..kept]);
                kept -= pop;
                for y in run {
                    if y.key() >= v[kept - 1].key() {
                        v[kept] = y;
                        kept += 1;
                    } else {
                        out.push(y);
                    }
                }
            }
        }
    }
    sort(&mut out);
    merge_back(v, kept, &out);
    true
}

dispatch!(fn merge_back = merge_back_impl [T: RadixKey] [T] (v: &mut [T], kept: usize, out: &[T]) -> ());

// Merges the sorted `out` into the sorted `v[..kept]`, filling `v` from the
// back; runs of kept keys move as blocks. The insertion point is found by
// stepping back 32 keys at a time and counting inside the last step, which
// mispredicts far less than a binary search when the runs are short.
#[inline(always)]
fn merge_back_impl<T: RadixKey>(v: &mut [T], kept: usize, out: &[T]) {
    let mut end = kept;
    for j in (0..out.len()).rev() {
        let k = out[j].key();
        let mut hi = end;
        let mut steps = 0;
        while hi >= 32 && steps < 16 && v[hi - 32].key() > k {
            hi -= 32;
            steps += 1;
        }
        let p = if steps == 16 {
            let mut step = 32;
            while step <= hi && v[hi - step].key() > k {
                step *= 2;
            }
            let lo = hi.saturating_sub(step);
            lo + v[lo..hi].partition_point(|y| y.key() <= k)
        } else {
            let lo = hi.saturating_sub(32);
            lo + v[lo..hi].iter().map(|y| (y.key() <= k) as usize).sum::<usize>()
        };
        v.copy_within(p..end, p + j + 1);
        v[p + j] = out[j];
        end = p;
    }
}

#[inline(always)]
fn sorted_prefix<T: RadixKey>(v: &mut [T]) -> usize {
    let n = v.len();
    if v[0].key() > v[1].key() {
        let mut p = 1;
        while p < n {
            let end = (p + 128).min(n);
            if !v[p - 1..end].windows(2).fold(true, |ok, w| ok & (w[0].key() >= w[1].key())) {
                return 1;
            }
            p = end;
        }
        v.reverse();
        return n;
    }
    let mut p = 1;
    while p < n {
        let end = (p + 128).min(n);
        if !v[p - 1..end].windows(2).fold(true, |ok, w| ok & (w[0].key() <= w[1].key())) {
            while v[p - 1].key() <= v[p].key() {
                p += 1;
            }
            return p;
        }
        p = end;
    }
    n
}

#[inline(always)]
fn presorted<T: RadixKey>(v: &mut [T]) -> bool {
    sorted_prefix(v) == v.len()
}

/// Samples 64 keys: true if there are few distinct values (many equal keys
/// favour the std sort's equal-run handling).
fn few_distinct<T: RadixKey>(v: &[T]) -> bool {
    let stride = v.len() / 64;
    let mut smp = [0u64; 64];
    for (i, s) in smp.iter_mut().enumerate() {
        *s = v[i * stride].key();
    }
    smp.sort_unstable();
    1 + smp.windows(2).filter(|w| w[0] != w[1]).count() <= 24
}

// LSD radix sort over the low `bits` bits (at most 24), `P` passes of
// balanced digit width (at most 8 bits).
dispatch!(fn lsd = lsd_impl [T: RadixKey, const P: usize, const M: usize] [T, P, M] (v: &mut [T], bits: usize) -> bool);

#[inline(always)]
fn lsd_impl<T: RadixKey, const P: usize, const M: usize>(v: &mut [T], bits: usize) -> bool {
    let n = v.len();
    let w = bits.div_ceil(P);
    let mask = (1u64 << w) - 1;
    let mut hist = [[0usize; M]; P];
    let (k0, mut diff) = (v[0].key(), 0u64);
    for &x in v.iter() {
        let k = x.key();
        diff |= k ^ k0;
        for q in 0..P {
            // SAFETY: digit <= mask < M.
            unsafe { *hist.get_unchecked_mut(q).get_unchecked_mut(((k >> (q * w)) & mask) as usize) += 1 };
        }
    }
    if diff >> bits != 0 {
        // The caller guessed the range from a sample and it is wider.
        return false;
    }
    with_scratch_inline(n, #[inline(always)] |buf: &mut [T]| lsd_passes::<T, P, M>(v, buf, &mut hist, w, mask));
    true
}

#[inline(always)]
fn lsd_passes<T: RadixKey, const P: usize, const M: usize>(
    v: &mut [T],
    buf: &mut [T],
    hist: &mut [[usize; M]; P],
    w: usize,
    mask: u64,
) {
    let n = v.len();
    let mut in_v = true;
    for q in 0..P {
        let h = &mut hist[q];
        if h.iter().any(|&c| c == n) {
            continue;
        }
        let mut sum = 0;
        for c in h.iter_mut() {
            let t = *c;
            *c = sum;
            sum += t;
        }
        let (src, dst): (&[T], &mut [T]) =
            if in_v { (&*v, &mut buf[..]) } else { (&buf[..], &mut *v) };
        let shift = q * w;
        for &x in src {
            let d = ((x.key() >> shift) & mask) as usize;
            // SAFETY: prefix sums keep every offset below n.
            unsafe {
                *dst.get_unchecked_mut(*h.get_unchecked(d)) = x;
                *h.get_unchecked_mut(d) += 1;
            }
        }
        in_v = !in_v;
    }
    if !in_v {
        v.copy_from_slice(buf);
    }
}

/// Insertion sort that gives up (returns false, slice still a permutation)
/// once it has shifted more than `budget` elements.
#[inline(always)]
fn insertion_budget<T: RadixKey>(v: &mut [T], mut budget: usize) -> bool {
    for i in 1..v.len() {
        let x = v[i];
        let k = x.key();
        let mut j = i;
        while j > 0 && v[j - 1].key() > k {
            v[j] = v[j - 1];
            j -= 1;
        }
        v[j] = x;
        let moved = i - j;
        if moved > budget {
            return false;
        }
        budget -= moved;
    }
    true
}

fn clog2(x: usize) -> usize {
    if x <= 1 { 0 } else { (usize::BITS - (x - 1).leading_zeros()) as usize }
}

/// Sorts `a` by its low `bits` bits. The result lands in `a` if `in_a`,
/// else in `b`. `arena` holds the per-level counters.
///
/// Big slices are split by one MSD scatter into cache-sized buckets; each
/// bucket is finished by `hot`.
fn fast<T: RadixKey>(a: &mut [T], b: &mut [T], bits: usize, in_a: bool, arena: &mut [u32]) {
    if a.len() <= HOT {
        hot(a, b, bits, in_a, arena);
    } else {
        msd_step(a, b, bits, in_a, arena);
    }
}

/// Largest length for `block_merge_sort` (its scratch lives on the stack).
const MERGE_MAX: usize = 64;
/// Network blocks plus merges only pay from this length (std wins below).
const MERGE_MIN: usize = 48;
/// Largest length for `small_radix` (stack scratch).
const SMALL_RADIX_MAX: usize = 3072;

/// Blocks of 32 by network, then bottom-up branch-free merges.
fn block_merge_sort<T: RadixKey>(v: &mut [T]) {
    let n = v.len();
    debug_assert!(n > SMALL && n <= MERGE_MAX);
    for block in v.chunks_mut(SMALL) {
        if block.len() >= 2 {
            network_sort(block);
        }
    }
    let mut buf = [0u64; MERGE_MAX];
    // SAFETY: T is a primitive of at most 8 bytes, buf is 8-aligned and
    // holds MERGE_MAX >= n words.
    let buf = unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut T, n) };
    let mut in_v = true;
    let mut width = SMALL;
    while width < n {
        let (src, dst): (&[T], &mut [T]) = if in_v { (&*v, &mut *buf) } else { (&*buf, &mut *v) };
        let mut start = 0;
        while start < n {
            let mid = (start + width).min(n);
            let end = (start + 2 * width).min(n);
            merge_runs(&src[start..mid], &src[mid..end], &mut dst[start..end]);
            start = end;
        }
        in_v = !in_v;
        width *= 2;
    }
    if !in_v {
        v.copy_from_slice(buf);
    }
}

/// Merges sorted `a` and `b` into `out`; the next key is picked by a select,
/// so there is no data-dependent branch.
fn merge_runs<T: RadixKey>(a: &[T], b: &[T], out: &mut [T]) {
    let (mut i, mut j, mut k) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        let (x, y) = (a[i], b[j]);
        let take_b = y.key() < x.key();
        out[k] = if take_b { y } else { x };
        i += !take_b as usize;
        j += take_b as usize;
        k += 1;
    }
    out[k..k + a.len() - i].copy_from_slice(&a[i..]);
    let k = k + a.len() - i;
    out[k..].copy_from_slice(&b[j..]);
}

// 65..=SMALL_RADIX_MAX keys: radix passes over the top ~log2(n) bits
// between the keys and a stack buffer, then one insertion pass. No
// allocation.
dispatch!(fn small_radix = small_radix_impl [T: RadixKey] [T] (v: &mut [T], bits: usize) -> ());

#[inline(always)]
fn small_radix_impl<T: RadixKey>(v: &mut [T], bits: usize) {
    let n = v.len();
    // Resolve 14 bits from 200 keys and 16 from 1500: almost no insertion
    // work is left.
    let want = (clog2(n) + 1).max(match n {
        0..200 => 0,
        200..1500 => 14,
        _ => 16,
    }).min(bits);
    let mut raw = [std::mem::MaybeUninit::<u64>::uninit(); SMALL_RADIX_MAX];
    // SAFETY: T is a primitive of at most 8 bytes; raw is 8-aligned and
    // holds SMALL_RADIX_MAX >= n words, all written before they are read.
    let buf = unsafe { std::slice::from_raw_parts_mut(raw.as_mut_ptr() as *mut T, n) };
    if want <= 8 {
        small_pass1::<T>(v, buf, bits, want);
    } else {
        small_pass2::<T>(v, buf, bits, want);
    }
}

/// True if the keys pile up in few buckets of `h` (duplicates, clusters,
/// skew): the insertion pass would be slow and a comparison sort wins.
#[inline(always)]
fn lopsided(h: &[u32], n: usize) -> bool {
    let squares: u64 = h.iter().map(|&c| c as u64 * c as u64).sum();
    squares as usize > 3 * (n + n * n / h.len())
}

/// One scatter pass on the top `want` (<= 12) bits.
#[inline(always)]
fn small_pass1<T: RadixKey>(v: &mut [T], buf: &mut [T], bits: usize, want: usize) {
    let shift = bits - want;
    let mask = (1u64 << want) - 1;
    let m = 1usize << want;
    let mut hist = [0u32; 256];
    for &x in v.iter() {
        // SAFETY: digit <= mask < m <= 4096.
        unsafe { *hist.get_unchecked_mut(((x.key() >> shift) & mask) as usize) += 1 };
    }
    if lopsided(&hist[..m], v.len()) {
        return give_up(v);
    }
    let mut sum = 0u32;
    for c in hist[..m].iter_mut() {
        let t = *c;
        *c = sum;
        sum += t;
    }
    for &x in v.iter() {
        let d = ((x.key() >> shift) & mask) as usize;
        // SAFETY: prefix sums keep every offset below n.
        unsafe {
            let p = hist.get_unchecked_mut(d);
            *buf.get_unchecked_mut(*p as usize) = x;
            *p += 1;
        }
    }
    finish_impl(v, buf, false, true);
}

/// Two LSD passes over the top `want` (<= 16) bits.
#[inline(always)]
fn small_pass2<T: RadixKey>(v: &mut [T], buf: &mut [T], bits: usize, want: usize) {
    let w = want.div_ceil(2);
    let shift0 = bits.saturating_sub(2 * w);
    let mask = (1u64 << w) - 1;
    let mut hist = [[0u32; 256]; 2];
    for &x in v.iter() {
        let k = x.key() >> shift0;
        // SAFETY: digit <= mask < 256.
        unsafe {
            *hist[0].get_unchecked_mut((k & mask) as usize) += 1;
            *hist[1].get_unchecked_mut(((k >> w) & mask) as usize) += 1;
        }
    }
    if lopsided(&hist[1][..1 << w], v.len()) {
        return give_up(v);
    }
    for q in 0..2 {
        let h = &mut hist[q];
        let mut sum = 0u32;
        for c in h[..1 << w].iter_mut() {
            let t = *c;
            *c = sum;
            sum += t;
        }
        let shift = shift0 + q * w;
        let (src, dst): (&[T], &mut [T]) = if q == 0 { (&*v, &mut *buf) } else { (&*buf, &mut *v) };
        for &x in src {
            let d = ((x.key() >> shift) & mask) as usize;
            // SAFETY: prefix sums keep every offset below n.
            unsafe {
                let p = h.get_unchecked_mut(d);
                *dst.get_unchecked_mut(*p as usize) = x;
                *p += 1;
            }
        }
    }
    finish_impl(v, buf, true, true);
}

fn leaf<T: RadixKey>(a: &mut [T], b: &mut [T], in_a: bool) {
    if in_a {
        network_sort(a);
    } else {
        b.copy_from_slice(a);
        network_sort(b);
    }
}

// One MSD scatter of `a` into `b`, then each bucket is sorted.
dispatch!(fn msd_step = msd_step_impl [T: RadixKey] [T] (a: &mut [T], b: &mut [T], bits: usize, in_a: bool, arena: &mut [u32]) -> ());

#[inline(always)]
fn msd_step_impl<T: RadixKey>(a: &mut [T], b: &mut [T], bits: usize, in_a: bool, arena: &mut [u32]) {
    let n = a.len();
    // Skip high bits that every key in this slice shares.
    let bits = if n > 1 << 18 {
        bits
    } else {
        let k0 = a[0].key();
        let diff = a.iter().fold(0u64, |d, &x| d | (x.key() ^ k0)) & (u64::MAX >> (64 - bits));
        if diff == 0 {
            if !in_a {
                b.copy_from_slice(a);
            }
            return;
        }
        64 - diff.leading_zeros() as usize
    };
    // Aim for buckets of a few thousand keys (they fit in L1/L2).
    let w = if n > HOT {
        clog2(n >> if T::BYTES == 4 { 11 } else { 12 }).clamp(1, 8)
    } else {
        clog2(n).saturating_sub(2).clamp(3, 10)
    }
    .min(bits);
    let m = 1usize << w;
    let shift = bits - w;
    let mask = (m - 1) as u64;
    let mut heap: Vec<u32> = Vec::new();
    let (cnt, rest): (&mut [u32], &mut [u32]) = if arena.len() >= m {
        arena.split_at_mut(m)
    } else {
        heap.resize(m, 0);
        (&mut heap[..], &mut [])
    };
    cnt.fill(0);
    for &x in a.iter() {
        // SAFETY: digit <= mask < m == cnt.len().
        unsafe { *cnt.get_unchecked_mut(((x.key() >> shift) & mask) as usize) += 1 };
    }
    let (mut mx, mut sum) = (0u32, 0u32);
    for c in cnt.iter_mut() {
        let t = *c;
        mx = mx.max(t);
        *c = sum;
        sum += t;
    }
    let mx = mx as usize;
    if mx == n {
        // Every key shares this digit.
        fast(a, b, shift, in_a, rest);
        return;
    }
    if mx * 4 > n * 3 {
        // One bucket holds most keys: radix is not helping here.
        a.sort_unstable();
        if !in_a {
            b.copy_from_slice(a);
        }
        return;
    }
    for &x in a.iter() {
        let d = ((x.key() >> shift) & mask) as usize;
        // SAFETY: cnt[d] stays inside bucket d, which is inside 0..n.
        unsafe {
            let p = cnt.get_unchecked_mut(d);
            *b.get_unchecked_mut(*p as usize) = x;
            *p += 1;
        }
    }
    // Data now in `b`, grouped by digit; cnt[d] is the end of bucket d.
    if shift == 0 {
        if in_a {
            a.copy_from_slice(b);
        }
        return;
    }
    let mut lo = 0usize;
    for d in 0..m {
        let hi = cnt[d] as usize;
        let k = hi - lo;
        if k > SMALL {
            if is_signed::<T>() {
                // Keys of one bucket share their sign bit, so they sort the
                // same as unsigned integers, without flipping it per key.
                type U<T> = <T as private::Sealed>::Bits;
                // SAFETY: `Bits` is the unsigned integer of T's size.
                let (x, y) = unsafe {
                    (
                        std::slice::from_raw_parts_mut(b[lo..].as_mut_ptr() as *mut U<T>, k),
                        std::slice::from_raw_parts_mut(a[lo..].as_mut_ptr() as *mut U<T>, k),
                    )
                };
                fast(x, y, shift, !in_a, rest);
            } else {
                fast(&mut b[lo..hi], &mut a[lo..hi], shift, !in_a, rest);
            }
        } else if k > 1 {
            leaf(&mut b[lo..hi], &mut a[lo..hi], !in_a);
        } else if in_a && k == 1 {
            a[lo] = b[lo];
        }
        lo = hi;
    }
}

/// Sorts a cache-sized slice: stable LSD passes over its top ~log2(n)
/// differing bits, then one fused copy-and-insertion pass.
fn hot<T: RadixKey>(a: &mut [T], b: &mut [T], bits: usize, in_a: bool, arena: &mut [u32]) {
    let n = a.len();
    if bits == 0 {
        if !in_a {
            b.copy_from_slice(a);
        }
        return;
    }
    if n <= SMALL {
        leaf(a, b, in_a);
        return;
    }
    let rb = bits;
    // Resolve about log2(n)+1 bits: roughly half a key per bucket.
    let want = (clog2(n) + 1).min(rb);
    if n >= 64 && want < rb && window_collides(a, rb - want, want) {
        // The chosen bits do not spread the keys (clustered data): go MSD,
        // which skips the constant bits first.
        msd_step(a, b, rb, in_a, arena);
        return;
    }
    if n <= 8192 && rb >= 16 {
        // Two full 8-bit passes cost the same as two narrower ones and leave
        // almost nothing for the insertion pass.
        return hot_lsd::<T, 2, 256>(a, b, rb, 16, in_a, arena);
    }
    let passes = want.div_ceil(LSD_BITS).max(1);
    let wide = want.div_ceil(passes) > 8;
    match (passes, wide) {
        (1, false) => hot_lsd::<T, 1, 256>(a, b, rb, want, in_a, arena),
        (1, true) => hot_lsd::<T, 1, 1024>(a, b, rb, want, in_a, arena),
        (2, false) => hot_lsd::<T, 2, 256>(a, b, rb, want, in_a, arena),
        (2, true) => hot_lsd::<T, 2, 1024>(a, b, rb, want, in_a, arena),
        (_, false) => hot_lsd::<T, 3, 256>(a, b, rb, want, in_a, arena),
        (_, true) => hot_lsd::<T, 3, 1024>(a, b, rb, want, in_a, arena),
    }
}

// `P` LSD passes of equal digit width over the top `want` of `rb` bits.
dispatch!(fn hot_lsd = hot_lsd_impl [T: RadixKey, const P: usize, const M: usize] [T, P, M] (a: &mut [T], b: &mut [T], rb: usize, want: usize, in_a: bool, arena: &mut [u32]) -> ());

#[inline(always)]
fn hot_lsd_impl<T: RadixKey, const P: usize, const M: usize>(
    a: &mut [T],
    b: &mut [T],
    rb: usize,
    want: usize,
    in_a: bool,
    arena: &mut [u32],
) {
    let n = a.len();
    let w = want.div_ceil(P);
    let shift0 = rb.saturating_sub(P * w);
    let mask = (1u64 << w) - 1;
    let mut hist = [[0u32; M]; P];
    for &x in a.iter() {
        let k = x.key() >> shift0;
        for q in 0..P {
            // SAFETY: digit <= mask < M.
            unsafe { *hist.get_unchecked_mut(q).get_unchecked_mut(((k >> (q * w)) & mask) as usize) += 1 };
        }
    }
    // Skewed top digit: the bits chosen do not split the keys; go MSD.
    if n > 64 && hist[P - 1].iter().any(|&c| c as usize * 2 > n) {
        msd_step(a, b, rb, in_a, arena);
        return;
    }
    let mut src_is_a = true;
    for q in 0..P {
        let h = &mut hist[q];
        if h.iter().any(|&c| c as usize == n) {
            continue;
        }
        let mut sum = 0u32;
        for c in h.iter_mut() {
            let t = *c;
            *c = sum;
            sum += t;
        }
        let shift = shift0 + q * w;
        let (src, dst): (&[T], &mut [T]) = if src_is_a { (&*a, &mut *b) } else { (&*b, &mut *a) };
        for &x in src {
            let d = ((x.key() >> shift) & mask) as usize;
            // SAFETY: prefix sums keep every offset below n.
            unsafe {
                let p = h.get_unchecked_mut(d);
                *dst.get_unchecked_mut(*p as usize) = x;
                *p += 1;
            }
        }
        src_is_a = !src_is_a;
    }
    finish_impl(a, b, src_is_a, in_a);
}

/// Data sits in `a` if `src_is_a`, else in `b`. Finishes with an insertion
/// pass into the wanted slice. The shift budget stops pathological inputs
/// (many keys sharing the resolved bits) from going quadratic.
#[inline(always)]
fn finish_impl<T: RadixKey>(a: &mut [T], b: &mut [T], src_is_a: bool, in_a: bool) {
    let budget = 4 * a.len() + 64;
    match (src_is_a, in_a) {
        (true, true) => {
            if !insertion_budget(a, budget) {
                give_up(a);
            }
        }
        (false, false) => {
            if !insertion_budget(b, budget) {
                give_up(b);
            }
        }
        (true, false) => {
            if !insertion_from(a, b, budget) {
                b.copy_from_slice(a);
                give_up(b);
            }
        }
        (false, true) => {
            if !insertion_from(b, a, budget) {
                a.copy_from_slice(b);
                give_up(a);
            }
        }
    }
}

#[cold]
#[inline(never)]
fn give_up<T: RadixKey>(v: &mut [T]) {
    v.sort_unstable();
}

/// Samples keys: true if distinct keys often share the same `want`-bit
/// window at `shift` (clustered data), so a radix pass over that window
/// would leave long unsorted runs. Equal keys do not count.
fn window_collides<T: RadixKey>(a: &[T], shift: usize, want: usize) -> bool {
    let s = if a.len() < 8192 { 32 } else { (a.len() / 64).clamp(64, 128) };
    let stride = a.len() / s;
    let mask = (1u64 << want) - 1;
    // Direct-mapped table of (window, key) seen so far.
    let mut win = [u64::MAX; 256];
    let mut key = [0u64; 256];
    let mut bad = 0;
    for i in 0..s {
        let k = a[i * stride].key();
        let w = (k >> shift) & mask;
        let h = (w.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as usize;
        if win[h] == w {
            bad += (key[h] != k) as usize;
        } else {
            win[h] = w;
            key[h] = k;
        }
    }
    bad >= 2.max(s / 32)
}

/// Insertion sort of `src` into `dst` (same length); `src` is left as is.
/// Gives up and returns false once it has shifted more than `budget` keys.
#[inline(always)]
fn insertion_from<T: RadixKey>(src: &[T], dst: &mut [T], mut budget: usize) -> bool {
    for i in 0..src.len() {
        let x = src[i];
        let k = x.key();
        let mut j = i;
        while j > 0 && dst[j - 1].key() > k {
            dst[j] = dst[j - 1];
            j -= 1;
        }
        dst[j] = x;
        let moved = i - j;
        if moved > budget {
            return false;
        }
        budget -= moved;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(seed: u64) -> impl FnMut() -> u64 {
        let mut x = seed | 1;
        move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        }
    }

    fn check<T: RadixKey + Ord + std::fmt::Debug>(mut v: Vec<T>) {
        let mut expect = v.clone();
        expect.sort();
        sort(&mut v);
        assert_eq!(v, expect);
    }

    #[test]
    fn wide_path_distributions() {
        for n in [33usize, 1000, 100_000, 300_000] {
            let mut r = rng(n as u64 + 9);
            let mut cases: Vec<Vec<u64>> = vec![
                (0..n).map(|_| r()).collect(),
                (0..n).map(|_| r() & 0xFFFFF).collect(),
                (0..n).map(|_| (r() % 1000) << 40 | (r() & 0xFFFFF)).collect(),
                (0..n).map(|_| r() % 7).collect(),
                (0..n).map(|_| { let s = r() % 60; r() >> s }).collect(),
                (0..n as u64).collect(),
                (0..n as u64).rev().collect(),
                vec![u64::MAX; n],
                (0..n).map(|i| if i % 2 == 0 { 0 } else { u64::MAX }).collect(),
            ];
            for v in cases.iter_mut() {
                let mut e = v.clone();
                e.sort();
                let mut w = v.clone();
                if w.len() > 32 && !presorted(&mut w) {
                    let diff = w.iter().fold(0u64, |d, &x| d | (x ^ w[0]));
                    if diff != 0 {
                        wide_sort(&mut w, 64 - diff.leading_zeros() as usize);
                        assert_eq!(w, e, "wide_sort n={n}");
                    }
                }
                sort(v);
                assert_eq!(*v, e, "sort n={n}");
            }
        }
    }

    #[test]
    fn par_sort_matches() {
        for n in [1000usize, 65_000, 150_000, 400_000, 1_000_000] {
            let mut r = rng(n as u64 + 31);
            let mut cases: Vec<Vec<u64>> = vec![
                (0..n).map(|_| r()).collect(),
                (0..n).map(|_| r() & 0xFFFFF).collect(),
                (0..n).map(|_| (r() % 1000) << 40 | (r() & 0xFFFFF)).collect(),
                (0..n).map(|_| r() % 7).collect(),
                (0..n).map(|_| { let s = r() % 60; r() >> s }).collect(),
                (0..n as u64).rev().collect(),
            ];
            for v in cases.iter_mut() {
                let mut e = v.clone();
                e.sort();
                par_sort(v);
                assert_eq!(*v, e, "par_sort n={n}");
            }
            let mut v: Vec<i64> = (0..n).map(|_| r() as i64).collect();
            let mut e = v.clone();
            e.sort();
            par_sort(&mut v);
            assert_eq!(v, e);
            let mut v: Vec<u32> = (0..n).map(|_| r() as u32).collect();
            let mut e = v.clone();
            e.sort();
            par_sort(&mut v);
            assert_eq!(v, e);
        }
    }

    #[test]
    fn wide_signed() {
        let mut r = rng(77);
        for n in [40usize, 5000, 200_000] {
            let mut v: Vec<i64> = (0..n).map(|_| r() as i64).collect();
            let mut e = v.clone();
            e.sort();
            let diff = v.iter().fold(0u64, |d, &x| d | (x.key() ^ v[0].key()));
            wide_sort(&mut v, 64 - diff.leading_zeros() as usize);
            assert_eq!(v, e);
        }
    }

    #[test]
    fn networks_sort_all_zero_one_inputs() {
        // 0-1 principle: a network that sorts every 0/1 input sorts everything.
        for n in 2..=16usize {
            for x in 0u32..(1 << n) {
                let mut v: Vec<u8> = (0..n).map(|k| ((x >> k) & 1) as u8).collect();
                network_sort(&mut v);
                assert!(v.windows(2).all(|w| w[0] <= w[1]), "n={n} x={x:b}");
            }
        }
    }

    #[test]
    fn networks_sort_random_up_to_32() {
        let mut r = rng(4242);
        for n in 2..=32usize {
            for round in 0..2000 {
                let range = [2u64, 5, 1 << 20, u64::MAX][round % 4];
                let mut v: Vec<u64> = (0..n).map(|_| if range == u64::MAX { r() } else { r() % range }).collect();
                let mut e = v.clone();
                e.sort();
                network_sort(&mut v);
                assert_eq!(v, e, "n={n}");
                let mut s: Vec<i16> = (0..n).map(|_| r() as i16).collect();
                let mut es = s.clone();
                es.sort();
                network_sort(&mut s);
                assert_eq!(s, es, "n={n} i16");
            }
        }
    }

    #[test]
    fn insertion_passes() {
        let mut r = rng(99);
        for n in 0..300usize {
            for range in [2u64, 7, 1000] {
                let orig: Vec<u64> = (0..n).map(|_| r() % range).collect();
                let mut want = orig.clone();
                want.sort();
                for budget in [0, 3, 40, usize::MAX] {
                    let mut v = orig.clone();
                    let done = insertion_budget(&mut v, budget);
                    if done {
                        assert_eq!(v, want);
                    }
                    v.sort();
                    assert_eq!(v, want, "not a permutation");
                    let mut d = vec![0u64; n];
                    if insertion_from(&orig, &mut d, budget) {
                        assert_eq!(d, want);
                    }
                }
            }
        }
    }

    #[test]
    fn counting_all_types() {
        let mut r = rng(7);
        macro_rules! check {
            ($t:ty) => {
                for n in [128usize, 129, 300, 5000, 70_000, 600_003] {
                    for range in [1u64, 2, 7, 250, 1000, 5000, 65_536] {
                        for base in [0i128, <$t>::MIN as i128, <$t>::MAX as i128 - 65_535, -300] {
                            let mut v: Vec<$t> = (0..n).map(|_| (base + (r() % range) as i128) as $t).collect();
                            let mut e = v.clone();
                            e.sort();
                            sort(&mut v);
                            assert_eq!(v, e, "{} n={n} range={range} base={base}", stringify!($t));
                        }
                    }
                }
            };
        }
        check!(u8);
        check!(i8);
        check!(u16);
        check!(i16);
        check!(u32);
        check!(i32);
        check!(u64);
        check!(i64);
        check!(usize);
        check!(isize);
    }

    #[test]
    fn nearly_sorted_inputs() {
        let mut r = rng(11);
        for n in [3073usize, 5000, 40_000, 300_000] {
            for bad in [1usize, 3, n / 200, n / 40, n / 17, n / 12, n / 3] {
                for shape in 0..4 {
                    let mut v: Vec<i64> = (0..n).map(|_| r() as i64).collect();
                    let mut e = v.clone();
                    e.sort();
                    match shape {
                        0 => {
                            v = e.clone();
                            for _ in 0..bad {
                                let (i, j) = (r() as usize % n, r() as usize % n);
                                v.swap(i, j);
                            }
                        }
                        1 => v[..n - bad].sort(),
                        2 => v[bad..].sort(),
                        _ => {
                            v = e.clone();
                            v[n - bad..].reverse();
                        }
                    }
                    let mut p = v.clone();
                    if !{ let pre = sorted_prefix(&mut p); pre == n || nearly_sorted(&mut p, pre) } {
                        p.sort();
                    }
                    assert_eq!(p, e, "direct n={n} bad={bad} shape={shape}");
                    sort(&mut v);
                    assert_eq!(v, e, "sort n={n} bad={bad} shape={shape}");
                }
            }
        }
    }

    #[test]
    fn few_values_and_skew() {
        let mut r = rng(31);
        for n in [512usize, 1000, 5000, 9000, 120_000] {
            for distinct in [1usize, 2, 3, 10, 16, 17, 40] {
                let pool: Vec<i64> = (0..distinct).map(|_| r() as i64).collect();
                let mut v: Vec<i64> = (0..n).map(|_| pool[r() as usize % distinct]).collect();
                if distinct == 3 {
                    v[n - 2] = 12345; // a value the sample never sees
                }
                let mut e = v.clone();
                e.sort();
                let mut direct = v.clone();
                if !few_values_sort(&mut direct) {
                    assert_eq!(direct, v, "rejected input was modified");
                } else {
                    assert_eq!(direct, e, "few n={n} distinct={distinct}");
                }
                sort(&mut v);
                assert_eq!(v, e, "sort n={n} distinct={distinct}");
            }
            let mut v: Vec<u64> = (0..n).map(|_| r() >> (r() % 64)).collect();
            v[0] = 0;
            v[1] = u64::MAX;
            let mut e = v.clone();
            e.sort();
            sort(&mut v);
            assert_eq!(v, e, "skewed n={n}");
        }
        for e in 0..64 {
            let k = 1u64 << e;
            for mb in [2, 5] {
                let d = |k| log_digit(k, mb);
                assert!(d(k - 1) <= d(k) && d(k) <= d(k | (k - 1)));
            }
        }
    }

    #[test]
    fn small_and_piled() {
        let mut r = rng(77);
        for n in (2..=130usize).chain([200, 511, 512, 1000, 3072]) {
            for round in 0..400 {
                let mut v: Vec<i64> = match round % 6 {
                    0 => (0..n).map(|_| r() as i64).collect(),
                    1 => (0..n).map(|_| (r() % 2) as i64 * i64::MAX).collect(),
                    2 => (0..n).map(|_| ((r() % 14) << 55) as i64).collect(),
                    3 => (0..n).map(|_| (r() >> (r() % 64)) as i64).collect(),
                    4 => (0..n).map(|_| (((r() % 16) << 58) + r() % 1000) as i64).collect(),
                    _ => {
                        let mut v: Vec<i64> = (0..n).map(|_| (r() % 50) as i64).collect();
                        let p = r() as usize % n;
                        v[..p].sort();
                        v[p..].sort();
                        v[p..].reverse();
                        v
                    }
                };
                let mut e = v.clone();
                e.sort();
                sort(&mut v);
                assert_eq!(v, e, "n={n} round={round}");
            }
        }
    }

    #[test]
    fn dense_mid_inputs() {
        let mut r = rng(5150);
        for n in 33..=128usize {
            for range in [3u64, 50, 255, 256, 257, 400] {
                for base in [i64::MIN, -100, 0, i64::MAX - 400] {
                    let mut v: Vec<i64> = (0..n).map(|_| base + (r() % range) as i64).collect();
                    let mut e = v.clone();
                    e.sort();
                    sort(&mut v);
                    assert_eq!(v, e, "n={n} range={range} base={base}");
                }
            }
        }
    }

    #[test]
    fn one_outlier_among_equal_keys() {
        // An unsampled key equal to the bitwise NOT of the repeated one was once dropped.
        for n in [200usize, 512, 1048, 3000, 5000, 70_000] {
            for base in [0u64, 7, u64::MAX] {
                for pos in [1, n / 3 + 1, n - 1] {
                    for odd in [!base, base ^ 1, base.wrapping_add(12345)] {
                        let mut v = vec![base; n];
                        v[pos] = odd;
                        let mut e = v.clone();
                        e.sort_unstable();
                        sort(&mut v);
                        assert!(v == e, "n={n} base={base} pos={pos} odd={odd}");
                    }
                }
            }
        }
    }

    #[test]
    fn mid_keys_at_both_ends_of_the_range() {
        for n in 33..=128usize {
            let mut v: Vec<u64> = (0..n).map(|i| u64::MAX - (i * 5 % 8) as u64).collect();
            v[n / 2 + 1] = 0;
            let mut e = v.clone();
            e.sort_unstable();
            sort(&mut v);
            assert_eq!(v, e, "n={n}");
        }
    }

    #[test]
    fn edge_cases() {
        check::<u64>(vec![]);
        check(vec![7u64]);
        check(vec![2u8, 1]);
        check(vec![5u32; 1000]);
    }

    #[test]
    fn random_all_types() {
        for n in [0, 1, 2, 63, 64, 65, 1000, 50_000] {
            let mut r = rng(n as u64 + 1);
            check((0..n).map(|_| r() as u8).collect());
            check((0..n).map(|_| r() as u16).collect());
            check((0..n).map(|_| r() as u32).collect());
            check((0..n).map(|_| r()).collect());
            check((0..n).map(|_| r() as i8).collect());
            check((0..n).map(|_| r() as i16).collect());
            check((0..n).map(|_| r() as i32).collect());
            check((0..n).map(|_| r() as i64).collect());
        }
    }

    #[test]
    fn extremes_and_patterns() {
        check(vec![i64::MIN, i64::MAX, 0, -1, 1, i64::MIN, i64::MAX]);
        check((0..5000u64).collect());
        check((0..5000u64).rev().collect());
        check((0..5000i32).map(|x| -x).collect());
        check((0..5000u64).map(|x| x % 7).collect());
    }
}
