//! C ABI for Rhysort. Declarations for C live in `include/rhysort.h`.

macro_rules! export {
    ($($t:ty => $sort:ident, $par:ident;)*) => {$(
        /// # Safety
        /// `data` must point to `len` valid, aligned elements that nothing
        /// else touches during the call. It may be null if `len` is 0.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $sort(data: *mut $t, len: usize) {
            if len > 1 {
                rhysort::sort(unsafe { std::slice::from_raw_parts_mut(data, len) });
            }
        }

        /// # Safety
        /// Same contract as the sequential function.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $par(data: *mut $t, len: usize) {
            if len > 1 {
                rhysort::par_sort(unsafe { std::slice::from_raw_parts_mut(data, len) });
            }
        }
    )*};
}

export! {
    u8  => rhysort_u8,  rhysort_par_u8;
    u16 => rhysort_u16, rhysort_par_u16;
    u32 => rhysort_u32, rhysort_par_u32;
    u64 => rhysort_u64, rhysort_par_u64;
    i8  => rhysort_i8,  rhysort_par_i8;
    i16 => rhysort_i16, rhysort_par_i16;
    i32 => rhysort_i32, rhysort_par_i32;
    i64 => rhysort_i64, rhysort_par_i64;
}
