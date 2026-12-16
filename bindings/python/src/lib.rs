//! Python bindings for Rhysort.

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyInt, PyList};
use rhysort_core::RadixKey;

fn run<T: RadixKey + Send + Sync>(v: &mut [T], parallel: bool) {
    if parallel {
        rhysort_core::par_sort(v);
    } else {
        rhysort_core::sort(v);
    }
}

fn sort_buffer<T>(buf: PyBuffer<T>, parallel: bool) -> PyResult<()>
where
    T: pyo3::buffer::Element + RadixKey + Send + Sync,
{
    if buf.readonly() {
        return Err(PyValueError::new_err("buffer is read-only"));
    }
    if buf.dimensions() != 1 || !buf.is_c_contiguous() {
        return Err(PyValueError::new_err("buffer must be one-dimensional and contiguous"));
    }
    let len = buf.item_count();
    if len < 2 {
        return Ok(());
    }
    let ptr = buf.buf_ptr() as *mut T;
    if !ptr.is_aligned() {
        return Err(PyValueError::new_err("buffer is not aligned"));
    }
    // SAFETY: the buffer is writable, contiguous, aligned, holds `len` items
    // of T and stays exported while `buf` lives. The GIL is held throughout.
    run(unsafe { std::slice::from_raw_parts_mut(ptr, len) }, parallel);
    Ok(())
}

fn sort_list(list: &Bound<'_, PyList>, parallel: bool) -> PyResult<()> {
    if !list.iter().all(|x| x.is_exact_instance_of::<PyInt>()) {
        return Err(PyTypeError::new_err("list must contain only int"));
    }
    if let Ok(mut v) = list.extract::<Vec<i64>>() {
        run(&mut v, parallel);
        for (i, x) in v.into_iter().enumerate() {
            list.set_item(i, x)?;
        }
    } else if let Ok(mut v) = list.extract::<Vec<u64>>() {
        run(&mut v, parallel);
        for (i, x) in v.into_iter().enumerate() {
            list.set_item(i, x)?;
        }
    } else {
        // Wider than 64 bits: Python's own sort handles it.
        list.sort()?;
    }
    Ok(())
}

/// Sort integers in place, ascending.
///
/// Accepts a list of int, or any writable one-dimensional integer buffer
/// (array.array, bytearray, numpy arrays, memoryview).
#[pyfunction]
#[pyo3(signature = (data, *, parallel = false))]
fn sort(data: &Bound<'_, PyAny>, parallel: bool) -> PyResult<()> {
    if let Ok(list) = data.cast::<PyList>() {
        return sort_list(list, parallel);
    }
    macro_rules! try_types {
        ($($t:ty),*) => {$(
            if let Ok(buf) = PyBuffer::<$t>::get(data) {
                return sort_buffer(buf, parallel);
            }
        )*};
    }
    try_types!(i64, u64, i32, u32, i16, u16, i8, u8);
    // CPython exports empty arrays with a placeholder pointer that fails the
    // alignment check above. There is nothing to sort in them.
    if let Ok(view) = pyo3::types::PyMemoryView::from(data) {
        let format: String = view.getattr("format")?.extract()?;
        let integer = format.len() == 1 && "bBhHiIlLqQnN".contains(format.as_str());
        if integer && view.getattr("nbytes")?.extract::<usize>()? == 0 {
            return Ok(());
        }
    }
    Err(PyTypeError::new_err("expected a list of int or an integer buffer"))
}

#[pymodule]
fn rhysort(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(sort, m)?)
}
