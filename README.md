# Rhysort

Fast radix sort for integers, written in Rust, usable from Rust, C, C++ and Python. All four run the same code.

## Rust

```sh
cargo add rhysort --git https://github.com/rhyelt/Rhysort
```

```rust
let mut v = vec![5u64, 3, 9, 1];
rhysort::sort(&mut v);
rhysort::par_sort(&mut v); // multithreaded
```

## C

Needs Rust to build.

```sh
git clone https://github.com/rhyelt/Rhysort
cd Rhysort
cargo build --release --manifest-path bindings/c/Cargo.toml
cc app.c -Ibindings/c/include -Lbindings/c/target/release -lrhysort -Wl,-rpath,$PWD/bindings/c/target/release
```

```c
#include "rhysort.h"

uint64_t v[] = {5, 3, 9, 1};
rhysort_u64(v, 4);
rhysort_par_u64(v, 4); // multithreaded
```

Also available: `u8`, `u16`, `u32`, `i8`, `i16`, `i32`, `i64`.

## C++

C++17, header-only wrapper over the C library. Build the C library as above and add `-Ibindings/cpp/include`.

```cpp
#include "rhysort.hpp"

std::vector<int> v{5, 3, 9, 1};
rhysort::sort(v);
rhysort::par_sort(v); // multithreaded
```

## Python

Python 3.11+. Needs Rust to build.

```sh
pip install "git+https://github.com/rhyelt/Rhysort#subdirectory=bindings/python"
```

```python
import rhysort

v = [5, 3, 9, 1]
rhysort.sort(v)
rhysort.sort(v, parallel=True)  # multithreaded
```

Works on lists of `int` and on writable integer buffers (`array.array`, `bytearray`, numpy arrays). Buffers are sorted without copying and are much faster than lists.

## Development

The bindings build from the Rust source in `src/`, so a change there reaches all four libraries. Test all of them with:

```sh
bindings/test-all.sh
```

CI runs the same script on every push.
