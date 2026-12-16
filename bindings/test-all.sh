#!/usr/bin/env bash
# Builds and tests the Rust, C, C++ and Python libraries from the current source.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== Rust"
cargo test --release --lib

echo "== C"
cargo build --release --manifest-path bindings/c/Cargo.toml
lib=$PWD/bindings/c/target/release
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
cc -O2 -Wall -Wextra -Werror -Ibindings/c/include bindings/c/tests/test.c \
   -L"$lib" -lrhysort -Wl,-rpath,"$lib" -o "$out/test_c"
"$out/test_c"

echo "== C++"
c++ -std=c++17 -O2 -Wall -Wextra -Werror -Ibindings/c/include -Ibindings/cpp/include \
   bindings/cpp/tests/test.cpp -L"$lib" -lrhysort -Wl,-rpath,"$lib" -o "$out/test_cpp"
"$out/test_cpp"

echo "== Python"
python3 -m venv "$out/venv"
"$out/venv/bin/pip" install -q ./bindings/python
"$out/venv/bin/python" bindings/python/tests/test_rhysort.py
