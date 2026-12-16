#include "rhysort.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

template <class T>
void check(std::size_t n) {
    std::mt19937_64 rng(n + sizeof(T));
    std::vector<T> v(n);
    for (auto &x : v) x = static_cast<T>(rng());
    auto p = v, want = v;
    std::sort(want.begin(), want.end());
    rhysort::sort(v);
    rhysort::par_sort(p);
    if (v != want || p != want) {
        std::fprintf(stderr, "FAIL size=%zu n=%zu\n", sizeof(T), n);
        std::exit(1);
    }
}

int main() {
    for (std::size_t n : {0u, 1u, 2u, 31u, 1000u, 5000u, 200000u}) {
        check<unsigned char>(n); check<signed char>(n); check<char>(n);
        check<short>(n); check<unsigned short>(n);
        check<int>(n); check<unsigned>(n);
        check<long>(n); check<unsigned long>(n);
        check<long long>(n); check<unsigned long long>(n);
    }
    std::array<int, 4> a{3, -1, 2, 0};
    rhysort::sort(a);
    if (!std::is_sorted(a.begin(), a.end())) return 1;
    std::puts("C++: ok");
}
