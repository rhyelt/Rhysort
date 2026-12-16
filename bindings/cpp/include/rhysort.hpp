// Rhysort for C++17: header-only wrapper over the C library.
#ifndef RHYSORT_HPP
#define RHYSORT_HPP

#include "rhysort.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace rhysort {
namespace detail {

template <bool Parallel, class T>
void run(T *data, std::size_t len) {
    static_assert(std::is_integral<T>::value && !std::is_same<T, bool>::value &&
                      !std::is_const<T>::value && sizeof(T) <= 8,
                  "rhysort sorts mutable integer types of up to 64 bits");
#define RHYSORT_CASE(bits)                                                     \
    if constexpr (sizeof(T) * 8 == bits) {                                     \
        if constexpr (std::is_signed<T>::value) {                              \
            auto *p = reinterpret_cast<std::int##bits##_t *>(data);            \
            Parallel ? rhysort_par_i##bits(p, len) : rhysort_i##bits(p, len);  \
        } else {                                                               \
            auto *p = reinterpret_cast<std::uint##bits##_t *>(data);           \
            Parallel ? rhysort_par_u##bits(p, len) : rhysort_u##bits(p, len);  \
        }                                                                      \
    }
    RHYSORT_CASE(8)
    RHYSORT_CASE(16)
    RHYSORT_CASE(32)
    RHYSORT_CASE(64)
#undef RHYSORT_CASE
}

} // namespace detail

template <class T>
void sort(T *data, std::size_t len) { detail::run<false>(data, len); }

template <class T>
void par_sort(T *data, std::size_t len) { detail::run<true>(data, len); }

// Any contiguous container with data() and size(): vector, array, span.
template <class C>
auto sort(C &c) -> decltype(c.data(), c.size(), void()) { sort(c.data(), c.size()); }

template <class C>
auto par_sort(C &c) -> decltype(c.data(), c.size(), void()) { par_sort(c.data(), c.size()); }

} // namespace rhysort

#endif
