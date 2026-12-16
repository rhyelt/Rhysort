#include "rhysort.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t state = 88172645463325252ull;
static uint64_t rnd(void) {
    state ^= state << 13; state ^= state >> 7; state ^= state << 17;
    return state;
}

#define CHECK(name, T)                                                        \
    static int cmp_##name(const void *a, const void *b) {                     \
        T x = *(const T *)a, y = *(const T *)b;                               \
        return (x > y) - (x < y);                                             \
    }                                                                         \
    static void check_##name(void (*sort)(T *, size_t), size_t n) {           \
        T *a = malloc(n * sizeof(T) + 1), *b = malloc(n * sizeof(T) + 1);      \
        for (size_t i = 0; i < n; i++) a[i] = b[i] = (T)rnd();                \
        sort(a, n);                                                           \
        qsort(b, n, sizeof(T), cmp_##name);                                   \
        if (memcmp(a, b, n * sizeof(T))) {                                    \
            fprintf(stderr, "FAIL %s n=%zu\n", #name, n);                     \
            exit(1);                                                          \
        }                                                                     \
        free(a); free(b);                                                     \
    }

CHECK(u8, uint8_t) CHECK(u16, uint16_t) CHECK(u32, uint32_t) CHECK(u64, uint64_t)
CHECK(i8, int8_t) CHECK(i16, int16_t) CHECK(i32, int32_t) CHECK(i64, int64_t)

#define ALL(name, n) check_##name(rhysort_##name, n); check_##name(rhysort_par_##name, n);

int main(void) {
    size_t sizes[] = {0, 1, 2, 31, 1000, 5000, 200000};
    for (size_t s = 0; s < sizeof sizes / sizeof *sizes; s++) {
        size_t n = sizes[s];
        ALL(u8, n) ALL(u16, n) ALL(u32, n) ALL(u64, n)
        ALL(i8, n) ALL(i16, n) ALL(i32, n) ALL(i64, n)
    }
    rhysort_u64(NULL, 0);
    puts("C: ok");
    return 0;
}
