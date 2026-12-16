/* Rhysort: fast radix sort for integer arrays.
 *
 * Every function sorts `len` elements at `data` in place, ascending.
 * `rhysort_par_*` may use several threads. `data` may be NULL if `len` is 0.
 */
#ifndef RHYSORT_H
#define RHYSORT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void rhysort_u8(uint8_t *data, size_t len);
void rhysort_par_u8(uint8_t *data, size_t len);
void rhysort_u16(uint16_t *data, size_t len);
void rhysort_par_u16(uint16_t *data, size_t len);
void rhysort_u32(uint32_t *data, size_t len);
void rhysort_par_u32(uint32_t *data, size_t len);
void rhysort_u64(uint64_t *data, size_t len);
void rhysort_par_u64(uint64_t *data, size_t len);
void rhysort_i8(int8_t *data, size_t len);
void rhysort_par_i8(int8_t *data, size_t len);
void rhysort_i16(int16_t *data, size_t len);
void rhysort_par_i16(int16_t *data, size_t len);
void rhysort_i32(int32_t *data, size_t len);
void rhysort_par_i32(int32_t *data, size_t len);
void rhysort_i64(int64_t *data, size_t len);
void rhysort_par_i64(int64_t *data, size_t len);

#ifdef __cplusplus
}
#endif

#endif
