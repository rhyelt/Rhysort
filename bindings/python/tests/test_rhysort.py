import array
import random

import rhysort

rng = random.Random(7)

for parallel in (False, True):
    for code in "bBhHiIlLqQ":
        bits = array.array(code).itemsize * 8
        lo, hi = (-(1 << bits - 1), (1 << bits - 1) - 1) if code.islower() else (0, (1 << bits) - 1)
        for n in (0, 1, 2, 31, 1000, 5000, 120_000):
            a = array.array(code, (rng.randint(lo, hi) for _ in range(n)))
            want = sorted(a)
            rhysort.sort(a, parallel=parallel)
            assert list(a) == want, (code, n, parallel)

    for lo, hi in ((-(1 << 63), (1 << 63) - 1), (0, (1 << 64) - 1), (-(1 << 80), 1 << 80)):
        xs = [rng.randint(lo, hi) for _ in range(5000)]
        want = sorted(xs)
        rhysort.sort(xs, parallel=parallel)
        assert xs == want

b = bytearray(rng.randbytes(10_000))
want = bytearray(sorted(b))
rhysort.sort(b)
assert b == want

for bad, error in ((b"cba", ValueError), ([1.5, 0.5], TypeError), ("cba", TypeError)):
    try:
        rhysort.sort(bad)
    except error:
        pass
    else:
        raise AssertionError(f"{bad!r} should raise {error.__name__}")

print("Python: ok")
