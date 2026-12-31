// Quick loops for the version without a server. NumPy comes to the browser without a fast matrix product and
// calculates one number at a time. `loops.py` puts the loops of this file in the place of its own: the matrix
// product, exp and tanh, and sums, products and roots, for numbers of 4 and of 8 bytes. All take the arguments of a loop of a NumPy "ufunc".
// The answers are the same up to the rounding of the last digits.
//
// clang --target=wasm32-unknown-emscripten -O2 -msimd128 -ffreestanding -fPIC -nostdlib -shared -Wl,--experimental-pic,--no-entry,--strip-all loops.c -o loops.wasm
#include <wasm_simd128.h>

typedef __INTPTR_TYPE__ step_t;
typedef void loop_t(char **args, const step_t *dims, const step_t *steps, void *data);
#define SEEN __attribute__((visibility("default")))

// ---- The matrix product

enum { DEEP = 256 }; // so many rows of b at a time, which stay in the fast memory of the processor

// out[i, j] = sum over p of a[i, p] b[p, j]. All steps are in numbers, not in bytes. WIDE numbers fit into one
// register, and the kernel makes 4 rows of 2 WIDE columns of the answer at once.
#define PRODUCT(NAME, T, WIDE, SPLAT, ADD, MUL, NONE) \
static void NAME##_part(const T *a, step_t row, step_t col, const T *b, step_t next, T *out, step_t down, step_t right, step_t n, step_t m, step_t k, int fresh) { \
  T made[8 * WIDE] __attribute__((aligned(16))); \
  for (step_t i = 0; i < n; i += 4) { \
    const step_t r1 = i + 1 < n ? row : 0, r2 = i + 2 < n ? 2 * row : 0, r3 = i + 3 < n ? 3 * row : 0; \
    v128_t c00 = NONE, c01 = NONE, c10 = NONE, c11 = NONE, c20 = NONE, c21 = NONE, c30 = NONE, c31 = NONE; \
    const T *x = a + i * row, *y = b; \
    if (n - i > 1) { \
      for (step_t p = 0; p < m; p++, x += col, y += next) { \
        const v128_t l = wasm_v128_load(y), r = wasm_v128_load(y + WIDE); v128_t s; \
        s = SPLAT(x); c00 = ADD(c00, MUL(s, l)); c01 = ADD(c01, MUL(s, r)); \
        s = SPLAT(x + r1); c10 = ADD(c10, MUL(s, l)); c11 = ADD(c11, MUL(s, r)); \
        s = SPLAT(x + r2); c20 = ADD(c20, MUL(s, l)); c21 = ADD(c21, MUL(s, r)); \
        s = SPLAT(x + r3); c30 = ADD(c30, MUL(s, l)); c31 = ADD(c31, MUL(s, r)); \
      } \
    } else { \
      for (step_t p = 0; p < m; p++, x += col, y += next) { \
        const v128_t s = SPLAT(x); \
        c00 = ADD(c00, MUL(s, wasm_v128_load(y))); c01 = ADD(c01, MUL(s, wasm_v128_load(y + WIDE))); \
      } \
    } \
    const step_t rows = n - i < 4 ? n - i : 4; T *o = out + i * down; \
    if (right == 1 && k == 2 * WIDE && fresh) { \
      wasm_v128_store(o, c00); wasm_v128_store(o + WIDE, c01); \
      if (rows > 1) { o += down; wasm_v128_store(o, c10); wasm_v128_store(o + WIDE, c11); } \
      if (rows > 2) { o += down; wasm_v128_store(o, c20); wasm_v128_store(o + WIDE, c21); } \
      if (rows > 3) { o += down; wasm_v128_store(o, c30); wasm_v128_store(o + WIDE, c31); } \
      continue; \
    } \
    wasm_v128_store(made, c00); wasm_v128_store(made + WIDE, c01); wasm_v128_store(made + 2 * WIDE, c10); wasm_v128_store(made + 3 * WIDE, c11); \
    wasm_v128_store(made + 4 * WIDE, c20); wasm_v128_store(made + 5 * WIDE, c21); wasm_v128_store(made + 6 * WIDE, c30); wasm_v128_store(made + 7 * WIDE, c31); \
    for (step_t q = 0; q < rows; q++) for (step_t j = 0; j < k; j++) { \
      T *at = o + q * down + j * right; \
      *at = fresh ? made[q * 2 * WIDE + j] : *at + made[q * 2 * WIDE + j]; \
    } \
  } \
} \
static void NAME##_whole(const T *a, step_t row, step_t col, const T *b, step_t next, step_t beside, T *out, step_t down, step_t right, step_t n, step_t m, step_t k) { \
  T tidy[DEEP * 2 * WIDE] __attribute__((aligned(16))); \
  if (!m) for (step_t i = 0; i < n; i++) for (step_t j = 0; j < k; j++) out[i * down + j * right] = 0; \
  for (step_t from = 0; from < m; from += DEEP) { \
    const step_t deep = m - from < DEEP ? m - from : DEEP; \
    for (step_t j = 0; j < k; j += 2 * WIDE) { \
      const step_t some = k - j < 2 * WIDE ? k - j : 2 * WIDE; \
      const T *y = b + from * next + j * beside; step_t onward = next; \
      if (beside != 1 || some < 2 * WIDE || (n > 8 && next > 4 * WIDE)) { \
        T *t = tidy; \
        for (step_t p = 0; p < deep; p++, t += 2 * WIDE) { \
          const T *s = y + p * next; step_t q = 0; \
          for (; q < some; q++) t[q] = s[q * beside]; \
          for (; q < 2 * WIDE; q++) t[q] = 0; \
        } \
        y = tidy; onward = 2 * WIDE; \
      } \
      NAME##_part(a + from * col, row, col, y, onward, out + j * right, down, right, n, deep, some, !from); \
    } \
  } \
  \
} \
SEEN void NAME(char **args, const step_t *dims, const step_t *steps, void *unused) { \
  const step_t n = dims[1], m = dims[2], k = dims[3], size = sizeof(T); \
  const step_t row = steps[3] / size, col = steps[4] / size, next = steps[5] / size, beside = steps[6] / size, down = steps[7] / size, right = steps[8] / size; \
  for (step_t q = 0; q < dims[0]; q++) { \
    const T *a = (const T *)(args[0] + q * steps[0]), *b = (const T *)(args[1] + q * steps[1]); T *out = (T *)(args[2] + q * steps[2]); \
    /* The transposed product has the same numbers. It is the better one if the answer has few columns. */ \
    if (k < 2 * WIDE && n > k) NAME##_whole(b, beside, next, a, col, row, out, right, down, k, m, n); \
    else NAME##_whole(a, row, col, b, next, beside, out, down, right, n, m, k); \
  } \
  (void)unused; \
}
PRODUCT(product32, float, 4, wasm_v128_load32_splat, wasm_f32x4_add, wasm_f32x4_mul, wasm_f32x4_const_splat(0))
PRODUCT(product64, double, 2, wasm_v128_load64_splat, wasm_f64x2_add, wasm_f64x2_mul, wasm_f64x2_const_splat(0))

// ---- exp and tanh, after the Cephes library of Stephen L. Moshier

#define TIMES(a, b) wasm_f64x2_mul(a, b)
#define PLUS(a, b) wasm_f64x2_add(a, b)
#define TWO wasm_f64x2_splat

/** 2 to the power of whole numbers, from -1023 to 1023. */
static inline v128_t power64(v128_t whole) {
  return wasm_i64x2_shl(wasm_i64x2_add(whole, wasm_i64x2_splat(1023)), 52);
}

static inline v128_t exp64(v128_t x) {
  // Beyond these numbers the answer is infinite or 0.
  x = wasm_f64x2_max(wasm_f64x2_min(x, TWO(720)), TWO(-760));
  const v128_t k = wasm_f64x2_nearest(TIMES(x, TWO(1.4426950408889634073599)));
  x = wasm_f64x2_sub(wasm_f64x2_sub(x, TIMES(k, TWO(6.93145751953125E-1))), TIMES(k, TWO(1.42860682030941723212E-6)));
  const v128_t s = TIMES(x, x);
  const v128_t p = TIMES(x, PLUS(TIMES(PLUS(TIMES(TWO(1.26177193074810590878E-4), s), TWO(3.02994407707441961300E-2)), s), TWO(9.99999999999999999910E-1)));
  const v128_t q = PLUS(TIMES(PLUS(TIMES(PLUS(TIMES(TWO(3.00198505138664455042E-6), s), TWO(2.52448340349684104192E-3)), s), TWO(2.27265548208155028766E-1)), s), TWO(2));
  const v128_t part = wasm_f64x2_div(p, wasm_f64x2_sub(q, p)), found = PLUS(TWO(1), PLUS(part, part));
  // In two halves, as 2 to the power of k alone may be too large or too small for a number.
  const v128_t whole = wasm_i64x2_extend_low_i32x4(wasm_i32x4_trunc_sat_f64x2_zero(k)), half = wasm_i64x2_shr(whole, 1);
  return TIMES(TIMES(found, power64(half)), power64(wasm_i64x2_sub(whole, half)));
}

static inline v128_t tanh64(v128_t x) {
  const v128_t size = wasm_f64x2_abs(x), s = TIMES(x, x);
  const v128_t p = PLUS(TIMES(PLUS(TIMES(TWO(-9.64399179425052238628E-1), s), TWO(-9.92877231001918586564E1)), s), TWO(-1.61468768441708447952E3));
  const v128_t q = PLUS(TIMES(PLUS(TIMES(PLUS(s, TWO(1.12811678491632931402E2)), s), TWO(2.23548839060100448583E3)), s), TWO(4.84406305325125486048E3));
  const v128_t near = PLUS(x, TIMES(x, TIMES(s, wasm_f64x2_div(p, q))));
  const v128_t far = wasm_f64x2_sub(TWO(1), wasm_f64x2_div(TWO(2), PLUS(exp64(PLUS(size, size)), TWO(1))));
  const v128_t sign = wasm_v128_and(x, TWO(-0.0));
  return wasm_v128_bitselect(near, wasm_v128_or(far, sign), wasm_f64x2_lt(size, TWO(0.625)));
}

#undef TIMES
#undef PLUS
#define TIMES(a, b) wasm_f32x4_mul(a, b)
#define PLUS(a, b) wasm_f32x4_add(a, b)
#define FOUR wasm_f32x4_splat

static inline v128_t power32(v128_t whole) {
  return wasm_i32x4_shl(wasm_i32x4_add(whole, wasm_i32x4_splat(127)), 23);
}

static inline v128_t exp32(v128_t x) {
  x = wasm_f32x4_max(wasm_f32x4_min(x, FOUR(90)), FOUR(-106));
  const v128_t k = wasm_f32x4_nearest(TIMES(x, FOUR(1.44269504088896341f)));
  x = wasm_f32x4_sub(wasm_f32x4_sub(x, TIMES(k, FOUR(0.693359375f))), TIMES(k, FOUR(-2.12194440e-4f)));
  v128_t y = PLUS(TIMES(FOUR(1.9875691500E-4f), x), FOUR(1.3981999507E-3f));
  y = PLUS(TIMES(y, x), FOUR(8.3334519073E-3f));
  y = PLUS(TIMES(y, x), FOUR(4.1665795894E-2f));
  y = PLUS(TIMES(y, x), FOUR(1.6666665459E-1f));
  y = PLUS(TIMES(y, x), FOUR(5.0000001201E-1f));
  y = PLUS(PLUS(TIMES(y, TIMES(x, x)), x), FOUR(1));
  const v128_t whole = wasm_i32x4_trunc_sat_f32x4(k), half = wasm_i32x4_shr(whole, 1);
  return TIMES(TIMES(y, power32(half)), power32(wasm_i32x4_sub(whole, half)));
}

static inline v128_t tanh32(v128_t x) {
  const v128_t size = wasm_f32x4_abs(x), s = TIMES(x, x);
  v128_t y = PLUS(TIMES(FOUR(-5.70498872745E-3f), s), FOUR(2.06390887954E-2f));
  y = PLUS(TIMES(y, s), FOUR(-5.37397155531E-2f));
  y = PLUS(TIMES(y, s), FOUR(1.33314422036E-1f));
  y = PLUS(TIMES(y, s), FOUR(-3.33332819422E-1f));
  const v128_t near = PLUS(TIMES(TIMES(y, s), x), x);
  const v128_t far = wasm_f32x4_sub(FOUR(1), wasm_f32x4_div(FOUR(2), PLUS(exp32(PLUS(size, size)), FOUR(1))));
  const v128_t sign = wasm_v128_and(x, FOUR(-0.0f));
  return wasm_v128_bitselect(near, wasm_v128_or(far, sign), wasm_f32x4_lt(size, FOUR(0.625f)));
}

// One answer for every number, wherever they lie. The last ones, and those that do not lie next to each other, are
// brought together first.
#define EACH(NAME, T, WIDE, FUNCTION) \
SEEN void NAME(char **args, const step_t *dims, const step_t *steps, void *unused) { \
  const step_t n = dims[0], from = steps[0], to = steps[1]; const char *x = args[0]; char *out = args[1]; step_t i = 0; \
  if (from == sizeof(T) && to == sizeof(T)) \
    for (; i + WIDE <= n; i += WIDE) wasm_v128_store(out + i * to, FUNCTION(wasm_v128_load(x + i * from))); \
  for (; i < n; i += WIDE) { \
    T few[WIDE] = {0}; const step_t some = n - i < WIDE ? n - i : WIDE; \
    for (step_t j = 0; j < some; j++) few[j] = *(const T *)(x + (i + j) * from); \
    wasm_v128_store(few, FUNCTION(wasm_v128_load(few))); \
    for (step_t j = 0; j < some; j++) *(T *)(out + (i + j) * to) = few[j]; \
  } \
  (void)unused; \
}
EACH(exponent32, float, 4, exp32)
EACH(exponent64, double, 2, exp64)
EACH(bend32, float, 4, tanh32)
EACH(bend64, double, 2, tanh64)

// ---- + - * / and roots. These are exact, so their answers are those of NumPy in every digit.

static loop_t *before[2][5]; // the loops of NumPy, for everything that does not lie in a row

/** Keeps the loop that NumPy had for a sign: 0 to 4 for + - * / and roots, wide for numbers of 8 bytes. */
SEEN void keep(int wide, int sign, loop_t *loop) { before[wide][sign] = loop; }

/** Whether an answer is written where a number is read a moment later, as in np.cumsum. Then they go one by one. */
static inline int ahead(const char *x, step_t step, const char *out, step_t all) {
  return step ? out > x && out < x + 16 : x >= out && x < out + all;
}

#define TWO_IN_A_ROW(NAME, T, WIDE, SPLAT, WITH, PLACE) \
SEEN void NAME(char **args, const step_t *dims, const step_t *steps, void *data) { \
  const step_t n = dims[0], size = sizeof(T), a = steps[0], b = steps[1]; \
  if (n < 2 * WIDE || steps[2] != size || (a && a != size) || (b && b != size) || !(a || b) || ahead(args[0], a, args[2], n * size) || ahead(args[1], b, args[2], n * size)) { before PLACE(args, dims, steps, data); return; } \
  const T *x = (const T *)args[0], *y = (const T *)args[1]; T *out = (T *)args[2]; step_t i = 0; \
  if (a && b) for (; i + WIDE <= n; i += WIDE) wasm_v128_store(out + i, WITH(wasm_v128_load(x + i), wasm_v128_load(y + i))); \
  else if (a) { const v128_t one = SPLAT(y); for (; i + WIDE <= n; i += WIDE) wasm_v128_store(out + i, WITH(wasm_v128_load(x + i), one)); } \
  else { const v128_t one = SPLAT(x); for (; i + WIDE <= n; i += WIDE) wasm_v128_store(out + i, WITH(one, wasm_v128_load(y + i))); } \
  if (i < n) { \
    char *rest[3] = {args[0] + i * a, args[1] + i * b, args[2] + i * size}; const step_t left = n - i; \
    before PLACE(rest, &left, steps, data); \
  } \
}
#define ROOTS(NAME, T, WIDE, ROOT, PLACE) \
SEEN void NAME(char **args, const step_t *dims, const step_t *steps, void *data) { \
  const step_t n = dims[0], size = sizeof(T); step_t i = 0; \
  if (steps[0] == size && steps[1] == size) \
    for (; i + WIDE <= n; i += WIDE) wasm_v128_store(args[1] + i * size, ROOT(wasm_v128_load(args[0] + i * size))); \
  if (i < n) { \
    char *rest[2] = {args[0] + i * steps[0], args[1] + i * steps[1]}; const step_t left = n - i; \
    before PLACE(rest, &left, steps, data); \
  } \
}
TWO_IN_A_ROW(sum32, float, 4, wasm_v128_load32_splat, wasm_f32x4_add, [0][0])
TWO_IN_A_ROW(minus32, float, 4, wasm_v128_load32_splat, wasm_f32x4_sub, [0][1])
TWO_IN_A_ROW(times32, float, 4, wasm_v128_load32_splat, wasm_f32x4_mul, [0][2])
TWO_IN_A_ROW(over32, float, 4, wasm_v128_load32_splat, wasm_f32x4_div, [0][3])
TWO_IN_A_ROW(sum64, double, 2, wasm_v128_load64_splat, wasm_f64x2_add, [1][0])
TWO_IN_A_ROW(minus64, double, 2, wasm_v128_load64_splat, wasm_f64x2_sub, [1][1])
TWO_IN_A_ROW(times64, double, 2, wasm_v128_load64_splat, wasm_f64x2_mul, [1][2])
TWO_IN_A_ROW(over64, double, 2, wasm_v128_load64_splat, wasm_f64x2_div, [1][3])
ROOTS(root32, float, 4, wasm_f32x4_sqrt, [0][4])
ROOTS(root64, double, 2, wasm_f64x2_sqrt, [1][4])
