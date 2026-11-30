// Hand-written AVX2 row kernels (x86-64), 16 pixels per iteration. Float operations follow the
// same order as seq, and border and remainder pixels use the scalar kernels from pixel.hpp.
#if defined(__AVX2__)

#include <immintrin.h>

#include "pagp/backend.hpp"
#include "pagp/pixel.hpp"
#include "pagp/rows.hpp"

namespace {

using namespace pagp;

struct Float16 {
  __m256 lo;
  __m256 hi;
};

inline __m128i load_u8x16(const uint8_t *p) {
  return _mm_loadu_si128(reinterpret_cast<const __m128i *>(p));
}

inline Float16 widen_u8x16(__m128i pixels) {
  __m256i u16 = _mm256_cvtepu8_epi16(pixels);
  __m128i lo = _mm256_castsi256_si128(u16);
  __m128i hi = _mm256_extracti128_si256(u16, 1);
  return {_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(lo)),
          _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(hi))};
}

inline __m256i narrow_f32x16(Float16 f) {
  const __m256 zero = _mm256_setzero_ps();
  const __m256 top = _mm256_set1_ps(255.0f);
  __m256i lo = _mm256_cvttps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_add_ps(f.lo,
                                                                            _mm256_set1_ps(0.5f)),
                                                               zero),
                                                  top));
  __m256i hi = _mm256_cvttps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_add_ps(f.hi,
                                                                            _mm256_set1_ps(0.5f)),
                                                               zero),
                                                  top));
  __m256i packed = _mm256_packs_epi32(lo, hi);
  packed = _mm256_permute4x64_epi64(packed, _MM_SHUFFLE(3, 1, 2, 0));
  return _mm256_castsi128_si256(
      _mm_packus_epi16(_mm256_castsi256_si128(packed), _mm256_extracti128_si256(packed, 1)));
}

inline void store_f32x16(uint8_t *out, Float16 f) {
  _mm_storeu_si128(reinterpret_cast<__m128i *>(out), _mm256_castsi256_si128(narrow_f32x16(f)));
}

inline __m256 widen_s16_low(__m256i v) {
  return _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(v)));
}

inline __m256 widen_s16_high(__m256i v) {
  return _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(v, 1)));
}

inline Float16 sobel_magnitude(__m256i gx, __m256i gy) {
  __m256 gx_lo = widen_s16_low(gx), gx_hi = widen_s16_high(gx);
  __m256 gy_lo = widen_s16_low(gy), gy_hi = widen_s16_high(gy);
  return {_mm256_sqrt_ps(_mm256_add_ps(_mm256_mul_ps(gx_lo, gx_lo),
                                       _mm256_mul_ps(gy_lo, gy_lo))),
          _mm256_sqrt_ps(_mm256_add_ps(_mm256_mul_ps(gx_hi, gx_hi),
                                       _mm256_mul_ps(gy_hi, gy_hi)))};
}

void gray_row(const uint8_t *rgb, uint8_t *out, int n) {
  const __m256 r_weight = _mm256_set1_ps(kGrayR);
  const __m256 g_weight = _mm256_set1_ps(kGrayG);
  const __m256 b_weight = _mm256_set1_ps(kGrayB);
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    uint8_t r[16], g[16], b[16];
    for (int j = 0; j < 16; ++j) {
      r[j] = rgb[3 * (i + j)];
      g[j] = rgb[3 * (i + j) + 1];
      b[j] = rgb[3 * (i + j) + 2];
    }
    Float16 rf = widen_u8x16(load_u8x16(r));
    Float16 gf = widen_u8x16(load_u8x16(g));
    Float16 bf = widen_u8x16(load_u8x16(b));
    Float16 y{_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(r_weight, rf.lo),
                                          _mm256_mul_ps(g_weight, gf.lo)),
                            _mm256_mul_ps(b_weight, bf.lo)),
              _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(r_weight, rf.hi),
                                          _mm256_mul_ps(g_weight, gf.hi)),
                            _mm256_mul_ps(b_weight, bf.hi))};
    store_f32x16(out + i, y);
  }
  for (; i < n; ++i)
    out[i] = px::gray(rgb + 3 * i);
}

void blur2d_row(const uint8_t *const rows_in[kBlurSize], uint8_t *out, int w) {
  const uint8_t *rows[kBlurSize] = {rows_in[0], rows_in[1], rows_in[2], rows_in[3], rows_in[4]};
  int x = 0;
  for (; x < kBlurRadius && x < w; ++x)
    out[x] = px::blur2d(rows, w, x);
  for (; x + 16 <= w - kBlurRadius; x += 16) {
    Float16 sum{_mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int ky = 0; ky < kBlurSize; ++ky)
      for (int kx = 0; kx < kBlurSize; ++kx) {
        Float16 pixels =
            widen_u8x16(load_u8x16(rows[ky] + x + kx - kBlurRadius));
        __m256 weight = _mm256_set1_ps(kGauss2D.w[ky][kx]);
        sum.lo = _mm256_add_ps(sum.lo, _mm256_mul_ps(weight, pixels.lo));
        sum.hi = _mm256_add_ps(sum.hi, _mm256_mul_ps(weight, pixels.hi));
      }
    store_f32x16(out + x, sum);
  }
  for (; x < w; ++x)
    out[x] = px::blur2d(rows, w, x);
}

void blur_h_row(const uint8_t *in, float *out, int w) {
  int x = 0;
  for (; x < kBlurRadius && x < w; ++x)
    out[x] = px::blur_h(in, w, x);
  for (; x + 16 <= w - kBlurRadius; x += 16) {
    Float16 sum{_mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int k = 0; k < kBlurSize; ++k) {
      Float16 pixels = widen_u8x16(load_u8x16(in + x + k - kBlurRadius));
      __m256 weight = _mm256_set1_ps(kGauss1D[k]);
      sum.lo = _mm256_add_ps(sum.lo, _mm256_mul_ps(weight, pixels.lo));
      sum.hi = _mm256_add_ps(sum.hi, _mm256_mul_ps(weight, pixels.hi));
    }
    _mm256_storeu_ps(out + x, sum.lo);
    _mm256_storeu_ps(out + x + 8, sum.hi);
  }
  for (; x < w; ++x)
    out[x] = px::blur_h(in, w, x);
}

void blur_v_row(const float *const rows_in[kBlurSize], uint8_t *out, int w) {
  const float *rows[kBlurSize] = {rows_in[0], rows_in[1], rows_in[2], rows_in[3], rows_in[4]};
  int x = 0;
  for (; x + 16 <= w; x += 16) {
    Float16 sum{_mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int k = 0; k < kBlurSize; ++k) {
      __m256 weight = _mm256_set1_ps(kGauss1D[k]);
      sum.lo = _mm256_add_ps(sum.lo, _mm256_mul_ps(weight, _mm256_loadu_ps(rows[k] + x)));
      sum.hi = _mm256_add_ps(sum.hi, _mm256_mul_ps(weight, _mm256_loadu_ps(rows[k] + x + 8)));
    }
    store_f32x16(out + x, sum);
  }
  for (; x < w; ++x)
    out[x] = px::blur_v(rows, x);
}

void sobel_row(const uint8_t *const rows_in[3], uint8_t *out, int w) {
  const uint8_t *rows[3] = {rows_in[0], rows_in[1], rows_in[2]};
  int x = 0;
  for (; x < kSobelRadius && x < w; ++x)
    out[x] = px::sobel(rows, w, x);
  for (; x + 16 <= w - kSobelRadius; x += 16) {
    __m256i left[3], center[3], right[3];
    for (int k = 0; k < 3; ++k) {
      left[k] = _mm256_cvtepu8_epi16(load_u8x16(rows[k] + x - 1));
      center[k] = _mm256_cvtepu8_epi16(load_u8x16(rows[k] + x));
      right[k] = _mm256_cvtepu8_epi16(load_u8x16(rows[k] + x + 1));
    }
    __m256i gx = _mm256_add_epi16(
        _mm256_add_epi16(_mm256_sub_epi16(right[0], left[0]),
                         _mm256_slli_epi16(_mm256_sub_epi16(right[1], left[1]), 1)),
        _mm256_sub_epi16(right[2], left[2]));
    __m256i top = _mm256_add_epi16(
        _mm256_add_epi16(left[0], _mm256_slli_epi16(center[0], 1)), right[0]);
    __m256i bottom = _mm256_add_epi16(
        _mm256_add_epi16(left[2], _mm256_slli_epi16(center[2], 1)), right[2]);
    __m256i gy = _mm256_sub_epi16(bottom, top);
    store_f32x16(out + x, sobel_magnitude(gx, gy));
  }
  for (; x < w; ++x)
    out[x] = px::sobel(rows, w, x);
}

const RowKernels kKernels{gray_row, blur2d_row, blur_h_row, blur_v_row, sobel_row};

std::vector<std::string> variants(Op) { return {"avx2"}; }

void run(Op op, const std::string &, const Options &, const Image &src, Image &out, Workspace &ws) {
  run_with_kernels(kKernels, op, src, out, ws);
}

} // namespace

const pagp::Backend &pagp::simd_backend() {
  static const Backend b{"simd", variants, run};
  return b;
}

#endif // __AVX2__
