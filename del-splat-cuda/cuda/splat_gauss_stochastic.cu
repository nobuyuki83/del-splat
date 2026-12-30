#include <stdint.h>
#include <cuda/std/array>
#include "del_geo/mat2_sym.h"
#include "tile_acceleration.h"

/// This should be the same as `DIST2_MAX` in "splat_gauss.cu"
constexpr float DIST2_MAX = 9.f;

/// Uniform random number in [0,1) computed from four integers.
/// "Hash Functions for GPU Rendering" (Jarzynski and Olano 2020), pcg4d
__device__
float random_uniform(uint32_t x, uint32_t y, uint32_t z, uint32_t w)
{
    x = x * 1664525u + 1013904223u;
    y = y * 1664525u + 1013904223u;
    z = z * 1664525u + 1013904223u;
    w = w * 1664525u + 1013904223u;
    x += y * w; y += z * x; z += x * y; w += y * z;
    x ^= x >> 16; y ^= y >> 16; z ^= z >> 16; w ^= w >> 16;
    x += y * w; y += z * x; z += x * y; w += y * z;
    return float(x >> 8) * (1.f / 16777216.f);
}

/// Range [i0,i1) of the pixels whose centers are in [vmin,vmax], clamped to the image
__device__
void pixel_range(float vmin, float vmax, uint32_t img_size, uint32_t& i0, uint32_t& i1)
{
    // clamp before the conversion to int, because the value may be too large for int
    const float size = float(img_size);
    i0 = uint32_t(fminf(fmaxf(ceilf(vmin - 0.5f), 0.f), size));
    i1 = uint32_t(fmaxf(fminf(floorf(vmax - 0.5f) + 1.f, size), 0.f));
    if( !(vmin <= vmax) || i1 < i0 ){ i1 = i0; } // empty or NaN
}

/// number of the rows of the pixels for each splat
extern "C" __global__
void count_row(
    uint32_t num_pnt,
    const float* pnt2pixaabb,
    uint32_t img_w,
    uint32_t img_h,
    uint32_t* pnt2cnt)
{
    const uint32_t i_pnt = blockDim.x * blockIdx.x + threadIdx.x;
    if( i_pnt >= num_pnt ){ return; }
    const float* aabb = pnt2pixaabb + i_pnt * 4;
    uint32_t ix0, ix1, iy0, iy1;
    pixel_range(aabb[0], aabb[2], img_w, ix0, ix1);
    pixel_range(aabb[1], aabb[3], img_h, iy0, iy1);
    pnt2cnt[i_pnt] = ix0 < ix1 ? iy1 - iy0 : 0;
}

/// One thread draws one row of one splat for one sample, because the sizes of the splats are very different.
/// The splat covers a pixel with the probability of its alpha,
/// and the nearest of the splats that cover the pixel remains in `pix2key`.
/// `pnt2row`: exclusive scan of the output of `count_row`. The size is `num_pnt + 1`
/// `pix2key`: the depth in the upper 32 bits and the index of the point in the lower 32 bits.
/// The nearest has the largest key. Zero means that there is no splat.
extern "C" __global__
void splat_sample(
    uint32_t num_row,
    uint32_t num_pnt,
    const uint32_t* pnt2row,
    const float* pnt2pixxydepth,
    const float* pnt2pixconvinv,
    const float* pnt2pixaabb,
    const float* pnt2opacity,
    uint32_t img_w,
    uint32_t img_h,
    uint32_t i_sample,
    uint32_t seed,
    unsigned long long* pix2key)
{
    const uint32_t i_row = blockDim.x * blockIdx.x + threadIdx.x;
    if( i_row >= num_row ){ return; }
    // find the splat such that pnt2row[i_pnt] <= i_row < pnt2row[i_pnt+1]
    uint32_t i_pnt = 0;
    for(uint32_t end = num_pnt; end - i_pnt > 1; ) {
        const uint32_t mid = i_pnt + (end - i_pnt) / 2;
        if( pnt2row[mid] <= i_row ){ i_pnt = mid; } else { end = mid; }
    }
    const float* aabb = pnt2pixaabb + i_pnt * 4;
    uint32_t ix0, ix1, iy0, iy1;
    pixel_range(aabb[0], aabb[2], img_w, ix0, ix1);
    pixel_range(aabb[1], aabb[3], img_h, iy0, iy1);
    const uint32_t iy = iy0 + (i_row - pnt2row[i_pnt]);
    const float* p = pnt2pixxydepth + i_pnt * 3;
    const float convinv[3] = {
        pnt2pixconvinv[i_pnt * 3], pnt2pixconvinv[i_pnt * 3 + 1], pnt2pixconvinv[i_pnt * 3 + 2]};
    const float center[2] = {p[0], p[1]};
    const float opacity = pnt2opacity[i_pnt];
    const unsigned long long key =
        (static_cast<unsigned long long>(tile_acceleration::depth_key(p[2])) << 32) | i_pnt;
    for(uint32_t ix = ix0; ix < ix1; ++ix) {
        const float d[2] = {float(ix) + 0.5f - center[0], float(iy) + 0.5f - center[1]};
        const float dist2 = mat2_sym::mult_vec_from_both_sides(convinv, d, d);
        if( !(dist2 <= DIST2_MAX) ){ continue; }
        const uint32_t i_pix = iy * img_w + ix;
        // The key only increases, so a splat behind the current one never remains
        if( key <= *const_cast<const volatile unsigned long long*>(pix2key + i_pix) ){ continue; }
        const float alpha = expf(-0.5f * dist2) * opacity;
        if( random_uniform(i_pix, i_pnt, i_sample, seed) >= alpha ){ continue; }
        atomicMax(pix2key + i_pix, key);
    }
}

/// add the color of the nearest splat multiplied by `weight`, and clear `pix2key` for the next sample
extern "C" __global__
void resolve_sample(
    uint32_t num_pix,
    unsigned long long* pix2key,
    const float* pnt2rgb,
    float weight,
    float* pix2rgb)
{
    const uint32_t i_pix = blockDim.x * blockIdx.x + threadIdx.x;
    if( i_pix >= num_pix ){ return; }
    const unsigned long long key = pix2key[i_pix];
    if( key == 0 ){ return; }
    const float* rgb = pnt2rgb + static_cast<uint32_t>(key) * 3;
    for(int k=0;k<3;++k){ pix2rgb[i_pix * 3 + k] += weight * rgb[k]; }
    pix2key[i_pix] = 0;
}
