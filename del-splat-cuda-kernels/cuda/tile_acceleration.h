namespace tile_acceleration {

__device__
uint32_t float_to_uint32(float value) {
    uint32_t result;
    memcpy(&result, &value, sizeof(result));
    return result;
}

/// The key to sort the points from back (ndc_z small) to front (ndc_z large) as an unsigned integer
__device__
uint32_t depth_key(float ndc_z) {
    float zp1 = ndc_z + 1.f;
    if( !(zp1 > 0.f) ){ zp1 = 0.f; }  // radix sort of float cannot handle negative value
    return float_to_uint32(zp1);
}

/// range of the tiles [ix0,ix1) x [iy0,iy1) that overlap with the box, clamped to the image.
/// The box can be much larger than the image, so do not iterate over the tiles outside the image.
struct TileRange {
    int ix0, iy0, ix1, iy1;
};

__device__
TileRange tile_range(
  const cuda::std::array<float,4>& aabb,
  uint32_t tile_w,
  uint32_t tile_h,
  uint32_t tile_size)
{
    if( !(aabb[0] <= aabb[2] && aabb[1] <= aabb[3]) ){ return {0, 0, 0, 0}; } // empty or NaN
    const float tile_size_f = float(tile_size);
    // clamp before the conversion to int, because the value may be too large for int
    return {
        int(fmaxf(floorf(aabb[0] / tile_size_f), 0.f)),
        int(fmaxf(floorf(aabb[1] / tile_size_f), 0.f)),
        int(fminf(floorf(aabb[2] / tile_size_f) + 1.f, float(tile_w))),
        int(fminf(floorf(aabb[3] / tile_size_f) + 1.f, float(tile_h)))
    };
}

/// write the pairs of the tile and the point from `idx0`
__device__
void fill_index_info(
  uint32_t i_pnt,
  const cuda::std::array<float,4>& aabb,
  uint32_t idx0,
  uint32_t* idx2tile,
  uint32_t* idx2pnt,
  uint32_t tile_w,
  uint32_t tile_h,
  uint32_t tile_size)
{
    const TileRange r = tile_range(aabb, tile_w, tile_h, tile_size);
    uint32_t idx = idx0;
    for(int ix = r.ix0; ix < r.ix1; ++ix ) {
        for(int iy = r.iy0; iy < r.iy1; ++iy) {
            idx2tile[idx] = iy * tile_w + ix;
            idx2pnt[idx] = i_pnt;
            ++idx;
        }
    }
}

__device__
void count_splat_in_tile(
  int i_pnt,
  const cuda::std::array<float,4>& aabb,
  uint32_t* tile2ind,
  uint32_t* pnt2ind,
  uint32_t tile_w,
  uint32_t tile_h,
  uint32_t tile_size)
{
    const TileRange r = tile_range(aabb, tile_w, tile_h, tile_size);
    uint32_t cnt = 0;
    for(int ix = r.ix0; ix < r.ix1; ++ix ) {
        for(int iy = r.iy0; iy < r.iy1; ++iy) {
            atomicAdd(&tile2ind[iy * tile_w + ix], 1);
            ++cnt;
        }
    }
    pnt2ind[i_pnt] = cnt;
}


} // namespace tile_acceleration
