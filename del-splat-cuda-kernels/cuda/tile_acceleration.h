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
    float tile_size_f = float(tile_size);
    int ix0 = int(floor(aabb[0] / tile_size_f));
    int iy0 = int(floor(aabb[1] / tile_size_f));
    int ix1 = int(floor(aabb[2] / tile_size_f))+1;
    int iy1 = int(floor(aabb[3] / tile_size_f))+1;
    uint32_t idx = idx0;
    for(int ix = ix0; ix < ix1; ++ix ) {
        if( ix < 0 || ix >= tile_w ){
            continue;
        }
        for(int iy=iy0;iy<iy1;++iy) {
            if( iy < 0 || iy >= tile_h ){
                continue;
            }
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
    float tile_size_f = float(tile_size);
    int ix0 = int(floor(aabb[0] / tile_size_f));
    int iy0 = int(floor(aabb[1] / tile_size_f));
    int ix1 = int(floor(aabb[2] / tile_size_f))+1;
    int iy1 = int(floor(aabb[3] / tile_size_f))+1;
    uint32_t cnt = 0;
    // printf("%d %d %d %d\n", ix0, iy0, ix1, iy1);
    for(int ix = ix0; ix < ix1; ++ix ) {
        if( ix < 0 || ix >= tile_w ){
            continue;
        }
        for(int iy=iy0;iy<iy1;++iy) {
            if( iy < 0 || iy >= tile_h ){
                continue;
            }
            int i_tile = iy * tile_w + ix;
            // printf("%d %d\n", i_pnt, i_tile);
            atomicAdd(&tile2ind[i_tile], 1);
            ++cnt;
        }
    }
    pnt2ind[i_pnt] = cnt;
}


} // namespace tile_acceleration