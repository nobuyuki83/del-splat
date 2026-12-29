#include <stdint.h>
#include <cuda/std/array>
#include "tile_acceleration.h"

/// 1 if the splat overlaps with a tile, 0 otherwise
extern "C" __global__
void pnt2flag_visible(
  uint32_t num_pnt,
  const uint32_t* pnt2cnt,
  uint32_t* pnt2flag)
{
    const uint32_t i_pnt = blockDim.x * blockIdx.x + threadIdx.x;
    if( i_pnt >= num_pnt ){ return; }
    pnt2flag[i_pnt] = pnt2cnt[i_pnt] > 0 ? 1 : 0;
}

/// list the visible points and their keys to sort by the depth
/// `pnt2vis`: exclusive scan of the output of `pnt2flag_visible`
extern "C" __global__
void list_visible(
  uint32_t num_pnt,
  const float* pnt2pixxydepth,
  const uint32_t* pnt2cnt,
  const uint32_t* pnt2vis,
  uint32_t* vis2pnt,
  uint32_t* vis2key)
{
    const uint32_t i_pnt = blockDim.x * blockIdx.x + threadIdx.x;
    if( i_pnt >= num_pnt || pnt2cnt[i_pnt] == 0 ){ return; }
    const uint32_t i_vis = pnt2vis[i_pnt];
    vis2pnt[i_vis] = i_pnt;
    vis2key[i_vis] = tile_acceleration::depth_key(pnt2pixxydepth[i_pnt * 3 + 2]);
}
