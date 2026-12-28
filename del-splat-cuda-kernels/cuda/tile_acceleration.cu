#include <stdint.h>
#include <cuda/std/array>
#include "tile_acceleration.h"

/// the key to sort the points by the depth
extern "C" __global__
void pnt2depthkey(
  uint32_t num_pnt,
  const float* pnt2pixxydepth,
  uint32_t* pnt2key)
{
    const uint32_t i_pnt = blockDim.x * blockIdx.x + threadIdx.x;
    if( i_pnt >= num_pnt ){ return; }
    pnt2key[i_pnt] = tile_acceleration::depth_key(pnt2pixxydepth[i_pnt * 3 + 2]);
}
