#include <metal_stdlib>
using namespace metal;

struct TileParam {
    uint tile_w; // number of the tiles
    uint tile_h;
    uint tile_size;
};

/// Range of the tiles [x,z) x [y,w) that overlap with the box, clamped to the image.
/// The box can be much larger than the image, so do not iterate over the tiles outside the image.
int4 tile_range(float4 aabb, constant TileParam& param)
{
    if( !(aabb.x <= aabb.z && aabb.y <= aabb.w) ){ return 0; } // empty or NaN
    const float4 r = floor(aabb / float(param.tile_size));
    // clamp before the conversion to int, because the value may be too large for int
    return int4(
        int2(max(r.xy, 0.f)),
        int2(min(r.zw + 1.f, float2(param.tile_w, param.tile_h))));
}

/// number of the splats for each tile, and number of the tiles for each splat
kernel void count_splat_in_tile(
    device const packed_float4* pnt2pixaabb [[buffer(0)]],
    constant TileParam& param [[buffer(1)]],
    device atomic_uint* tile2cnt [[buffer(2)]],
    device uint* pnt2cnt [[buffer(3)]],
    device uint* pnt2flag [[buffer(4)]], // 1 if the splat overlaps with a tile, 0 otherwise
    uint i_pnt [[thread_position_in_grid]])
{
    const int4 r = tile_range(float4(pnt2pixaabb[i_pnt]), param);
    uint cnt = 0;
    for(int iy = r.y; iy < r.w; ++iy) {
        for(int ix = r.x; ix < r.z; ++ix) {
            atomic_fetch_add_explicit(tile2cnt + iy * param.tile_w + ix, 1, memory_order_relaxed);
            ++cnt;
        }
    }
    pnt2cnt[i_pnt] = cnt;
    pnt2flag[i_pnt] = cnt > 0 ? 1 : 0;
}

/// List the visible points and their keys to sort from back (ndc_z small) to front (ndc_z large).
/// `pnt2vis`: exclusive prefix sum of `pnt2flag`
kernel void list_visible(
    device const packed_float3* pnt2pixxyndcz [[buffer(0)]],
    device const uint* pnt2cnt [[buffer(1)]],
    device const uint* pnt2vis [[buffer(2)]],
    device uint* vis2pnt [[buffer(3)]],
    device uint* vis2key [[buffer(4)]],
    uint i_pnt [[thread_position_in_grid]])
{
    if( pnt2cnt[i_pnt] == 0 ){ return; }
    const uint i_vis = pnt2vis[i_pnt];
    float zp1 = pnt2pixxyndcz[i_pnt][2] + 1.f;
    if( !(zp1 > 0.f) ){ zp1 = 0.f; } // the order of the bits is not correct for the negative value
    vis2pnt[i_vis] = i_pnt;
    vis2key[i_vis] = as_type<uint>(zp1);
}

/// out[i] = in[idx[i]]
kernel void permute(
    device const uint* in [[buffer(0)]],
    device const uint* idx [[buffer(1)]],
    device uint* out [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    out[i] = in[idx[i]];
}

/// Write the pairs of the tile and the point.
/// `ord2pnt`: the points sorted by the depth, `ord2idx`: where to write for each of the sorted points
kernel void fill_index_info(
    device const packed_float4* pnt2pixaabb [[buffer(0)]],
    constant TileParam& param [[buffer(1)]],
    device const uint* ord2pnt [[buffer(2)]],
    device const uint* ord2idx [[buffer(3)]],
    device uint* idx2tile [[buffer(4)]],
    device uint* idx2pnt [[buffer(5)]],
    uint i_ord [[thread_position_in_grid]])
{
    const uint i_pnt = ord2pnt[i_ord];
    const int4 r = tile_range(float4(pnt2pixaabb[i_pnt]), param);
    uint idx = ord2idx[i_ord];
    for(int iy = r.y; iy < r.w; ++iy) {
        for(int ix = r.x; ix < r.z; ++ix) {
            idx2tile[idx] = iy * param.tile_w + ix;
            idx2pnt[idx] = i_pnt;
            ++idx;
        }
    }
}
