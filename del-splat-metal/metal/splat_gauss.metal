#include <metal_stdlib>
using namespace metal;

/// The splat is drawn inside the ellipse of three standard deviations, i.e., the squared distance is up to this value.
/// This should be the same as `DIST2_MAX` in "del-splat-cpu/src/splat_gauss.rs"
constant float DIST2_MAX = 9.f;

/// the pixel is finished if the accumulated alpha is larger than this value
constant float ALPHA_SUM_MAX = 0.999f;

/// columns of the rotation matrix. The real part of the quaternion is the last
float3x3 quaternion_to_mat3(float4 q)
{
    const float x2 = q.x * q.x * 2.f, y2 = q.y * q.y * 2.f, z2 = q.z * q.z * 2.f;
    const float xy = q.x * q.y * 2.f, yz = q.y * q.z * 2.f, zx = q.z * q.x * 2.f;
    const float xw = q.x * q.w * 2.f, yw = q.y * q.w * 2.f, zw = q.z * q.w * 2.f;
    return float3x3(
        float3(1.f - y2 - z2, xy + zw, zx - yw),
        float3(xy - zw, 1.f - z2 - x2, yz + xw),
        float3(zx + yw, yz - xw, 1.f - x2 - y2));
}

/// Inverse of the symmetric matrix [[a,b],[b,c]]. If one of the eigenvalues is nearly zero, `eps` is added to them.
/// This is the same as `safe_inverse_preserve_positive_definiteness` in "del-geo-core/src/mat2_sym.rs"
float3 safe_inverse(float3 abc, float eps)
{
    const float a = abc.x, b = abc.y, c = abc.z;
    const float det = a * c - b * b;
    if( abs(det) < (a + c) * eps ){
        float2 e(a, c);
        float2 v(1.f, 0.f); // eigenvector of e[0]. The other one is perpendicular to this
        if( b != 0.f ){
            const float tmp = sqrt((a - c) * (a - c) + 4.f * b * b);
            e = 0.5f * float2(a + c - tmp, a + c + tmp);
            // two expressions of the same direction. Use the one without the cancellation
            v = normalize(a > c ? float2(-2.f * b, a - c + tmp) : float2(a - c - tmp, 2.f * b));
        }
        const float2 ei = 1.f / (e + eps);
        return float3(
            ei[0] * v.x * v.x + ei[1] * v.y * v.y,
            (ei[0] - ei[1]) * v.x * v.y,
            ei[0] * v.y * v.y + ei[1] * v.x * v.x);
    }
    if( abs(det) <= FLT_EPSILON ){
        return float3(c + FLT_EPSILON, -b, a + FLT_EPSILON) / FLT_EPSILON;
    }
    return float3(c, -b, a) / det;
}

/// The bounding box is empty (min > max) if the center is not between the near and far planes,
/// or if the box is NaN because the Gaussian is degenerated.
/// This should be consistent with `project` in "del-splat-cpu/src/splat_gauss.rs"
kernel void project(
    device const packed_float3* pnt2xyz [[buffer(0)]],
    device const packed_float4* pnt2quat [[buffer(1)]],
    device const packed_float3* pnt2scale [[buffer(2)]],
    constant float4x4& world2ndc [[buffer(3)]],
    constant uint2& img_shape [[buffer(4)]],
    device packed_float3* pnt2pixxyndcz [[buffer(5)]],
    device packed_float3* pnt2pixcovinv [[buffer(6)]],
    device packed_float4* pnt2pixaabb [[buffer(7)]],
    uint i_pnt [[thread_position_in_grid]])
{
    const float4 pos = world2ndc * float4(float3(pnt2xyz[i_pnt]), 1.f);
    const float3 ndc = pos.xyz / pos.w;
    const float2 half_size = 0.5f * float2(img_shape);
    const float2 ndc2pix = float2(half_size.x, -half_size.y);
    const float2 pixxy = ndc.xy * ndc2pix + half_size;
    // principal axes of the Gaussian on the image
    const float3x3 rot = quaternion_to_mat3(float4(pnt2quat[i_pnt]));
    const float3 scale = pnt2scale[i_pnt];
    float3 cov = 0.f;
    for(int k=0;k<3;++k){
        // derivative of `ndc` in the direction of the axis
        const float4 d = world2ndc * float4(rot[k], 0.f);
        const float2 p = (d.xy - ndc.xy * d.w) / pos.w * ndc2pix * scale[k];
        cov += float3(p.x * p.x, p.x * p.y, p.y * p.y);
    }
    const float3 covinv = safe_inverse(cov, 1.0e-5f);
    const float det = covinv.x * covinv.z - covinv.y * covinv.y;
    const float2 rad = 3.f * sqrt(float2(covinv.z, covinv.x) / det);
    float4 aabb = float4(pixxy - rad, pixxy + rad);
    // the point behind the camera is also out of this range
    const bool is_visible = ndc.z > -1.f && ndc.z < 1.f && aabb.x <= aabb.z && aabb.y <= aabb.w;
    if( !is_visible ){ aabb = float4(1.f, 1.f, -1.f, -1.f); }
    pnt2pixxyndcz[i_pnt] = float3(pixxy, ndc.z);
    pnt2pixcovinv[i_pnt] = covinv;
    pnt2pixaabb[i_pnt] = aabb;
}

struct RasterizeParam {
    uint img_w;
    uint img_h;
    uint tile_w; // number of the tiles in the horizontal direction
    uint tile_size;
};

/// One thread group draws one tile, and one thread draws one pixel.
/// The splats of the tile are processed in batches from front to back. For each batch,
/// each thread loads one splat to the thread group memory, and then all the threads read all of them.
/// The number of the splats in a batch is the number of the threads in the group.
kernel void rasterize_with_tile(
    constant RasterizeParam& param [[buffer(0)]],
    device packed_float3* pix2rgb [[buffer(1)]],
    device const packed_float3* pnt2pixxyndcz [[buffer(2)]],
    device const packed_float3* pnt2pixcovinv [[buffer(3)]],
    device const float* pnt2opacity [[buffer(4)]],
    device const packed_float3* pnt2rgb [[buffer(5)]],
    device const uint* tile2idx [[buffer(6)]],
    device const uint* idx2pnt [[buffer(7)]],
    threadgroup float4* batch_xyop [[threadgroup(0)]], // pixel position, opacity, and index of the point
    threadgroup packed_float3* batch_covinv [[threadgroup(1)]],
    threadgroup atomic_uint& num_done [[threadgroup(2)]], // number of the finished pixels
    uint2 tile [[threadgroup_position_in_grid]],
    uint2 pix [[thread_position_in_grid]],
    uint i_thread [[thread_index_in_threadgroup]])
{
    const uint num_batch = param.tile_size * param.tile_size;
    const float2 t = float2(pix) + 0.5f;
    const uint i_tile = tile.y * param.tile_w + tile.x;
    const uint idx0 = tile2idx[i_tile];
    const uint num_pnt = tile2idx[i_tile + 1] - idx0;
    if( num_pnt == 0 ){ return; }
    // the thread outside the image does not draw, but it still loads the splats
    const bool is_inside = pix.x < param.img_w && pix.y < param.img_h;
    bool is_done = !is_inside;
    if( i_thread == 0 ){ atomic_store_explicit(&num_done, 0, memory_order_relaxed); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if( is_done ){ atomic_fetch_add_explicit(&num_done, 1, memory_order_relaxed); }
    float3 rgb = 0.f;
    float alpha_sum = 0.f;
    float alpha_occu = 1.f;
    // iterate front (z large) to back (z small)
    for(uint i_start=0; i_start<num_pnt; i_start+=num_batch) {
        if( i_start + i_thread < num_pnt ){
            const uint i_pnt = idx2pnt[idx0 + num_pnt - 1 - i_start - i_thread];
            const float3 p = pnt2pixxyndcz[i_pnt];
            batch_xyop[i_thread] = float4(p.xy, pnt2opacity[i_pnt], as_type<float>(i_pnt));
            batch_covinv[i_thread] = pnt2pixcovinv[i_pnt];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint num_load = min(num_batch, num_pnt - i_start);
        for(uint i=0; i<num_load && !is_done; ++i) {
            const float4 xyop = batch_xyop[i];
            const float3 c = batch_covinv[i];
            const float2 d = t - xyop.xy;
            const float dist2 = c.x * d.x * d.x + 2.f * c.y * d.x * d.y + c.z * d.y * d.y;
            if( !(dist2 <= DIST2_MAX) ){ continue; }
            const float e = exp(-0.5f * dist2) * xyop.z;
            const float e_out = alpha_occu * e;
            rgb += float3(pnt2rgb[as_type<uint>(xyop.w)]) * e_out;
            alpha_occu *= 1.f - e;
            alpha_sum += e_out;
            if( alpha_sum > ALPHA_SUM_MAX ){
                is_done = true;
                atomic_fetch_add_explicit(&num_done, 1, memory_order_relaxed);
            }
        }
        // Wait for the other threads before overwriting the batch. Stop if all the pixels are opaque.
        // All the threads read the same value, because it changes only after the barrier of the next batch
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if( atomic_load_explicit(&num_done, memory_order_relaxed) == num_batch ){ break; }
    }
    if( is_inside ){
        const uint i_pix = pix.y * param.img_w + pix.x;
        pix2rgb[i_pix] = float3(pix2rgb[i_pix]) + rgb;
    }
}
