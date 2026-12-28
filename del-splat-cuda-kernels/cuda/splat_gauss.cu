#include "del_geo/mat2_sym.h"
#include "del_geo/mat4_col_major.h"
#include "del_geo/mat2x3_col_major.h"
#include "del_geo/quaternion.h"
#include "del_geo/aabb2.h"
#include "tile_acceleration.h"

/// Splats of a tile in the shared memory. Each thread of the block loads one splat.
/// The size is 11 x 4 bytes for each thread.
struct SplatBatch {
    float4* xyop; // pixel position, opacity, and index of the point
    float4* aabb;
    float* convinv; // [xx.., xy.., yy..]
    uint32_t size; // number of the threads in the block

    __device__
    SplatBatch(float4* shmem, uint32_t num_thread) :
        xyop(shmem), aabb(shmem + num_thread), convinv((float*)(shmem + num_thread * 2)), size(num_thread) {}

    __device__
    void store(
        uint32_t i,
        uint32_t i_pnt,
        const float* pnt2pixxydepth,
        const float* pnt2pixconvinv,
        const float* pnt2pixaabb,
        const float* pnt2oppacity) const
    {
        const float* p = pnt2pixxydepth + i_pnt * 3;
        const float* b = pnt2pixaabb + i_pnt * 4;
        const float* c = pnt2pixconvinv + i_pnt * 3;
        xyop[i] = make_float4(p[0], p[1], pnt2oppacity[i_pnt], __uint_as_float(i_pnt));
        aabb[i] = make_float4(b[0], b[1], b[2], b[3]);
        convinv[i] = c[0];
        convinv[i + size] = c[1];
        convinv[i + size * 2] = c[2];
    }

    __device__
    bool is_include_point(uint32_t i, const float t[2]) const {
        const float4 b = aabb[i];
        const float b0[4] = {b.x, b.y, b.z, b.w};
        return aabb2::is_inlcude_point(b0, t);
    }

    /// value of the Gaussian without the opacity. `d` is the vector from the center to `t`
    __device__
    float weight(uint32_t i, const float t[2], float d[2]) const {
        const float c[3] = {convinv[i], convinv[i + size], convinv[i + size * 2]};
        d[0] = t[0] - xyop[i].x;
        d[1] = t[1] - xyop[i].y;
        return expf(-0.5f * mat2_sym::mult_vec_from_both_sides(c, d, d));
    }
};

/// the pixel is finished if the accumulated alpha is larger than this value
constexpr float ALPHA_SUM_MAX = 0.999f;

/// Sum of `v` over the threads in the warp. Only the result of the lane 0 is valid.
/// All the threads in the warp should call this function. `num_lane` is their number, which can be
/// smaller than 32. Do not read from the lane that does not exist, because the value is undefined
__device__
float sum_warp_to_lane0(float v, uint32_t lane, uint32_t num_lane, uint32_t mask) {
    for(uint32_t offset=16; offset>0; offset/=2) {
        const float w = __shfl_down_sync(mask, v, offset);
        if( lane + offset < num_lane ){ v += w; }
    }
    return v;
}

extern "C" {

/// The bounding box is empty (min > max) if the center is not between the near and far planes,
/// or if the box is NaN because the Gaussian is degenerated.
/// This should be consistent with `project` in "del-splat-cpu/src/splat_gauss.rs"
__global__
void project(
  uint32_t num_pnt,
  float* pnt2pixxydepth,
  float* pnt2pixconvinv,
  float* pnt2pixaabb,
  const float* pnt2xyz,
  const float* pnt2quat,
  const float* pnt2scale,
  const float *transform_world2ndc,
  const uint32_t img_w,
  const uint32_t img_h)
{
    int i_pnt = blockDim.x * blockIdx.x + threadIdx.x;
    if( i_pnt >= num_pnt ){ return; }
    //
    const float* xyz = pnt2xyz + i_pnt * 3;
    const cuda::std::array<float,9> world2ndc = mat4_col_major::jacobian_transform(transform_world2ndc, xyz);
    const cuda::std::array<float,6> ndc2pix = mat2x3_col_major::transform_ndc2pix(img_w, img_h);
    // the translation does not contribute to the derivative
    const cuda::std::array<float,6> dndc2pix = {ndc2pix[0], ndc2pix[1], ndc2pix[2], ndc2pix[3], 0.f, 0.f};
    const cuda::std::array<float,6> world2pix = mat2x3_col_major::mult_mat3_col_major(dndc2pix.data(), world2ndc.data());
    const auto pos_ndc = mat4_col_major::transform_homogeneous(
        transform_world2ndc, xyz);
    const float pos_scrn[3] = {pos_ndc[0], pos_ndc[1], 1.f};
    const auto pixxy = mat2x3_col_major::mult_vec3(ndc2pix.data(), pos_scrn);
    const cuda::std::array<float,3> pixconv = mat2_sym::projected_spd_mat3(
        world2pix.data(),
        pnt2quat + i_pnt * 4,
        pnt2scale + i_pnt * 3);
    const cuda::std::array<float,3> pixconvinv = mat2_sym::safe_inverse_preserve_positive_definiteness(pixconv.data(), 1.0e-5f);
    const cuda::std::array<float,4> _aabb0 = mat2_sym::aabb2(pixconvinv.data());
    const cuda::std::array<float,4> _aabb1 = aabb2::scale(_aabb0.data(), 3.f);
    cuda::std::array<float,4> pixaabb = aabb2::translate(_aabb1.data(), pixxy.data());
    // the point behind the camera is also out of this range
    const bool is_visible = pos_ndc[2] > -1.f && pos_ndc[2] < 1.f
        && pixaabb[0] <= pixaabb[2] && pixaabb[1] <= pixaabb[3];
    if( !is_visible ){ pixaabb = {1.f, 1.f, -1.f, -1.f}; }
    //
    pnt2pixxydepth[i_pnt*3+0] = pixxy[0];
    pnt2pixxydepth[i_pnt*3+1] = pixxy[1];
    pnt2pixxydepth[i_pnt*3+2] = pos_ndc[2];
    pnt2pixconvinv[i_pnt*3+0] = pixconvinv[0];
    pnt2pixconvinv[i_pnt*3+1] = pixconvinv[1];
    pnt2pixconvinv[i_pnt*3+2] = pixconvinv[2];
    pnt2pixaabb[i_pnt*4+0] = pixaabb[0];
    pnt2pixaabb[i_pnt*4+1] = pixaabb[1];
    pnt2pixaabb[i_pnt*4+2] = pixaabb[2];
    pnt2pixaabb[i_pnt*4+3] = pixaabb[3];
}


/// One block draws one tile, and one thread draws one pixel.
/// The splats of the tile are processed in batches from front to back. For each batch,
/// each thread loads one splat to the shared memory, and then all the threads read all of them.
/// The number of the splats in a batch is the number of the threads in the block.
/// The shared memory should have 11 x 4 bytes for each thread.
__global__
void rasterize_with_tile(
    uint32_t img_w,
    uint32_t img_h,
    float* d_pix2rgb,
    const float* pnt2pixxydepth,
    const float* pnt2pixconvinv,
    const float* pnt2pixaabb,
    const float* pnt2oppacity,
    const float* pnt2rgb,
    uint32_t tile_w,
    uint32_t tile_h,
    uint32_t tile_size,
    const uint32_t* d_tile2idx,
    const uint32_t* d_idx2pnt)
{
    extern __shared__ float4 shmem[];
    const uint32_t num_batch = blockDim.x * blockDim.y;
    const SplatBatch batch(shmem, num_batch);
    //
    const uint32_t i_thread = blockDim.x * threadIdx.y + threadIdx.x;
    const uint32_t ix = blockDim.x * blockIdx.x + threadIdx.x;
    const uint32_t iy = blockDim.y * blockIdx.y + threadIdx.y;
    const float t[2] = {float(ix) + 0.5f, float(iy) + 0.5f};
    const uint32_t i_tile = blockIdx.y * tile_w + blockIdx.x;
    const uint32_t idx0 = d_tile2idx[i_tile];
    const uint32_t num_pnt = d_tile2idx[i_tile+1] - idx0;
    // the thread outside the image does not draw, but it still loads the splats
    const bool is_inside = ix < img_w && iy < img_h;
    bool is_done = !is_inside;
    float rgb[3] = {0.f, 0.f, 0.f};
    float alpha_sum = 0.f;
    float alpha_occu = 1.f;
    // iterate front (z large) to back (z small)
    for(uint32_t i_start=0; i_start<num_pnt; i_start+=num_batch) {
        if( i_start + i_thread < num_pnt ){
            const uint32_t i_pnt = d_idx2pnt[idx0 + num_pnt - 1 - i_start - i_thread];
            batch.store(i_thread, i_pnt, pnt2pixxydepth, pnt2pixconvinv, pnt2pixaabb, pnt2oppacity);
        }
        __syncthreads();
        const uint32_t num_load = min(num_batch, num_pnt - i_start);
        for(uint32_t i=0; i<num_load && !is_done; ++i) {
            if( !batch.is_include_point(i, t) ){ continue; }
            float d[2];
            const float e = batch.weight(i, t, d) * batch.xyop[i].z;
            const float e_out = alpha_occu * e;
            const float* rgb_pnt = pnt2rgb + __float_as_uint(batch.xyop[i].w) * 3;
            rgb[0] += rgb_pnt[0] * e_out;
            rgb[1] += rgb_pnt[1] * e_out;
            rgb[2] += rgb_pnt[2] * e_out;
            alpha_occu *= 1.f - e;
            alpha_sum += e_out;
            is_done = alpha_sum > ALPHA_SUM_MAX;
        }
        // wait for the other threads before overwriting the batch. Stop if all the pixels are opaque
        if( __syncthreads_and(is_done) ){ break; }
    }
    if( is_inside ){
        float* pix = d_pix2rgb + (iy * img_w + ix) * 3;
        pix[0] += rgb[0];
        pix[1] += rgb[1];
        pix[2] += rgb[2];
    }
}

/// Gradient of the loss with respect to the 2D Gaussians, given the gradient with respect to the image
/// of `rasterize_with_tile`. The order of the depth and the pixels in the boxes are assumed to be constant.
/// The gradient is added to the output.
///
/// The splats are processed from front to back to compute the transmittance, and then from back to front
/// with the color `behind` of the splats behind: d(rgb)/d(alpha) = transmittance * (color - behind).
/// The gradient is summed up in each warp before the atomic operation, because many pixels share a splat.
/// The order of the atomic operations is not fixed, thus the rounding error differs for each run.
///
/// The shared memory should have 11 x 4 bytes for each thread.
__global__
void rasterize_with_tile_backward(
    uint32_t img_w,
    uint32_t img_h,
    const float* dw_pix2rgb,
    const float* pnt2pixxydepth,
    const float* pnt2pixconvinv,
    const float* pnt2pixaabb,
    const float* pnt2oppacity,
    const float* pnt2rgb,
    uint32_t tile_w,
    const uint32_t* d_tile2idx,
    const uint32_t* d_idx2pnt,
    float* dw_pnt2pixxy, // 2 values for each point
    float* dw_pnt2pixconvinv,
    float* dw_pnt2oppacity,
    float* dw_pnt2rgb)
{
    extern __shared__ float4 shmem[];
    const uint32_t num_batch = blockDim.x * blockDim.y;
    const SplatBatch batch(shmem, num_batch);
    //
    const uint32_t i_thread = blockDim.x * threadIdx.y + threadIdx.x;
    const uint32_t ix = blockDim.x * blockIdx.x + threadIdx.x;
    const uint32_t iy = blockDim.y * blockIdx.y + threadIdx.y;
    const float t[2] = {float(ix) + 0.5f, float(iy) + 0.5f};
    const uint32_t i_tile = blockIdx.y * tile_w + blockIdx.x;
    const uint32_t idx0 = d_tile2idx[i_tile];
    const uint32_t num_pnt = d_tile2idx[i_tile+1] - idx0;
    if( num_pnt == 0 ){ return; }
    float dw_rgb[3] = {0.f, 0.f, 0.f};
    if( ix < img_w && iy < img_h ){
        const float* p = dw_pix2rgb + (iy * img_w + ix) * 3;
        dw_rgb[0] = p[0];
        dw_rgb[1] = p[1];
        dw_rgb[2] = p[2];
    }
    // the pixel without the gradient does nothing, but it still loads the splats
    const bool is_active = dw_rgb[0] != 0.f || dw_rgb[1] != 0.f || dw_rgb[2] != 0.f;
    const auto load = [&](uint32_t i_start) {
        if( i_start + i_thread < num_pnt ){
            const uint32_t i_pnt = d_idx2pnt[idx0 + num_pnt - 1 - i_start - i_thread];
            batch.store(i_thread, i_pnt, pnt2pixxydepth, pnt2pixconvinv, pnt2pixaabb, pnt2oppacity);
        }
    };
    // ----------------------------------------
    // front to back. This should be consistent with `rasterize_with_tile`
    uint32_t num_draw = 0; // the splats [0,num_draw) are drawn
    float transfer = 1.f; // transmittance in front of the last splat
    uint32_t i_start = 0; // first splat of the batch in the shared memory
    {
        bool is_done = !is_active;
        float alpha_sum = 0.f;
        float alpha_occu = 1.f;
        while( true ) {
            load(i_start);
            __syncthreads();
            const uint32_t num_load = min(num_batch, num_pnt - i_start);
            for(uint32_t i=0; i<num_load && !is_done; ++i) {
                if( !batch.is_include_point(i, t) ){ continue; }
                float d[2];
                const float e = batch.weight(i, t, d) * batch.xyop[i].z;
                num_draw = i_start + i + 1;
                transfer = alpha_occu;
                alpha_sum += alpha_occu * e;
                alpha_occu *= 1.f - e;
                is_done = alpha_sum > ALPHA_SUM_MAX;
            }
            if( __syncthreads_and(is_done) || i_start + num_batch >= num_pnt ){ break; }
            i_start += num_batch;
        }
    }
    // ----------------------------------------
    // back to front. The shared memory already has the last batch.
    // All the threads in the warp go through this loop together, because they exchange the values
    const uint32_t lane = i_thread % 32;
    const uint32_t num_lane = min(32u, num_batch - (i_thread - lane));
    const uint32_t mask = num_lane == 32 ? 0xffffffffu : (1u << num_lane) - 1u;
    float behind[3] = {0.f, 0.f, 0.f}; // color composited from the splats behind
    while( true ) {
        for(uint32_t i=min(num_batch, num_pnt - i_start); i-->0; ) {
            const bool is_hit = i_start + i < num_draw && batch.is_include_point(i, t);
            if( !__any_sync(mask, is_hit) ){ continue; }
            const uint32_t i_pnt = __float_as_uint(batch.xyop[i].w);
            float dw[9] = {0.f}; // position(2), inverse of covariance(3), opacity(1), color(3)
            if( is_hit ){
                float d[2];
                const float w = batch.weight(i, t, d);
                const float a = w * batch.xyop[i].z;
                // Only the last splat can be opaque, because the pixel is finished there.
                // Thus, this is not the division by zero
                if( i_start + i + 1 != num_draw ){ transfer /= 1.f - a; }
                const float* rgb = pnt2rgb + i_pnt * 3;
                float dw_alpha = 0.f;
                for(int k=0;k<3;++k){
                    dw[6+k] = dw_rgb[k] * transfer * a;
                    dw_alpha += dw_rgb[k] * transfer * (rgb[k] - behind[k]);
                    behind[k] = rgb[k] * a + behind[k] * (1.f - a);
                }
                dw[5] = dw_alpha * w;
                // the gradient with respect to the log of alpha: -0.5 * d^T * convinv * d
                const float dw_log = dw_alpha * a;
                dw[0] = dw_log * (batch.convinv[i] * d[0] + batch.convinv[i + num_batch] * d[1]);
                dw[1] = dw_log * (batch.convinv[i + num_batch] * d[0] + batch.convinv[i + num_batch * 2] * d[1]);
                dw[2] = dw_log * -0.5f * d[0] * d[0];
                dw[3] = -dw_log * d[0] * d[1];
                dw[4] = dw_log * -0.5f * d[1] * d[1];
            }
            for(int k=0;k<9;++k){ dw[k] = sum_warp_to_lane0(dw[k], lane, num_lane, mask); }
            if( lane == 0 ){
                for(int k=0;k<2;++k){ atomicAdd(dw_pnt2pixxy + i_pnt * 2 + k, dw[k]); }
                for(int k=0;k<3;++k){ atomicAdd(dw_pnt2pixconvinv + i_pnt * 3 + k, dw[2+k]); }
                atomicAdd(dw_pnt2oppacity + i_pnt, dw[5]);
                for(int k=0;k<3;++k){ atomicAdd(dw_pnt2rgb + i_pnt * 3 + k, dw[6+k]); }
            }
        }
        if( i_start == 0 ){ break; }
        i_start -= num_batch;
        __syncthreads(); // wait for the other threads before overwriting the batch
        load(i_start);
        __syncthreads();
    }
}

/// Gradient with respect to the 3D Gaussians, given the gradient with respect to the output of `project`.
/// The gradient is added to the output.
///
/// Let `J` be the derivative of the pixel position, `S3` the 3D covariance, `S2 = J * S3 * J^T` and `P = S2^-1`.
/// The change of the loss is `tr(G * dP) = tr(H * dS2)`, where `H = -P * G * P`.
/// * scale: `dS2 = 2 * s_k * ds_k * (J * r_k) * (J * r_k)^T`, where `r_k` is the principal axis
/// * rotation: `dS3 = [w] * S3 - S3 * [w]`, which gives `2 * tr(S3 * J^T * H * J * [w])`
/// * position: the center moves by `J * dp`, and the row of `J` changes as
///   `dJ_i = -e * ((J_i * dp) * c + (c * dp) * J_i)`, where `c` is the last row of the transformation,
///   and `e` is the inverse of the homogeneous coordinate
__global__
void project_backward(
  uint32_t num_pnt,
  const float* pnt2xyz,
  const float* pnt2quat,
  const float* pnt2scale,
  const float* pnt2pixconvinv,
  const float* transform_world2ndc,
  const uint32_t img_w,
  const uint32_t img_h,
  const float* dw_pnt2pixxy,
  const float* dw_pnt2pixconvinv,
  float* dw_pnt2xyz,
  float* dw_pnt2scale,
  float* dw_pnt2rot)
{
    const uint32_t i_pnt = blockDim.x * blockIdx.x + threadIdx.x;
    if( i_pnt >= num_pnt ){ return; }
    const float* dw_xy = dw_pnt2pixxy + i_pnt * 2;
    const float* dw_p = dw_pnt2pixconvinv + i_pnt * 3;
    // the projection of the point that is not drawn may be infinite
    if( dw_xy[0] == 0.f && dw_xy[1] == 0.f && dw_p[0] == 0.f && dw_p[1] == 0.f && dw_p[2] == 0.f ){ return; }
    //
    const float* xyz = pnt2xyz + i_pnt * 3;
    const float* scale = pnt2scale + i_pnt * 3;
    const cuda::std::array<float,9> world2ndc = mat4_col_major::jacobian_transform(transform_world2ndc, xyz);
    const cuda::std::array<float,6> ndc2pix = mat2x3_col_major::transform_ndc2pix(img_w, img_h);
    // the translation does not contribute to the derivative
    const cuda::std::array<float,6> dndc2pix = {ndc2pix[0], ndc2pix[1], ndc2pix[2], ndc2pix[3], 0.f, 0.f};
    const cuda::std::array<float,6> jac = mat2x3_col_major::mult_mat3_col_major(dndc2pix.data(), world2ndc.data());
    const cuda::std::array<float,9> rot = quaternion::to_mat3_col_major(pnt2quat + i_pnt * 4);
    // H = -P * G * P
    float h[2][2];
    {
        const float* q = pnt2pixconvinv + i_pnt * 3;
        const float p[2][2] = {{q[0], q[1]}, {q[1], q[2]}};
        const float g[2][2] = {{dw_p[0], 0.5f * dw_p[1]}, {0.5f * dw_p[1], dw_p[2]}};
        float gp[2][2];
        for(int i=0;i<2;++i){ for(int j=0;j<2;++j){ gp[i][j] = g[i][0] * p[0][j] + g[i][1] * p[1][j]; } }
        for(int i=0;i<2;++i){ for(int j=0;j<2;++j){ h[i][j] = -p[i][0] * gp[0][j] - p[i][1] * gp[1][j]; } }
    }
    // l = S3 * J^T * H
    float l[3][2] = {{0.f}};
    for(int k=0;k<3;++k){
        const float* r = rot.data() + k * 3;
        const cuda::std::array<float,2> jr = mat2x3_col_major::mult_vec3(jac.data(), r);
        const float hjr[2] = {h[0][0] * jr[0] + h[0][1] * jr[1], h[1][0] * jr[0] + h[1][1] * jr[1]};
        dw_pnt2scale[i_pnt * 3 + k] += 2.f * scale[k] * (jr[0] * hjr[0] + jr[1] * hjr[1]);
        for(int i=0;i<3;++i){
            l[i][0] += scale[k] * scale[k] * r[i] * hjr[0];
            l[i][1] += scale[k] * scale[k] * r[i] * hjr[1];
        }
    }
    // a = S3 * J^T * H * J
    float a[3][3];
    for(int i=0;i<3;++i){ for(int j=0;j<3;++j){ a[i][j] = l[i][0] * jac[j*2] + l[i][1] * jac[j*2+1]; } }
    dw_pnt2rot[i_pnt * 3 + 0] += 2.f * (a[1][2] - a[2][1]);
    dw_pnt2rot[i_pnt * 3 + 1] += 2.f * (a[2][0] - a[0][2]);
    dw_pnt2rot[i_pnt * 3 + 2] += 2.f * (a[0][1] - a[1][0]);
    // position
    const float c[3] = {transform_world2ndc[3], transform_world2ndc[7], transform_world2ndc[11]};
    const float e = 1.f / (c[0] * xyz[0] + c[1] * xyz[1] + c[2] * xyz[2] + transform_world2ndc[15]);
    const float cl[2] = {
        c[0] * l[0][0] + c[1] * l[1][0] + c[2] * l[2][0],
        c[0] * l[0][1] + c[1] * l[1][1] + c[2] * l[2][1]};
    const float tr = a[0][0] + a[1][1] + a[2][2];
    for(int i=0;i<3;++i){
        dw_pnt2xyz[i_pnt * 3 + i] +=
            jac[i*2] * (dw_xy[0] - 2.f * e * cl[0])
            + jac[i*2+1] * (dw_xy[1] - 2.f * e * cl[1])
            - 2.f * e * tr * c[i];
    }
}

__global__
void count_splat_in_tile(
  uint32_t num_pnt,
  const float* pnt2pixaabb,
  uint32_t* tile2ind,
  uint32_t* pnt2ind,
  uint32_t tile_w,
  uint32_t tile_h,
  uint32_t tile_size)
{
    int i_pnt = blockDim.x * blockIdx.x + threadIdx.x;
    if( i_pnt >= num_pnt ){ return; }
    //
    const float* aabb = pnt2pixaabb + i_pnt * 4;
    const cuda::std::array<float,4> aabb0 {aabb[0], aabb[1], aabb[2], aabb[3]};
    //
    tile_acceleration::count_splat_in_tile(
        i_pnt, aabb0,
        tile2ind, pnt2ind,
        tile_w, tile_h, tile_size);
}

/// `ord2pnt`: the points sorted by the depth, `ord2idx`: where to write for each of the sorted points
__global__
void fill_index_info(
  uint32_t num_pnt,
  const float* pnt2pixaabb,
  const uint32_t* ord2pnt,
  const uint32_t* ord2idx,
  uint32_t* idx2tile,
  uint32_t* idx2pnt,
  uint32_t tile_w,
  uint32_t tile_h,
  uint32_t tile_size)
{
    const uint32_t i_ord = blockDim.x * blockIdx.x + threadIdx.x;
    if( i_ord >= num_pnt ){ return; }
    //
    const uint32_t i_pnt = ord2pnt[i_ord];
    const float* aabb = pnt2pixaabb + i_pnt * 4;
    const cuda::std::array<float,4> aabb0 {aabb[0], aabb[1], aabb[2], aabb[3]};
    tile_acceleration::fill_index_info(
        i_pnt, aabb0, ord2idx[i_ord],
        idx2tile, idx2pnt,
        tile_w, tile_h, tile_size);
}

}
