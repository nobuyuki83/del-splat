#include "del_geo/mat2_sym.h"
#include "del_geo/mat4_col_major.h"
#include "del_geo/mat2x3_col_major.h"
#include "del_geo/quaternion.h"
#include "del_geo/aabb2.h"
#include "tile_acceleration.h"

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
    float4* s_xyop = shmem; // pixel position, opacity, and index of the point
    float4* s_aabb = shmem + num_batch;
    float* s_convinv = (float*)(shmem + num_batch * 2); // [xx.., xy.., yy..]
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
            const float* pixxy = pnt2pixxydepth + i_pnt * 3;
            const float* aabb = pnt2pixaabb + i_pnt * 4;
            const float* convinv = pnt2pixconvinv + i_pnt * 3;
            s_xyop[i_thread] = make_float4(pixxy[0], pixxy[1], pnt2oppacity[i_pnt], __uint_as_float(i_pnt));
            s_aabb[i_thread] = make_float4(aabb[0], aabb[1], aabb[2], aabb[3]);
            s_convinv[i_thread] = convinv[0];
            s_convinv[i_thread + num_batch] = convinv[1];
            s_convinv[i_thread + num_batch * 2] = convinv[2];
        }
        __syncthreads();
        const uint32_t num_load = min(num_batch, num_pnt - i_start);
        for(uint32_t i=0; i<num_load && !is_done; ++i) {
            const float4 b = s_aabb[i];
            const float aabb[4] = {b.x, b.y, b.z, b.w};
            if( !aabb2::is_inlcude_point(aabb, t) ){ continue; }
            const float4 xyop = s_xyop[i];
            const float convinv[3] = {s_convinv[i], s_convinv[i + num_batch], s_convinv[i + num_batch * 2]};
            const float t0[2] = {t[0] - xyop.x, t[1] - xyop.y};
            const float e = expf(-0.5f * mat2_sym::mult_vec_from_both_sides(convinv, t0, t0)) * xyop.z;
            const float e_out = alpha_occu * e;
            const float* rgb_pnt = pnt2rgb + __float_as_uint(xyop.w) * 3;
            rgb[0] += rgb_pnt[0] * e_out;
            rgb[1] += rgb_pnt[1] * e_out;
            rgb[2] += rgb_pnt[2] * e_out;
            alpha_occu *= 1.f - e;
            alpha_sum += e_out;
            is_done = alpha_sum > 0.999f;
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
