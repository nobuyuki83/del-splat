// return false if the point is outside the view volume or the image
__device__
bool pixel_and_unitdepth(
    const float* pixxyndcz,
    uint32_t width,
    uint32_t height,
    uint32_t& i_pix,
    float& unitdepth)
{
    const float x = pixxyndcz[0];
    const float y = pixxyndcz[1];
    const float ndcz = pixxyndcz[2];
    if (!(ndcz > -1.f && ndcz < 1.f)) { return false; }
    // compare as float before the cast: casting a negative float to an integer gives 0
    if (!(x >= 0.f && x < float(width))) { return false; }
    if (!(y >= 0.f && y < float(height))) { return false; }
    i_pix = static_cast<uint32_t>(y) * width + static_cast<uint32_t>(x);
    unitdepth = 1.f - (ndcz + 1.f) * 0.5f; // large z -> small depth -> near to the viewer
    return true;
}

// 1st pass: compute the nearest depth for each pixel.
// The depth is non-negative, so the order of floats is the same as the order of their bits.
extern "C" __global__
void rasterize_zbuffer_depth(
    uint32_t num_pnt,
    const float* pnt2pixxyndcz,
    const float* pnt2rgb,
    float* pix2unitdepth,
    float* pix2color,
    uint32_t width,
    uint32_t height,
    uint32_t num_channel)
{
    const uint32_t i_pnt = blockIdx.x * blockDim.x + threadIdx.x;
    if (i_pnt >= num_pnt) return;
    uint32_t i_pix;
    float unitdepth;
    if (!pixel_and_unitdepth(pnt2pixxyndcz + i_pnt * 3, width, height, i_pix, unitdepth)) { return; }
    atomicMin(reinterpret_cast<unsigned int*>(&pix2unitdepth[i_pix]), __float_as_uint(unitdepth));
}

// 2nd pass: only the point that has the nearest depth writes its color.
// Writing color in the 1st pass is a race, because depth and color cannot be updated together.
extern "C" __global__
void rasterize_zbuffer_color(
    uint32_t num_pnt,
    const float* pnt2pixxyndcz,
    const float* pnt2rgb,
    const float* pix2unitdepth,
    float* pix2color,
    uint32_t width,
    uint32_t height,
    uint32_t num_channel)
{
    const uint32_t i_pnt = blockIdx.x * blockDim.x + threadIdx.x;
    if (i_pnt >= num_pnt) return;
    uint32_t i_pix;
    float unitdepth;
    if (!pixel_and_unitdepth(pnt2pixxyndcz + i_pnt * 3, width, height, i_pix, unitdepth)) { return; }
    if (__float_as_uint(unitdepth) != __float_as_uint(pix2unitdepth[i_pix])) { return; }
    const float* rgb = pnt2rgb + i_pnt * 3;
    pix2color[i_pix * num_channel + 0] = rgb[0];
    pix2color[i_pix * num_channel + 1] = rgb[1];
    pix2color[i_pix * num_channel + 2] = rgb[2];
    if (num_channel == 4) {
        pix2color[i_pix * num_channel + 3] = 1.f;
    }
}
