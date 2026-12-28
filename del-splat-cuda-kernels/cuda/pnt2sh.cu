// view-dependent color using the spherical harmonics (SH)
// this should be consistent with "del-splat-cpu/src/pnt2sh.rs"
extern "C" __global__
void to_rgb(
  uint32_t num_pnt,
  const float* pnt2xyz,
  const float* pnt2rgbdc,
  const float* pnt2sh, // [R1,..,R15, G1,..,G15, B1,..,B15] for each point
  uint32_t degree,
  float cam_x,
  float cam_y,
  float cam_z,
  const float* pnt2pixaabb, // compute only the points whose box overlaps with the image. This can be null
  float img_w,
  float img_h,
  float* pnt2rgb)
{
    const uint32_t i_pnt = blockDim.x * blockIdx.x + threadIdx.x;
    if( i_pnt >= num_pnt ){ return; }
    if( pnt2pixaabb ){
        const float* b = pnt2pixaabb + i_pnt * 4;
        const bool is_visible = b[0] <= b[2] && b[2] >= 0.f && b[3] >= 0.f && b[0] <= img_w && b[1] <= img_h;
        if( !is_visible ){ return; }
    }
    // direction from the camera to the point
    float x = pnt2xyz[i_pnt*3+0] - cam_x;
    float y = pnt2xyz[i_pnt*3+1] - cam_y;
    float z = pnt2xyz[i_pnt*3+2] - cam_z;
    const float leninv = 1.f / sqrtf(x*x + y*y + z*z);
    x *= leninv;
    y *= leninv;
    z *= leninv;
    // orthonormal real SH basis of the degree 1, 2 and 3
    const float basis[15] = {
        -0.48860251f * y,
         0.48860251f * z,
        -0.48860251f * x,
        //
         1.09254843f * x * y,
        -1.09254843f * y * z,
         0.31539157f * (2.f*z*z - x*x - y*y),
        -1.09254843f * x * z,
         0.54627422f * (x*x - y*y),
        //
        -0.59004359f * y * (3.f*x*x - y*y),
         2.89061144f * x * y * z,
        -0.45704580f * y * (4.f*z*z - x*x - y*y),
         0.37317633f * z * (2.f*z*z - 3.f*x*x - 3.f*y*y),
        -0.45704580f * x * (4.f*z*z - x*x - y*y),
         1.44530572f * z * (x*x - y*y),
        -0.59004359f * x * (x*x - 3.f*y*y)
    };
    const uint32_t num_coeff = (degree + 1) * (degree + 1) - 1;
    for(uint32_t i_rgb=0;i_rgb<3;++i_rgb){
        const float* coeff = pnt2sh + (i_pnt * 3 + i_rgb) * 15;
        float v = pnt2rgbdc[i_pnt*3+i_rgb];
        for(uint32_t i=0;i<num_coeff;++i){ v += coeff[i] * basis[i]; }
        pnt2rgb[i_pnt*3+i_rgb] = fmaxf(v, 0.f);
    }
}
