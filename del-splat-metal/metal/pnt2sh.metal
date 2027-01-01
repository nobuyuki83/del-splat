#include <metal_stdlib>
using namespace metal;

struct ShParam {
    packed_float3 cam_pos;
    packed_float2 img_shape; // negative to compute all the points
};

/// View-dependent color using the spherical harmonics (SH).
/// This should be consistent with "del-splat-cpu/src/pnt2sh.rs"
kernel void to_rgb(
    device const packed_float3* pnt2xyz [[buffer(0)]],
    device const packed_float3* pnt2rgbdc [[buffer(1)]],
    device const float* pnt2sh [[buffer(2)]], // [R1,..,R15, G1,..,G15, B1,..,B15] for each point
    constant uint& degree [[buffer(3)]],
    constant ShParam& param [[buffer(4)]],
    device const packed_float4* pnt2pixaabb [[buffer(5)]], // not used if `img_shape` is negative
    device packed_float3* pnt2rgb [[buffer(6)]],
    uint i_pnt [[thread_position_in_grid]])
{
    const float2 img_shape = param.img_shape;
    if( img_shape.x >= 0.f ){
        const float4 b = pnt2pixaabb[i_pnt];
        const bool is_visible = b.x <= b.z && all(b.zw >= 0.f) && all(b.xy <= img_shape);
        if( !is_visible ){ return; }
    }
    // direction from the camera to the point
    const float3 dir = normalize(float3(pnt2xyz[i_pnt]) - float3(param.cam_pos));
    const float x = dir.x, y = dir.y, z = dir.z;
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
    const uint num_coeff = (degree + 1) * (degree + 1) - 1;
    float3 rgb = pnt2rgbdc[i_pnt];
    for(uint i_rgb=0;i_rgb<3;++i_rgb){
        device const float* coeff = pnt2sh + (i_pnt * 3 + i_rgb) * 15;
        for(uint i=0;i<num_coeff;++i){ rgb[i_rgb] += coeff[i] * basis[i]; }
    }
    pnt2rgb[i_pnt] = max(rgb, 0.f);
}
