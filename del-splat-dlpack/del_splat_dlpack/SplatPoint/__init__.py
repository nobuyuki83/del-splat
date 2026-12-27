def rasterize(
    pnt2pixxyndcz,
    pnt2rgb,
    pix2rgb,
    stream_ptr=0):
    #
    from ..del_splat_dlpack import splat_point_rasterize

    splat_point_rasterize(pnt2pixxyndcz, pnt2rgb, pix2rgb, stream_ptr)


def rasterize_zbuffer(
    pnt2pixxyndcz,
    pnt2rgb,
    pix2color,
    pix2unitdepth,
    stream_ptr=0):
    #
    from ..del_splat_dlpack import splat_point_rasterize_zbuffer

    splat_point_rasterize_zbuffer(pnt2pixxyndcz, pnt2rgb, pix2color, pix2unitdepth, stream_ptr)