

def project(
    pnt2xyz,
    radius: float,
    transform_world2ndc,
    img_shape,
    pnt2pixxyndcz,
    pnt2pixrad,
    stream_ptr=0):
    #
    from ..del_splat_dlpack import splat_circle_project

    return splat_circle_project(pnt2xyz, radius, transform_world2ndc, img_shape, pnt2pixxyndcz, pnt2pixrad, stream_ptr)