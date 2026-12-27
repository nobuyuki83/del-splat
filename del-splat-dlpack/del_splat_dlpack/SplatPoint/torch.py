import torch
from .. import util_torch

def rasterize_pix(
    pnt2pixxyndcz: torch.Tensor,
    pnt2rgb: torch.Tensor,
    pix2color: torch.Tensor):
    #
    device = pnt2pixxyndcz.device
    num_pnt = pnt2pixxyndcz.shape[0]
    #
    assert pnt2rgb.shape == (num_pnt,3)
    assert pnt2rgb.device == device
    assert pnt2rgb.dtype == torch.float32
    assert len(pix2color.shape) == 3
    assert pix2color.shape[2] == 3 or pix2color.shape[2] == 4
    assert pix2color.device == device
    assert pix2color.dtype == torch.float32
    #
    stream_ptr = 0
    if device.type == "cuda":
        torch.cuda.set_device(device)
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
    #
    from .. import SplatPoint

    SplatPoint.rasterize_pix(
        util_torch.to_dlpack_safe(pnt2pixxyndcz,stream_ptr),
        util_torch.to_dlpack_safe(pnt2rgb,stream_ptr),
        util_torch.to_dlpack_safe(pix2color,stream_ptr),
        stream_ptr)


def rasterize_pix_zbuffer(
        pnt2pixxyndcz,
        pnt2rgb,
        pix2color):
    #
    device = pnt2pixxyndcz.device
    num_pnt = pnt2pixxyndcz.shape[0]
    #
    assert pnt2rgb.shape == (num_pnt,3)
    assert pnt2rgb.device == device
    assert pnt2rgb.dtype == torch.float32
    assert len(pix2color.shape) == 3
    assert pix2color.shape[2] == 3 or pix2color.shape[2] == 4
    assert pix2color.device == device
    assert pix2color.dtype == torch.float32
    #
    pix2unitdepth = torch.empty((pix2color.shape[0], pix2color.shape[1]), device=device, dtype=torch.float32) # zbuffer
    #
    pix2color.fill_(0.0)
    pix2unitdepth.fill_(torch.finfo(torch.float32).max)
    #
    stream_ptr = 0
    if device.type == "cuda":
        torch.cuda.set_device(device)
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
    #
    from .. import SplatPoint

    SplatPoint.rasterize_pix_zbuffer(
        util_torch.to_dlpack_safe(pnt2pixxyndcz,stream_ptr),
        util_torch.to_dlpack_safe(pnt2rgb,stream_ptr),
        util_torch.to_dlpack_safe(pix2color,stream_ptr),
        util_torch.to_dlpack_safe(pix2unitdepth,stream_ptr),
        stream_ptr)