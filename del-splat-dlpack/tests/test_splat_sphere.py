from pathlib import Path
#
import torch
import numpy as np
from PIL import Image
#
import del_splat_dlpack.Points.torch
import del_splat_dlpack.SplatCircle.torch
import del_splat_dlpack.SplatPoint.torch

def save_tensor_image(t, path):
    # t: (H, W, C), float32, 0-1
    t = t.detach().cpu().clamp(0, 1)            # 念のため clamp
    t = (t * 255).byte()                        # uint8 に変換
    img = Image.fromarray(t.numpy())
    img.save(path)


def test():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device=", device)

    file_path = Path(__file__).resolve().parent.parent.parent / "asset" / "juice_box.ply"
    pnt2xyz, pnt2rgb = del_splat_dlpack.Points.torch.load_ply(str(file_path))
    pnt2xyz, pnt2rgb = pnt2xyz.to(device), pnt2rgb.to(device)

    img_shape = (600, 600)
    mat_mvp = np.diag([4.0, 4.0, 0.1, 1.0]).astype(np.float32)
    transform_world2ndc = torch.from_numpy(mat_mvp).to(device)

    pnt2pixxyndcz, pnt2pixrad = del_splat_dlpack.SplatCircle.torch.from_project_spheres(
        pnt2xyz,
        0.0015,
        transform_world2ndc,
        img_shape)

    pix2color = torch.zeros((img_shape[1], img_shape[0], 4), device=device, dtype=torch.float32)
    del_splat_dlpack.SplatPoint.torch.rasterize_pix_zbuffer(
        pnt2pixxyndcz,
        pnt2rgb,
        pix2color)
    save_tensor_image(pix2color, "../target/dlpack_juice_box_pix_gpu_zbuffer_rgba.png")

    pix2color = torch.zeros((img_shape[1], img_shape[0], 3), device=device, dtype=torch.float32)
    del_splat_dlpack.SplatPoint.torch.rasterize_pix_zbuffer(
        pnt2pixxyndcz,
        pnt2rgb,
        pix2color)
    save_tensor_image(pix2color, "../target/dlpack_juice_box_pix_gpu_zbuffer_rgb.png")