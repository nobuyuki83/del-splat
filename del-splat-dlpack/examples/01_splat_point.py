import torch
#
import del_splat_dlpack.Points.torch
import del_splat_dlpack.SplatCircle.torch
import del_splat_dlpack.SplatPoint.torch


class PointsWithColor:

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print("device = ", self.device)
        self.pnt2xyz, self.pnt2rgb = del_splat_dlpack.Points.torch.load_ply("../../asset/juice_box.ply")
        self.pnt2xyz, self.pnt2rgb = self.pnt2xyz.to(self.device), self.pnt2rgb.to(self.device)
        self.aabb = torch.cat([self.pnt2xyz.min(dim=0).values, self.pnt2xyz.max(dim=0).values])
        center = (self.aabb[0:3] + self.aabb[3:6])*0.5
        self.pnt2xyz[:,:] -= center
        self.aabb[0:3] -= center
        self.aabb[3:6] -= center


    def rasterize(self, win_shape, mat_mvp) -> torch.Tensor:
        win_w, win_h = win_shape
        transform_world2ndc = torch.from_numpy(mat_mvp).to(self.device)

        pnt2pixxyndcz, pnt2pixrad = del_splat_dlpack.SplatCircle.torch.from_project_spheres(
            self.pnt2xyz,
            0.0015,
            transform_world2ndc,
            (win_w,win_h))

        self.pix2color_float = torch.zeros((win_h, win_h, 4), dtype=torch.float32, device=pnt2pixxyndcz.device)
        del_splat_dlpack.SplatPoint.torch.rasterize_pix_zbuffer(
            pnt2pixxyndcz,
            self.pnt2rgb,
            self.pix2color_float)

        self.pix2rgb_u8 = (self.pix2color_float.clamp(0, 1) * 255.0).to(torch.uint8).contiguous()

        return self.pix2rgb_u8


if __name__ == "__main__":
    point_with_color = PointsWithColor()
    #import demo_viewer
    #demo_viewer.main(point_with_color)

    import demo_viewer_cuda_interop
    demo_viewer_cuda_interop.main(rasterizer=point_with_color)
