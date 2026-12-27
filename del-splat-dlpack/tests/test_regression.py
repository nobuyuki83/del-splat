"""compare the Python API against independent reference computations"""
from pathlib import Path

import numpy as np
import pytest
import torch

import del_splat_dlpack.Points.torch
import del_splat_dlpack.SplatCircle.torch
import del_splat_dlpack.SplatPoint.torch

WIDTH, HEIGHT = 37, 23

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device"),
    ),
]


def random_points(num_pnt, seed=0):
    """many points for each pixel, all the depths are different, some are outside of the view"""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-10, WIDTH + 10, num_pnt)
    y = rng.uniform(-10, HEIGHT + 10, num_pnt)
    z = rng.permutation(num_pnt) / num_pnt * 2.4 - 1.2
    pnt2pixxyndcz = np.stack([x, y, z], axis=1).astype(np.float32)
    pnt2rgb = rng.uniform(0.1, 1.0, (num_pnt, 3)).astype(np.float32)
    return pnt2pixxyndcz, pnt2rgb


def render_reference(pnt2pixxyndcz, pnt2rgb, num_channel):
    img = np.zeros((HEIGHT, WIDTH, num_channel), dtype=np.float32)
    for i in np.argsort(pnt2pixxyndcz[:, 2]):  # large z is near to the viewer
        x, y, z = pnt2pixxyndcz[i]
        if -1 < z < 1 and 0 <= x < WIDTH and 0 <= y < HEIGHT:
            img[int(y), int(x), :3] = pnt2rgb[i]
            img[int(y), int(x), 3:] = 1.0
    return img


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("num_channel", [3, 4])
def test_rasterize_pix_zbuffer(device, num_channel):
    pnt2pixxyndcz, pnt2rgb = random_points(100_000)
    expected = render_reference(pnt2pixxyndcz, pnt2rgb, num_channel)
    for _ in range(5):  # repeat to detect race conditions
        pix2color = torch.zeros((HEIGHT, WIDTH, num_channel), device=device)
        del_splat_dlpack.SplatPoint.torch.rasterize_pix_zbuffer(
            torch.from_numpy(pnt2pixxyndcz).to(device),
            torch.from_numpy(pnt2rgb).to(device),
            pix2color,
        )
        np.testing.assert_array_equal(pix2color.cpu().numpy(), expected)


def test_rasterize_pix():
    pnt2pixxyndcz, pnt2rgb = random_points(5_000)
    pix2color = torch.zeros((HEIGHT, WIDTH, 3))
    del_splat_dlpack.SplatPoint.torch.rasterize_pix(
        torch.from_numpy(pnt2pixxyndcz), torch.from_numpy(pnt2rgb), pix2color
    )
    np.testing.assert_array_equal(
        pix2color.numpy(), render_reference(pnt2pixxyndcz, pnt2rgb, 3)
    )


@pytest.mark.parametrize("device", DEVICES)
def test_project_spheres(device):
    radius = 0.01
    # perspective projection of a camera at z=2 (row major)
    world2ndc = np.array(
        [[1.5, 0, 0, 0], [0, 2.0, 0, 0], [0, 0, 1.1, -1.0], [0, 0, -1, 2]],
        dtype=np.float32,
    )
    xyz = np.random.default_rng(0).uniform(-0.5, 0.5, (1000, 3)).astype(np.float32)

    def project(p):
        q = np.concatenate([p, np.ones((len(p), 1))], axis=1) @ world2ndc.T.astype(np.float64)
        return q[:, :3] / q[:, 3:]

    ndc = project(xyz.astype(np.float64))
    expected_pos = np.stack(
        [(ndc[:, 0] + 1) * 0.5 * WIDTH, (1 - ndc[:, 1]) * 0.5 * HEIGHT, ndc[:, 2]], axis=1
    )
    # radius from the inverse of the finite-difference jacobian
    eps = 1e-5
    jac = np.stack(
        [(project(xyz + e) - project(xyz - e)) / (2 * eps) for e in np.eye(3) * eps], axis=2
    )
    inv = np.linalg.inv(jac)
    size = 0.5 * radius * np.array([WIDTH, HEIGHT])
    expected_rad = (size / np.linalg.norm(inv[:, :, :2], axis=1)).mean(axis=1)

    pos, rad = del_splat_dlpack.SplatCircle.torch.from_project_spheres(
        torch.from_numpy(xyz).to(device),
        radius,
        torch.from_numpy(world2ndc).to(device),
        (WIDTH, HEIGHT),
    )
    np.testing.assert_allclose(pos.cpu().numpy(), expected_pos, atol=1e-4)
    np.testing.assert_allclose(rad.cpu().numpy(), expected_rad, rtol=1e-3)


def test_load_ply():
    path = Path(__file__).resolve().parents[2] / "asset" / "juice_box.ply"
    xyz, rgb = del_splat_dlpack.Points.torch.load_ply(str(path))
    assert xyz.shape == rgb.shape
    assert xyz.shape[0] > 0 and xyz.shape[1] == 3
    assert torch.isfinite(xyz).all()
    assert rgb.min() >= 0 and rgb.max() <= 1
