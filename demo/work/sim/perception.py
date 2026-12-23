"""Camera perception: RGB, depth and instance masks from the simulated top camera,
deprojected to 3-D points in the world frame.

In simulation the instance mask comes from MuJoCo's segmentation render. On a real
robot the same interface would be filled by an open-vocabulary detector plus
Segment Anything; nothing downstream depends on which one supplied the mask.
"""
import _gl  # noqa: F401
import mujoco
import numpy as np


class TopCamera:
    def __init__(self, model, width=320, height=240, cam="top", depth_noise_m=0.0, rng=None):
        self.m, self.cam = model, model.camera(cam).id
        self.w, self.h = width, height
        # no multisampling for the measuring camera: on some NVIDIA drivers multisampled
        # segmentation images are wrong and objects measure too wide (found on the PC)
        model.vis.quality.offsamples = 0
        self.r = mujoco.Renderer(model, height, width)
        self.noise = depth_noise_m
        self.rng = rng or np.random.default_rng(0)
        fovy = np.deg2rad(model.cam_fovy[self.cam])
        self.f = 0.5 * height / np.tan(fovy / 2)

    def capture(self, data):
        self.r.update_scene(data, self.cam)
        rgb = self.r.render().copy()
        self.r.enable_depth_rendering()
        depth = self.r.render().copy()
        self.r.disable_depth_rendering()
        self.r.enable_segmentation_rendering()
        seg = self.r.render()[..., 0].copy()     # geom id per pixel (-1 background)
        self.r.disable_segmentation_rendering()
        if self.noise > 0:
            depth = depth + self.rng.normal(0, self.noise, depth.shape)
        return rgb, depth, seg

    def deproject(self, data, depth, mask):
        v, u = np.nonzero(mask)
        z = depth[v, u]
        x_c = (u - self.w / 2 + 0.5) * z / self.f
        y_c = -(v - self.h / 2 + 0.5) * z / self.f
        pts_c = np.stack([x_c, y_c, -z], axis=1)       # MuJoCo camera looks along -z
        R = data.cam_xmat[self.cam].reshape(3, 3)
        return pts_c @ R.T + data.cam_xpos[self.cam]
