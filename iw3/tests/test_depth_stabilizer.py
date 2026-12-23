import unittest

import torch

from iw3.depth_model_factory import create_depth_model
from iw3.depth_scaler import EMAMinMaxScaler
from iw3.depth_stabilizer import DepthStabilizer, update_depth_stabilizer
from iw3.desktop.utils import create_parser

DT = 1 / 60


def picture(seed):
    g = torch.Generator().manual_seed(seed)
    small = torch.rand(1, 3, 9, 16, generator=g) * 0.6 + 0.4 * torch.rand(1, 3, 1, 1, generator=g)
    return torch.nn.functional.interpolate(small, (270, 480), mode="nearest")[0].clamp(0, 1)


def wall(near=0.0):
    """A sloped wall (raw depth 20..40). near > 0: a person at that raw depth covers a third of it."""
    depth = torch.linspace(20, 40, 140).reshape(1, 1, 140).repeat(1, 98, 1)
    if near:
        depth[:, 30:, 90:130] = near
    return depth


class DepthStabilizerTest(unittest.TestCase):
    device = "cpu"

    def make(self, mode="minmax"):
        self.now = 0.0
        return DepthStabilizer(mode=mode, clock=lambda: self.now)

    def step(self, scaler, depth, rgb=None, dt=DT):
        self.now += dt
        if rgb is not None:
            scaler.observe(rgb.to(self.device))
        return scaler(depth.to(self.device)).cpu()

    def test_first_frame_equals_plain_scaler(self):
        for mode in ("minmax", "max"):
            out = self.step(self.make(mode), wall(90))
            torch.testing.assert_close(out, EMAMinMaxScaler(mode=mode)(wall(90)))

    def test_wall_stays_when_someone_walks_in(self):
        scaler, plain = self.make(), EMAMinMaxScaler(decay=0.9)
        for _ in range(5):
            before = self.step(scaler, wall(), picture(0))
            plain_before = plain(wall())
        for _ in range(6):  # 0.1 s
            after = self.step(scaler, wall(100), picture(0))
            plain_after = plain(wall(100))
        bg = (slice(None), slice(0, 30))
        self.assertLess((after[bg] - before[bg]).abs().mean().item(), 0.1)
        self.assertGreater((plain_after[bg] - plain_before[bg]).abs().mean().item(), 0.17)

    def test_model_rescaling_the_same_picture_is_cancelled(self):
        scaler = self.make()
        before = self.step(scaler, wall(60), picture(0))
        after = self.step(scaler, wall(60) * 1.7 + 12, picture(0))
        torch.testing.assert_close(after, before, atol=0.01, rtol=0)

    def test_near_object_is_not_flattened(self):
        scaler = self.make()
        self.step(scaler, wall(), picture(0))
        depth = wall(100)
        depth[:, 60:, 90:130] = 140  # part of the person is nearer still
        out = self.step(scaler, depth, picture(0))
        self.assertGreater((out[0, 80, 100] - out[0, 45, 100]).item(), 0.03)
        self.assertLessEqual(out.max().item(), 1.0)
        self.assertGreaterEqual(out.min().item(), 0.0)

    def test_settles_to_the_full_range(self):
        scaler = self.make()
        self.step(scaler, wall(), picture(0))
        for _ in range(240):  # 4 s
            out = self.step(scaler, wall(100), picture(0))
        torch.testing.assert_close(out, EMAMinMaxScaler()(wall(100)), atol=0.01, rtol=0)

    def test_speed_does_not_depend_on_the_frame_rate(self):
        outs = []
        for fps in (30, 60):
            scaler = self.make()
            self.step(scaler, wall(), picture(0), dt=1 / fps)
            for _ in range(fps // 2):
                out = self.step(scaler, wall(100), picture(0), dt=1 / fps)
            outs.append(out)
        torch.testing.assert_close(outs[0], outs[1], atol=0.02, rtol=0)

    def test_scene_cut_starts_over(self):
        scaler = self.make()
        for _ in range(3):
            self.step(scaler, wall(), picture(0))
        other = wall(100).flip(2)
        out = self.step(scaler, other, picture(7))
        torch.testing.assert_close(out, EMAMinMaxScaler()(other))

    def test_flat_depth_and_shape_change(self):
        scaler = self.make()
        for depth in (wall(), torch.full((1, 98, 140), 5.0), wall(100), torch.rand(1, 70, 98), torch.zeros(1, 70, 98)):
            out = self.step(scaler, depth, picture(0))
            self.assertEqual(out.shape, depth.shape)
            self.assertTrue(torch.isfinite(out).all())
            self.assertTrue(0 <= out.min().item() and out.max().item() <= 1)

    def test_reset_keeps_the_scaler_interface(self):
        scaler = self.make()
        self.step(scaler, wall())
        scaler.reset(decay=0.9, buffer_size=1)
        self.assertEqual(scaler.buffer_size, 1)
        torch.testing.assert_close(self.step(scaler, wall(100)), EMAMinMaxScaler()(wall(100)))


class SwitchTest(unittest.TestCase):
    def test_off_unless_asked_for(self):
        self.assertFalse(create_parser().parse_args([]).stable_depth)
        self.assertTrue(create_parser().parse_args(["--stable-depth"]).stable_depth)

    def test_switch_while_running(self):
        model = create_depth_model("Any_V2_S")
        model.enable_ema(0.9, buffer_size=1)
        plain = model.scaler
        update_depth_stabilizer(model, False, picture(0), 0.9)
        self.assertIs(model.scaler, plain)

        update_depth_stabilizer(model, True, picture(0), 0.9)
        stabilizer = model.scaler
        self.assertIsInstance(stabilizer, DepthStabilizer)
        model.minmax_normalize_chw(wall())
        update_depth_stabilizer(model, True, picture(0), 0.9)
        self.assertIs(model.scaler, stabilizer)  # keeps its state between frames

        update_depth_stabilizer(model, False, picture(0), 0.75)
        self.assertNotIsInstance(model.scaler, DepthStabilizer)
        self.assertEqual(model.get_ema_state(), (0.75, 1))

    def test_keeps_the_scaling_mode_of_the_model(self):
        for model_type, mode in (("Any_V3_Mono", "max"), ("Any_V3_Mono_01", "minmax"), ("Any_V2_S", "minmax")):
            model = create_depth_model(model_type)
            update_depth_stabilizer(model, True, picture(0), 0.9)
            self.assertEqual(model.scaler.mode, mode)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class DepthStabilizerCudaTest(DepthStabilizerTest):
    device = "cuda"

    def test_does_not_synchronize(self):
        scaler = self.make()
        rgb, depth = picture(0).cuda(), wall(100).cuda()
        prev = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            for _ in range(3):
                self.now += DT
                scaler.observe(rgb)
                scaler(depth)
        finally:
            torch.cuda.set_sync_debug_mode(prev)


if __name__ == "__main__":
    unittest.main()
