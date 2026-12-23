import unittest

import torch

from iw3.base_depth_model import HUB_MODEL_DIR, BaseDepthModel
from iw3.depth_model_factory import create_depth_model
from iw3.depth_models import depth_anything_v3_model as da3
from nunif.utils.ui import HiddenPrints, TorchHubDir

ANY_VIEW_MODELS = ("Any_V3_S", "Any_V3_B")


def has_checkpoint(model_type):
    return BaseDepthModel.has_model_checkpoint_file(model_type)


def load_original(model_type):
    with HiddenPrints(), TorchHubDir(HUB_MODEL_DIR):
        return torch.hub.load(
            "nagadomi/Depth-Anything-3_iw3:main",
            "load_model",
            model_name=da3.NAME_MAP[model_type],
            verbose=False,
            trust_repo=True,
        )


class RegistrationTest(unittest.TestCase):
    def test_listed_for_desktop(self):
        models = BaseDepthModel.get_available_models(desktop=True)
        for name in ANY_VIEW_MODELS:
            self.assertIn(name, models)

    def test_small_flag(self):
        self.assertTrue(BaseDepthModel.is_small("Any_V3_S"))
        self.assertFalse(BaseDepthModel.is_small("Any_V3_B"))
        self.assertFalse(BaseDepthModel.is_small("Any_V3_Mono"))

    def test_minmax_scaler(self):
        # Without a sky output the far end is not 0, so Max=1 scaling would leave a pedestal.
        depth = torch.linspace(2, 5, 16).reshape(1, 4, 4)
        for name in ANY_VIEW_MODELS:
            out = create_depth_model(name).minmax_normalize_chw(depth)
            self.assertAlmostEqual(out.min().item(), 0.0, places=5)
            self.assertAlmostEqual(out.max().item(), 1.0, places=5)


class ForwardWithoutSkyTest(unittest.TestCase):
    distance = torch.tensor([[[[0.5, 1.0], [2.0, 8.0]]]])

    def model(self, x):
        assert x.ndim == 5
        return {"depth": self.distance}

    def test_near_is_larger(self):
        out = da3._forward(self.model, torch.zeros(1, 3, 2, 2), enable_amp=False)
        torch.testing.assert_close(out, 1.0 / (self.distance + 0.2))

    def test_raw_output_is_distance(self):
        out = da3._forward(self.model, torch.zeros(1, 3, 2, 2), enable_amp=False, raw_output=True)
        torch.testing.assert_close(out, self.distance)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class DepthOnlyTest(unittest.TestCase):
    """The depth-only patch must return exactly the depth of the unpatched hub model."""

    def check(self, model_type):
        if not has_checkpoint(model_type):
            self.skipTest(f"{model_type} checkpoint not found")
        original = load_original(model_type).cuda().eval()
        patched = da3.depth_only(load_original(model_type)).cuda().eval()
        g = torch.Generator().manual_seed(0)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for B, H, W in ((1, 392, 700), (2, 392, 392)):
                x = torch.randn(B, 1, 3, H, W, generator=g).cuda()
                self.assertTrue(torch.equal(original(x)["depth"], patched(x)["depth"]))

            # A host sync makes the CPU wait for the GPU in the middle of the model
            patched(x)
            torch.cuda.synchronize()
            prev = torch.cuda.get_sync_debug_mode()
            torch.cuda.set_sync_debug_mode("error")
            try:
                patched(x)
            finally:
                torch.cuda.set_sync_debug_mode(prev)

    def test_small(self):
        self.check("Any_V3_S")

    def test_base(self):
        self.check("Any_V3_B")


if __name__ == "__main__":
    unittest.main()
