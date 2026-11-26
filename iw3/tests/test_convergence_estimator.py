import unittest

import torch

from iw3.convergence_estimator import ConvergenceEstimator


def reference_depth_position(saliency_map, depth, pos):
    """The original per-sample implementation (boolean indexing), kept as the ground truth."""
    B = depth.shape[0]
    result = []
    for i in range(B):
        d = depth[i].flatten()
        mask = saliency_map[i].flatten() > 0.5
        d = d[mask]
        if d.numel() == 0:
            result.append(torch.tensor(0.5, device=saliency_map.device, dtype=saliency_map.dtype))
            continue
        q01 = d.quantile(0.1)
        q09 = d.quantile(0.9)
        q_range = q09 - q01
        center = (q01 + q09) * 0.5
        expanded_range = q_range * 3.0
        q_pos = torch.where(q_range < 1e-6, q01, center + (pos - 0.5) * expanded_range)
        result.append(q_pos)
    return torch.stack(result, dim=0).reshape(B, 1, 1, 1).clamp(0, 1)


def make_inputs(device, B=4, H=48, W=48, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    saliency = torch.rand(B, 1, H, W, generator=g).to(device)
    depth = torch.rand(B, 1, H, W, generator=g).to(device)
    saliency[1] = 0.0  # no salient pixels -> falls back to 0.5
    depth[2] = 0.3  # flat depth -> q_range < 1e-6 branch
    saliency[3, :, : H // 2] = 0.0  # partial mask
    return saliency, depth


class DepthPositionTest(unittest.TestCase):
    def check_matches_reference(self, device):
        saliency, depth = make_inputs(device)
        for pos in (0.0, 0.25, 0.5, 1.0):
            expected = reference_depth_position(saliency, depth, pos)
            actual = ConvergenceEstimator.depth_position_from_ratio(saliency, depth, pos)
            self.assertEqual(actual.shape, expected.shape)
            self.assertEqual(actual.dtype, expected.dtype)
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    def test_matches_reference_cpu(self):
        self.check_matches_reference(torch.device("cpu"))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_matches_reference_cuda(self):
        self.check_matches_reference(torch.device("cuda"))

    def test_empty_mask_returns_mid_depth(self):
        saliency = torch.zeros(2, 1, 8, 8)
        depth = torch.rand(2, 1, 8, 8)
        out = ConvergenceEstimator.depth_position_from_ratio(saliency, depth, 0.25)
        torch.testing.assert_close(out, torch.full((2, 1, 1, 1), 0.5))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_does_not_synchronize_cuda(self):
        # A host sync here stalls the realtime desktop pipeline every frame.
        saliency, depth = make_inputs(torch.device("cuda"))
        torch.cuda.synchronize()
        prev = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            ConvergenceEstimator.depth_position_from_ratio(saliency, depth, 0.5)
        finally:
            torch.cuda.set_sync_debug_mode(prev)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class CudaGraphInferTest(unittest.TestCase):
    """The SOD model launches ~1200 tiny kernels per call; replaying a captured CUDA graph removes the
    CPU launch cost. The graph path must give exactly the eager result, for new input data each call."""

    @classmethod
    def setUpClass(cls):
        import iw3.models  # noqa: F401  (registers iw3.sod_v1)

        cls.est = ConvergenceEstimator(0.5, device_id=0, enable_ema=False)

    def inputs(self, seed, H=270, W=480):
        g = torch.Generator(device="cpu").manual_seed(seed)
        rgb = torch.rand(1, 3, H, W, generator=g).cuda()
        depth = torch.rand(1, 1, H, W, generator=g).cuda()
        return rgb, depth

    def run_est(self, rgb, depth):
        from nunif.device import autocast

        with torch.inference_mode(), autocast(rgb.device):
            return self.est(rgb, depth)

    def test_disabled_by_default(self):
        # offline video conversion keeps the eager path; only the desktop pipeline turns it on
        self.assertFalse(ConvergenceEstimator(0.5, device_id=0).cuda_graph)

    def test_graph_matches_eager_for_changing_inputs(self):
        self.est.cuda_graph = False
        expected = [self.run_est(*self.inputs(seed)) for seed in (1, 2, 3)]
        self.est.cuda_graph = True
        try:
            actual = [self.run_est(*self.inputs(seed)) for seed in (1, 2, 3)]
            self.assertEqual(len(self.est._graphs), 1)
        finally:
            self.est.cuda_graph = False
        for a, e in zip(actual, expected):
            torch.testing.assert_close(a, e, rtol=0, atol=0)

    def test_new_input_shape_gets_its_own_graph(self):
        self.est.cuda_graph = True
        try:
            self.est._graphs.clear()
            out_a = self.run_est(*self.inputs(5, 270, 480))
            out_b = self.run_est(*self.inputs(5, 180, 320))
            self.assertEqual(len(self.est._graphs), 2)
        finally:
            self.est.cuda_graph = False
        torch.testing.assert_close(out_a, self.run_est(*self.inputs(5, 270, 480)), rtol=0, atol=0)
        torch.testing.assert_close(out_b, self.run_est(*self.inputs(5, 180, 320)), rtol=0, atol=0)

    def test_graph_cache_is_bounded(self):
        # e.g. autocrop changes the frame shape; do not capture an unbounded number of graphs
        saved = ConvergenceEstimator.MAX_CUDA_GRAPHS
        ConvergenceEstimator.MAX_CUDA_GRAPHS = 1
        self.est.cuda_graph = True
        try:
            self.est._graphs.clear()
            self.run_est(*self.inputs(7, 270, 480))
            out = self.run_est(*self.inputs(7, 180, 320))
            self.assertEqual(len(self.est._graphs), 1)
            self.assertTrue(self.est.cuda_graph)
        finally:
            self.est.cuda_graph = False
            ConvergenceEstimator.MAX_CUDA_GRAPHS = saved
        torch.testing.assert_close(out, self.run_est(*self.inputs(7, 180, 320)), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
