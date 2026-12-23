import gc
import unittest

import torch

from iw3.base_depth_model import BaseDepthModel
from iw3.cuda_graph import CudaGraphForward
from iw3.depth_model_factory import create_depth_model


class CountingNet(torch.nn.Module):
    def __init__(self, fail_in_capture=False):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 4, 3, padding=1)
        self.calls = 0
        self.fail_in_capture = fail_in_capture

    def forward(self, x):
        self.calls += 1
        if self.fail_in_capture and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("not capturable")
        return {"depth": self.conv(x).sin(), "note": None}


class CpuTest(unittest.TestCase):
    def test_cpu_runs_eagerly(self):
        net = CountingNet()
        fwd = CudaGraphForward(net.forward)
        x = torch.rand(1, 3, 8, 8)
        for _ in range(fwd.STABLE_FRAMES * 2):
            fwd(x)
        self.assertEqual(net.calls, fwd.STABLE_FRAMES * 2)

    def test_unsupported_model_is_left_alone(self):
        model = create_depth_model("NULL")
        model.set_cuda_graph(True)
        self.assertFalse(model.cuda_graph_enabled())


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class CudaGraphForwardTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def run_frames(self, fwd, size, n):
        with torch.inference_mode(), torch.autocast("cuda"):
            for _ in range(n):
                fwd(torch.rand(1, 3, size, size, device="cuda"))

    def test_replay_equals_eager_and_outputs_are_kept(self):
        net = CountingNet().cuda()
        fwd = CudaGraphForward(net.forward)
        self.run_frames(fwd, 16, fwd.STABLE_FRAMES + 1)
        calls = net.calls
        xs = [torch.rand(1, 3, 16, 16, device="cuda") for _ in range(3)]
        with torch.inference_mode(), torch.autocast("cuda"):
            outs = [fwd(x)["depth"] for x in xs]
            self.assertEqual(net.calls, calls)  # replayed, Python forward not run
            for x, out in zip(xs, outs):  # earlier outputs are not overwritten by later replays
                self.assertTrue(torch.equal(out, net(x)["depth"]))

    def test_changing_size_is_not_captured(self):
        # Dragging a captured window's border changes the size every frame
        net = CountingNet().cuda()
        fwd = CudaGraphForward(net.forward)
        for size in range(8, 8 + fwd.STABLE_FRAMES * 2):
            self.run_frames(fwd, size, 1)
        self.assertEqual(len(fwd.graphs), 0)

    def test_old_sizes_are_dropped(self):
        net = CountingNet().cuda()
        fwd = CudaGraphForward(net.forward)
        for size in (8, 16, 24, 32):
            self.run_frames(fwd, size, fwd.STABLE_FRAMES + 1)
        self.assertEqual(len(fwd.graphs), fwd.MAX_GRAPHS)
        calls = net.calls
        self.run_frames(fwd, 32, 1)
        self.assertEqual(net.calls, calls)

    def test_capture_failure_falls_back_to_eager(self):
        net = CountingNet(fail_in_capture=True).cuda()
        fwd = CudaGraphForward(net.forward)
        self.run_frames(fwd, 16, fwd.STABLE_FRAMES * 2)
        x = torch.rand(1, 3, 16, 16, device="cuda")
        with torch.inference_mode(), torch.autocast("cuda"):
            self.assertTrue(torch.equal(fwd(x)["depth"], net(x)["depth"]))
        self.assertEqual(len(fwd.graphs), 0)

    def test_old_graph_in_a_reference_cycle(self):
        # If Python's garbage collector destroys an old graph during a capture, the capture is lost
        net = CountingNet().cuda()
        gc.disable()
        self.addCleanup(gc.enable)
        old = CudaGraphForward(net.forward)
        self.run_frames(old, 16, old.STABLE_FRAMES + 1)
        old.cycle = old
        del old

        def forward(x):
            if torch.cuda.is_current_stream_capturing():
                gc.collect()
            return net(x)

        fwd = CudaGraphForward(forward)
        self.run_frames(fwd, 16, fwd.STABLE_FRAMES + 1)
        self.assertEqual(len(fwd.graphs), 1)

    def test_invalidated_capture_falls_back_to_eager(self):
        # Unlike a Python error, this breaks the capture itself, so ending it fails too
        net = CountingNet().cuda()

        def forward(x):
            if torch.cuda.is_current_stream_capturing():
                try:
                    torch.cuda.synchronize()
                except Exception:  # noqa: BLE001, S110
                    pass
            return net(x)

        stream = torch.cuda.current_stream()
        fwd = CudaGraphForward(forward)
        self.run_frames(fwd, 16, fwd.STABLE_FRAMES * 2)
        self.assertEqual(torch.cuda.current_stream(), stream)
        x = torch.rand(1, 3, 24, 24, device="cuda")
        self.assertTrue(torch.equal(fwd(x)["depth"], net(x)["depth"]))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class DepthModelCudaGraphTest(unittest.TestCase):
    def test_same_depth_as_eager(self):
        for model_type in ("Any_V2_S", "Ultimate_DAV2_B", "Any_V3_S"):
            with self.subTest(model_type=model_type):
                if not BaseDepthModel.has_model_checkpoint_file(model_type):
                    self.skipTest(f"{model_type} checkpoint not found")
                model = create_depth_model(model_type)
                model.load(gpu=0)
                frames = [torch.rand(3, 270, 480, device="cuda") for _ in range(3)]
                expected = [model.infer(x, edge_dilation=2) for x in frames]
                model.set_cuda_graph(True)
                self.assertTrue(model.cuda_graph_enabled())
                for _ in range(CudaGraphForward.STABLE_FRAMES + 1):
                    model.infer(frames[0])
                self.assertEqual(len(model.model.forward.graphs), 1)
                for x, y in zip(frames, expected):
                    self.assertTrue(torch.equal(model.infer(x, edge_dilation=2), y))
                model.set_cuda_graph(False)
                self.assertFalse(model.cuda_graph_enabled())
                self.assertTrue(torch.equal(model.infer(frames[1], edge_dilation=2), expected[1]))


if __name__ == "__main__":
    unittest.main()
