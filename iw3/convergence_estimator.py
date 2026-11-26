import sys
from types import SimpleNamespace

import torch

from nunif.device import autocast, create_device
from nunif.models import load_model
from nunif.utils.ui import TorchHubDir

from .hub_dir import HUB_MODEL_DIR

SOD_URL = "https://github.com/nagadomi/nunif/releases/download/0.0.0/iw3_sod_v1_20260125.pth"


class ConvergenceEstimator:
    MAX_CUDA_GRAPHS = 4  # input shapes kept as captured graphs; others run eagerly

    def __init__(self, convergence, device_id, enable_ema=False, decay=0.9, compile=False):
        with TorchHubDir(HUB_MODEL_DIR):
            self.model, _ = load_model(SOD_URL, device_ids=[device_id], weights_only=True)
            self.model = self.model.eval().fuse()
            # SOD input is resized to 192x192, recompilation does not occur due to image size differences.
            # However, recompilation does occur when the batch size changes.
            self.model = self.model.compile(mode=compile)
            self.convergence = convergence

        self.device = create_device(device_id)
        self.enable_ema = enable_ema
        self.decay = decay
        self.convergence_ema = None
        self.compiled = bool(compile)
        # The SOD model launches ~1200 small kernels per call, so at batch size 1 it is bound by
        # CPU launch time (~14 ms on an RTX 4090 host). Replaying a captured CUDA graph cuts that
        # to ~3.5 ms. Off by default: it suits fixed input shapes such as the realtime desktop.
        self.cuda_graph = False
        self._graphs = {}

    def reset(self, enable_ema=None, decay=None):
        if enable_ema is not None:
            self.enable_ema = enable_ema
        if decay is not None:
            self.decay = decay
        self.convergence_ema = None

    @staticmethod
    def depth_position_from_ratio(saliency_map, depth, pos):
        # Fixed-shape and branch-free: boolean indexing (d[mask]) and d.numel() checks force a
        # host-device sync on every call, which stalls the realtime desktop pipeline.
        B = depth.shape[0]
        d = depth.reshape(B, -1)
        mask = saliency_map.reshape(B, -1) > 0.5
        masked = torch.where(mask, d, torch.full_like(d, float("nan")))
        # scalar q: a q tensor built from a Python list would be a synchronizing host-to-device copy
        q01 = torch.nanquantile(masked, 0.1, dim=1)
        q09 = torch.nanquantile(masked, 0.9, dim=1)
        q_range = q09 - q01
        center = (q01 + q09) * 0.5
        expanded_range = q_range * 3.0
        q_pos = torch.where(q_range < 1e-6, q01, center + (pos - 0.5) * expanded_range)
        # No salient pixels: depth values are normalized to the [0, 1] range,
        # with 0.5 corresponding to the mid depth.
        q_pos = torch.where(mask.any(dim=1), q_pos, torch.full_like(q_pos, 0.5))
        return q_pos.reshape(B, 1, 1, 1).clamp(0, 1)

    def _capture_graph(self, rgb, depth):
        static_rgb, static_depth = rgb.clone(), depth.clone()
        side = torch.cuda.Stream(device=rgb.device)
        side.wait_stream(torch.cuda.current_stream(rgb.device))
        with torch.cuda.stream(side):
            for _ in range(3):  # warm up cuDNN algorithm selection outside the capture
                self.model.infer(static_rgb, static_depth)
        torch.cuda.current_stream(rgb.device).wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            saliency_map, depth_scaled = self.model.infer(static_rgb, static_depth)
        return SimpleNamespace(
            graph=graph, rgb=static_rgb, depth=static_depth, saliency_map=saliency_map, depth_scaled=depth_scaled
        )

    def _infer(self, rgb, depth):
        if not self.cuda_graph or self.compiled or rgb.device.type != "cuda":
            return self.model.infer(rgb, depth)
        key = (tuple(rgb.shape), tuple(depth.shape), rgb.dtype, depth.dtype, torch.is_autocast_enabled("cuda"))
        entry = self._graphs.get(key)
        if entry is None:
            if len(self._graphs) >= self.MAX_CUDA_GRAPHS:
                return self.model.infer(rgb, depth)
            try:
                entry = self._capture_graph(rgb, depth)
            except Exception as e:  # noqa: BLE001
                print(f"ConvergenceEstimator: CUDA graph capture failed, using eager mode: {e!r}", file=sys.stderr)
                self.cuda_graph = False
                self._graphs.clear()
                return self.model.infer(rgb, depth)
            self._graphs[key] = entry
        entry.rgb.copy_(rgb)
        entry.depth.copy_(depth)
        entry.graph.replay()
        # Outputs live in the graph's static buffers and are overwritten by the next replay;
        # they are only consumed within __call__, in stream order before that replay.
        return entry.saliency_map, entry.depth_scaled

    def __call__(self, rgb, depth, reset_pts=None):
        rgb = rgb.to(self.device)
        depth = depth.to(self.device)

        with torch.inference_mode(), autocast(self.device):
            saliency_map, depth_scaled = self._infer(rgb, depth)
            z_pos = self.depth_position_from_ratio(saliency_map, depth_scaled, self.convergence)

        if self.enable_ema:
            reset_pts = reset_pts if reset_pts is not None else [False] * depth.shape[0]
            results = []
            for i in range(z_pos.shape[0]):
                p = z_pos[i]
                if self.convergence_ema is None:
                    self.convergence_ema = p.clone()
                else:
                    self.convergence_ema = self.decay * self.convergence_ema + (1.0 - self.decay) * p
                results.append(self.convergence_ema.clone())
                if reset_pts[i]:
                    self.reset()

            z_pos = torch.stack(results, dim=0)

        return z_pos
