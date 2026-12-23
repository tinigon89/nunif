import math
import time

import torch
import torch.nn.functional as F

from .cuda_graph import CudaGraphForward
from .depth_scaler import EMAMinMaxScaler, max_normalize


class DepthStabilizer(EMAMinMaxScaler):
    """Depth scaler for realtime video that keeps things where they already were.

    Min-max scaling moves the whole picture back whenever something near walks in. Here each new depth map is first
    fitted (scale and shift) to the previous result, using the pixels that still agree with it. The scale then
    drifts to the plain min-max scale. A scene cut starts over. It looks at past frames only, so it adds no delay.

    Everything stays on the GPU: reading a value back would stall the realtime pipeline.
    """

    RELAX_SECONDS = 0.55  # time constant of the drift to the plain scale
    MAX_DT = 0.1
    FIT_SIZE = (56, 98)
    FIT_STEPS = 5
    TOLERANCE = 0.03  # pixels that moved more than about this do not count in the fit
    SHOULDER = 0.2  # share of the output range where values beyond the range are squeezed into
    CUT_COLOR = 0.15
    CUT_PICTURE = 0.15
    COLOR_BINS = 6

    def __init__(self, mode="minmax", clock=time.perf_counter):
        self.mode = mode
        self.clock = clock
        self._align_graph = CudaGraphForward(self._align)  # fixed size, ~150 small operations
        super().__init__(decay=0, buffer_size=1, mode=mode)

    def reset(self, decay=None, buffer_size=None, **kwargs):
        super().reset(decay=decay, buffer_size=buffer_size)
        self.prev = None  # previous result, not clamped
        self.prev_a = self.prev_b = None  # and its scale and shift
        self.prev_time = None
        self.prev_scene = None
        self.cut = None

    def _describe(self, rgb):
        # A coarse picture and its color histogram
        n = self.COLOR_BINS
        h, w = rgb.shape[-2:]
        rgb = rgb[..., :: max(h // 108, 1), :: max(w // 192, 1)].float()
        picture = F.adaptive_avg_pool2d(rgb, (9, 16))
        q = (rgb.clamp(0, 0.999) * n).long()
        index = ((q[0] * n + q[1]) * n + q[2]).flatten()
        color = torch.zeros(n**3, device=rgb.device).scatter_add_(0, index, torch.ones_like(index, dtype=torch.float32))
        return picture, color / index.shape[0]

    @torch.inference_mode()
    def observe(self, rgb):
        """Call with the frame (CHW, 0..1) before its depth is scaled. Finds scene cuts."""
        scene = self._describe(rgb)
        if self.prev_scene is not None and self.prev_scene[0].device == rgb.device:
            (picture, color), (prev_picture, prev_color) = scene, self.prev_scene
            brightness = torch.maximum(picture, prev_picture).mean()
            picture_change = (picture - prev_picture).abs().mean() / (brightness + 0.05)
            color_change = (color - prev_color).abs().sum() * 0.5
            self.cut = (picture_change > self.CUT_PICTURE) & (color_change > self.CUT_COLOR)
        self.prev_scene = scene

    def _fit(self, x, y, a0, b0):
        """Robust y = a * x + b, starting from a0, b0. Returns a, b and the variance of x among agreeing pixels."""
        # One matrix product per step: every separate small operation costs CPU time in the realtime loop
        moments = torch.stack([torch.ones_like(x), x, y, x * x, x * y], dim=1)

        def solve(w):
            n, sx, sy, sxx, sxy = (w @ moments).unbind(1)
            var = (sxx - sx * sx / n).clamp(min=1e-9)
            a = (sxy - sx * sy / n) / var
            return a, (sy - a * sx) / n, var / n

        def weight(a, b):
            r = torch.addcmul(b[:, None] - y, a[:, None], x)
            return 1 / (1 + (r / self.TOLERANCE) ** 2)

        # Two starting points: the previous scale (something new has appeared), and a plain fit
        # (the model has rescaled the same picture). Keep the one that more pixels agree with.
        a, b, _ = solve(torch.ones_like(x)[None])
        w = weight(torch.cat([a0.view(1), a]), torch.cat([b0.view(1), b]))
        for _ in range(self.FIT_STEPS):
            a, b, var = solve(w)
            w = weight(a, b)
        agree = w.sum(1)
        best = torch.where(agree[0] >= agree[1], torch.stack([a, b, var])[:, 0], torch.stack([a, b, var])[:, 1])
        return best.unbind(0)

    def _align(self, packed):
        """One frame's scale and shift. Tensors go in and out as one, for CudaGraphForward."""
        full_a, full_b, prev_a, prev_b, restart, keep = packed[:6].unbind(0)
        x, prev = packed[6:].chunk(2)
        # The fit works on the plainly scaled depth, and a, b are relative to it
        x = x * full_a + full_b
        a0 = prev_a / full_a
        fit_a, fit_b, var = self._fit(x, prev, a0, prev_b - a0 * full_b)
        # Start over if the fit is meaningless (inverted, flat) or the scene has changed
        valid = (fit_a > 0) & (var > 1e-6) & (restart == 0)
        a = torch.where(valid, keep * fit_a + (1 - keep), 1.0)
        b = torch.where(valid, keep * fit_b, 0.0)
        return torch.cat([torch.stack([a * full_a, a * full_b + b]), a * x + b])

    def _squeeze(self, out):
        # Values out of 0..1 are squeezed into the outer part of the range, so near objects keep their shape
        s = self.SHOULDER
        bottom, top = out.aminmax()
        bottom, top = bottom.clamp(max=0.0), top.clamp(min=1.0)
        high = 1 - s + (out - (1 - s)) * (s / (top - (1 - s)))
        low = s - (s - out) * (s / (s - bottom))
        return torch.where(out > 1 - s, high, torch.where(out < s, low, out)).clamp(0, 1)

    @torch.inference_mode()
    def update(self, frame, return_minmax=False):
        now = self.clock()
        lo, hi = frame.aminmax()
        if self.mode == "max":
            lo = torch.zeros_like(lo)
        size = hi - lo
        flat = size <= 1e-6
        # The plain scale: full_a * frame + full_b
        full_a = torch.where(flat, 1.0, 1 / size.clamp(min=1e-6))
        full_b = torch.where(flat, 0.0, -lo * full_a)

        x = F.adaptive_avg_pool2d(frame.reshape(1, 1, *frame.shape[-2:]).float(), self.FIT_SIZE).flatten()
        if self.prev is None or self.prev.device != x.device:
            a, b = full_a, full_b
            self.prev = a * x + b
        else:
            keep = math.exp(-min(now - self.prev_time, self.MAX_DT) / self.RELAX_SECONDS)
            restart = flat if self.cut is None else flat | self.cut
            scalars = torch.stack([full_a, full_b, self.prev_a, self.prev_b, restart.to(x.dtype)])
            result = self._align_graph(torch.cat([scalars, x.new_full((1,), keep), x, self.prev]))
            a, b, self.prev = result[0], result[1], result[2:]
        self.prev_a, self.prev_b = a, b
        self.prev_time = now
        self.cut = None

        out = self._squeeze(a * frame + b)
        if return_minmax:
            return out, -b / a, (1 - b) / a
        return out

    def flush(self, return_minmax=False):
        self.reset()
        return []


def update_depth_stabilizer(depth_model, enabled, rgb, ema_decay):
    """Call before each realtime frame. Switches the stabilizer of the depth model on or off while running."""
    if enabled != isinstance(depth_model.scaler, DepthStabilizer):
        scaler = depth_model.create_depth_scaler()
        if enabled:
            depth_model.scaler = DepthStabilizer(mode="max" if scaler.normalize is max_normalize else "minmax")
        else:
            depth_model.scaler = scaler
            depth_model.enable_ema(ema_decay, buffer_size=1)
    if enabled:
        depth_model.scaler.observe(rgb)
