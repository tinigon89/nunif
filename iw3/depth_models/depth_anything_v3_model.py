import os
import sys
import types
from os import path

import torch
from PIL import Image
from torchvision.transforms import functional as TF

from nunif.device import autocast, create_device, device_is_mps, device_is_xpu  # noqa

from ..base_depth_model import HUB_MODEL_DIR, BaseDepthModel
from ..depth_scaler import EMAMinMaxScaler
from ..dilation import dilate_edge, edge_dilation_is_enabled
from ..models import DepthAA
from .depth_anything_model import batch_preprocess

NAME_MAP = {
    "Any_V3_Mono": "da3mono-large",
    "Any_V3_Mono_01": "da3mono-large",
    "Any_V3_S": "da3-small",
    "Any_V3_B": "da3-base",
}
MODEL_FILES = {
    "Any_V3_Mono": path.join(HUB_MODEL_DIR, "checkpoints", "da3mono-large.safetensors"),
    "Any_V3_Mono_01": path.join(HUB_MODEL_DIR, "checkpoints", "da3mono-large.safetensors"),
    "Any_V3_S": path.join(HUB_MODEL_DIR, "checkpoints", "da3-small.safetensors"),
    "Any_V3_B": path.join(HUB_MODEL_DIR, "checkpoints", "da3-base.safetensors"),
}
MODEL_URLS = {
    "Any_V3_Mono": "https://huggingface.co/depth-anything/DA3MONO-LARGE/resolve/main/model.safetensors?download=true",
    "Any_V3_Mono_01": "https://huggingface.co/depth-anything/DA3MONO-LARGE/resolve/main/model.safetensors?download=true",
    "Any_V3_S": "https://huggingface.co/depth-anything/DA3-SMALL/resolve/main/model.safetensors?download=true",
    "Any_V3_B": "https://huggingface.co/depth-anything/DA3-BASE/resolve/main/model.safetensors?download=true",
}
AA_SUPPORTED_MODELS = {
    "Any_V3_Mono",
    "Any_V3_Mono_01",
    "Any_V3_S",
    "Any_V3_B",
}
SMALL_MODELS = {
    "Any_V3_S",
}
# Any-view models: they also predict camera pose and rays, and have no sky output
ANY_VIEW_MODELS = {
    "Any_V3_S",
    "Any_V3_B",
}


def depth_only(model):
    """Make an any-view DA3 model predict depth only. The depth is unchanged, bit for bit.

    Camera pose and ray branches are skipped, and the position code no longer moves data between CPU and GPU:
    those round trips stall the realtime desktop and make CUDA graph capture impossible.
    """
    model.cam_enc = None
    model.cam_dec = None
    vit = model.backbone.pretrained
    head = model.head
    custom_interpolate = sys.modules[type(head).__module__].custom_interpolate

    def prepare_rope(self, B, S, H, W, device):
        pos = self.position_getter(B * S, H // self.patch_size, W // self.patch_size, device=device)
        pos = pos.view(B, S, -1, 2) + 1
        special = pos.new_zeros((B, S, self.patch_start_idx, 2))
        return torch.cat([special, pos], dim=2), torch.cat([special, torch.ones_like(pos)], dim=2)

    def rope_forward(self, tokens, positions):
        # Fixed table length instead of int(positions.max()) + 1. 1024 patches = 14336 px
        cos, sin = self._compute_frequency_components(tokens.size(-1) // 2, 1024, tokens.device, tokens.dtype)
        v, h = tokens.chunk(2, dim=-1)
        v = self._apply_1d_rope(v, positions[..., 0], cos, sin)
        h = self._apply_1d_rope(h, positions[..., 1], cos, sin)
        return torch.cat((v, h), dim=-1)

    def head_forward(self, feats, H, W, patch_start_idx):
        B, _, C = feats[0].shape
        ph, pw = H // self.patch_size, W // self.patch_size
        scratch = self.scratch
        layers = []
        for i, layer_idx in enumerate(self.intermediate_layer_idx):
            x = self.norm(feats[layer_idx][:, patch_start_idx:]).permute(0, 2, 1).reshape(B, C, ph, pw)
            x = self.projects[i](x)
            if self.pos_embed:
                x = self._add_pos_embed(x, W, H)
            layers.append(self.resize_layers[i](x))
        l1, l2, l3, l4 = (
            rn(x) for rn, x in zip((scratch.layer1_rn, scratch.layer2_rn, scratch.layer3_rn, scratch.layer4_rn), layers)
        )
        out = scratch.refinenet4(l4, size=l3.shape[2:])
        out = scratch.refinenet3(out, l3, size=l2.shape[2:])
        out = scratch.refinenet2(out, l2, size=l1.shape[2:])
        out = scratch.output_conv1(scratch.refinenet1(out, l1))
        size = (int(ph * self.patch_size / self.down_ratio), int(pw * self.patch_size / self.down_ratio))
        out = custom_interpolate(out, size, mode="bilinear", align_corners=True)
        if self.pos_embed:
            out = self._add_pos_embed(out, W, H)
        out = scratch.output_conv2(out).permute(0, 2, 3, 1)
        return {self.head_main: self._apply_activation_single(out[..., :-1], self.activation).squeeze(-1)}

    vit._prepare_rope = types.MethodType(prepare_rope, vit)
    for module in [*vit.modules(), vit.rope]:
        if type(module).__name__ == "RotaryPositionEmbedding2D":
            module.forward = types.MethodType(rope_forward, module)
    head._forward_impl = types.MethodType(head_forward, head)
    return model


def _forward(model, x, enable_amp, sky_thresh=0.3, raw_output=False):
    amp_dtype = torch.bfloat16 if (x.device.type == "cuda" and torch.cuda.is_bf16_supported()) else None
    with autocast(device=x.device, enabled=enable_amp, dtype=amp_dtype):
        x = x.unsqueeze(1)  # (B, S, C, H, W)
        out = model(x)

    depths = out["depth"]
    if "sky" not in out:
        return depths if raw_output else 1.0 / (depths + 0.2)

    sky_masks = out["sky"] > sky_thresh
    sky_weights = (out["sky"].clamp(sky_thresh, 1.0) - sky_thresh) / (1.0 - sky_thresh)

    if not raw_output:
        num_pixels = sky_masks.shape[-2] * sky_masks.shape[-1]
        non_sky_pixels = num_pixels - sky_masks.sum(dim=(-2, -1), keepdim=True)
        # TODO: This value should ideally be adjustable via the foreground scale option,
        #       but currently it is not possible.
        shift = 0.2
        inv_depth = (1.0 / (depths + shift)) * (1.0 - sky_weights)
        out = torch.where(non_sky_pixels < 10, torch.zeros_like(depths), inv_depth)
    else:
        disparity_maps = []
        for depth, sky_mask, sky_weight in zip(depths, sky_masks, sky_weights):
            if (~sky_mask).any():
                max_rel_dist = torch.quantile(depth[~sky_mask], 0.99)
            else:
                max_rel_dist = depth.amax()
            depth = (depth * (1.0 - sky_weight) + sky_weight * max_rel_dist).clamp(max=max_rel_dist)
            disparity_maps.append(depth)
        out = torch.stack(disparity_maps)

    return out


@torch.inference_mode()
def batch_infer(
    model,
    im,
    flip_aug=True,
    low_vram=False,
    enable_amp=True,
    output_device="cpu",
    device=None,
    edge_dilation=2,
    depth_aa=None,
    limit_resolution=False,
    raw_output=False,
    alpha=None,
    **kwargs,
):
    device = device if device is not None else model.device
    batch = False
    if torch.is_tensor(im):
        assert im.ndim == 3 or im.ndim == 4
        if im.ndim == 3:
            im = im.unsqueeze(0)
        else:
            batch = True
        x = im.to(device)
    else:
        # PIL
        x = TF.to_tensor(im).unsqueeze(0).to(device)

    x = batch_preprocess(x, model.prep_lower_bound, limit_resolution=limit_resolution)

    if not low_vram:
        if flip_aug:
            x = torch.cat([x, torch.flip(x, dims=[3])], dim=0)
        out = _forward(model, x, enable_amp, raw_output=raw_output)
    else:
        x_org = x
        out = _forward(model, x, enable_amp, raw_output=raw_output)
        if flip_aug:
            x = torch.flip(x_org, dims=[3])
            out2 = _forward(model, x, enable_amp, raw_output=raw_output)
            out = torch.cat([out, out2], dim=0)

    if alpha is not None:
        out = BaseDepthModel.apply_alpha_mask(out, alpha, flip_aug=flip_aug, is_metric=raw_output)

    if depth_aa is not None:
        out = depth_aa.infer(out)

    if edge_dilation_is_enabled(edge_dilation):
        if not raw_output:
            out = dilate_edge(out, edge_dilation)
        else:
            out = -dilate_edge(-out, edge_dilation)

    if flip_aug:
        n = out.shape[0] // 2
        z = (out[:n] + torch.flip(out[n:], dims=[3])) * 0.5
    else:
        z = out
    if not batch:
        assert z.shape[0] == 1
        z = z.squeeze(0)

    z = z.to(output_device)

    return z


class DepthAnythingV3MonoModel(BaseDepthModel):
    def __init__(self, model_type):
        super().__init__(model_type)

    def create_depth_scaler(self):
        if self.model_type == "Any_V3_Mono":
            # Max=1 scaling
            return EMAMinMaxScaler(decay=0, buffer_size=1, mode="max")
        else:
            # Max=1 and Min=0 scaling
            return EMAMinMaxScaler(decay=0, buffer_size=1, mode="minmax")

    def load_model(self, model_type, resolution=None, device=None, raw_output=False):
        # load aa model
        if model_type in AA_SUPPORTED_MODELS:
            self.depth_aa = DepthAA().load().eval().to(device)
        else:
            self.depth_aa = None

        model_name = NAME_MAP[model_type]
        if not os.getenv("IW3_DEBUG"):
            model = torch.hub.load(
                "nagadomi/Depth-Anything-3_iw3:main",
                "load_model",
                model_name=model_name,
                verbose=False,
                trust_repo=True,
            )
        else:
            assert path.exists("../Depth-Anything-3_iw3/hubconf.py")
            model = torch.hub.load(
                "../Depth-Anything-3_iw3",
                "load_model",
                model_name=model_name,
                source="local",
                verbose=False,
                trust_repo=True,
            )

        if model_type in ANY_VIEW_MODELS:
            model = depth_only(model)

        model.prep_lower_bound = resolution or 392
        if model.prep_lower_bound % 14 != 0:
            # From GUI, 512 -> 518
            model.prep_lower_bound += 14 - model.prep_lower_bound % 14
        model.device = device
        self.raw_output = raw_output

        return model

    def infer(
        self,
        x: torch.Tensor | Image.Image,
        tta: bool = False,
        low_vram: bool = False,
        enable_amp: bool = True,
        edge_dilation: int | tuple[int, int] = 0,
        depth_aa: bool = False,
        alpha: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        x_in, alpha_in, is_batch, orig_batch_size = self._prepare_infer_input(x, alpha=alpha)
        out = batch_infer(
            self.model,
            x_in,
            flip_aug=tta,
            low_vram=low_vram,
            enable_amp=enable_amp,
            output_device=x_in.device,
            device=x_in.device,
            edge_dilation=edge_dilation,
            depth_aa=self.depth_aa if depth_aa else None,
            raw_output=self.raw_output,
            limit_resolution=self.limit_resolution,
            alpha=alpha_in,
        )
        return self._restore_infer_output(out, is_batch=is_batch, orig_batch_size=orig_batch_size)

    order: int = 40

    @classmethod
    def get_name(cls):
        return "DepthAnythingV3Mono"

    @classmethod
    def has_auto_download(cls, model_type: str) -> bool:
        return cls.supported(model_type)

    def cuda_graph_supported(self) -> bool:
        # Large is limited by the GPU, not by launching kernels
        return self.model_type in ANY_VIEW_MODELS

    @classmethod
    def is_small(cls, model_type: str) -> bool:
        return model_type in SMALL_MODELS

    @classmethod
    def has_checkpoint_file(cls, model_type):
        return cls.supported(model_type) and path.exists(MODEL_FILES[model_type])

    @classmethod
    def supported(cls, model_type):
        return model_type in MODEL_FILES

    @classmethod
    def get_model_types(cls) -> list[str]:
        return list(MODEL_FILES.keys())

    @classmethod
    def get_model_path(cls, model_type):
        return MODEL_FILES[model_type]

    @classmethod
    def get_model_url(cls, model_type: str) -> str | None:
        return MODEL_URLS.get(model_type)

    def is_metric(self):
        return False

    @classmethod
    def multi_gpu_supported(cls, model_type):
        return True

    @classmethod
    def is_depth_aa_supported(cls, model_type: str) -> bool:
        return model_type in AA_SUPPORTED_MODELS

    @classmethod
    def force_update(cls):
        BaseDepthModel.force_update_hub("nagadomi/Depth-Anything-3_iw3:main", "load_model")


def _bench(resolution=504, do_compile=False):
    import gc
    import time

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    B = 4
    N = 20
    model = DepthAnythingV3MonoModel("Any_V3_Mono")
    model.load(gpu=0, resolution=resolution)

    print(f"*** bench: resolution={resolution}, batch={B}, compile={do_compile}")

    if do_compile:
        model.compile()
    x = torch.randn((B, 3, 1080, 1920)).cuda()
    model.infer(x)
    torch.cuda.synchronize()

    t = time.time()
    for _ in range(N):
        model.infer(x)
    torch.cuda.synchronize()
    print(round(1.0 / ((time.time() - t) / (B * N)), 4), "FPS")

    max_vram_mb = int(torch.cuda.max_memory_allocated("cuda") / (1024 * 1024))
    print(f"GPU Max Memory Allocated {max_vram_mb}MB")


if __name__ == "__main__":
    _bench(do_compile=False)
    _bench(do_compile=True)
