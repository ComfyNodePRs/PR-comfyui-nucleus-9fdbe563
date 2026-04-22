"""
comfyui-nucleus: Nucleus Image model support for ComfyUI.
Backport of https://github.com/Comfy-Org/ComfyUI/pull/13471
"""
import os
import sys
import types
import importlib.util

NODE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _register_module(comfy_name, file_path, package):
    spec = importlib.util.spec_from_file_location(comfy_name, file_path)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = package
    sys.modules[comfy_name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Node class — defined FIRST so it's always available regardless of what
# fails below.  All heavy imports happen inside methods, not at class body.
# ---------------------------------------------------------------------------
import folder_paths as _fp
import comfy.model_management


def _ensure_nucleus_te_registered():
    """Register Nucleus TE module in sys.modules. Idempotent.

    Called early so NucleusCLIPLoader.load_clip works even if the heavy
    patch block below fails partway through.
    """
    if "comfy.text_encoders.nucleus_image" in sys.modules:
        return sys.modules["comfy.text_encoders.nucleus_image"]
    try:
        _nucleus_pkg_name = "comfy.ldm.nucleus"
        if _nucleus_pkg_name not in sys.modules:
            _pkg = types.ModuleType(_nucleus_pkg_name)
            _pkg.__path__ = [os.path.join(NODE_DIR, "ldm", "nucleus")]
            _pkg.__package__ = _nucleus_pkg_name
            sys.modules[_nucleus_pkg_name] = _pkg
        if "comfy.ldm.nucleus.model" not in sys.modules:
            _register_module(
                "comfy.ldm.nucleus.model",
                os.path.join(NODE_DIR, "ldm", "nucleus", "model.py"),
                "comfy.ldm.nucleus",
            )
        return _register_module(
            "comfy.text_encoders.nucleus_image",
            os.path.join(NODE_DIR, "text_encoders", "nucleus_image.py"),
            "comfy.text_encoders",
        )
    except Exception as _e:
        print(f"[comfyui-nucleus] nucleus_image TE registration failed: {_e}")
        return None


class NucleusCLIPLoader:
    """Load a Qwen3-8B text encoder configured for Nucleus Image models."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip_name": (_fp.get_filename_list("text_encoders"),),
            },
            "optional": {
                "device": (["default", "cpu"], {"advanced": True}),
            },
        }

    RETURN_TYPES = ("CLIP",)
    FUNCTION = "load_clip"
    CATEGORY = "nucleus"
    DESCRIPTION = "Load a Qwen3-8B text encoder for Nucleus Image models."

    def load_clip(self, clip_name, device="default"):
        # Build CLIP directly with Nucleus TE — bypass comfy.sd.load_clip
        # routing which (pre-PR-13471) sends Qwen3-8B state dicts through
        # flux.klein_te. Klein's TE stacks last-3 LLaMA hidden states,
        # producing 3*4096=12288 dim output instead of Nucleus's single
        # hidden-state 4096 dim output.
        import comfy.sd as _comfy_sd
        import comfy.utils
        import comfy.supported_models_base as _smb
        from comfy.text_encoders.hunyuan_video import llama_detect

        _nucleus_te_mod = _ensure_nucleus_te_registered()
        if _nucleus_te_mod is None:
            raise RuntimeError(
                "comfyui-nucleus: failed to register nucleus_image text encoder module"
            )

        clip_path = _fp.get_full_path_or_raise("text_encoders", clip_name)
        sd = comfy.utils.load_torch_file(clip_path, safe_load=True)

        detect_kwargs = llama_detect(sd)
        # Filter to kwargs accepted by te() — older comfy llama_detect
        # versions may return extra keys
        import inspect as _inspect
        _te_params = _inspect.signature(_nucleus_te_mod.te).parameters
        detect_kwargs = {k: v for k, v in detect_kwargs.items() if k in _te_params}
        clip_class = _nucleus_te_mod.te(**detect_kwargs)

        clip_target = _smb.ClipTarget(
            _nucleus_te_mod.NucleusImageTokenizer,
            clip_class,
        )
        clip_target.params = {}

        model_options = {}
        if device == "cpu":
            model_options["load_device"] = comfy.model_management.cpu
            model_options["offload_device"] = comfy.model_management.cpu

        parameters = sum(t.numel() for t in sd.values() if hasattr(t, "numel"))

        clip = _comfy_sd.CLIP(
            target=clip_target,
            embedding_directory=_fp.get_folder_paths("embeddings"),
            parameters=parameters,
            model_options=model_options,
        )
        result = clip.load_sd(sd)
        if isinstance(result, tuple) and len(result) == 2:
            missing, unexpected = result
            if missing:
                print(f"[comfyui-nucleus] TE missing keys ({len(missing)}): {list(missing)[:3]}")
            if unexpected:
                print(f"[comfyui-nucleus] TE unexpected keys ({len(unexpected)}): {list(unexpected)[:3]}")
        return (clip,)


# ---------------------------------------------------------------------------
# NODE_CLASS_MAPPINGS set NOW — safe even if everything below crashes
# ---------------------------------------------------------------------------
NODE_CLASS_MAPPINGS = {"NucleusCLIPLoader": NucleusCLIPLoader}
NODE_DISPLAY_NAME_MAPPINGS = {"NucleusCLIPLoader": "Load CLIP (Nucleus Image)"}

# ---------------------------------------------------------------------------
# All remaining patches in one big try/except so a failure here never
# prevents the node above from registering.
# ---------------------------------------------------------------------------
try:
    import torch
    import comfy.model_base as _model_base
    import comfy.conds as _conds
    import comfy.model_detection as _model_detection
    import comfy.supported_models as _supported_models
    import comfy.supported_models_base as _supported_models_base
    import comfy.text_encoders.hunyuan_video as _hunyuan_video
    import comfy.latent_formats as _latent_formats
    import comfy.sd as _sd
    import comfy.text_encoders.flux as _flux_te

    # ------------------------------------------------------------------
    # 1. Register local nucleus modules under comfy.* namespace
    # ------------------------------------------------------------------
    _nucleus_pkg = types.ModuleType("comfy.ldm.nucleus")
    _nucleus_pkg.__path__ = [os.path.join(NODE_DIR, "ldm", "nucleus")]
    _nucleus_pkg.__package__ = "comfy.ldm.nucleus"
    sys.modules["comfy.ldm.nucleus"] = _nucleus_pkg

    _nucleus_model = _register_module(
        "comfy.ldm.nucleus.model",
        os.path.join(NODE_DIR, "ldm", "nucleus", "model.py"),
        "comfy.ldm.nucleus",
    )
    _nucleus_pkg.model = _nucleus_model

    _nucleus_te = _register_module(
        "comfy.text_encoders.nucleus_image",
        os.path.join(NODE_DIR, "text_encoders", "nucleus_image.py"),
        "comfy.text_encoders",
    )

    # ------------------------------------------------------------------
    # 2. comfy.model_base — NucleusImage
    # ------------------------------------------------------------------
    class _NucleusImage(_model_base.BaseModel):
        def __init__(self, model_config, model_type=_model_base.ModelType.FLUX, device=None):
            super().__init__(
                model_config, model_type, device=device,
                unet_model=_nucleus_model.NucleusMoEImageTransformer2DModel,
            )

        def extra_conds(self, **kwargs):
            out = super().extra_conds(**kwargs)
            if kwargs.get("attention_mask") is not None:
                out["attention_mask"] = _conds.CONDRegular(kwargs["attention_mask"])
            if kwargs.get("cross_attn") is not None:
                out["c_crossattn"] = _conds.CONDRegular(kwargs["cross_attn"])
            return out

    _model_base.NucleusImage = _NucleusImage

    # ------------------------------------------------------------------
    # 3. comfy.model_detection — nucleus detection before Qwen Image
    # ------------------------------------------------------------------
    _orig_detect_unet = _model_detection.detect_unet_config

    def _patched_detect_unet(state_dict, key_prefix, metadata=None):
        sd_keys = list(state_dict.keys())
        txt_norm_key = "{}txt_norm.weight".format(key_prefix)
        nucleus_markers = (
            "{}transformer_blocks.3.moe_layer.gate.weight".format(key_prefix),
            "{}transformer_blocks.3.img_mlp.experts.gate_up_proj".format(key_prefix),
            "{}transformer_blocks.3.img_mlp.experts.gate_up_projs.0.weight".format(key_prefix),
        )
        if (txt_norm_key in sd_keys
                and any(k in sd_keys for k in nucleus_markers)):
            cfg = {"image_model": "nucleus_image"}
            cfg["in_channels"] = state_dict["{}img_in.weight".format(key_prefix)].shape[1]
            cfg["num_layers"] = _model_detection.count_blocks(
                sd_keys, "{}transformer_blocks.".format(key_prefix) + "{}.")
            # Read joint_attention_dim directly from txt_norm weight shape
            # rather than assuming 4096 — actual checkpoint may differ
            cfg["joint_attention_dim"] = state_dict[txt_norm_key].shape[0]
            return cfg
        return _orig_detect_unet(state_dict, key_prefix, metadata)

    _model_detection.detect_unet_config = _patched_detect_unet

    # ------------------------------------------------------------------
    # 4. comfy.supported_models — NucleusImage supported model
    # ------------------------------------------------------------------
    class _NucleusImageModel(_supported_models_base.BASE):
        unet_config = {"image_model": "nucleus_image"}
        unet_extra_config = {
            "in_channels": 16, "out_channels": 16, "patch_size": 2,
            "attention_head_dim": 128, "num_attention_heads": 16,
            "num_key_value_heads": 4,
            # joint_attention_dim intentionally absent — detected from txt_norm.weight
            # shape in detect_unet_config so unet_extra_config doesn't stomp it
            "axes_dims_rope": [16, 56, 56], "rope_theta": 10000,
            "scale_rope": True,
            "dense_moe_strategy": "leave_first_three_blocks_dense",
            "num_experts": 64, "moe_intermediate_dim": 1344,
            "capacity_factors": [0,0,0,4,4,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2],
            "use_sigmoid": False, "route_scale": 2.5, "use_grouped_mm": True,
        }
        sampling_settings = {"multiplier": 1.0, "shift": 1.0}
        memory_usage_factor = 2.0
        latent_format = _latent_formats.Wan21
        supported_inference_dtypes = [torch.bfloat16, torch.float32]
        vae_key_prefix = ["vae."]
        text_encoder_key_prefix = ["text_encoders."]

        def get_model(self, state_dict, prefix="", device=None):
            return _NucleusImage(self, device=device)

        def clip_target(self, state_dict={}):
            pref = self.text_encoder_key_prefix[0]
            detect = _hunyuan_video.llama_detect(
                state_dict, "{}qwen3_8b.transformer.".format(pref))
            return _supported_models_base.ClipTarget(
                _nucleus_te.NucleusImageTokenizer, _nucleus_te.te(**detect))

        def process_unet_state_dict(self, state_dict):
            return {k.replace(".moe_layer.", ".img_mlp."): v
                    for k, v in state_dict.items()}

    _supported_models.NucleusImage = _NucleusImageModel
    try:
        _supported_models.models.insert(
            _supported_models.models.index(_supported_models.QwenImage),
            _NucleusImageModel)
    except (ValueError, AttributeError):
        _supported_models.models.append(_NucleusImageModel)

    # ------------------------------------------------------------------
    # 5. comfy.sd.CLIPType — add NUCLEUS_IMAGE
    # ------------------------------------------------------------------
    _CLIPType = _sd.CLIPType
    if not hasattr(_CLIPType, "NUCLEUS_IMAGE"):
        _existing = {e.value for e in _CLIPType}
        _val = 27
        while _val in _existing:
            _val += 1
        _m = object.__new__(_CLIPType)
        _m._name_ = "NUCLEUS_IMAGE"
        _m._value_ = _val
        _CLIPType._member_map_["NUCLEUS_IMAGE"] = _m
        _CLIPType._value2member_map_[_val] = _m
        _CLIPType.NUCLEUS_IMAGE = _m

    # ------------------------------------------------------------------
    # 6. comfy.sd.load_text_encoder_state_dicts — NUCLEUS_IMAGE path
    # ------------------------------------------------------------------
    _orig_load_te = _sd.load_text_encoder_state_dicts

    def _patched_load_te(state_dicts=[], embedding_directory=None,
                         clip_type=_sd.CLIPType.STABLE_DIFFUSION,
                         model_options={}, disable_dynamic=False):
        nucleus_type = getattr(_sd.CLIPType, "NUCLEUS_IMAGE", None)
        if nucleus_type is not None and clip_type == nucleus_type:
            _orig_klein = _flux_te.klein_te
            _orig_klein_tok = _flux_te.KleinTokenizer8B
            _flux_te.klein_te = lambda model_type=None, **kw: _nucleus_te.te(**kw)
            _flux_te.KleinTokenizer8B = _nucleus_te.NucleusImageTokenizer
            try:
                return _orig_load_te(state_dicts, embedding_directory,
                                     clip_type, model_options, disable_dynamic)
            finally:
                _flux_te.klein_te = _orig_klein
                _flux_te.KleinTokenizer8B = _orig_klein_tok
        return _orig_load_te(state_dicts, embedding_directory,
                             clip_type, model_options, disable_dynamic)

    _sd.load_text_encoder_state_dicts = _patched_load_te

    # ------------------------------------------------------------------
    # 7. CLIPLoader — add nucleus_image to dropdown
    # ------------------------------------------------------------------
    try:
        import nodes as _nodes
        _orig_fn = _nodes.CLIPLoader.__dict__["INPUT_TYPES"].__func__

        @classmethod
        def _patched_it(cls):
            r = _orig_fn(cls)
            lst = r["required"]["type"][0]
            if "nucleus_image" not in lst:
                lst.append("nucleus_image")
            return r

        _nodes.CLIPLoader.INPUT_TYPES = _patched_it
    except Exception as _e2:
        print(f"[comfyui-nucleus] CLIPLoader dropdown patch skipped: {_e2}")

    # ------------------------------------------------------------------
    # 8. comfy.ops — FP8 MoE full-precision fix
    # ------------------------------------------------------------------
    try:
        import comfy.ops as _ops
        for _attr in dir(_ops):
            _obj = getattr(_ops, _attr, None)
            if (isinstance(_obj, type)
                    and issubclass(_obj, torch.nn.Module)
                    and hasattr(_obj, "_full_precision_mm")):
                _orig_lfsd = _obj._load_from_state_dict

                def _fp8_lfsd(self, sd, prefix, lm, strict, mk, uk, em,
                               _o=_orig_lfsd):
                    _o(self, sd, prefix, lm, strict, mk, uk, em)
                    if (not self._full_precision_mm
                            and getattr(self, "quant_format", None)
                            in ("float8_e4m3fn", "float8_e5m2")):
                        lp = ".{}.".format(prefix.rstrip("."))
                        if any(p in lp for p in (
                            ".img_mlp.experts.gate_up_projs.",
                            ".img_mlp.experts.down_projs.",
                            ".img_mlp.shared_expert.",
                            ".img_mlp.gate.",
                        )):
                            self._full_precision_mm = True
                            self._full_precision_mm_config = True

                _obj._load_from_state_dict = _fp8_lfsd
                break
    except Exception as _e3:
        print(f"[comfyui-nucleus] FP8 MoE patch skipped: {_e3}")

    print("[comfyui-nucleus] Full Nucleus Image support loaded (model + patches).")

except Exception as _top_e:
    print(f"[comfyui-nucleus] ERROR during model registration: {_top_e}")
    print("[comfyui-nucleus] NucleusCLIPLoader node still available; "
          "checkpoint loading may not work until error is fixed.")
    import traceback
    traceback.print_exc()
