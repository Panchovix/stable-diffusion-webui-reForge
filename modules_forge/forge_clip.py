import types
import torch
import comfy.ops as comfy_ops
from comfy import model_management
from comfy.model_patcher import CallbacksMP, LowVramPatch
from comfy.quant_ops import QuantizedTensor
from modules.sd_hijack_clip import FrozenCLIPEmbedderWithCustomWords
from modules import sd_models
from modules.shared import opts


class _RoundedLowVramPatch(LowVramPatch):
    def __call__(self, weight):
        out = super().__call__(weight)
        target_dtype = getattr(self, '_vbar_dtype', out.dtype)
        if target_dtype != out.dtype:
            mod_ref = getattr(self, '_vbar_mod_ref', None)
            if mod_ref is not None:
                mod = mod_ref()
                seed = comfy_ops.comfy.utils.string_to_seed(mod.seed_key) if mod is not None else 0
                out = comfy_ops.comfy.float.stochastic_rounding(out, target_dtype, seed=seed).to(dtype=out.dtype)
            else:
                out = out.to(dtype=target_dtype).to(dtype=out.dtype)
        return out


def _make_vbar_sync_fn(mod, param_key, v_attr):
    import weakref
    mod_ref = weakref.ref(mod)

    def _sync(x):
        m = mod_ref()
        if m is None or isinstance(x, QuantizedTensor):
            return x
        prefetch = getattr(m, '_prefetch', None)
        if prefetch is None or prefetch['resident']:
            return x
        if prefetch['signature'] is not None:
            v = getattr(m, v_attr, None)
            if isinstance(v, QuantizedTensor):
                return v.to(dtype=x.dtype).dequantize()
            if v is not None and v.dtype != x.dtype:
                return v.to(dtype=x.dtype)
            return x
        param = getattr(m, param_key, None)
        if isinstance(param, QuantizedTensor):
            seed = comfy_ops.comfy.utils.string_to_seed(m.seed_key)
            y = param.requantize_from_float(x, scale='recalculate', stochastic_rounding=seed)
            return y.to(dtype=x.dtype).dequantize()
        return x

    _sync._is_vbar_sync_fn = True
    return _sync


def _apply_vbar_lora_rounding(patcher, *_args, **_kwargs):
    if patcher is None or not patcher.is_dynamic() or not patcher.patches:
        return
    import weakref
    for m in patcher.model.modules():
        if not hasattr(m, '_v'):
            continue
        for param_key, v_attr in (('weight', '_v_weight'), ('bias', '_v_bias')):
            lowvram_fn = getattr(m, param_key + '_lowvram_function', None)
            if lowvram_fn is None:
                continue
            param = getattr(m, param_key, None)
            if param is None:
                continue
            if isinstance(param, QuantizedTensor):
                if not getattr(m, '_full_precision_mm', False):
                    continue
                fns = getattr(m, param_key + '_function', None)
                if isinstance(fns, list) and not any(getattr(fn, '_is_vbar_sync_fn', False) for fn in fns):
                    fns.insert(0, _make_vbar_sync_fn(m, param_key, v_attr))
                continue
            model_dtype = getattr(param, '_model_dtype', None) or getattr(m, param_key + '_comfy_model_dtype', None) or param.dtype
            if model_dtype == torch.float32:
                continue
            if isinstance(lowvram_fn, LowVramPatch):
                lowvram_fn._vbar_dtype = model_dtype
                lowvram_fn._vbar_mod_ref = None if model_dtype in (torch.float16, torch.bfloat16) else weakref.ref(m)
                if not isinstance(lowvram_fn, _RoundedLowVramPatch):
                    lowvram_fn.__class__ = _RoundedLowVramPatch


def install_dynamic_vbar_rounding(target=None):
    if target is None:
        target = sd_models.model_data.sd_model
    clip = getattr(getattr(target, 'forge_objects', None), 'clip', target)
    patcher = getattr(clip, 'patcher', None)
    if patcher is None or not hasattr(patcher, 'callbacks'):
        return
    existing = patcher.callbacks.get(CallbacksMP.ON_LOAD, {}).get('vbar_lora_round', ())
    if _apply_vbar_lora_rounding not in existing:
        patcher.add_callback_with_key(CallbacksMP.ON_LOAD, 'vbar_lora_round', _apply_vbar_lora_rounding)
    if patcher.is_dynamic() and patcher.patches:
        _apply_vbar_lora_rounding(patcher)


def clip_device(fallback=None):
    patcher = getattr(getattr(getattr(sd_models.model_data.sd_model, 'forge_objects', None), 'clip', None), 'patcher', None)
    if patcher is not None and getattr(patcher, 'load_device', None) is not None:
        return patcher.load_device
    return fallback if fallback is not None else model_management.text_encoder_device()


def move_clip_to_gpu():
    if sd_models.model_data.sd_model is None:
        print('Error: CLIP called before SD is loaded!')
        return

    install_dynamic_vbar_rounding(sd_models.model_data.sd_model)
    model_management.load_model_gpu(sd_models.model_data.sd_model.forge_objects.clip.patcher)
    return


def move_embeddings(transformer, device):
    # with dynamic VRAM comfy.ops casts the embeddings to the TE dtype from the VBAR, moving them skips that cast
    patcher = getattr(getattr(getattr(sd_models.model_data.sd_model, 'forge_objects', None), 'clip', None), 'patcher', None)
    if patcher is None or not patcher.is_dynamic():
        transformer.text_model.embeddings.to(device)


def hf_outputs(transformer, tokens, index):
    layer = index - 1 if index is not None and index > 0 else index
    x, i, pooled = transformer.text_model(input_tokens=tokens, intermediate_output=layer, final_layer_norm_intermediate=False)
    return types.SimpleNamespace(last_hidden_state=x, hidden_states={index: i}, pooler_output=pooled)


class ClipSlot(torch.nn.Module):
    def __init__(self, tokenizer, transformer, layer, layer_idx, return_pooled=None, text_projection=None):
        super().__init__()
        self.tokenizer = tokenizer
        self.transformer = transformer
        self.layer = layer
        self.layer_idx = layer_idx
        if return_pooled is not None:
            self.return_pooled = return_pooled
        self.max_length = 77
        if text_projection is not None:
            self.text_projection = text_projection


class CLIP_SD_15_L(FrozenCLIPEmbedderWithCustomWords):
    def __init__(self, wrapped, hijack):
        super().__init__(wrapped, hijack)
        self.minimal_clip_skip = 1

    def encode_with_transformers(self, tokens):
        move_clip_to_gpu()
        orig_device = tokens.device
        target_device = clip_device(orig_device)
        tokens_in = tokens.to(target_device) if target_device != orig_device else tokens
        with model_management.cuda_device_context(target_device):
            move_embeddings(self.wrapped.transformer, target_device)
            outputs = hf_outputs(self.wrapped.transformer, tokens_in, -opts.CLIP_stop_at_last_layers)

            if opts.CLIP_stop_at_last_layers > self.minimal_clip_skip:
                z = outputs.hidden_states[-opts.CLIP_stop_at_last_layers] if hasattr(outputs, 'hidden_states') else outputs[1]
                z = self.wrapped.transformer.text_model.final_layer_norm(z)
            else:
                z = outputs.last_hidden_state if hasattr(outputs, 'last_hidden_state') else outputs[0]

        if z.device != orig_device:
            z = z.to(orig_device)
        return z


class CLIP_SD_21_H(FrozenCLIPEmbedderWithCustomWords):
    def __init__(self, wrapped, hijack):
        super().__init__(wrapped, hijack)

        if self.wrapped.layer == "penultimate":
            self.wrapped.layer = "hidden"
            self.wrapped.layer_idx = -2

        self.id_start = 49406
        self.id_end = 49407
        self.id_pad = 0
        self.minimal_clip_skip = 2

    def encode_with_transformers(self, tokens):
        move_clip_to_gpu()
        orig_device = tokens.device
        target_device = clip_device(orig_device)
        tokens_in = tokens.to(target_device) if target_device != orig_device else tokens
        with model_management.cuda_device_context(target_device):
            move_embeddings(self.wrapped.transformer, target_device)
            index = -opts.CLIP_stop_at_last_layers if opts.CLIP_stop_at_last_layers > self.minimal_clip_skip else self.wrapped.layer_idx
            outputs = hf_outputs(self.wrapped.transformer, tokens_in, index)

            if opts.CLIP_stop_at_last_layers > self.minimal_clip_skip:
                z = outputs.hidden_states[-opts.CLIP_stop_at_last_layers] if hasattr(outputs, 'hidden_states') else outputs[1]
                z = self.wrapped.transformer.text_model.final_layer_norm(z)
            elif self.wrapped.layer == "last":
                z = outputs.last_hidden_state if hasattr(outputs, 'last_hidden_state') else outputs[0]
            else:
                z = outputs.hidden_states[self.wrapped.layer_idx] if hasattr(outputs, 'hidden_states') else outputs[1]
                z = self.wrapped.transformer.text_model.final_layer_norm(z)

        if z.device != orig_device:
            z = z.to(orig_device)
        return z


class CLIP_SD_XL_L(FrozenCLIPEmbedderWithCustomWords):
    def __init__(self, wrapped, hijack):
        super().__init__(wrapped, hijack)
        self.minimal_clip_skip = 2

    def encode_with_transformers(self, tokens):
        orig_device = tokens.device
        target_device = clip_device(orig_device)
        tokens_in = tokens.to(target_device) if target_device != orig_device else tokens
        with model_management.cuda_device_context(target_device):
            move_embeddings(self.wrapped.transformer, target_device)
            index = -opts.CLIP_stop_at_last_layers if opts.CLIP_stop_at_last_layers > self.minimal_clip_skip else self.wrapped.layer_idx
            outputs = hf_outputs(self.wrapped.transformer, tokens_in, index)

            if opts.CLIP_stop_at_last_layers > self.minimal_clip_skip:
                z = outputs.hidden_states[-opts.CLIP_stop_at_last_layers] if hasattr(outputs, 'hidden_states') else outputs[1]
            elif self.wrapped.layer == "last":
                z = outputs.last_hidden_state if hasattr(outputs, 'last_hidden_state') else outputs[0]
            else:
                z = outputs.hidden_states[self.wrapped.layer_idx] if hasattr(outputs, 'hidden_states') else outputs[1]

        if z.device != orig_device:
            z = z.to(orig_device)
        return z


class CLIP_SD_XL_G(FrozenCLIPEmbedderWithCustomWords):
    def __init__(self, wrapped, hijack):
        super().__init__(wrapped, hijack)

        if self.wrapped.layer == "penultimate":
            self.wrapped.layer = "hidden"
            self.wrapped.layer_idx = -2

        self.id_start = 49406
        self.id_end = 49407
        self.id_pad = 0
        self.minimal_clip_skip = 2

    def encode_with_transformers(self, tokens):
        orig_device = tokens.device
        target_device = clip_device(orig_device)
        tokens_in = tokens.to(target_device) if target_device != orig_device else tokens
        with model_management.cuda_device_context(target_device):
            move_embeddings(self.wrapped.transformer, target_device)
            index = -opts.CLIP_stop_at_last_layers if opts.CLIP_stop_at_last_layers > self.minimal_clip_skip else self.wrapped.layer_idx
            outputs = hf_outputs(self.wrapped.transformer, tokens_in, index)

            if opts.CLIP_stop_at_last_layers > self.minimal_clip_skip:
                z = outputs.hidden_states[-opts.CLIP_stop_at_last_layers] if hasattr(outputs, 'hidden_states') else outputs[1]
            elif self.wrapped.layer == "last":
                z = outputs.last_hidden_state if hasattr(outputs, 'last_hidden_state') else outputs[0]
            else:
                z = outputs.hidden_states[self.wrapped.layer_idx] if hasattr(outputs, 'hidden_states') else outputs[1]

            pooled_output = outputs.pooler_output if hasattr(outputs, 'pooler_output') else outputs[2]
            pooled_output = self.wrapped.text_projection(pooled_output.float())

        if z.device != orig_device:
            z = z.to(orig_device)
        if pooled_output.device != orig_device:
            pooled_output = pooled_output.to(orig_device)
        z.pooled = pooled_output
        return z
    