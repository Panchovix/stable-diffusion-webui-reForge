import types
import torch
from modules.sd_hijack_clip import FrozenCLIPEmbedderWithCustomWords
from comfy import model_management
from modules import sd_models
from modules.shared import opts


def move_clip_to_gpu():
    if sd_models.model_data.sd_model is None:
        print('Error: CLIP called before SD is loaded!')
        return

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
        move_embeddings(self.wrapped.transformer, tokens.device)
        outputs = hf_outputs(self.wrapped.transformer, tokens, -opts.CLIP_stop_at_last_layers)

        if opts.CLIP_stop_at_last_layers > self.minimal_clip_skip:
            z = outputs.hidden_states[-opts.CLIP_stop_at_last_layers] if hasattr(outputs, 'hidden_states') else outputs[1]
            z = self.wrapped.transformer.text_model.final_layer_norm(z)
        else:
            z = outputs.last_hidden_state if hasattr(outputs, 'last_hidden_state') else outputs[0]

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
        move_embeddings(self.wrapped.transformer, tokens.device)
        index = -opts.CLIP_stop_at_last_layers if opts.CLIP_stop_at_last_layers > self.minimal_clip_skip else self.wrapped.layer_idx
        outputs = hf_outputs(self.wrapped.transformer, tokens, index)

        if opts.CLIP_stop_at_last_layers > self.minimal_clip_skip:
            z = outputs.hidden_states[-opts.CLIP_stop_at_last_layers] if hasattr(outputs, 'hidden_states') else outputs[1]
            z = self.wrapped.transformer.text_model.final_layer_norm(z)
        elif self.wrapped.layer == "last":
            z = outputs.last_hidden_state if hasattr(outputs, 'last_hidden_state') else outputs[0]
        else:
            z = outputs.hidden_states[self.wrapped.layer_idx] if hasattr(outputs, 'hidden_states') else outputs[1]
            z = self.wrapped.transformer.text_model.final_layer_norm(z)

        return z


class CLIP_SD_XL_L(FrozenCLIPEmbedderWithCustomWords):
    def __init__(self, wrapped, hijack):
        super().__init__(wrapped, hijack)
        self.minimal_clip_skip = 2

    def encode_with_transformers(self, tokens):
        move_embeddings(self.wrapped.transformer, tokens.device)
        index = -opts.CLIP_stop_at_last_layers if opts.CLIP_stop_at_last_layers > self.minimal_clip_skip else self.wrapped.layer_idx
        outputs = hf_outputs(self.wrapped.transformer, tokens, index)

        if opts.CLIP_stop_at_last_layers > self.minimal_clip_skip:
            z = outputs.hidden_states[-opts.CLIP_stop_at_last_layers] if hasattr(outputs, 'hidden_states') else outputs[1]
        elif self.wrapped.layer == "last":
            z = outputs.last_hidden_state if hasattr(outputs, 'last_hidden_state') else outputs[0]
        else:
            z = outputs.hidden_states[self.wrapped.layer_idx] if hasattr(outputs, 'hidden_states') else outputs[1]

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
        move_embeddings(self.wrapped.transformer, tokens.device)
        index = -opts.CLIP_stop_at_last_layers if opts.CLIP_stop_at_last_layers > self.minimal_clip_skip else self.wrapped.layer_idx
        outputs = hf_outputs(self.wrapped.transformer, tokens, index)

        if opts.CLIP_stop_at_last_layers > self.minimal_clip_skip:
            z = outputs.hidden_states[-opts.CLIP_stop_at_last_layers] if hasattr(outputs, 'hidden_states') else outputs[1]
        elif self.wrapped.layer == "last":
            z = outputs.last_hidden_state if hasattr(outputs, 'last_hidden_state') else outputs[0]
        else:
            z = outputs.hidden_states[self.wrapped.layer_idx] if hasattr(outputs, 'hidden_states') else outputs[1]

        pooled_output = outputs.pooler_output if hasattr(outputs, 'pooler_output') else outputs[2]
        pooled_output = self.wrapped.text_projection(pooled_output.float())
        z.pooled = pooled_output
        return z
    