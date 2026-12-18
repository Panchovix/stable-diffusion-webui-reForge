"""HuggingFace-compatible call surface for ComfyUI's tokenizers-backed FastTokenizer classes."""
import torch


def install():
    """Extend ComfyUI's FastTokenizer classes with the HF tokenizer surface expected by reForge and extensions."""
    import comfy.text_encoders.tokenizer as comfy_tok

    FastTokenizer = comfy_tok.FastTokenizer
    if getattr(FastTokenizer, "_reforge_compat_installed", False):
        return

    def _first_token_id(self, candidates):
        for tok in candidates:
            tid = self.convert_tokens_to_ids(tok)
            if tid is not None:
                return tid
        return None

    FastTokenizer.bos_token_id = property(
        lambda self: _first_token_id(self, ("<|startoftext|>", "<s>", "<bos>", "<|begin_of_text|>", "<|im_start|>"))
    )
    FastTokenizer.eos_token_id = property(
        lambda self: _first_token_id(self, ("<|endoftext|>", "</s>", "<eos>", "<|end_of_text|>", "<|im_end|>"))
    )
    FastTokenizer.pad_token_id = property(
        lambda self: _first_token_id(self, ("<pad>", "<|pad|>", "<|endoftext|>", "</s>"))
    )

    def _convert_tokens_to_string(self, tokens):
        text = tokens if isinstance(tokens, str) else "".join(str(t) for t in tokens)
        return text.replace("</w>", " ").strip()

    FastTokenizer.convert_tokens_to_string = _convert_tokens_to_string

    orig_call = FastTokenizer.__call__
    FastTokenizer._reforge_orig_call = orig_call

    def _compat_call(
        self,
        text,
        add_special_tokens=True,
        truncation=None,
        max_length=None,
        return_tensors=None,
        return_offsets_mapping=False,
        **kwargs,
    ):
        is_single = isinstance(text, str)
        if is_single and max_length is None and not truncation and return_tensors is None and not return_offsets_mapping:
            return orig_call(self, text, add_special_tokens=add_special_tokens)

        items = [text] if is_single else list(text)
        encs = [self.tokenizer.encode(t, add_special_tokens=add_special_tokens) for t in items]
        ids_list = [enc.ids for enc in encs]
        offsets_list = [list(enc.offsets) for enc in encs] if return_offsets_mapping else None

        if max_length is not None and truncation is not False:
            ids_list = [ids[:max_length] for ids in ids_list]
            if offsets_list is not None:
                offsets_list = [offs[:max_length] for offs in offsets_list]

        if return_tensors == "pt":
            input_ids = torch.tensor(ids_list, dtype=torch.long)
        else:
            input_ids = ids_list[0] if is_single else ids_list

        out = {"input_ids": input_ids}
        if offsets_list is not None:
            out["offset_mapping"] = offsets_list[0] if is_single else offsets_list
        return out

    FastTokenizer.__call__ = _compat_call

    for cls_name in ("FastTokenizer", "CLIPTokenizer", "T5TokenizerFast", "ByT5Tokenizer"):
        cls = getattr(comfy_tok, cls_name, None)
        if cls is None or "decode" not in cls.__dict__:
            continue
        orig_decode = cls.__dict__["decode"]
        cls._reforge_orig_decode = orig_decode

        def _compat_decode(self, token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=None, _orig=orig_decode, **kwargs):
            return _orig(self, token_ids, skip_special_tokens=skip_special_tokens)

        cls.decode = _compat_decode

    FastTokenizer._reforge_compat_installed = True
