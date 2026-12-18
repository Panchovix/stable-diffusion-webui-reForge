"""Unit tests for HuggingFace tokenizer compatibility on ComfyUI's FastTokenizer classes."""
import os
import sys
import unittest

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)


def _install_compat():
    from modules_forge.compat import tokenizer_compat

    tokenizer_compat.install()


class TestComfyTokenizerCompat(unittest.TestCase):
    def test_clip_tokenizer_hf_compat_and_parity(self):
        _install_compat()
        from comfy.text_encoders.tokenizer import CLIPTokenizer

        tok_dir = os.path.join(REPO, "comfy", "sd1_tokenizer")
        tok = CLIPTokenizer.from_pretrained(tok_dir)

        self.assertEqual(tok.bos_token_id, 49406)
        self.assertEqual(tok.eos_token_id, 49407)
        self.assertEqual(tok.pad_token_id, 49407)

        # Single-string fast path (ComfyUI default call)
        self.assertEqual(tok("a cat", add_special_tokens=False), {"input_ids": [320, 2368]})

        # Batch list call with truncation=False (modules/sd_hijack_clip.py:366)
        batch = tok(["a cat", "a dog"], truncation=False, add_special_tokens=False)["input_ids"]
        self.assertEqual(batch, [[320, 2368], [320, 1929]])

        # Textual inversion init_text call with max_length + return_tensors="pt" (modules/sd_hijack_clip.py:383)
        ids_pt = tok("a cat dog", max_length=2, return_tensors="pt", add_special_tokens=False)["input_ids"]
        self.assertIsInstance(ids_pt, torch.Tensor)
        self.assertEqual(tuple(ids_pt.shape), (1, 2))
        self.assertEqual(ids_pt.tolist(), [[320, 2368]])

        # decode() accepting clean_up_tokenization_spaces kwarg
        decoded = tok.decode([320, 2368], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        self.assertEqual(decoded, "a cat")

        # convert_tokens_to_string (modules/sd_hijack_clip_old.py:55)
        self.assertEqual(tok.convert_tokens_to_string(["a</w>", "cat</w>"]), "a cat")
        self.assertEqual(tok.convert_tokens_to_string("a</w>cat</w>"), "a cat")

        # Exact token parity with transformers.CLIPTokenizer when available
        try:
            from transformers import CLIPTokenizer as HFCLIPTokenizer
        except ImportError:
            return
        hf = HFCLIPTokenizer.from_pretrained(tok_dir)
        for text in (
            "a cat, (masterpiece:1.2), 1girl, solo",
            "UPPERCASE   multiple   spaces! café",
            "l'arachel \\(fire emblem\\), :3, [blue|red]",
            "",
        ):
            self.assertEqual(
                tok([text], truncation=False, add_special_tokens=False)["input_ids"],
                hf([text], truncation=False, add_special_tokens=False)["input_ids"],
            )

    def test_qwen2_tokenizer_negpip_batch_offsets_and_decode(self):
        _install_compat()
        from comfy.text_encoders.tokenizer import Qwen2Tokenizer

        qwen_dir = os.path.join(REPO, "comfy", "text_encoders", "qwen25_tokenizer")
        if not os.path.isdir(qwen_dir):
            self.skipTest("qwen25_tokenizer assets missing")

        tok = Qwen2Tokenizer.from_pretrained(qwen_dir)
        templated = "<|im_start|>user\na smiling fox in snow<|im_end|>\n<|im_start|>assistant\n"

        # neo-krea2-negpip templated_ids / raw_ids batch call
        batch_ids = tok([templated, "red apple"], add_special_tokens=False)["input_ids"]
        self.assertIsInstance(batch_ids, list)
        self.assertEqual(len(batch_ids), 2)
        self.assertTrue(all(isinstance(row, list) and len(row) > 0 for row in batch_ids))

        # neo-krea2-negpip reported_offsets call
        encoded = tok([templated], return_offsets_mapping=True, add_special_tokens=False)
        ids = encoded["input_ids"][0]
        offsets = encoded["offset_mapping"][0]
        self.assertEqual(ids, batch_ids[0])
        self.assertEqual(len(offsets), len(ids))
        self.assertEqual(offsets[0][0], 0)
        self.assertEqual(offsets[-1][1], len(templated))

        # neo-krea2-negpip _decoded_offsets fallback call
        reconstructed = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        self.assertEqual(reconstructed, templated)

    def test_t5_and_byt5_decode_accepts_cleanup_kwarg(self):
        _install_compat()
        from comfy.text_encoders.tokenizer import ByT5Tokenizer, T5TokenizerFast

        byt5_dir = os.path.join(REPO, "comfy", "text_encoders", "byt5_tokenizer")
        if os.path.isdir(byt5_dir):
            btok = ByT5Tokenizer.from_pretrained(byt5_dir)
            ids = btok("hello")["input_ids"]
            self.assertEqual(btok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False), "hello")

        t5_dir = os.path.join(REPO, "comfy", "text_encoders", "t5_tokenizer")
        if os.path.isdir(t5_dir):
            ttok = T5TokenizerFast.from_pretrained(t5_dir)
            self.assertIsNotNone(ttok.eos_token_id)
            ids = ttok(["hello world"], add_special_tokens=False)["input_ids"][0]
            self.assertIsInstance(ttok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False), str)


if __name__ == "__main__":
    unittest.main()
