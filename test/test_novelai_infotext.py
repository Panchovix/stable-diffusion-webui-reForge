"""NovelAI metadata extraction is pure Python and does not require a running WebUI."""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modules.novelai_infotext import convert_nai_prompt, extract_novelai


class TestNovelAIInfotext(unittest.TestCase):
    def test_convert_nai_prompt_weights_and_parentheses(self):
        src = (
            "three quarter view, 3::dark, dark room::, artist:kagto (alterna), "
            "1.0::artist:kida eve::, 0.8::artist:mo (kireinamo)::, -2::shiny skin::, "
            "0::ai-generated::, year 2026"
        )
        self.assertEqual(
            convert_nai_prompt(src),
            r"three quarter view, (dark, dark room:3), artist:kagto \(alterna\), "
            r"artist:kida eve, (artist:mo \(kireinamo\):0.8), (shiny skin:-2), "
            r"(ai-generated:0), year 2026",
        )

    def test_convert_nai_prompt_braces_and_brackets(self):
        self.assertEqual(convert_nai_prompt("{best quality}, [lowres]"), "(best quality:1.05), (lowres:0.95238)")
        self.assertEqual(convert_nai_prompt("{{tag}}"), "(tag:1.1025)")

    def test_extract_novelai_v5_with_character_captions(self):
        comment = {
            "prompt": "bedroom, 3::dark, dark room::, artist:kagto (alterna)",
            "uc": "lowres, 1.2::bad hands::",
            "steps": 28,
            "width": 1216,
            "height": 832,
            "scale": 5.0,
            "seed": 3075157236,
            "sampler": "k_euler_ancestral",
            "noise_schedule": "karras",
            "v4_prompt": {
                "caption": {
                    "base_caption": "bedroom, 3::dark, dark room::, artist:kagto (alterna), ",
                    "char_captions": [
                        {"char_caption": "girl, rover (game), -1::slippers::", "centers": [{"x": 0.5, "y": 0.5}]},
                        {"char_caption": "   ", "centers": [{"x": 0.5, "y": 0.5}]},
                    ],
                },
                "use_coords": False,
            },
            "v4_negative_prompt": {
                "caption": {
                    "base_caption": "lowres, 1.2::bad hands::",
                    "char_captions": [{"char_caption": "pov", "centers": [{"x": 0.5, "y": 0.5}]}],
                },
                "use_coords": False,
            },
        }
        items = {
            "Software": "NovelAI",
            "Source": "NovelAI Diffusion V5 0ADF9AB7",
            "Description": comment["prompt"],
            "Comment": json.dumps(comment),
        }
        fields = extract_novelai(items)
        self.assertEqual(
            fields,
            {
                "Prompt": "bedroom, (dark, dark room:3), artist:kagto \\(alterna\\),\ngirl, rover \\(game\\), (slippers:-1)",
                "Negative prompt": "lowres, (bad hands:1.2)\npov",
                "Steps": 28,
                "CFG scale": 5.0,
                "Seed": 3075157236,
                "Size-1": 1216,
                "Size-2": 832,
                "Sampler": "k_euler_a",
                "Schedule type": "karras",
            },
        )

    def test_extract_novelai_samplers_schedules_and_img2img_strength(self):
        base = {"prompt": "meadow", "uc": "", "steps": 24, "scale": 8.0, "seed": 42, "width": 832, "height": 1216}
        cases = [
            ("k_dpmpp_2m_sde", "karras", "k_dpmpp_2m_sde", "karras"),
            ("k_dpmpp_2s_ancestral", "exponential", "k_dpmpp_2s_a", "exponential"),
            ("k_dpmpp_sde", "polyexponential", "k_dpmpp_sde", "polyexponential"),
            ("k_euler", "native", "k_euler", None),
            ("ddim_v3", "karras", "ddim", None),
        ]
        for raw_sampler, raw_sched, expected_sampler, expected_sched in cases:
            comment = {**base, "sampler": raw_sampler, "noise_schedule": raw_sched, "strength": 0.65}
            fields = extract_novelai({"Software": "NovelAI", "Description": "meadow", "Comment": json.dumps(comment)})
            self.assertEqual(fields["Sampler"], expected_sampler)
            self.assertEqual(fields.get("Schedule type"), expected_sched)
            self.assertEqual(fields["Denoising strength"], 0.65)

    def test_extract_novelai_director_tool_and_malformed(self):
        director = {"Software": "NovelAI", "Comment": json.dumps({"req_type": "colorize", "prompt": "warm sunset"})}
        self.assertEqual(extract_novelai(director), {"Prompt": "warm sunset", "Negative prompt": ""})
        for bad in ({}, {"Software": "Other", "Comment": "{}"}, {"Software": "NovelAI", "Comment": "{bad"}, {"Software": "NovelAI"}):
            with self.subTest(bad=bad):
                self.assertEqual(extract_novelai(bad), {})


if __name__ == "__main__":
    unittest.main()
