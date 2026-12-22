import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules import extra_networks
from modules_forge import refiner_loras


class RefinerLoraRuleTests(unittest.TestCase):
    def test_replace_exact_names_with_all_arguments_and_occurrences(self):
        _, data = extra_networks.parse_prompt(
            "<lora:Style.v2:0.8:1@0,0.5@1:lbw=0,1:expert=low> "
            "<lora:Style.v2:0.4> <lora:Style.v20:0.3> <some_other:Style.v2>"
        )
        result = refiner_loras.apply_rules(data, refiner_loras.parse_rules(" style.V2 = Refined.v2 "))
        self.assertEqual(
            [p.items for p in result["lora"]],
            [["Refined.v2", "0.8", "1@0,0.5@1", "lbw=0,1", "expert=low"], ["Refined.v2", "0.4"], ["Style.v20", "0.3"]],
        )
        self.assertEqual(result["lora"][0].positional, ["Refined.v2", "0.8", "1@0,0.5@1"])
        self.assertEqual(result["lora"][0].refiner_source_name, "Style.v2")
        self.assertEqual(result["lora"][0].named, {"lbw": "0,1", "expert": "low"})
        self.assertEqual(data["lora"][0].items[0], "Style.v2")
        self.assertEqual(result["some_other"][0].items, ["Style.v2"])

    def test_activation_can_mutate_the_copy(self):
        _, data = extra_networks.parse_prompt("<lora:A:0.8:te=1.0> <lora:C:0.5> <other:A:target=1>")
        result = refiner_loras.apply_rules(data, refiner_loras.parse_rules("A=B"))
        result["lora"][0].items[1] = 0.3
        result["lora"][0].positional[1] = 0.3
        result["lora"][0].named["te"] = 0.3
        result["lora"][1].items.clear()
        result["lora"].append(extra_networks.ExtraNetworkParams(["D"]))
        result["other"][0].named["target"] = "2"
        self.assertEqual([p.items for p in data["lora"]], [["A", "0.8", "te=1.0"], ["C", "0.5"]])
        self.assertEqual(data["lora"][0].positional, ["A", "0.8"])
        self.assertEqual(data["lora"][0].named, {"te": "1.0"})
        self.assertEqual(data["other"][0].named, {"target": "1"})

        empty_rules = refiner_loras.parse_rules(" \r\n\t ")
        self.assertIsInstance(empty_rules, tuple)
        self.assertFalse(empty_rules)
        duplicate = refiner_loras.apply_rules(data, empty_rules)
        self.assertEqual(duplicate, data)
        self.assertIsNot(duplicate["lora"][0], data["lora"][0])

    def test_remove_then_replace_then_add(self):
        _, data = extra_networks.parse_prompt("<lora:Red:0.3> <lora:Redder:1> <lora:Blue:0.55>")
        rules = refiner_loras.parse_rules("Blue=Green\n-Green\n-Red\nGreen=Purple\nRed+0.4\nRed+0.2")
        result = refiner_loras.apply_rules(data, rules)
        self.assertEqual([p.items for p in result["lora"]], [["Redder", "1"], ["Purple", "0.55"], ["Red", 0.4], ["Red", 0.2]])

    def test_independent_list_and_addition_from_empty_prompt(self):
        rules = refiner_loras.parse_rules("-*\nAccent+0.75\nPlus+Model+-1e+1")
        _, base = extra_networks.parse_prompt("<lora:Original:1> <something:keeper>")
        result = refiner_loras.apply_rules(base, rules)
        self.assertEqual([p.items for p in result["lora"]], [["Accent", 0.75], ["Plus+Model", -10.0]])
        self.assertEqual(result["something"][0].items, ["keeper"])
        self.assertEqual(result["lora"], refiner_loras.apply_rules(None, rules)["lora"])

    def test_registered_model_names_and_extra_network_aliases(self):
        base_model = types.SimpleNamespace(filename="/models/Real.Name.safetensors")
        refiner_model = types.SimpleNamespace(filename="/models/New.Name.safetensors")
        catalog = types.SimpleNamespace(
            available_networks={"Real.Name": base_model, "other/New.Name": refiner_model},
            available_network_aliases={"Metadata Name": base_model, "Metadata Refiner": refiner_model},
            forbidden_network_aliases={},
        )
        lora = extra_networks.ExtraNetwork("lora")
        _, data = extra_networks.parse_prompt("<lora:Metadata Name:0.4> <lyco:Real.Name:0.7> <other:Metadata Name>")
        with (
            patch.dict(sys.modules, {"networks": catalog}),
            patch.dict(extra_networks.extra_network_registry, {"lora": lora}, clear=True),
            patch.dict(extra_networks.extra_network_aliases, {"lyco": lora}, clear=True),
        ):
            rules = refiner_loras.parse_rules("real.name.SAFETENSORS=metadata refiner\nnew.name.safetensors+0.75")
            result = refiner_loras.apply_rules(data, rules)
        self.assertEqual([p.items for p in result["lora"]], [["Metadata Refiner", "0.4"]])
        self.assertEqual([p.items for p in result["lyco"]], [["Metadata Refiner", "0.7"], ["other/New.Name", 0.75]])
        self.assertEqual(result["other"][0].items, ["Metadata Name"])

    def test_distinct_registered_case_and_ambiguous_aliases(self):
        uppercase = types.SimpleNamespace(filename="/a/File.Name.safetensors")
        lowercase = types.SimpleNamespace(filename="/b/file.name.safetensors")
        catalog = types.SimpleNamespace(
            available_networks={"File.Name": uppercase, "file.name": lowercase},
            available_network_aliases={"Shared": uppercase},
            forbidden_network_aliases={"shared": 1},
        )
        _, data = extra_networks.parse_prompt("<lora:File.Name:1> <lora:file.name:2>")
        with patch.dict(sys.modules, {"networks": catalog}):
            result = refiner_loras.apply_rules(data, refiner_loras.parse_rules("-File.Name\n-Shared\n-FILE.NAME.SAFETENSORS"))
        self.assertEqual([p.items for p in result["lora"]], [["file.name", "2"]])

    def test_malformed_lines_report_location(self):
        for line in ("-", "Base=", "=Refiner", "Base=Refiner=unexpected", "Base+invalid", "Base+", "+0.75",
                     "Base+nan", "Base+-inf", "Base+1e999", "<lora:Base:0.7>", "Just a name"):
            with self.subTest(line=line), self.assertRaisesRegex(ValueError, r"Line 3:"):
                refiner_loras.parse_rules("Good+0.75\n\n" + line)


if __name__ == "__main__":
    unittest.main()
