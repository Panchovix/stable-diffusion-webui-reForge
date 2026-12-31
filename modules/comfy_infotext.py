"""Read a single ComfyUI sampling branch from PNG metadata, without loading nodes."""

_SAMPLERS = {"KSampler", "KSamplerAdvanced"}
_LATENTS = {"EmptyLatentImage", "EmptySD3LatentImage", "EmptyFlux2LatentImage"}
_PRIMITIVES = {"PrimitiveNode", "PrimitiveString", "PrimitiveStringMultiline", "PrimitiveInt", "PrimitiveFloat"}
_WIDGETS = {
    "KSampler": "seed control_after_generate steps cfg sampler_name scheduler denoise",
    "KSamplerAdvanced": "add_noise noise_seed control_after_generate steps cfg sampler_name scheduler start_at_step end_at_step return_with_leftover_noise",
    "Seed (rgthree)": "seed",
    "CLIPTextEncode": "text",
    "CLIPTextEncodeSDXL": "width height crop_w crop_h target_width target_height text_g text_l",
    "CLIPSetLastLayer": "stop_at_clip_layer",
    "CLIPLoader": "clip_name",
    "UNETLoader": "unet_name",
    "CheckpointLoaderSimple": "ckpt_name",
    "CheckpointLoader": "config_name ckpt_name",
    "VAELoader": "vae_name",
    "LoraLoader": "lora_name strength_model strength_clip",
    "LoraLoaderModelOnly": "lora_name strength_model",
    "ModelSamplingAuraFlow": "shift",
    "ModelSamplingSD3": "shift",
    "SkipLayerGuidanceDiTSimple": "double_layers single_layers start_percent end_percent",
    "LatentUpscaleBy": "upscale_method scale_by",
    **dict.fromkeys(_PRIMITIVES, "value"),
    **dict.fromkeys(_LATENTS, "width height"),
}


def _workflow_nodes(workflow):
    """Translate LiteGraph widgets and edges into API-style inputs."""
    if len(workflow["nodes"]) > 1024 or len(workflow.get("links", [])) > 8192:
        raise ValueError
    links = {}
    for link in workflow.get("links", []):
        if isinstance(link, dict):
            link = [link["id"], link["origin_id"], link["origin_slot"]]
        if link[0] in links:
            raise ValueError("Duplicate link")
        links[link[0]] = [str(link[1]), link[2]]

    result = {}
    for node in workflow["nodes"]:
        kind = node["type"]
        mode = node.get("mode", 0)
        if mode not in (0, 4):
            continue
        widgets = node.get("widgets_values", [])
        keys = _WIDGETS.get(kind, "").split()
        inputs = dict(zip(keys, widgets)) if isinstance(widgets, list) else {}
        if kind == "Lora Loader Stack (rgthree)" and isinstance(widgets, list):
            inputs["stack"] = list(zip(widgets[0::2], widgets[1::2]))
        inputs.update(node.get("widgets_values_named") or {})
        sockets = node.get("inputs", [])
        for socket in sockets:
            if socket.get("link") is not None:
                # A linked widget can still contain its old, unconnected value.
                inputs[socket["name"]] = links.get(socket["link"])
        if mode == 4:
            # Bypass only an unambiguous input of the selected output's type.
            bypass = {}
            if len(sockets) > 64 or len(node.get("outputs", [])) > 64:
                raise ValueError
            for slot, output in enumerate(node.get("outputs", [])):
                matches = [s["name"] for s in sockets if s.get("type") == output.get("type")]
                if len(matches) == 1:
                    bypass[slot] = inputs.get(matches[0])
            kind, inputs = "Bypass", bypass
        node_id = str(node["id"])
        if node_id in result:
            raise ValueError("Duplicate node")
        result[node_id] = (kind, inputs)
    return result


class _Graph:
    def __init__(self, nodes):
        self.nodes = nodes

    def kind(self, node):
        return self.nodes.get(node, ("", {}))[0]

    def input(self, node, key):
        return self.nodes.get(node, ("", {}))[1].get(key)

    def source(self, node, key):
        link = self.input(node, key)
        for _ in range(64):
            if not isinstance(link, list) or len(link) != 2:
                return None
            if type(link[0]) not in (str, int) or type(link[1]) is not int or link[1] < 0:
                return None
            origin, slot = str(link[0]), link[1]
            kind = self.kind(origin)
            if kind not in ("Reroute", "Bypass"):
                return origin if kind else None
            link = self.input(origin, "" if kind == "Reroute" else slot)
        raise ValueError("Circular or excessive routing")

    def value(self, node, key):
        value = self.input(node, key)
        if isinstance(value, list):
            origin = self.source(node, key)
            kind = self.kind(origin)
            if kind == "Seed (rgthree)":
                value = self.input(origin, "seed")
            elif kind in _PRIMITIVES:
                value = self.input(origin, "value")
        return value if type(value) in (str, int, float) else None

    def chain(self, node, key):
        for _ in range(64):
            node = self.source(node, key)
            if node is None:
                return
            yield node
        raise ValueError("Circular or excessive node chain")

    def output(self):
        # A preview may show an intermediate branch. Prefer an actual save.
        def find(kinds):
            return {node for node in self.nodes if self.kind(node) in kinds}

        outputs = find({"SaveImage", "Save Image (LoraManager)"}) or find({"PreviewImage"})
        decoders = {self.source(node, "images") for node in outputs} if outputs else find({"VAEDecode", "VAEDecodeTiled"})
        if decoders:
            decoder, = decoders
            if self.kind(decoder) not in {"VAEDecode", "VAEDecodeTiled"}:
                return None, None
            return self.source(decoder, "samples"), self.source(decoder, "vae")
        sampler, = find(_SAMPLERS)
        return sampler, None

    def sample(self, sampler, hires=False):
        def text(key):
            encoder = self.source(sampler, key)
            if self.kind(encoder) == "CLIPTextEncode":
                return self.value(encoder, "text")
            if self.kind(encoder) == "CLIPTextEncodeSDXL":
                text_g = self.value(encoder, "text_g")
                text_l = self.value(encoder, "text_l")
                if not text_g or not text_l or text_g == text_l:
                    return text_g or text_l
            return None

        return {
            "Hires prompt" if hires else "Prompt": text("positive"),
            "Hires negative prompt" if hires else "Negative prompt": text("negative"),
            "Hires steps" if hires else "Steps": self.value(sampler, "steps"),
            "Hires sampler" if hires else "Sampler": self.value(sampler, "sampler_name"),
            "Hires schedule type" if hires else "Schedule type": self.value(sampler, "scheduler"),
            "Hires CFG Scale" if hires else "CFG scale": self.value(sampler, "cfg"),
        }

    def extract(self):
        sampler, vae = self.output()
        if self.kind(sampler) not in _SAMPLERS:
            return {}
        latent = self.source(sampler, "latent_image")
        params = {}
        if self.kind(latent) == "LatentUpscaleBy":
            base = self.source(latent, "samples")
            if self.kind(base) not in _SAMPLERS or self.source(base, "model") != self.source(sampler, "model"):
                return {}
            params = self.sample(sampler, hires=True)
            if self.kind(sampler) == "KSamplerAdvanced":
                steps = params["Hires steps"]
                start = self.value(sampler, "start_at_step")
                end = self.value(sampler, "end_at_step")
                if self.value(sampler, "add_noise") != "enable" or not 0 <= start < steps <= end:
                    return {}
                # Advanced slices a full schedule. KSampler already specifies
                # the effective step count and expands its own schedule.
                params["Hires steps"] = steps - start
                params["Denoising strength"] = (steps - start) / steps
            else:
                params["Denoising strength"] = self.value(sampler, "denoise")
            params["Hires upscale"] = self.value(latent, "scale_by")
            params["Hires upscaler"] = {
                "bilinear": "Latent", "bicubic": "Latent (bicubic)", "nearest-exact": "Latent (nearest-exact)",
            }.get(self.value(latent, "upscale_method"))
            sampler = base
            latent = self.source(base, "latent_image")

        if self.kind(latent) in _SAMPLERS or self.kind(latent) == "LatentUpscaleBy":
            return {}  # More sampling passes than we can represent.
        params.update(self.sample(sampler))
        for key in ("Hires prompt", "Hires negative prompt"):
            if params.get(key) == params.get(key[6:].capitalize()):
                params.pop(key, None)
        params["Seed"] = self.value(sampler, "seed" if self.kind(sampler) == "KSampler" else "noise_seed")
        if self.kind(latent) in _LATENTS:
            params["Size-1"] = self.value(latent, "width")
            params["Size-2"] = self.value(latent, "height")
        if self.kind(vae) == "VAELoader":
            params["VAE"] = self.value(vae, "vae_name")

        for node in self.chain(self.source(sampler, "positive"), "clip"):
            if self.kind(node) == "CLIPLoader":
                params["Text encoder"] = self.value(node, "clip_name")
            elif self.kind(node) == "CLIPSetLastLayer":
                layer = self.value(node, "stop_at_clip_layer")
                if isinstance(layer, int) and layer < 0:
                    params["Clip skip"] = -layer

        loras = []
        for node in self.chain(sampler, "model"):
            kind = self.kind(node)
            if kind in ("CheckpointLoader", "CheckpointLoaderSimple", "UNETLoader"):
                params["Model"] = self.value(node, "unet_name" if kind == "UNETLoader" else "ckpt_name")
            elif kind in ("LoraLoader", "LoraLoaderModelOnly"):
                clip = self.value(node, "strength_clip") if kind == "LoraLoader" else 0
                name, strength = self.value(node, "lora_name"), self.value(node, "strength_model")
                if isinstance(name, str) and strength is not None and clip is not None:
                    loras.append((name, strength, clip))
            elif kind == "Lora Loader Stack (rgthree)":
                for name, weight in reversed(self.input(node, "stack") or ()):
                    if isinstance(name, str) and name not in ("None", "") and type(weight) in (int, float) and weight:
                        loras.append((name, weight, weight))
            elif kind in ("ModelSamplingAuraFlow", "ModelSamplingSD3"):
                params["Shift"] = self.value(node, "shift")
            elif kind == "SkipLayerGuidanceDiTSimple":
                double = self.value(node, "double_layers")
                single = self.value(node, "single_layers")
                if double or single:
                    params.update(slg_enabled=True, slg_mode="Simple (Uncond only)",
                                  slg_double_layers=double or "", slg_single_layers=single or "",
                                  slg_start_percent=self.value(node, "start_percent"),
                                  slg_end_percent=self.value(node, "end_percent"))
        if loras:
            params["loras"] = loras[::-1]
        return {key: value for key, value in params.items() if value is not None}


def extract_comfy(prompt, workflow):
    """Prefer the executed API graph over editor state. Never combine branches."""
    try:
        if isinstance(prompt, dict) and 0 < len(prompt) <= 1024:
            nodes = {str(key): (node["class_type"], node.get("inputs", {}))
                     for key, node in prompt.items() if isinstance(node, dict) and "class_type" in node}
            if any(kind in _SAMPLERS for kind, _ in nodes.values()):
                return _Graph(nodes).extract()
        if isinstance(workflow, dict):
            return _Graph(_workflow_nodes(workflow)).extract()
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError, RecursionError):
        # Incomplete metadata, malformed edges or multiple distinct outputs.
        pass
    return {}
