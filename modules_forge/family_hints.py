CLIPTYPE = {
    'MOSSImage': 'MOSS_IMAGE',
    'Krea2': 'KREA2',
    'Flux': 'FLUX',
    'FluxSchnell': 'FLUX',
    'FluxInpaint': 'FLUX',
    'Flux2': 'FLUX2',
    'LTXAV': 'LTXV',
    'MiniMaxH3Image': 'MINIMAX',
    'HunyuanImage21': 'HUNYUAN_IMAGE',
}

# lowercase names that refer to a family in code, read by tools/comfy_sync.py nofam-regex
IDENTIFIERS = ('anima', 'moss_image', 'krea2', 'minimax', 'minimax_h3', 'ltxav', 'ltxv')

# recipe keys of HINTS: function in modules_forge/comfy_recipes, what it applies to, the argument a bare value fills, the
# arguments the CFG of the request fills, for a frame or guide recipe the frames it takes and the recipes its images go
# through, and for a guide recipe the most stages it runs in, its sampler recipe and the recipe that crops its guides,
# whether a video recipe takes reference images, and the choices of an argument that is a list in the node
RECIPES = {
    'slg': {'function': 'slg.skip_layer_guidance_dit_simple', 'applies_to': 'unet'},
    'edit': {'function': 'moss_image.text_encode_moss_image_edit', 'applies_to': 'encode', 'value': 'edit_format'},
    'reference_latent': {'function': 'edit_model.reference_latent', 'applies_to': 'cond'},
    'qwen_edit_plus': {'function': 'qwen.text_encode_qwen_image_edit_plus', 'applies_to': 'encode'},
    'style_ref': {
        'function': 'flux.flux_kontext_multi_reference_latent_method', 'applies_to': 'cond', 'value': 'reference_latents_method',
        'choices': {'reference_latents_method': ('offset', 'index', 'uxo/uno', 'index_timestep_zero', 'index_timestep_zero_isolated', 'index_timestep_zero_text_start')},
    },
    'enhancer': {'function': 'textgen.text_generate_v2', 'applies_to': 'prompt'},
    'shift_av': {'function': 'minimax_h3.minimax_h3_sigma_shift', 'applies_to': 'unet'},
    'fl2va': {'function': 'minimax_h3.minimax_h3_image_to_video', 'applies_to': 'video'},
    'image_pdd': {'function': 'minimax_h3.minimax_h3_image_conditioning', 'applies_to': 'image'},
    'ref2va': {'function': 'minimax_h3.minimax_h3_reference_to_video', 'applies_to': 'video', 'references': True},
    'lt_conditioning': {'function': 'lt.ltxv_conditioning', 'applies_to': 'conditioning'},
    'lt_audio_decode': {'function': 'lt_audio.ltxv_audio_vae_decode', 'applies_to': 'audio'},
    'lt_video_latent': {'function': 'lt.empty_ltxv_latent_video', 'applies_to': 'latent'},
    'lt_audio_latent': {'function': 'lt_audio.ltxv_empty_latent_audio', 'applies_to': 'latent'},
    'lt_concat': {'function': 'lt.ltxv_concat_av_latent', 'applies_to': 'latent'},
    'lt_separate': {'function': 'lt.ltxv_separate_av_latent', 'applies_to': 'latent'},
    'manual_sigmas': {'function': 'custom_sampler.manual_sigmas', 'applies_to': 'sigmas'},
    'lt_scheduler': {'function': 'lt.ltxv_scheduler', 'applies_to': 'sigmas'},
    'lt_dual_cfg': {'function': 'lt_guider.dual_cfg_guider', 'applies_to': 'guider', 'cfg': ('video_cfg', 'audio_cfg')},
    'lt_stages': {'function': 'lt_upsampler.ltxv_latent_upsampler', 'applies_to': 'stages', 'value': 'stages'},
    'i2v': {'function': 'lt.ltxv_img_to_video_inplace', 'applies_to': 'frame', 'frames': ('first_frame',), 'images': ('i2v_resize', 'lt_preprocess')},
    'i2v_resize': {'function': 'post_processing.scale_longer_dimension', 'applies_to': 'frame_image'},
    'lt_preprocess': {'function': 'lt.ltxv_preprocess', 'applies_to': 'frame_image'},
    'flf2v': {
        'function': 'lt.ltxv_add_guide', 'applies_to': 'guide', 'frames': ('first_frame', 'last_frame'), 'images': ('flf2v_resize', 'lt_preprocess'),
        'stages': 1, 'sampler': 'flf2v_sampler', 'crop': 'lt_crop_guides',
    },
    'flf2v_resize': {'function': 'post_processing.scale_dimensions', 'applies_to': 'frame_image'},
    'flf2v_sampler': {'function': 'custom_sampler.sampler_euler_ancestral', 'applies_to': 'sampler'},
    'lt_crop_guides': {'function': 'lt.ltxv_crop_guides', 'applies_to': 'latent'},
    'controlnet_apply': {'function': 'controlnet_apply.apply_controlnet', 'applies_to': 'control'},
    # model patches of a ControlNet unit: the keys ModelPatchLoader tests for the patch and the argument of the image
    'lllite': {'function': 'model_patch.anima_lllite_apply', 'applies_to': 'patch', 'keys': ('lllite_conditioning1.conv1.weight',)},
    'fun_control': {'function': 'model_patch.diffsynth_controlnet', 'applies_to': 'patch', 'keys': ('control_all_x_embedder.2-1.weight',)},
    'h3_fun': {
        'function': 'minimax_h3.minimax_h3_fun_controlnet_apply', 'applies_to': 'patch', 'image': 'control_video',
        'keys': ('control_proj_in.weight', 'control_blocks.0.adaln_proj.linear.weight', 'control_blocks.0.after_proj.weight', 'control_blocks.0.before_proj.weight',
                 'control_blocks.0.attn.qkv_proj.weight', 'control_blocks.0.attn.q_norm.weight', 'control_blocks.0.mlp.fc1.weight'),
    },
}

# ControlNet loaders of comfy.controlnet that read no model config from the file, by the kind of
# model_index.control_kind, and the class they are made for
CONTROLNET_CLASS = {'sd35': 'SD3', 'qwen_fun': 'QwenImage', 'cascade': 'Stable_Cascade_C'}

REJECTED = {
    'nf4': 'bitsandbytes NF4 is not supported: the pinned ComfyUI has no NF4 layers, use a bf16, fp8 or nvfp4 file',
    'svdquant': 'SVDQuant is not supported: the pinned ComfyUI has no SVDQuant layers',
    'gguf': 'GGUF is not supported yet: the pinned ComfyUI does not load GGUF files',
}

HINTS = {
    'Anima': {
        'label': 'Anima',
        'kind': 'image',
        'text_route': 'weighted',
        'defaults': {'steps': 30, 'cfg': 4.0, 'sampler': 'euler', 'scheduler': 'simple'},
        'variants': {'turbo': {'match': 'turbo', 'defaults': {'steps': 8, 'cfg': 1.0}}},
        'roles': {'text_encoder': 'qwen_3_06b_base', 'vae': 'qwen_image_vae'},
        'forbidden': {'net.anima_v2_connector.': 'Anima 3.8B (anima_v2_connector) is not supported yet'},
        'recipes': ('lllite',),
        'compile_verified': False,
        'verified': False,
    },
    'MOSSImage': {
        'label': 'MOSS-Image',
        'text_route': 'literal',
        'size_multiple': 16,
        'defaults': {
            'steps': 25, 'cfg': 2.5, 'sampler': 'er_sde', 'scheduler': 'simple',
            'recipes': {'slg': {'double_layers': '', 'single_layers': '22', 'start_percent': 0.0, 'end_percent': 0.5}, 'edit': {'edit_format': 'Moss-Image-Edit'}},
        },
        'recipes': ('slg', 'edit', 'enhancer'),
        'roles': {'text_encoder': 'qwen3.5_9b_bf16', 'vae': 'flux2-vae_small'},
        'compile_verified': False,
        'verified': False,
    },
    'Krea2': {
        'label': 'Krea 2',
        'kind': 'image',
        'text_route': 'literal',
        'size_multiple': 16,
        'defaults': {
            'steps': 8, 'cfg': 1.0, 'sampler': 'euler', 'scheduler': 'simple',
            'recipes': {'qwen_edit_plus': {}, 'style_ref': {'reference_latents_method': 'index_timestep_zero'}},
        },
        'variants': {
            'turbo': {'match': 'turbo', 'defaults': {'steps': 8, 'cfg': 1.0, 'shift': 1.15}},
            # mu of upstream, linear in the 16x16 px image tokens: x1 and x2 are the tokens of 256x256 and 1280x1280
            'raw': {
                'match': 'raw', 'defaults': {'steps': 52, 'cfg': 4.5}, 'mu_by_resolution': {'mu_min': 0.5, 'mu_max': 1.15, 'x1': 256, 'x2': 6400},
                # declared data that nothing reads yet: a request with <lora:krea2_turbo_lora_rank_64_bf16:1> on Raw sends these defaults itself
                'recipe_lora': {'name': 'krea2_turbo_lora_rank_64_bf16', 'strength': 1.0, 'defaults': {'steps': 8, 'cfg': 1.0, 'shift': 1.15, 'mu_by_resolution': False}},
            },
        },
        'recipes': ('qwen_edit_plus', 'style_ref', 'enhancer'),
        'roles': {'text_encoder': 'qwen3vl_4b_fp8_scaled', 'vae': 'qwen_image_vae'},
        'compile_verified': False,
        'verified': False,
    },
    'MiniMaxH3': {
        'label': 'MiniMax H3',
        'kind': 'av',
        'text_route': 'literal',
        'size_multiple': 32,
        'frames_rule': {'step': 17, 'offset': 5, 'fps': 24},
        'max_batch': 1,
        'seed_required': True,
        'defaults': {'steps': 20, 'cfg': 1.0, 'sampler': 'res_multistep', 'scheduler': 'simple', 'recipes': {'fl2va': {}}},
        'variants': {'fl2va': {'match': 'fl2va'}, 'ref2va': {'match': 'ref2va', 'recipe': 'ref2va'}},
        'recipes': ('shift_av', 'fl2va', 'ref2va', 'h3_fun'),
        'roles': {'text_encoder': 'qwen3vl_32b_minimax_h3_int8_convrot', 'vae': 'minimax_h3_video_vae_fp16', 'audio_vae': 'minimax_h3_audio_vae_fp32'},
        'compile_verified': False,
        'verified': False,
    },
    'MiniMaxH3Image': {
        'label': 'MiniMax H3 Image',
        'kind': 'image',
        'text_route': 'literal',
        'size_multiple': 32,
        'max_batch': 1,
        'defaults': {'steps': 6, 'cfg': 1.0, 'sampler': 'euler', 'scheduler': 'simple', 'recipes': {'image_pdd': {}}},
        'recipes': ('image_pdd',),
        'roles': {'text_encoder': 'qwen3vl_32b_minimax_h3_int8_convrot', 'vae': 'minimax_h3_image_vae_fp16'},
        'required': {'diffusion_model': 'config'},
        'compile_verified': False,
        'verified': False,
    },
    'LTXAV': {
        'label': 'LTX-2',
        'kind': 'av',
        'nested': True,
        'te_expected': 'lt.ltxav_te',
        'text_route': 'literal',
        'size_multiple': 64,
        'frames_rule': {'step': 8, 'offset': 1, 'fps': 24},
        'shift_kind': 'table',
        'defaults': {
            'steps': 8, 'cfg': 1.0, 'sampler': 'euler_ancestral',
            'recipes': {
                'lt_conditioning': {}, 'manual_sigmas': {}, 'lt_dual_cfg': {}, 'lt_stages': {},
                'i2v': {'strength': (0.7, 1.0)}, 'i2v_resize': {'longer_size': 1536, 'scale_method': 'lanczos'}, 'lt_preprocess': {'img_compression': 18},
                'flf2v': {'strength': 0.7}, 'flf2v_resize': {'scale_method': 'nearest-exact', 'crop': 'center'}, 'flf2v_sampler': {'eta': 0.0, 's_noise': 1.0},
            },
        },
        'variants': {
            'distilled': {'match': 'distilled', 'defaults': {'steps': 8, 'cfg': 1.0}, 'stage_steps': [8, 3]},
            'dev': {
                'match': 'dev',
                'defaults': {
                    'steps': 8, 'cfg': 3.0,
                    'recipes': {'manual_sigmas': None, 'lt_scheduler': {'max_shift': 2.05, 'base_shift': 0.95, 'stretch': True, 'terminal': 0.1}, 'lt_dual_cfg': {'audio_cfg': 7.0}, 'lt_stages': None},
                },
                'stage_lora': 'ltx-2.5-22b-distilled-lora-450-bf16',
            },
        },
        'recipes': ('lt_conditioning', 'manual_sigmas', 'lt_scheduler', 'lt_dual_cfg', 'lt_stages', 'i2v', 'i2v_resize', 'lt_preprocess', 'flf2v', 'flf2v_resize', 'flf2v_sampler'),
        'stages': {
            'latent': ('lt_video_latent', 'lt_audio_latent'), 'concat': 'lt_concat', 'separate': 'lt_separate', 'scale': 2,
            'sigmas': ('1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0', '0.85, 0.725, 0.4219, 0.0'), 'noise_seeds': (None, 42),
        },
        'decode_tiled': {'tile_size': 512, 'overlap': 64, 'temporal_size': 64, 'temporal_overlap': 16},
        'roles': {
            'text_encoder': 'gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot',
            'vae': 'ltx-2.5-video-vae-bf16',
            'audio_vae': 'ltx-2.5-audio-vae-bf16',
            'latent_upscaler': 'ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0',
        },
        'audio_decode': 'lt_audio_decode',
        'required': {'diffusion_model': 'config', 'audio_vae': 'config'},
        'compile_verified': False,
        'verified': False,
    },
    'ZImage': {'recipes': ('fun_control',)},
    'SAM3': {'kind': 'other'},
    'SAM31': {'kind': 'other'},
    'RT_DETR_v4': {'kind': 'other'},
    'DepthAnything3': {'kind': 'other'},
    'Trellis2': {'kind': 'other'},
    'Hunyuan3Dv2': {'kind': 'other'},
    'Hunyuan3Dv2_1': {'kind': 'other'},
    'Hunyuan3Dv2mini': {'kind': 'other'},
    'TripoSplat': {'kind': 'other'},
    'LotusD': {'kind': 'other'},
    'SeedVR2': {'kind': 'other'},
    'SV3D_u': {'kind': 'other'},
    'SV3D_p': {'kind': 'other'},
}
