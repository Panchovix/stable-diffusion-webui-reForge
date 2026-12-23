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
    'HunyuanImage21Refiner': 'HUNYUAN_IMAGE',
    'Chroma': 'CHROMA',
    'ChromaRadiance': 'CHROMA',
    'PixArtAlpha': 'PIXART',
    'PixArtSigma': 'PIXART',
    'LongCatImage': 'LONGCAT_IMAGE',
    'PixelDiTT2I': 'PIXELDIT',
    'Ideogram4': 'IDEOGRAM4',
    'Ideogram46': 'IDEOGRAM4',
    'Boogu': 'BOOGU',
    'MageFlow': 'MAGE',
    'JoyImage': 'JOYIMAGE',
    'QwenImage': 'QWEN_IMAGE',
    'QwenImage21': 'QWEN_IMAGE',
    'Fibo2': 'FIBO2',
    'Flux3': 'FLUX3',
    'Kandinsky5Image': 'KANDINSKY5_IMAGE',
    'HiDream': 'HIDREAM',
    'SD3': 'SD3',
    'Stable_Cascade_C': 'STABLE_CASCADE',
    'Stable_Cascade_B': 'STABLE_CASCADE',
    'Lumina2': 'NEWBIE',
    'HunyuanDiT': 'HUNYUAN_DIT',
    'HunyuanDiT1': 'HUNYUAN_DIT',
    'WAN22_T2V': 'WAN',
    'WAN21_CausalAR_T2V': 'WAN',
    'WAN21_T2V': 'WAN',
    'WAN21_I2V': 'WAN',
    'WAN21_FunControl2V': 'WAN',
    'WAN21_Vace': 'WAN',
    'WAN21_Camera': 'WAN',
    'WAN22_Camera': 'WAN',
    'WAN22_S2V': 'WAN',
    'WAN21_HuMo': 'WAN',
    'WAN21_FlowRVS': 'WAN',
    'WAN22_Animate': 'WAN',
    'WAN_Animate2': 'WAN',
    'WAN21_SCAIL': 'WAN',
    'WAN21_SCAIL2': 'WAN',
    'WAN22_WanDancer': 'WAN',
    'HunyuanVideo': 'HUNYUAN_VIDEO',
    'HunyuanVideoI2V': 'HUNYUAN_VIDEO',
    'HunyuanVideoSkyreelsI2V': 'HUNYUAN_VIDEO',
    'HunyuanVideo15': 'HUNYUAN_VIDEO_15',
    'Kandinsky5': 'KANDINSKY5',
    'LTXV': 'LTXV',
    'GenmoMochi': 'MOCHI',
    'CogVideoX_T2V': 'COGVIDEOX',
    'CogVideoX_I2V': 'COGVIDEOX',
    'CogVideoX_Inpaint': 'COGVIDEOX',
    'PAN2': 'PAN2',
    'ACEStep': 'ACE',
    'ACEStep15': 'ACE',
    'MiniMaxMusic3': 'MINIMAX',
    'YuE2': 'YUE2',
}

# lowercase names that refer to a family in code, read by tools/comfy_sync.py nofam-regex
IDENTIFIERS = ('anima', 'moss_image', 'krea2', 'minimax', 'minimax_h3', 'ltxav', 'ltxv')

# camera_pose choices of WanCameraEmbedding
CAMERA_POSES = ('Static', 'Pan Up', 'Pan Down', 'Pan Left', 'Pan Right', 'Zoom In', 'Zoom Out', 'Anti Clockwise (ACW)', 'ClockWise (CW)')

# language and keyscale choices of TextEncodeAceStepAudio15
ACE15_LANGUAGES = (
    'ar', 'az', 'bg', 'bn', 'ca', 'cs', 'da', 'de', 'el', 'en', 'es', 'fa', 'fi', 'fr', 'he', 'hi', 'hr', 'ht', 'hu', 'id', 'is', 'it', 'ja', 'ko', 'la', 'lt',
    'ms', 'ne', 'nl', 'no', 'pa', 'pl', 'pt', 'ro', 'ru', 'sa', 'sk', 'sr', 'sv', 'sw', 'ta', 'te', 'th', 'tl', 'tr', 'uk', 'ur', 'vi', 'yue', 'zh', 'unknown',
)
ACE15_KEYSCALES = (
    'C major', 'C# major', 'Db major', 'D major', 'D# major', 'Eb major', 'E major', 'F major', 'F# major', 'Gb major', 'G major', 'G# major', 'Ab major',
    'A major', 'A# major', 'Bb major', 'B major', 'C minor', 'C# minor', 'Db minor', 'D minor', 'D# minor', 'Eb minor', 'E minor', 'F minor', 'F# minor',
    'Gb minor', 'G minor', 'G# minor', 'Ab minor', 'A minor', 'A# minor', 'Bb minor', 'B minor',
)

# recipe keys of HINTS: function in modules_forge/comfy_recipes, what it applies to, the argument a bare value fills, the
# arguments the CFG of the request fills, for a frame or guide recipe the frames it takes and the recipes its images go
# through, and for a guide recipe the most stages it runs in, its sampler recipe and the recipe that crops its guides,
# whether a video recipe takes reference images, the choices of an argument that is a list or a boolean in the node,
# and for a video conditioning recipe the request fields it takes with the node argument each one fills, the outputs of
# the node when they are more than positive, negative and latent, and the infotext label of the recipe. An audio_latent
# recipe makes the empty latent of an audio family in txt2img: it takes seconds, the duration of the request, and
# batch_size, and returns the latent dict of the node, with the downscale_ratio_temporal the sampling passes to
# fix_empty_latent_channels when the node sets one. An audio family without one stops before the text encoder runs. A
# conditioning recipe takes the positive and the negative before each sampling pass, the frame rate when it takes one,
# and the argument its duration key names gets the seconds of the audio latent unless the request sets it. An
# audio_encode recipe encodes the prompt in place of the text encoder call: it takes the text encoder, the prompt text
# and, when its function names them, the lyrics, the seed of the request (the first of the batch, as the sampling) and
# the duration of the request or of the family defaults. When it also returns the seconds of the audio it made, the
# audio_latent recipe takes them in place of the duration. A required recipe cannot be turned off: the family does not
# sample without it
RECIPES = {
    'slg': {'function': 'slg.skip_layer_guidance_dit_simple', 'applies_to': 'unet'},
    'easycache': {'function': 'easycache.easycache', 'applies_to': 'unet', 'value': 'reuse_threshold', 'infotext': 'Cache recipe', 'universal': True},
    'lazycache': {'function': 'easycache.lazycache', 'applies_to': 'unet', 'value': 'reuse_threshold', 'infotext': 'Cache recipe', 'universal': True},
    'forecast_cache': {'function': 'easycache.forecast_cache', 'applies_to': 'unet', 'value': 'reuse_threshold', 'infotext': 'Cache recipe', 'universal': True},
    'edit': {'function': 'moss_image.text_encode_moss_image_edit', 'applies_to': 'encode', 'value': 'edit_format'},
    'reference_latent': {'function': 'edit_model.reference_latent', 'applies_to': 'cond'},
    'qwen_edit_plus': {'function': 'qwen.text_encode_qwen_image_edit_plus', 'applies_to': 'encode'},
    'qwen_edit': {'function': 'qwen.text_encode_qwen_image_edit', 'applies_to': 'encode'},
    'qwen21_edit': {'function': 'qwen21.reference_encoder', 'host': True, 'applies_to': 'encode', 'prepare': True, 'value': 'resolution'},
    'style_ref': {
        'function': 'flux.flux_kontext_multi_reference_latent_method', 'applies_to': 'cond', 'value': 'reference_latents_method',
        'choices': {'reference_latents_method': ('offset', 'index', 'uxo/uno', 'index_timestep_zero', 'index_timestep_zero_isolated', 'index_timestep_zero_text_start')},
    },
    'enhancer': {'function': 'textgen.text_generate_v2', 'applies_to': 'prompt'},
    'ideogram46_magic_prompt': {'function': 'ideogram4.ideogram46_magic_prompt', 'applies_to': 'prompt', 'infotext': 'Magic prompt', 'lora_match': 'magic_prompt'},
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
    'ideogram4_scheduler': {'function': 'ideogram4.ideogram4_scheduler', 'applies_to': 'sigmas', 'infotext': 'Scheduler recipe'},
    'ideogram46_snapback': {'function': 'ideogram4.ideogram46_snapback', 'applies_to': 'post_decode', 'infotext': 'Post-decode recipe'},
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
    'controlnet_inpaint_apply': {'function': 'controlnet_apply.apply_inpaint_controlnet', 'applies_to': 'control'},
    # model patches of a ControlNet unit: the keys ModelPatchLoader tests for the patch and the argument of the image
    'lllite': {'function': 'model_patch.anima_lllite_apply', 'applies_to': 'patch', 'keys': ('lllite_conditioning1.conv1.weight',)},
    'fun_control': {'function': 'model_patch.diffsynth_controlnet', 'applies_to': 'patch', 'keys': ('control_all_x_embedder.2-1.weight',)},
    'qwen21_fun': {'function': 'model_patch.diffsynth_controlnet', 'applies_to': 'patch', 'keys': ('control_img_in.weight', 'control_blocks.0.img_mlp.out.weight')},
    'h3_fun': {
        'function': 'minimax_h3.minimax_h3_fun_controlnet_apply', 'applies_to': 'patch', 'image': 'control_video',
        'keys': ('control_proj_in.weight', 'control_blocks.0.adaln_proj.linear.weight', 'control_blocks.0.after_proj.weight', 'control_blocks.0.before_proj.weight',
                 'control_blocks.0.attn.qkv_proj.weight', 'control_blocks.0.attn.q_norm.weight', 'control_blocks.0.mlp.fc1.weight'),
    },
    'wan_i2v': {
        'function': 'wan.wan_image_to_video', 'applies_to': 'video_cond', 'inputs': {'first_frame': 'start_image'}, 'infotext': 'Wan recipe',
    },
    'wan_fun_control': {
        'function': 'wan.wan_fun_control_to_video', 'applies_to': 'video_cond', 'inputs': {'control_video': 'control_video', 'first_frame': 'start_image'}, 'infotext': 'Wan recipe',
    },
    # the node schema takes no start_image, so the first frame is not one of its inputs
    'wan22_fun_control': {
        'function': 'wan.wan22_fun_control_to_video', 'applies_to': 'video_cond', 'inputs': {'control_video': 'control_video', 'reference_images': 'ref_image'}, 'infotext': 'Wan recipe',
    },
    # WanCameraEmbedding into WanCameraImageToVideo: camera_pose comes from its API field, speed, fx, fy, cx and cy are
    # arguments of the recipe
    'wan_camera': {
        'function': 'wan.wan_camera_image_to_video', 'applies_to': 'video_cond', 'inputs': {'camera_pose': 'camera_pose', 'first_frame': 'start_image'}, 'infotext': 'Wan recipe',
        'choices': {'camera_pose': CAMERA_POSES},
    },
    # AudioEncoderEncode into WanSoundImageToVideo and into WanHuMoImageToVideo: the audio encoder of the role encodes the
    # reference audio
    'wan_s2v': {
        'function': 'wan_audio.wan_s2v', 'applies_to': 'video_cond', 'inputs': {'reference_audios': 'audio', 'reference_images': 'ref_image', 'control_video': 'control_video'},
        'infotext': 'Wan recipe',
    },
    'wan_humo': {'function': 'wan_audio.wan_humo', 'applies_to': 'video_cond', 'inputs': {'reference_audios': 'audio', 'reference_images': 'ref_image'}, 'infotext': 'Wan recipe'},
    # WanDancerEncodeAudio into WanDancerVideo: the node reads the audio itself, with no audio encoder
    'wan_dancer': {'function': 'wan_audio.wan_dancer', 'applies_to': 'video_cond', 'inputs': {'reference_audios': 'audio', 'first_frame': 'start_image'}, 'infotext': 'Wan recipe'},
    'wan_flow_rvs': {'function': 'vision_tools.wan_flow_rvs_encode', 'host': True, 'applies_to': 'video_cond', 'inputs': {'control_video': 'control_video'}, 'infotext': 'Wan recipe'},
    # WanAnimateToVideo, WanAnimate2ToVideo and WanSCAILToVideo for one segment: the scalars of the node are arguments of
    # the recipe with the node defaults. Animate and Animate 2 return the latent frame of the reference as trim_latent
    'wan_animate': {
        'function': 'wan_pose.wan_animate_to_video', 'applies_to': 'video_cond', 'infotext': 'Wan recipe',
        'inputs': {'reference_images': 'reference_image', 'pose_video': 'pose_video', 'face_video': 'face_video', 'background_video': 'background_video', 'character_mask': 'character_mask'},
        'outputs': ('positive', 'negative', 'latent', 'trim_latent', 'trim_image', 'video_frame_offset'),
    },
    'wan_animate2': {
        'function': 'wan_pose.wan_animate2_to_video', 'applies_to': 'video_cond', 'infotext': 'Wan recipe', 'inputs': {'reference_images': 'reference_image', 'pose_video': 'pose_video'},
        'outputs': ('positive', 'negative', 'latent', 'trim_latent', 'trim_image', 'video_frame_offset'),
    },
    'wan_scail': {
        'function': 'wan_pose.wan_scail_to_video', 'applies_to': 'video_cond', 'infotext': 'Wan recipe', 'inputs': {'pose_video': 'pose_video', 'reference_images': 'reference_image'},
        'outputs': ('positive', 'negative', 'latent', 'video_frame_offset'), 'choices': {'replacement_mode': (False, True)},
    },
    'trim_video_latent': {'function': 'wan.trim_video_latent', 'applies_to': 'latent'},
    # EmptyLatentAudio, also the latent of Stable Audio 3: its 64 channels and ratio 2048 go through
    # fix_empty_latent_channels as in ComfyUI. ConditioningStableAudio, off by default
    'sa_latent': {'function': 'audio.empty_latent_audio', 'applies_to': 'audio_latent'},
    'sa_conditioning': {'function': 'audio.conditioning_stable_audio', 'applies_to': 'conditioning', 'duration': 'seconds_total', 'infotext': 'Audio conditioning recipe'},
    # EmptyAceStepLatentAudio, TextEncodeAceStepAudio with the prompt as tags, and LatentOperationTonemapReinhard into
    # LatentApplyOperationCFG on the model
    'ace_latent': {'function': 'ace.empty_ace_step_latent_audio', 'applies_to': 'audio_latent'},
    'ace_encode': {'function': 'ace.ace_encode', 'applies_to': 'audio_encode', 'value': 'lyrics_strength', 'infotext': 'Audio encode recipe'},
    'ace_tonemap': {'function': 'ace.ace_tonemap', 'applies_to': 'unet', 'value': 'multiplier', 'infotext': 'Audio CFG recipe'},
    # EmptyAceStep15LatentAudio, and TextEncodeAceStepAudio15 with the prompt as tags, the seed of the request for its
    # language model and the duration of the request
    'ace15_latent': {'function': 'ace.empty_ace_step15_latent_audio', 'applies_to': 'audio_latent'},
    'ace15_encode': {
        'function': 'ace.ace15_encode', 'applies_to': 'audio_encode', 'infotext': 'Audio encode recipe',
        'choices': {'timesignature': ('2', '3', '4', '6'), 'language': ACE15_LANGUAGES, 'keyscale': ACE15_KEYSCALES, 'generate_audio_codes': (False, True)},
    },
    # EmptyAceMusicFlashLatentAudio, and TextEncodeAceMusicFlash with the prompt as caption, which returns the seconds the
    # latent takes
    'ace_flash_latent': {'function': 'ace.empty_ace_music_flash_latent_audio', 'applies_to': 'audio_latent'},
    'ace_flash_encode': {'function': 'ace.ace_flash_encode', 'applies_to': 'audio_encode', 'infotext': 'Audio encode recipe', 'required': True},
    # MiniMaxMusic3TextEncode with the prompt as caption, which returns the seconds the latent takes, and
    # EmptyMiniMaxMusic3LatentAudio
    'minimax_music_latent': {'function': 'minimax_music.empty_minimax_music3_latent_audio', 'applies_to': 'audio_latent'},
    'minimax_music_encode': {'function': 'minimax_music.minimax_music_encode', 'applies_to': 'audio_encode', 'infotext': 'Audio encode recipe', 'required': True},
    # YuE2GenerateMusic with the prompt as style, which returns the seconds the latent takes, and EmptyYuE2LatentAudio
    'yue2_latent': {'function': 'yue2.empty_yue2_latent_audio', 'applies_to': 'audio_latent'},
    'yue2_encode': {'function': 'yue2.yue2_encode', 'applies_to': 'audio_encode', 'infotext': 'Audio encode recipe', 'required': True, 'choices': {'mode': ('full', 'melody')}},
    'anima_qwen35': {'function': 'anima38b.configure', 'host': True, 'applies_to': 'dual_encode', 'value': 'strength', 'infotext': 'Anima connector'},
    'mosstard': {'function': 'mosstard.configure', 'host': True, 'applies_to': 'dual_encode', 'value': 'strength', 'infotext': 'MOSS-TARD'},
}

# ControlNet loaders of comfy.controlnet that read no model config from the file, by the kind of
# model_index.control_kind, and the class they are made for
CONTROLNET_CLASS = {'sd35': 'SD3', 'qwen_fun': 'QwenImage', 'cascade': 'Stable_Cascade_C'}

REJECTED = {
    'nf4': 'bitsandbytes NF4 is not supported: the pinned ComfyUI has no NF4 layers, use a bf16, fp8 or nvfp4 file',
    'svdquant': 'SVDQuant is not supported: the pinned ComfyUI has no SVDQuant layers',
    'gguf': 'GGUF VAEs are not supported, use a safetensors VAE',
}

# hint keys of the audio families: negative_cond 'zero' makes the negative the zeroed positive, as ConditioningZeroOut,
# and the negative prompt is ignored with a notice. defaults duration is the seconds of the empty latent when the
# request sets no duration
HINTS = {
    'Anima': {
        'label': 'Anima',
        'kind': 'image',
        'text_route': 'weighted',
        'defaults': {'steps': 30, 'cfg': 4.0, 'sampler': 'euler', 'scheduler': 'simple', 'recipes': {'reference_latent': {}}},
        'variants': {'turbo': {'match': 'turbo', 'defaults': {'steps': 8, 'cfg': 1.0}}},
        'roles': {'text_encoder': 'qwen_3_06b_base', 'vae': 'qwen_image_vae'},
        'recipes': ('lllite', 'anima_qwen35', 'reference_latent'),
        'compile_verified': True,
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
        'variants': {
            'Embeddings (artists)': {
                'header_key': 'moss_engrams.weight',
                'match_regex': r'mosstard|kromoss',
                'aliases': ('mosstard',),
                'defaults': {
                    'steps': 22, 'cfg': 3.2, 'sampler': 'euler', 'scheduler': 'simple', 'shift': 5.0,
                    'recipes': {'slg': None, 'edit': {'edit_format': 'Moss-Image-Edit'}},
                },
            },
        },
        'recipes': ('slg', 'edit', 'enhancer', 'mosstard'),
        'roles': {'text_encoder': 'qwen3.5_9b_bf16', 'vae': 'flux2-vae_small'},
        'compile_verified': True,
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
        'compile_verified': True,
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
        'compile_verified': True,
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
        'compile_verified': True,
        'verified': False,
    },
    # Flux.2 Klein references (text encoder and VAE from Settings). Compile window e5-f5-flux2-emulate, mode default with
    # emulate_precision_casts: GGUF 41 dB, GGUF with LoRA 40 dB and bf16 above 41 dB against eager, the only family it helps
    'Flux2': {
        'defaults': {'recipes': {'reference_latent': {}}},
        'recipes': ('reference_latent',),
        'compile_verified': True,
        'compile_emulate_precision_casts': True,
    },
    # image families without a verification window: label, kind when the latent says video, the text encoder and VAE
    # files Automatic picks, and smoke_verified set by the W4-13a smoke window
    'ZImage': {'label': 'Z-Image', 'recipes': ('fun_control',), 'roles': {'text_encoder': 'qwen_3_4b', 'vae': 'ae'}, 'smoke_verified': True},
    'ZImagePixelSpace': {'label': 'Z-Image (pixel space)', 'roles': {'text_encoder': 'qwen_3_4b'}, 'smoke_verified': True},
    'Flux': {'label': 'Flux.1', 'roles': {'vae': 'ae'}, 'smoke_verified': True},
    'FluxSchnell': {'label': 'Flux.1 schnell', 'roles': {'vae': 'ae'}, 'smoke_verified': True},
    # smoke_verified on 6000_max (flux1-fill-dev, phases14-gpu-r2): InpaintModelConditioning border_mad=2.827 center_mad=87.822
    'FluxInpaint': {'label': 'Flux.1 Fill', 'roles': {'vae': 'ae'}, 'smoke_verified': True},
    # defaults of the official Klein templates, mu = ln(16) from their alpha 16: the distilled Klein samples 16 steps without CFG, Klein base 50 with CFG 4
    # smoke window e5-f6-humo 04-dic: Klein int8 and bf16 bit-identical to the ComfyUI oracle
    'Flux3': {'label': 'Flux.3', 'defaults': {'steps': 16, 'cfg': 1.0, 'sampler': 'euler', 'scheduler': 'simple', 'shift': 2.772588722239781}, 'variants': {'base': {'match': 'klein-base', 'defaults': {'steps': 50, 'cfg': 4.0}}}, 'roles': {'text_encoder': 'qwen3vl_4b_fp8_scaled', 'vae': 'flux2-vae_small'}, 'smoke_verified': True},
    'Chroma': {'label': 'Chroma', 'roles': {'text_encoder': 't5xxl_fp8_e4m3fn_scaled', 'vae': 'ae'}, 'smoke_verified': True},
    'ChromaRadiance': {'label': 'Chroma Radiance', 'roles': {'text_encoder': 't5xxl_fp8_e4m3fn_scaled'}, 'smoke_verified': True},
    'SD3': {'label': 'Stable Diffusion 3', 'smoke_verified': True},
    'AuraFlow': {'label': 'AuraFlow', 'smoke_verified': True},
    'PixArtAlpha': {'label': 'PixArt-alpha', 'te_expected': 'pixart_t5.pixart_te', 'roles': {'text_encoder': 't5xxl_fp8_e4m3fn_scaled'}, 'smoke_verified': True},
    'PixArtSigma': {'label': 'PixArt-sigma', 'te_expected': 'pixart_t5.pixart_te', 'roles': {'text_encoder': 't5xxl_fp8_e4m3fn_scaled', 'vae': 'sdxl_vae'}, 'smoke_verified': True},
    'HunyuanDiT': {'label': 'Hunyuan-DiT', 'smoke_verified': True},
    # smoke window e5-f6-humo 04-dic, bit-identical to the ComfyUI oracle
    'HunyuanDiT1': {'label': 'Hunyuan-DiT 1.0', 'smoke_verified': True},
    'HunyuanImage21': {'label': 'HunyuanImage 2.1', 'roles': {'text_encoder': 'qwen_2.5_vl_7b_fp8_scaled', 'vae': 'hunyuan_image_2.1_vae_fp16'}, 'smoke_verified': True},
    'HunyuanImage21Refiner': {'label': 'HunyuanImage 2.1 refiner', 'kind': 'image', 'te_expected': 'hunyuan_image.te', 'roles': {'text_encoder': 'qwen_2.5_vl_7b_fp8_scaled', 'vae': 'hunyuan_image_refiner_vae_fp16'}, 'smoke_verified': False},
    'HiDream': {'label': 'HiDream-I1', 'roles': {'vae': 'ae'}, 'smoke_verified': False},
    # smoke window e5-f6-humo-hidream2 04-dic, both passes bit-identical to the ComfyUI oracle with the K/V cache cleared per generation
    'HiDreamO1': {'label': 'HiDream-O1', 'smoke_verified': True},
    'LongCatImage': {'label': 'LongCat-Image', 'roles': {'text_encoder': 'qwen_2.5_vl_7b_fp8_scaled', 'vae': 'ae'}, 'smoke_verified': True},
    'Lumina2': {'label': 'Lumina Image 2.0', 'te_expected': ('lumina2.te', 'newbie.te'), 'roles': {'vae': 'ae'}, 'smoke_verified': True},
    'Omnigen2': {'label': 'OmniGen2', 'roles': {'text_encoder': 'qwen_2.5_vl_fp16', 'vae': 'ae'}, 'smoke_verified': True},
    'QwenImage': {
        'label': 'Qwen-Image', 'kind': 'image', 'roles': {'text_encoder': 'qwen_2.5_vl_7b_fp8_scaled', 'vae': 'qwen_image_vae'},
        'recipes': ('qwen_edit_plus', 'qwen_edit', 'style_ref'),
        'defaults': {'recipes': {'qwen_edit_plus': {}}},
        'variants': {
            'edit_2509': {'match': '2509', 'defaults': {'recipes': {'qwen_edit_plus': {}}}},
            'edit_2511': {
                'match': '2511',
                'match_regex': r'(?<![0-9])2511(?![0-9])',
                'header_key': '__index_timestep_zero__',
                'defaults': {'recipes': {'qwen_edit_plus': {}, 'style_ref': {'reference_latents_method': 'index_timestep_zero'}}},
            },
            'edit': {'match': 'edit', 'defaults': {'recipes': {'qwen_edit': {}, 'qwen_edit_plus': None}}},
        },
        'smoke_verified': True,
    },
    'QwenImage21': {'label': 'Qwen-Image 2.1', 'recipes': ('qwen21_edit', 'qwen21_fun'), 'defaults': {'recipes': {'qwen21_edit': {}}}, 'roles': {'text_encoder': 'qwen3vl_8b_fp8_scaled', 'vae': 'qwen_image_2.1_vae_bf16'}, 'smoke_verified': True},
    'JoyImage': {'label': 'JoyImage Edit', 'kind': 'image', 'roles': {'text_encoder': 'qwen3vl_8b_joyimage_edit_int8_convrot', 'vae': 'wan_2.1_vae'}, 'smoke_verified': True},
    'Boogu': {'label': 'Boogu Image Edit', 'roles': {'text_encoder': 'qwen3vl_8b_fp8_scaled', 'vae': 'ae'}, 'smoke_verified': True},
    'MageFlow': {'label': 'Mage-Flow', 'roles': {'text_encoder': 'qwen3vl_4b_fp8_scaled', 'vae': 'mage_flow_vae_bf16'}, 'smoke_verified': True},
    'Ideogram4': {'label': 'Ideogram 4', 'te_expected': 'ideogram4.te_qwen3vl', 'roles': {'text_encoder': 'qwen3vl_8b_fp8_scaled', 'vae': 'flux2-vae_small'}, 'smoke_verified': True},
    'Ideogram46': {
        'label': 'Ideogram 4.6',
        'te_expected': 'ideogram4.te_qwen3vl',
        'text_route': 'literal',
        'defaults': {
            'steps': 12, 'cfg': 1.0, 'sampler': 'euler', 'scheduler': 'simple',
            'recipes': {
                'ideogram4_scheduler': {'mu': 1.25, 'std': 2.25, 'alpha': 0.25},
                'reference_latent': {},
                'ideogram46_snapback': {'change_threshold': 15.0, 'blur': 8.0, 'feather': 60.0, 'shade_match': True},
            },
        },
        'recipes': ('ideogram4_scheduler', 'reference_latent', 'ideogram46_snapback', 'ideogram46_magic_prompt'),
        'roles': {'text_encoder': 'qwen3vl_8b_int8_convrot', 'vae': 'flux2-vae'},
    },
    'Fibo2': {'label': 'Fibo 2', 'roles': {'text_encoder': 'qwen3vl_4b_fp8_scaled', 'vae': 'flux2-vae_small'}, 'smoke_verified': True},
    'Lens': {'label': 'Lens', 'roles': {'text_encoder': 'gpt_oss_20b_nvfp4', 'vae': 'flux2-vae_small'}, 'smoke_verified': True},
    'ErnieImage': {'label': 'ERNIE-Image', 'roles': {'text_encoder': 'ministral-3-3b', 'vae': 'flux2-vae_small'}, 'smoke_verified': True},
    'MingImage': {'label': 'Ming-Image', 'kind': 'image', 'roles': {'text_encoder': 'ming_image_0.2_ling_mini_2.0_w4a8', 'vae': 'ming_image_vae_bf16'}, 'smoke_verified': True},
    'CosmosT2IPredict2': {'label': 'Cosmos Predict2 text to image', 'kind': 'image', 'roles': {'text_encoder': 'oldt5_xxl_fp8_e4m3fn_scaled', 'vae': 'wan_2.1_vae'}, 'smoke_verified': True},
    'PixelDiTT2I': {'label': 'PixelDiT', 'te_expected': 'pixeldit.pixeldit_te', 'roles': {'text_encoder': 'gemma_2_2b_it_elm_fp8_scaled'}, 'smoke_verified': True},
    # smoke window e5-f6-humo 04-dic, bit-identical to the ComfyUI oracle, also with LoRA
    'SenseNovaU15': {'label': 'SenseNova U1.5', 'smoke_verified': True},
    'Kandinsky5Image': {'label': 'Kandinsky 5 image', 'roles': {'vae': 'ae'}, 'smoke_verified': True},
    'Stable_Cascade_C': {'label': 'Stable Cascade stage C', 'smoke_verified': False},
    'Stable_Cascade_B': {'label': 'Stable Cascade stage B', 'smoke_verified': False},
    # video and audio families without a verification window, smoke_verified set by the W4-13b smoke window. Audio
    # families stop before sampling until their hints declare an audio_latent recipe
    # Wan 2.2 Fun Control 5B detects as this class: its variant runs Wan22FunControlToVideo, the steps and CFG of the
    # VideoX-Fun card
    'WAN22_T2V': {
        'label': 'Wan 2.2 5B', 'variants': {'fun_control': {'match': 'fun_control', 'recipe': 'wan22_fun_control', 'defaults': {'steps': 50, 'cfg': 6.0}}},
        'recipes': ('wan22_fun_control',), 'roles': {'text_encoder': 'umt5_xxl_fp8_e4m3fn_scaled', 'vae': 'wan2.2_vae'}, 'smoke_verified': True,
    },
    'WAN21_T2V': {
        'label': 'Wan 2.1 text to video',
        'recipes': ('wan_i2v',),
        'dual_expert': {'boundary': 0.875},
        'variants': {'i2v': {'match': 'i2v', 'defaults': {'recipes': {'wan_i2v': {}}}, 'dual_expert': {'boundary': 0.900}}},
        'roles': {'text_encoder': 'umt5_xxl_fp8_e4m3fn_scaled', 'vae': 'wan_2.1_vae'},
        'smoke_verified': True,
    },
    'WAN21_CausalAR_T2V': {'label': 'Wan 2.1 causal text to video', 'roles': {'text_encoder': 'umt5_xxl_fp8_e4m3fn_scaled', 'vae': 'wan_2.1_vae'}, 'smoke_verified': True},
    'WAN21_I2V': {
        'label': 'Wan 2.1 image to video',
        'defaults': {'recipes': {'wan_i2v': {}}},
        'recipes': ('wan_i2v',),
        'dual_expert': {'boundary': 0.900},
        'roles': {'text_encoder': 'umt5_xxl_fp8_e4m3fn_scaled', 'vae': 'wan_2.1_vae'},
        'smoke_verified': False,
    },
    # WanFunControlToVideo by default at the 16 fps of Wan 2.1, 50 steps of flow Euler at CFG 6 as the VideoX-Fun card
    'WAN21_FunControl2V': {
        'label': 'Wan Fun Control', 'frames_rule': {'step': 4, 'offset': 1, 'fps': 16},
        'defaults': {'steps': 50, 'cfg': 6.0, 'sampler': 'euler', 'scheduler': 'simple', 'recipes': {'wan_fun_control': {}}},
        'recipes': ('wan_fun_control',), 'roles': {'text_encoder': 'umt5_xxl_fp8_e4m3fn_scaled', 'vae': 'wan_2.1_vae'}, 'smoke_verified': False,
    },
    'WAN21_FlowRVS': {
        'label': 'FlowRVS on Wan 2.1', 'frames_rule': {'step': 4, 'offset': 1, 'fps': 16},
        'defaults': {'steps': 4, 'cfg': 1.0, 'sampler': 'euler', 'scheduler': 'simple', 'recipes': {'wan_flow_rvs': {}}},
        'recipes': ('wan_flow_rvs',), 'roles': {'text_encoder': 'umt5_xxl_fp8_e4m3fn_scaled', 'vae': 'wan21_flow_rvs_mask_vae_bf16'}, 'smoke_verified': True,
    },
    'WAN21_Vace': {'label': 'Wan VACE', 'roles': {'text_encoder': 'umt5_xxl_fp8_e4m3fn_scaled', 'vae': 'wan_2.1_vae'}, 'smoke_verified': True},
    # the wan_camera recipe by default, with the frames, steps, CFG and sampler of Wan Fun Control
    'WAN21_Camera': {
        'label': 'Wan 2.1 Fun Camera', 'frames_rule': {'step': 4, 'offset': 1, 'fps': 16},
        'defaults': {'steps': 50, 'cfg': 6.0, 'sampler': 'euler', 'scheduler': 'simple', 'recipes': {'wan_camera': {}}},
        'recipes': ('wan_camera',), 'roles': {'text_encoder': 'umt5_xxl_fp8_e4m3fn_scaled', 'vae': 'wan_2.1_vae'}, 'smoke_verified': False,
    },
    # as Wan 2.1 Fun Camera. Also supports dual-expert sampling with a matching high-noise/low-noise expert pair
    'WAN22_Camera': {
        'label': 'Wan 2.2 Fun Camera', 'frames_rule': {'step': 4, 'offset': 1, 'fps': 16},
        'defaults': {'steps': 50, 'cfg': 6.0, 'sampler': 'euler', 'scheduler': 'simple', 'recipes': {'wan_camera': {}}},
        'dual_expert': {'boundary': 0.875},
        'recipes': ('wan_camera',), 'roles': {'text_encoder': 'umt5_xxl_fp8_e4m3fn_scaled', 'vae': 'wan_2.1_vae'}, 'smoke_verified': False,
    },
    # wan_s2v by default with the wav2vec2 audio encoder, the 16 fps, 40 steps and CFG 4.5 of the Wan 2.2 S2V config,
    # Euler and Simple as Wan Fun Control
    'WAN22_S2V': {
        'label': 'Wan 2.2 speech to video', 'frames_rule': {'step': 4, 'offset': 1, 'fps': 16},
        'defaults': {'steps': 40, 'cfg': 4.5, 'sampler': 'euler', 'scheduler': 'simple', 'recipes': {'wan_s2v': {}}},
        'recipes': ('wan_s2v',), 'roles': {'text_encoder': 'umt5_xxl_fp8_e4m3fn_scaled', 'vae': 'wan_2.1_vae', 'audio_encoder': 'wav2vec2_large_english_fp16'}, 'smoke_verified': False,
    },
    # wan_humo by default with the whisper audio encoder, the 25 fps, 30 steps and CFG 6 of the workflow the HuMo file
    # carries, Euler in place of its UniPC
    'WAN21_HuMo': {
        'label': 'HuMo on Wan 2.1', 'frames_rule': {'step': 4, 'offset': 1, 'fps': 25},
        'defaults': {'steps': 30, 'cfg': 6.0, 'sampler': 'euler', 'scheduler': 'simple', 'recipes': {'wan_humo': {}}},
        'recipes': ('wan_humo',), 'roles': {'text_encoder': 'umt5_xxl_fp8_e4m3fn_scaled', 'vae': 'wan_2.1_vae', 'audio_encoder': 'whisper_large_v3_fp16'}, 'smoke_verified': False,
    },
    # Wan with a pose video and a reference image, one recipe by default, 4k+1 frames at the 16 fps of Wan 2.1, flow Euler
    # with Simple. The blueprints of the pin run them with a step distill LoRA, so no steps or CFG are set for the base
    # weights. The recipe gets length = the frames of the request after the frame rule. WanAnimateToVideo takes the
    # first length frames of the pose and face videos, holds the last pose frame when the pose video is shorter, scales
    # the face video to 512x512, puts the background video in place of the grey frames and takes the character mask as
    # a MASK: one image is repeated over the frames, a video goes frame by frame. The latent has one more frame, the
    # reference, cut before the decode
    'WAN22_Animate': {
        'label': 'Wan 2.2 Animate', 'frames_rule': {'step': 4, 'offset': 1, 'fps': 16}, 'defaults': {'sampler': 'euler', 'scheduler': 'simple', 'recipes': {'wan_animate': {}}},
        'recipes': ('wan_animate',), 'roles': {'text_encoder': 'umt5_xxl_fp8_e4m3fn_scaled', 'vae': 'wan_2.1_vae'}, 'smoke_verified': False,
    },
    # WanAnimate2ToVideo holds the last pose frame as Animate, reads the positive prompt as the prompt of the pose and
    # splits each cond in sampling ranges when the pose window is narrower than 0 to 1. The reference frame is cut
    # before the decode
    'WAN_Animate2': {
        'label': 'Wan Animate 2', 'frames_rule': {'step': 4, 'offset': 1, 'fps': 16}, 'defaults': {'sampler': 'euler', 'scheduler': 'simple', 'recipes': {'wan_animate2': {}}},
        'recipes': ('wan_animate2',), 'roles': {'text_encoder': 'umt5_xxl_fp8_e4m3fn_scaled', 'vae': 'wan_2.1_vae'}, 'smoke_verified': False,
    },
    # WanSCAILToVideo takes sides in steps of 32, encodes the pose video at half the size, cut to 4k+1 frames and at
    # most length (not held), and the reference as reference_latents: nothing is cut before the decode. SCAIL 2 runs the
    # same recipe without its identity masks. Its nvfp4 and mxfp8 weights run natively on a Blackwell GPU (compute
    # capability 10 or higher)
    'WAN21_SCAIL': {
        'label': 'SCAIL on Wan 2.1', 'size_multiple': 32, 'frames_rule': {'step': 4, 'offset': 1, 'fps': 16}, 'defaults': {'sampler': 'euler', 'scheduler': 'simple', 'recipes': {'wan_scail': {}}},
        'recipes': ('wan_scail',), 'roles': {'text_encoder': 'umt5_xxl_fp8_e4m3fn_scaled', 'vae': 'wan_2.1_vae'}, 'smoke_verified': False,
    },
    'WAN21_SCAIL2': {
        'label': 'SCAIL 2 on Wan 2.1', 'size_multiple': 32, 'frames_rule': {'step': 4, 'offset': 1, 'fps': 16}, 'defaults': {'sampler': 'euler', 'scheduler': 'simple', 'recipes': {'wan_scail': {}}},
        'recipes': ('wan_scail',), 'roles': {'text_encoder': 'umt5_xxl_fp8_e4m3fn_scaled', 'vae': 'wan_2.1_vae'}, 'smoke_verified': False,
    },
    # wan_dancer by default, without an audio encoder. 30 fps is the base rate of WanDancerEncodeAudio, 25 steps at CFG 5
    # with Euler and Simple the global stage of ComfyUI's blueprint without the distilled LoRA
    'WAN22_WanDancer': {
        'label': 'WanDancer on Wan 2.2', 'frames_rule': {'step': 4, 'offset': 1, 'fps': 30},
        'defaults': {'steps': 25, 'cfg': 5.0, 'sampler': 'euler', 'scheduler': 'simple', 'recipes': {'wan_dancer': {}}},
        'recipes': ('wan_dancer',), 'roles': {'text_encoder': 'umt5_xxl_fp8_e4m3fn_scaled', 'vae': 'wan_2.1_vae'}, 'smoke_verified': False,
    },
    'HunyuanVideo': {'label': 'HunyuanVideo', 'roles': {'vae': 'hunyuan_video_vae_bf16'}, 'smoke_verified': True},
    'HunyuanVideoI2V': {'label': 'HunyuanVideo image to video', 'roles': {'vae': 'hunyuan_video_vae_bf16'}, 'smoke_verified': False},
    'HunyuanVideoSkyreelsI2V': {'label': 'SkyReels image to video', 'roles': {'vae': 'hunyuan_video_vae_bf16'}, 'smoke_verified': False},
    'HunyuanVideo15': {'label': 'HunyuanVideo 1.5', 'roles': {'vae': 'hunyuanvideo15_vae_fp16'}, 'smoke_verified': True},
    'Kandinsky5': {'label': 'Kandinsky 5 video', 'roles': {'vae': 'hunyuan_video_vae_bf16'}, 'smoke_verified': True},
    'CosmosT2V': {'label': 'Cosmos 1 text to video', 'roles': {'text_encoder': 'oldt5_xxl_fp8_e4m3fn_scaled', 'vae': 'cosmos_cv8x8x8_1.0'}, 'smoke_verified': True},
    'CosmosI2V': {'label': 'Cosmos 1 image to video', 'roles': {'text_encoder': 'oldt5_xxl_fp8_e4m3fn_scaled', 'vae': 'cosmos_cv8x8x8_1.0'}, 'smoke_verified': False},
    'CosmosI2VPredict2': {'label': 'Cosmos Predict2 image to video', 'roles': {'text_encoder': 'oldt5_xxl_fp8_e4m3fn_scaled', 'vae': 'wan_2.1_vae'}, 'smoke_verified': False},
    'GenmoMochi': {'label': 'Mochi 1', 'roles': {'text_encoder': 't5xxl_fp8_e4m3fn_scaled', 'vae': 'mochi_vae'}, 'smoke_verified': True},
    'LTXV': {'label': 'LTX-Video', 'roles': {'text_encoder': 't5xxl_fp8_e4m3fn_scaled'}, 'smoke_verified': True},
    'CogVideoX_T2V': {'label': 'CogVideoX text to video', 'te_expected': 'cogvideo.cogvideo_te', 'roles': {'text_encoder': 't5xxl_fp8_e4m3fn_scaled', 'vae': 'cogvideox_vae'}, 'smoke_verified': False},
    'CogVideoX_I2V': {'label': 'CogVideoX image to video', 'te_expected': 'cogvideo.cogvideo_te', 'roles': {'text_encoder': 't5xxl_fp8_e4m3fn_scaled', 'vae': 'cogvideox_vae'}, 'smoke_verified': False},
    'CogVideoX_Inpaint': {'label': 'CogVideoX inpaint', 'te_expected': 'cogvideo.cogvideo_te', 'roles': {'text_encoder': 't5xxl_fp8_e4m3fn_scaled', 'vae': 'cogvideox_vae'}, 'smoke_verified': False},
    'PAN2': {'label': 'PAN 2', 'roles': {'text_encoder': 'qwen3.5_9b_bf16', 'vae': 'wan2.2_vae'}, 'smoke_verified': True},
    # Stable Audio Open: the defaults of ComfyUI's audio example, its sampler without the _gpu noise. Stable Audio 3: the
    # steps, CFG, sampler and scheduler of the Stable Audio 3 blueprint and the 120 s of the small music model card
    'StableAudio': {
        'label': 'Stable Audio Open', 'defaults': {'steps': 50, 'cfg': 4.98, 'sampler': 'dpmpp_3m_sde', 'scheduler': 'exponential', 'duration': 47.6, 'recipes': {'sa_latent': {}}},
        'recipes': ('sa_latent', 'sa_conditioning'), 'roles': {'text_encoder': 't5-base'}, 'smoke_verified': False,
    },
    'StableAudio3': {
        'label': 'Stable Audio 3', 'defaults': {'steps': 8, 'cfg': 1.0, 'sampler': 'lcm', 'scheduler': 'simple', 'duration': 120.0, 'recipes': {'sa_latent': {}}},
        'recipes': ('sa_latent',), 'roles': {'text_encoder': 't5gemma_b_b_ul2'}, 'smoke_verified': False,
    },
    # defaults of ComfyUI's official ACE-Step 1.0 workflow: 50 steps, CFG 5, Euler, Simple, 120 s and ModelSamplingSD3
    # with shift 5, the negative ConditioningZeroOut of the prompt and the Reinhard tonemap on the CFG. The latent is
    # [B, 8, 16, T]: no size multiple
    'ACEStep': {
        'label': 'ACE-Step', 'kind': 'audio', 'size_multiple': None, 'negative_cond': 'zero',
        'defaults': {'steps': 50, 'cfg': 5.0, 'sampler': 'euler', 'scheduler': 'simple', 'shift': 5.0, 'duration': 120.0, 'recipes': {'ace_encode': {}, 'ace_tonemap': {}}},
        'recipes': ('ace_latent', 'ace_encode', 'ace_tonemap'), 'smoke_verified': False,
    },
    # defaults of ComfyUI's Text to Audio (ACE-Step 1.5) blueprint: 8 steps, CFG 1, Euler, Simple and 120 s, the
    # negative ConditioningZeroOut of the prompt. Its ModelSamplingAuraFlow shift 3 is the one of the class. The text
    # encoder is the folder of its two Qwen3 files, chosen in the Text Encoder setting
    'ACEStep15': {
        'label': 'ACE-Step 1.5', 'kind': 'audio', 'size_multiple': None, 'negative_cond': 'zero',
        'defaults': {'steps': 8, 'cfg': 1.0, 'sampler': 'euler', 'scheduler': 'simple', 'duration': 120.0, 'recipes': {'ace15_encode': {}}},
        'recipes': ('ace15_latent', 'ace15_encode'), 'roles': {'vae': 'ace_1.5_vae'}, 'smoke_verified': False,
    },
    # defaults of ComfyUI's ACE Music V1 Flash text to music blueprint: 15 steps, CFG 1, AB3, Simple and 60 s, and the
    # negative ConditioningZeroOut of the prompt. The checkpoint carries the text encoder and the spectral VAE. Its
    # tokenizer gives a chat dictionary without token weights, so the text route is declared instead of probed
    'AceMusicFlash': {
        'label': 'ACE Music v1 Flash', 'kind': 'audio', 'text_route': 'literal', 'size_multiple': None, 'negative_cond': 'zero',
        'defaults': {'steps': 15, 'cfg': 1.0, 'sampler': 'ab3', 'scheduler': 'simple', 'duration': 60.0, 'recipes': {'ace_flash_encode': {}}},
        'recipes': ('ace_flash_latent', 'ace_flash_encode'), 'smoke_verified': False,
    },
    # defaults of ComfyUI's MiniMax Music 3 blueprint: 30 steps, CFG 1.7, Euler, Simple and 60 s, and the negative
    # ConditioningZeroOut of the prompt. The audio decodes with VAEDecodeAudio, without tiles
    'MiniMaxMusic3': {
        'label': 'MiniMax Music 3', 'kind': 'audio', 'size_multiple': None, 'negative_cond': 'zero',
        'defaults': {'steps': 30, 'cfg': 1.7, 'sampler': 'euler', 'scheduler': 'simple', 'duration': 60.0, 'recipes': {'minimax_music_encode': {}}},
        'recipes': ('minimax_music_latent', 'minimax_music_encode'), 'roles': {'text_encoder': 'minimax_music3_text_encoder_pruned_int8_convrot', 'vae': 'minimax_music3_dav'},
        'smoke_verified': False,
    },
    # defaults of ComfyUI's YuE2 text to music blueprint without its ABC planning: 32 steps, CFG 1, DPM2, SGM Uniform and
    # 120 s, and the negative ConditioningZeroOut of the prompt. The checkpoint carries the text encoder and the VAE. Its
    # tokenizer gives token ids without weights, so the text route is declared instead of probed
    'YuE2': {
        'label': 'YuE2', 'kind': 'audio', 'text_route': 'literal', 'size_multiple': None, 'negative_cond': 'zero',
        'defaults': {'steps': 32, 'cfg': 1.0, 'sampler': 'dpm_2', 'scheduler': 'sgm_uniform', 'duration': 120.0, 'recipes': {'yue2_encode': {}}},
        'recipes': ('yue2_latent', 'yue2_encode'), 'smoke_verified': False,
    },
    # classes the pin registers that do not generate from a prompt: kind other, and the load stops with this reason
    'SAM3': {'label': 'SAM 3', 'kind': 'other', 'rejected': 'image and video segmentation model, which reForge does not load'},
    'SAM31': {'label': 'SAM 3.1', 'kind': 'other', 'rejected': 'image and video segmentation model, which reForge does not load'},
    'RT_DETR_v4': {'label': 'RT-DETR v4', 'kind': 'other', 'rejected': 'object detection model, which reForge does not load'},
    'DepthAnything3': {'label': 'Depth Anything 3', 'kind': 'other', 'rejected': 'depth estimation model, which reForge does not load'},
    'LotusD': {'label': 'Lotus', 'kind': 'other', 'rejected': 'depth and normal estimation model on SD2, which reForge does not load'},
    'Trellis2': {'label': 'TRELLIS.2', 'kind': 'other', 'rejected': '3D asset model, which reForge does not load'},
    'Direct3DV3': {'label': 'Direct3D v3', 'kind': 'other', 'rejected': '3D shape model, which reForge does not load'},
    'Direct3DV3_1_1': {'label': 'Direct3D v3 1.1', 'kind': 'other', 'rejected': '3D shape model, which reForge does not load'},
    'Hunyuan3Dv2': {'label': 'Hunyuan3D 2.0', 'kind': 'other', 'rejected': '3D shape model, which reForge does not load'},
    'Hunyuan3Dv2_1': {'label': 'Hunyuan3D 2.1', 'kind': 'other', 'rejected': '3D shape model, which reForge does not load'},
    'Hunyuan3Dv2mini': {'label': 'Hunyuan3D 2.0 mini', 'kind': 'other', 'rejected': '3D shape model, which reForge does not load'},
    'TripoSplat': {'label': 'TripoSplat', 'kind': 'other', 'rejected': '3D Gaussian splat model, which reForge does not load'},
    'SV3D_u': {'label': 'SV3D', 'kind': 'other', 'rejected': 'multi-view model (orbit views of an object from one image), which reForge does not load'},
    'SV3D_p': {'label': 'SV3D with camera poses', 'kind': 'other', 'rejected': 'multi-view model (orbit views of an object from one image), which reForge does not load'},
    'SeedVR2': {'label': 'SeedVR2', 'kind': 'other', 'rejected': 'video and image restoration model, which reForge does not load'},
    'SD_X4Upscaler': {'label': 'Stable Diffusion x4 upscaler', 'kind': 'other', 'rejected': 'image upscaler that needs a low resolution input image, which reForge does not load'},
    'WAN22_RelayVSR': {'label': 'RelayVSR on Wan 2.2', 'kind': 'other', 'rejected': 'video super-resolution model that needs an input video, which reForge does not load'},
    'HunyuanVideo15_SR_Distilled': {'label': 'HunyuanVideo 1.5 super-resolution', 'kind': 'other', 'rejected': 'video super-resolution model that needs the latent of a low resolution video, which reForge does not load'},
    'KandinskyImageSR': {'label': 'Kandinsky ImageSR 2.0', 'kind': 'other', 'rejected': 'image super-resolution model that needs a low resolution input image, which reForge does not load'},
    'PiD': {'label': 'PiD', 'kind': 'other', 'rejected': 'pixel diffusion decoder (it turns the latent of another model into a 4x image), which reForge does not load'},
}

# Supported non-generative vision model classes mapped by tool key so callers do not name model classes outside this file.
VISION_TOOLS = {
    'depth_anything_3': ('DepthAnything3',),
    'lotus': ('LotusD',),
    'rtdetr': ('RT_DETR_v4',),
    'sam3': ('SAM3', 'SAM31'),
}

# Supported non-generative super-resolution model classes, CLIP types, and PiD latent format names.
SR_TOOLS = {
    'seedvr2': ('SeedVR2',),
    'sd_x4_upscaler': ('SD_X4Upscaler',),
    'relayvsr': ('WAN22_RelayVSR',),
    'pid': ('PiD',),
    'hunyuan15_sr': ('HunyuanVideo15_SR_Distilled',),
}
SR_CLIPTYPES = {
    'pid': 'PIXELDIT',
    'hunyuan15_sr': 'HUNYUAN_VIDEO_15',
}
PID_LATENT_FORMATS = {
    'flux_16': 'Flux',
    'flux_128': 'Flux2',
    'sd3': 'SD3',
    'sdxl': 'SDXL',
    'qwenimage': 'Wan21',
}

# Supported 3D / multi-view model classes, VAE branches, and latent formats (kept inside family_hints).
THREED_TOOLS = {
    'hunyuan3d': ('Hunyuan3Dv2', 'Hunyuan3Dv2_1', 'Hunyuan3Dv2mini'),
    'trellis2': ('Trellis2',),
    'triposplat': ('TripoSplat',),
    'sv3d': ('SV3D_u', 'SV3D_p'),
}
THREED_VAE_BRANCHES = {
    'trellis2_shape': (604,),
    'trellis2_texture': (609,),
    'hunyuan3d_shape': (896,),
    'triposplat_decoder': (1153,),
}
THREED_LATENT_FORMATS = {
    'trellis2_shape': 'Trellis2ShapeSLAT',
    'trellis2_texture': 'Trellis2TexSLAT',
}
