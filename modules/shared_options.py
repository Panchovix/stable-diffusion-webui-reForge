import os
import gradio as gr

from modules import localization, model_dirs, ui_components, shared_items, shared, interrogate, shared_gradio_themes, util, sd_emphasis
from modules.paths_internal import models_path, script_path, data_path, sd_configs_path, sd_default_config, sd_model_file, default_sd_model_file, extensions_dir, extensions_builtin_dir, default_output_dir  # noqa: F401
from modules.shared_cmd_options import cmd_opts
from modules.options import options_section, OptionInfo, OptionHTML, categories
from modules_forge import samplers_extra as k_diffusion_sampling
from modules_forge import anima_remap, family_controls, media, multigpu, user_presets


def _attention_kernel_status_html():
    from modules_forge import attention_kernel
    return attention_kernel.status_html()


def _unlocked_fp32_linear_status_html():
    from modules_forge import unlocked_fp32_linear
    return unlocked_fp32_linear.status_html()


def _sdnq_status_html():
    import importlib.util
    if importlib.util.find_spec("sdnq") is not None:
        return (
            "<div class='settings-info'>"
            "<strong>SDNQ package:</strong> installed. Enable weight quantization via "
            "<code>Optimizations -&gt; Diffusion model dtype = sdnq</code> or "
            "<code>Text Encoder dtype = sdnq</code>, or quantized FlashAttention via "
            "<code>Attention kernel = sdnq</code>."
            "</div>"
        )
    return (
        "<div class='settings-info'>"
        "<strong>SDNQ package:</strong> not installed. Install optionally in the venv with "
        "<code>pip install --no-deps git+https://github.com/Disty0/sdnq.git</code> "
        "(or <code>sdnq&gt;=0.3.2</code> once published on PyPI)."
        "</div>"
    )


def _media_opt_in_choices(tabname):
    from modules import scripts
    return scripts.media_opt_in_choices(tabname)

options_templates = {}
hide_dirs = shared.hide_dirs
IMG2IMG_BATCH_ORDER_CHOICES = [
    "Natural (A to Z)",
    "Alphabetical (Z to A)",
    "Modified time (oldest to newest)",
    "Modified time (newest to oldest)",
    "Creation time (oldest to newest)",
    "Creation time (newest to oldest)",
]

restricted_opts = {
    "samples_filename_pattern",
    "directories_filename_pattern",
    "outdir_samples",
    "outdir_txt2img_samples",
    "outdir_hires_samples",
    "control_net_detectedmap_dir",
    "outdir_img2img_samples",
    "outdir_video_samples",
    "outdir_audio_samples",
    "outdir_3d_samples",
    "outdir_extras_samples",
    "outdir_grids",
    "outdir_txt2img_grids",
    "outdir_save",
    "outdir_init_images",
    "temp_dir",
    "clean_temp_dir_at_start",
    "extra_ckpt_dirs",
    "extra_diffusion_models_dirs",
    "extra_text_encoders_dirs",
    "extra_vae_dirs",
    "extra_lora_dirs",
    "extra_model_patches_dirs",
    "extra_clip_vision_dirs",
    "extra_audio_encoders_dirs",
    "extra_latent_upscale_dirs",
    "extra_geometry_estimation_dirs",
    "extra_detection_dirs",
    "extra_background_removal_dirs",
    "model_dirs_status",
}

categories.register_category("saving", "Saving media")
categories.register_category("sd", "Models & Sampling")
categories.register_category("ui", "User Interface")
categories.register_category("system", "System")
categories.register_category("postprocessing", "Postprocessing")

options_templates.update(options_section(('saving-images', "Saving images/grids", "saving"), {
    "samples_save": OptionInfo(True, "Always save all generated images"),
    "samples_format": OptionInfo('png', 'File format for images', ui_components.DropdownEditable, {"choices": ("png", "jpg", "jpeg", "webp", "avif")}).info("manual input of <a href='https://pillow.readthedocs.io/en/stable/handbook/image-file-formats.html' target='_blank'>other formats</a> is possible, but compatibility is not guaranteed"),
    "samples_filename_pattern": OptionInfo("", "Images filename pattern", component_args=hide_dirs).link("wiki", "https://github.com/AUTOMATIC1111/stable-diffusion-webui/wiki/Custom-Images-Filename-Name-and-Subdirectory"),
    "save_images_add_number": OptionInfo(True, "Add number to filename when saving", component_args=hide_dirs),
    "save_images_replace_action": OptionInfo("Replace", "Saving the image to an existing file", gr.Radio, {"choices": ["Replace", "Add number suffix"], **hide_dirs}),
    "grid_save": OptionInfo(True, "Always save all generated image grids"),
    "grid_format": OptionInfo('png', 'File format for grids', ui_components.DropdownEditable, {"choices": ("png", "jpg", "jpeg", "webp", "avif")}).info("manual input of <a href='https://pillow.readthedocs.io/en/stable/handbook/image-file-formats.html' target='_blank'>other formats</a> is possible, but compatibility is not guaranteed"),
    "grid_extended_filename": OptionInfo(False, "Add extended info (seed, prompt) to filename when saving grid"),
    "grid_only_if_multiple": OptionInfo(True, "Do not save grids consisting of one picture"),
    "grid_prevent_empty_spots": OptionInfo(False, "Prevent empty spots in grid (when set to autodetect)"),
    "grid_zip_filename_pattern": OptionInfo("", "Archive filename pattern", component_args=hide_dirs).link("wiki", "https://github.com/AUTOMATIC1111/stable-diffusion-webui/wiki/Custom-Images-Filename-Name-and-Subdirectory"),
    "n_rows": OptionInfo(-1, "Grid row count; use -1 for autodetect and 0 for it to be same as batch size", gr.Slider, {"minimum": -1, "maximum": 16, "step": 1}),
    "font": OptionInfo("", "Font for image grids that have text"),
    "grid_text_active_color": OptionInfo("#000000", "Text color for image grids", ui_components.FormColorPicker, {}),
    "grid_text_inactive_color": OptionInfo("#999999", "Inactive text color for image grids", ui_components.FormColorPicker, {}),
    "grid_background_color": OptionInfo("#ffffff", "Background color for image grids", ui_components.FormColorPicker, {}),

    "save_images_before_face_restoration": OptionInfo(False, "Save a copy of image before doing face restoration."),
    "save_images_before_highres_fix": OptionInfo(False, "Save a copy of image before applying highres fix."),
    "save_images_before_color_correction": OptionInfo(False, "Save a copy of image before applying color correction to img2img results"),
    "save_mask": OptionInfo(False, "For inpainting, save a copy of the greyscale mask"),
    "save_mask_composite": OptionInfo(False, "For inpainting, save a masked composite"),
    "jpeg_quality": OptionInfo(80, "Quality for saved jpeg and avif images", gr.Slider, {"minimum": 1, "maximum": 100, "step": 1}),
    "alpha_threshold": OptionInfo(0, "Alpha threshold for RGBA exports", gr.Slider, {"minimum": 0, "maximum": 255, "step": 1}).info("Clear pixels with alpha below this value before embedding Stealth metadata. 0 preserves the existing export behavior."),
    "webp_lossless": OptionInfo(False, "Use lossless compression for webp images"),
    "png_encoder": OptionInfo("LastPNG", "PNG encoder", gr.Radio, {"choices": ["Pillow", "LastPNG"]}).info("LastPNG is a fast lossless Rust PNG encoder (default; falls back to Pillow if unavailable, incompatible, or when Stealth infotext is enabled)."),
    "lastpng_compression_level": OptionInfo(2, "LastPNG compression level", gr.Slider, {"minimum": 1, "maximum": 6, "step": 1}).info("1 = Ultrafast, 2 = Fast (recommended, ~10x faster than Pillow at similar file size), 3 = Balance, 4 = High, 5 = Extra, 6 = MaxEffort."),
    "export_for_4chan": OptionInfo(True, "Save copy of large images as JPG").info("if the file size is above the limit, or either width or height are above the limit"),
    "img_downscale_threshold": OptionInfo(4.0, "File size limit for the above option, MB", gr.Number),
    "target_side_length": OptionInfo(4000, "Width/height limit for the above option, in pixels", gr.Number),
    "img_max_size_mp": OptionInfo(200, "Maximum image size", gr.Number).info("in megapixels"),

    "use_original_name_batch": OptionInfo(True, "Use original name for output filename during batch process in extras tab"),
    "save_selected_only": OptionInfo(True, "When using 'Save' button, only save a single selected image"),
    "save_write_log_csv": OptionInfo(True, "Write log.csv when saving images using 'Save' button"),
    "save_init_img": OptionInfo(False, "Save init images when using img2img"),

    "temp_dir":  OptionInfo("", "Directory for temporary images; leave empty for default"),
    "clean_temp_dir_at_start": OptionInfo(False, "Cleanup non-default temporary directory when starting webui"),

    "save_incomplete_images": OptionInfo(False, "Save incomplete images").info("save images that has been interrupted in mid-generation; even if not saved, they will still show up in webui output."),

    "notification_audio": OptionInfo(True, "Play notification sound after image generation").info("notification.mp3 should be present in the root directory").needs_reload_ui(),
    "notification_volume": OptionInfo(100, "Notification sound volume", gr.Slider, {"minimum": 0, "maximum": 100, "step": 1}).info("in %"),
}))

options_templates.update(options_section(('saving-media', "Saving video / audio", "saving"), {
    "video_container": OptionInfo("mp4", "Video container", gr.Radio, {"choices": list(media.VIDEO_CONTAINERS)}).info("Use the file list to download the original MKV. The browser player may use an MP4 preview."),
    "video_codec": OptionInfo("h264", "Video codec", gr.Radio, {"choices": ["h264", "h265"]}).info("Codec for saved videos. H.265 falls back to H.264 if HEVC encoding is unavailable."),
    "video_profile": OptionInfo("Automatic", "H.264 compatibility profile", gr.Dropdown, {"choices": list(media.VIDEO_PROFILES)}).info("Automatic lets the encoder choose. H.265 and lossless H.264 (CRF 0) ignore this preference."),
    "video_preset": OptionInfo("Automatic", "Video encoding preset", gr.Dropdown, {"choices": list(media.VIDEO_PRESETS)}).info("Adjust video encoding speed and compression for libx264 and libx265. Automatic keeps the encoder default."),
    "video_save_frames": OptionInfo(False, "Save individual video frames as PNG files").info("Save numbered frames in a separate folder beside each saved video. This can use considerably more disk space than the video itself."),
    "video_player_auto": OptionInfo(False, "Autoplay generated videos").info("Start playback when a video is ready, if allowed by the browser. Does not change the audio in the saved file.").needs_reload_ui(),
    "video_player_loop": OptionInfo(False, "Loop generated videos in the output player").info("Playback only. Does not change the saved video."),
    "video_crf": OptionInfo(18, "Video CRF quality", gr.Slider, {"minimum": 0, "maximum": 51, "step": 1}).info("Constant Rate Factor for video encoding (lower = higher quality and larger file, default 18)"),
    "audio_format": OptionInfo("flac", "Audio output format", gr.Radio, {"choices": ["flac", "wav", "mp3"]}).info("format for saved audio files; mp3 falls back to flac if the MP3 encoder is unavailable"),
    "media_save_preview_png": OptionInfo(True, "Save companion preview PNG alongside video/audio").info("when disabled, video and audio generations save only the media file without writing a companion PNG"),
}))

options_templates.update(options_section(('saving-paths', "Paths for saving", "saving"), {
    "outdir_samples": OptionInfo("", "Output directory for images; if empty, defaults to directories below", component_args=hide_dirs),
    "outdir_hires_samples": OptionInfo("", "Output directory for Hires. fix results", component_args=hide_dirs).info("Optional. Only the final high-resolution images go here. Leave empty to use the usual samples directory."),
    "outdir_txt2img_samples": OptionInfo(util.truncate_path(os.path.join(default_output_dir, 'txt2img-images')), 'Output directory for txt2img / txt2media images', component_args=hide_dirs),
    "outdir_img2img_samples": OptionInfo(util.truncate_path(os.path.join(default_output_dir, 'img2img-images')), 'Output directory for img2img images', component_args=hide_dirs),
    "outdir_video_samples": OptionInfo(util.truncate_path(os.path.join(default_output_dir, 'video')), 'Output directory for Video tab media', component_args=hide_dirs),
    "outdir_audio_samples": OptionInfo(util.truncate_path(os.path.join(default_output_dir, 'audio')), 'Output directory for Audio tab media', component_args=hide_dirs),
    "outdir_3d_samples": OptionInfo(util.truncate_path(os.path.join(default_output_dir, '3d')), 'Output directory for 3D tab assets', component_args=hide_dirs),
    "outdir_extras_samples": OptionInfo(util.truncate_path(os.path.join(default_output_dir, 'extras-images')), 'Output directory for images from extras tab', component_args=hide_dirs),
    "outdir_grids": OptionInfo("", "Output directory for grids; if empty, defaults to two directories below", component_args=hide_dirs),
    "outdir_txt2img_grids": OptionInfo(util.truncate_path(os.path.join(default_output_dir, 'txt2img-grids')), 'Output directory for txt2img grids', component_args=hide_dirs),
    "outdir_img2img_grids": OptionInfo(util.truncate_path(os.path.join(default_output_dir, 'img2img-grids')), 'Output directory for img2img grids', component_args=hide_dirs),
    "outdir_save": OptionInfo(util.truncate_path(os.path.join(data_path, 'log', 'images')), "Directory for saving images using the Save button", component_args=hide_dirs),
    "outdir_init_images": OptionInfo(util.truncate_path(os.path.join(default_output_dir, 'init-images')), "Directory for saving init images when using img2img", component_args=hide_dirs),
}))

options_templates.update(options_section(('saving-to-dirs', "Saving to a directory", "saving"), {
    "save_to_dirs": OptionInfo(True, "Save images to a subdirectory"),
    "grid_save_to_dirs": OptionInfo(True, "Save grids to a subdirectory"),
    "use_save_to_dirs_for_ui": OptionInfo(False, "When using \"Save\" button, save images to a subdirectory"),
    "directories_filename_pattern": OptionInfo("[date]", "Directory name pattern", component_args=hide_dirs).link("wiki", "https://github.com/AUTOMATIC1111/stable-diffusion-webui/wiki/Custom-Images-Filename-Name-and-Subdirectory"),
    "directories_max_prompt_words": OptionInfo(8, "Max prompt words for [prompt_words] pattern", gr.Slider, {"minimum": 1, "maximum": 20, "step": 1, **hide_dirs}),
}))

options_templates.update(options_section(('upscaling', "Upscaling", "postprocessing"), {
    "unload_sd_during_upscale": OptionInfo(False, "Unload SD Model from VRAM to RAM during upscale"),
    "composite_tiles_on_gpu": OptionInfo(False, "Composite the Tiles on GPU").info("keep upscaled tiles on the GPU and blend overlaps with feathered weights instead of compositing on the CPU with PIL"),
    "ESRGAN_tile": OptionInfo(256, "Tile size for ESRGAN upscalers.", gr.Slider, {"minimum": 0, "maximum": 4096, "step": 16}).info("0 = no tiling"),
    "ESRGAN_tile_overlap": OptionInfo(32, "Tile overlap for ESRGAN upscalers.", gr.Slider, {"minimum": 0, "maximum": 2048, "step": 8}).info("Low values = visible seam"),
    "RCAN_tile": OptionInfo(512, "Tile size for RCAN upscaler. 0 = no tiling.", gr.Slider, {"minimum": 0, "maximum": 4096, "step": 16}),
    "RCAN_tile_overlap": OptionInfo(32, "Tile overlap for RCAN upscaler. Higher values = fewer artifacts but slower processing.", gr.Slider, {"minimum": 0, "maximum": 2048, "step": 8}),
    "PLKSR_tile": OptionInfo(512, "Tile size for PLKSR upscaler. 0 = no tiling.", gr.Slider, {"minimum": 0, "maximum": 2048, "step": 64}),
    "PLKSR_tile_overlap": OptionInfo(32, "Tile overlap for PLKSR upscaler. Higher values = fewer artifacts but slower processing.", gr.Slider, {"minimum": 0, "maximum": 256, "step": 16}),
    "DAT_tile": OptionInfo(256, "Tile size for DAT upscalers.", gr.Slider, {"minimum": 0, "maximum": 4096, "step": 32}).info("0 = no tiling"),
    "DAT_tile_overlap": OptionInfo(32, "Tile overlap for DAT upscalers.", gr.Slider, {"minimum": 0, "maximum": 2048, "step": 32}).info("Low values = visible seam"),
    "HAT_tile": OptionInfo(256, "Tile size for HAT upscalers.", gr.Slider, {"minimum": 0, "maximum": 4096, "step": 16}).info("0 = no tiling"),
    "HAT_tile_overlap": OptionInfo(32, "Tile overlap for HAT upscalers.", gr.Slider, {"minimum": 0, "maximum": 2048, "step": 16}).info("Low values = visible seam"),
    "SRFormer_tile": OptionInfo(176, "Tile size for SRFormer upscalers. Recommended: Multiple of 22 for SRFormer, Multiple of 16 for SRFormerLight", gr.Slider, {"minimum": 0, "maximum": 4096, "step": 2}).info("0 = no tiling"),
    "SRFormer_tile_overlap": OptionInfo(32, "Tile overlap for SRFormer upscalers. Recommended: Multiple of 22 for SRFormer, Multiple of 16 for SRFormerLight", gr.Slider, {"minimum": 0, "maximum": 2048, "step": 2}).info("Low values = visible seam"),
    "GRL_tile": OptionInfo(256, "Tile size for GRL upscalers.", gr.Slider, {"minimum": 0, "maximum": 4096, "step": 8}).info("0 = no tiling"),
    "GRL_tile_overlap": OptionInfo(32, "Tile overlap for GRL upscalers.", gr.Slider, {"minimum": 0, "maximum": 2048, "step": 8}).info("Low values = visible seam"),
    "OmniSR_tile": OptionInfo(256, "Tile size for OmniSR upscalers.", gr.Slider, {"minimum": 0, "maximum": 4096, "step": 8}).info("0 = no tiling"),
    "OmniSR_tile_overlap": OptionInfo(32, "Tile overlap for OmniSR upscalers.", gr.Slider, {"minimum": 0, "maximum": 2048, "step": 8}).info("Low values = visible seam"),
    "SPAN_tile": OptionInfo(256, "Tile size for SPAN upscalers.", gr.Slider, {"minimum": 0, "maximum": 4096, "step": 32}).info("0 = no tiling"),
    "SPAN_tile_overlap": OptionInfo(32, "Tile overlap for SPAN upscalers.", gr.Slider, {"minimum": 0, "maximum": 2048, "step": 32}).info("Low values = visible seam"),
    "COMPACT_tile": OptionInfo(0, "Tile size for COMPACT upscalers.", gr.Slider, {"minimum": 0, "maximum": 4096, "step": 16}).info("0 = no tiling"),
    "COMPACT_tile_overlap": OptionInfo(32, "Tile overlap for COMPACT upscalers.", gr.Slider, {"minimum": 0, "maximum": 2048, "step": 16}).info("Low values = visible seam"),
    "SPANDREL_tile": OptionInfo(256, "Tile size for upscalers in the upscale_models folder.", gr.Slider, {"minimum": 0, "maximum": 4096, "step": 16}).info("0 = no tiling"),
    "SPANDREL_tile_overlap": OptionInfo(32, "Tile overlap for upscalers in the upscale_models folder.", gr.Slider, {"minimum": 0, "maximum": 2048, "step": 8}).info("Low values = visible seam"),
    "realesrgan_enabled_models": OptionInfo(["R-ESRGAN 4x+", "R-ESRGAN 4x+ Anime6B"], "Select which Real-ESRGAN models to show in the web UI.", gr.CheckboxGroup, lambda: {"choices": shared_items.realesrgan_models_names()}),
    "dat_enabled_models": OptionInfo(["DAT x2", "DAT x3", "DAT x4"], "Select which DAT models to show in the web UI.", gr.CheckboxGroup, lambda: {"choices": shared_items.dat_models_names()}),
    "upscaler_for_img2img": OptionInfo(None, "Upscaler for img2img", gr.Dropdown, lambda: {"choices": [x.name for x in shared.sd_upscalers]}),
    "video_upscaler_default": OptionInfo("None", "Default video upscaler", gr.Dropdown, lambda: {"choices": ["None"] + [x.name for x in shared.sd_upscalers if x.name != "None"]}).info("initial upscaler selected in the Video tab Family/Video accordion; does not override API requests"),
    "set_scale_by_when_changing_upscaler": OptionInfo(False, "Automatically set the Scale by factor based on the name of the selected Upscaler."),
    "prefer_fp16_upscalers": OptionInfo(False, "Prefer to load Upscaler in half precision").info("increase speed; reduce quality; will try <b>fp16</b>, then <b>bf16</b>, then fall back to <b>fp32</b> if not supported").needs_restart(),
}))

options_templates.update(options_section(('face-restoration', "Face restoration", "postprocessing"), {
    "face_restoration": OptionInfo(False, "Restore faces", infotext='Face restoration').info("will use a third-party model on generation result to reconstruct faces"),
    "face_restoration_model": OptionInfo("CodeFormer", "Face restoration model", gr.Radio, lambda: {"choices": [x.name() for x in shared.face_restorers]}),
    "code_former_weight": OptionInfo(0.5, "CodeFormer weight", gr.Slider, {"minimum": 0, "maximum": 1, "step": 0.01}).info("0 = maximum effect; 1 = minimum effect"),
    "face_restoration_unload": OptionInfo(True, "Move face restoration model from VRAM into RAM after processing"),
}))

options_templates.update(options_section(('system', "System", "system"), {
    "auto_launch_browser": OptionInfo("Local", "Automatically open webui in browser on startup", gr.Radio, lambda: {"choices": ["Disable", "Local", "Remote"]}),
    "enable_console_prompts": OptionInfo(False, "Print prompts to console when generating with txt2img and img2img."),
    "show_warnings": OptionInfo(False, "Show warnings in console.").needs_reload_ui(),
    "show_gradio_deprecation_warnings": OptionInfo(True, "Show gradio deprecation warnings in console.").needs_reload_ui(),
    "memmon_poll_rate": OptionInfo(8, "VRAM usage polls per second during generation.", gr.Slider, {"minimum": 0, "maximum": 40, "step": 1}).info("0 = disable"),
    "samples_log_stdout": OptionInfo(False, "Always print all generation info to standard output"),
    "multiple_tqdm": OptionInfo(True, "Add a second progress bar to the console that shows progress for an entire job."),
    "enable_upscale_progressbar": OptionInfo(True, "Show a progress bar in the console for tiled upscaling."),
    "list_hidden_files": OptionInfo(True, "Load models/files in hidden directories").info("directory is hidden if its name starts with \".\""),
    "disable_mmap_load_safetensors": OptionInfo(False, "Disable memmapping for loading .safetensors files.").info("fixes very slow loading speed in some cases; unified with --disable-mmap"),
    "no_hashing": OptionInfo(False, "Skip SHA256 hashing of checkpoints and LoRAs").info("equivalent to --no-hashing; already cached hashes continue to work"),
    "skip_load_model_at_start": OptionInfo(False, "Skip loading initial model at startup").info("defers model loading until generation or explicit model selection; equivalent to --skip-load-model-at-start").needs_restart(),
    "dump_stacks_on_signal": OptionInfo(False, "Print stack traces before exiting the program with ctrl+c."),
    "concurrent_git_fetch_limit": OptionInfo(16, "Number of simultaneous extension update checks ", gr.Slider, {"step": 1, "minimum": 1, "maximum": 100}).info("reduce extension update check time"),
}))

options_templates.update(options_section(('profiler', "Profiler", "system"), {
    "profiling_explanation": OptionHTML("""
Those settings allow you to enable torch profiler when generating pictures.
Profiling allows you to see which code uses how much of computer's resources during generation.
Each generation writes its own profile to one file, overwriting previous.
The file can be viewed in <a href="chrome:tracing">Chrome</a>, or on a <a href="https://ui.perfetto.dev/">Perfetto</a> web site.
Warning: writing profile can take a lot of time, up to 30 seconds, and the file itelf can be around 500MB in size.
"""),
    "profiling_enable": OptionInfo(False, "Enable profiling"),
    "profiling_activities": OptionInfo(["CPU"], "Activities", gr.CheckboxGroup, {"choices": ["CPU", "CUDA"]}),
    "profiling_record_shapes": OptionInfo(True, "Record shapes"),
    "profiling_profile_memory": OptionInfo(True, "Profile memory"),
    "profiling_with_stack": OptionInfo(True, "Include python stack"),
    "profiling_filename": OptionInfo("trace.json", "Profile filename"),
}))

options_templates.update(options_section(('API', "API", "system"), {
    "api_enable_requests": OptionInfo(True, "Allow http:// and https:// URLs for input images in API", restrict_api=True),
    "api_forbid_local_requests": OptionInfo(True, "Forbid URLs to local resources", restrict_api=True),
    "api_useragent": OptionInfo("", "User agent for requests", restrict_api=True),
}))

options_templates.update(options_section(('sd', "Diffusion models", "sd"), {
    "sd_model_checkpoint": OptionInfo(None, "Diffusion checkpoint", gr.Dropdown, lambda: {"choices": shared_items.list_checkpoint_tiles(shared.opts.sd_checkpoint_dropdown_use_short), "allow_custom_value": True}, refresh=shared_items.refresh_checkpoints, infotext='Model hash'),
    "sd_checkpoint_load_mode": OptionInfo("Load on Generation", "Checkpoint load mode", gr.Dropdown, {"choices": ["Load on Generation", "Load when selected (instant)"]}).info("Load on Generation waits until the next Generate to load the selected weights. Instant loads the checkpoint, VAE or text encoder as soon as the current job finishes, or immediately when idle."),
    "allow_mid_generation_model_changes": OptionInfo(False, "Allow manual model changes during generation").info("By default, checkpoint, VAE and text encoder changes wait for the entire job, including all batches and X/Y/Z cells. Enable to let later batches or cells use a new selection."),
    "dit_checkpoints": OptionInfo(True, "List diffusion models as checkpoints", onchange=shared_items.refresh_dit_checkpoints),
    "sd_checkpoints_limit": OptionInfo(1, "Maximum number of checkpoints loaded at the same time", gr.Slider, {"minimum": 1, "maximum": 10, "step": 1}),
    "reload_checkpoint_only_when_changed": OptionInfo(False, "Only reload checkpoint on generate when changed").info("skips reloading checkpoint weights before each generation unless the selected checkpoint or its load settings changed"),
    "sd_text_encoder": OptionInfo("Automatic", "Text Encoder", ui_components.DropdownMulti, lambda: {"choices": shared_items.module_choices(shared_items.sd_text_encoder_items()), "allow_custom_value": False, "max_choices": 4}, refresh=shared_items.refresh_text_encoder_list).info("choose Text Encoder model(s): Automatic = match checkpoint; None = built-in only; select 1 or up to 4 loose TE files to combine them"),
    "klein_do_reference": OptionInfo(True, "Use the img2img input as a reference for FLUX.2 Klein").info("Keep the usual denoising strength and also condition on the first input image."),
    "anima_do_reference": OptionInfo(False, "Use the img2img input as a reference for Anima (experimental)").info("Use a compatible Anima Edit LoRA. References are resized to each pass."),
    "qwen21_do_reference": OptionInfo(False, "Use the img2img input as a reference for Qwen-Image 2.1", infotext="QwenImage21 input reference").info("Use the first input for vision and latent conditioning. Keep the usual denoising strength."),
    "krea2_do_reference": OptionInfo(False, "Use the img2img input as a reference for Krea 2", infotext="Krea 2 input reference").info("Use a compatible edit LoRA. The input takes the first of three reference slots."),
    "moss_do_reference": OptionInfo("Disable", "MOSS-Image reference method", gr.Dropdown, {"choices": list(family_controls.MOSS_REFERENCE_METHODS)}, infotext="MOSS reference method").info("Select the format of your edit LoRA. In img2img the first input is also used as a reference. Disable keeps explicit references available."),
    "reference_max_side": OptionInfo(0, "Qwen Image 2.1 maximum reference side (px)", gr.Slider, {"minimum": 0, "maximum": 4096, "step": 32}).info("0 keeps the recipe size. Caps the longest side after applying the target area, using the same size for vision and VAE. Output dimensions stay unchanged."),
    "sd_text_encoder_show_checkpoints": OptionInfo(False, "Show checkpoints in the Text Encoder list").info("Include full checkpoints and unclassified files from checkpoint directories. Saved selections remain available when disabled."),
    "family_auto_apply_defaults": OptionInfo(False, "Auto-apply family defaults when switching native model").info("when enabled, switching to a different native checkpoint updates steps, CFG, shift, and empty negative prompt automatically"),
    "enable_quantization": OptionInfo(False, "Enable quantization in K samplers for sharper and cleaner results. This may change existing seeds").needs_reload_ui(),
    "emphasis": OptionInfo("Original", "Emphasis mode", gr.Radio, lambda: {"choices": [x.name for x in sd_emphasis.options]}, infotext="Emphasis").info("makes it possible to make model to pay (more:1.1) or (less:0.9) attention to text when you use the syntax in prompt; " + sd_emphasis.get_options_descriptions()),
    "comma_padding_backtrack": OptionInfo(20, "Prompt word wrap length limit", gr.Slider, {"minimum": 0, "maximum": 74, "step": 1}).info("in tokens - for texts shorter than specified, if they don't fit into 75 token limit, move them to the next 75 token chunk"),
    "CLIP_stop_at_last_layers": OptionInfo(1, "Clip skip", gr.Slider, {"minimum": 1, "maximum": 12, "step": 1}, infotext="Clip skip").link("wiki", "https://github.com/AUTOMATIC1111/stable-diffusion-webui/wiki/Features#clip-skip").info("ignore last layers of CLIP network; 1 ignores none, 2 ignores one layer"),
    "upcast_attn": OptionInfo(False, "Upcast cross attention layer to float32"),
    "randn_source": OptionInfo("GPU", "Random number generator source.", gr.Radio, {"choices": ["GPU", "CPU", "NV"]}, infotext="RNG").info("changes seeds drastically; use CPU to produce the same picture across different videocard vendors; use NV to produce same picture as on NVidia videocards"),
    "tiling": OptionInfo(False, "Tiling", infotext='Tiling').info("produce a tileable picture"),
    "reflective_padding_vae_sd": OptionInfo("Automatic", "Reflective VAE padding (for VAEs like MS-LC-EQ-D-VR VAE and Pad EQB7)", gr.Radio, {"choices": ["Automatic", "Disabled", "Enabled"]}, onchange=shared_items.refresh_vae_reflective_padding, infotext="reflective vae padding").info("Automatic enables reflective Conv2d padding when a reflective-trained VAE is detected and disables it for standard VAEs"),
}))

options_templates.update(options_section(('vae', "VAE", "sd"), {
    "sd_vae_explanation": OptionHTML("""
<abbr title='Variational autoencoder'>VAE</abbr> is a neural network that transforms a standard <abbr title='red/green/blue'>RGB</abbr>
image into latent space representation and back. Latent space representation is what stable diffusion is working on during sampling
(i.e. when the progress bar is between empty and full). For txt2img, VAE is used to create a resulting image after the sampling is finished.
For img2img, VAE is used to process user's input image before the sampling, and to create an image after sampling.
"""),
    "sd_vae_checkpoint_cache": OptionInfo(0, "VAE Checkpoints to cache in RAM", gr.Slider, {"minimum": 0, "maximum": 10, "step": 1}),
    "sd_vae": OptionInfo("Automatic", "SD VAE", gr.Dropdown, lambda: {"choices": shared_items.module_choices(shared_items.sd_vae_items()), "allow_custom_value": True}, refresh=shared_items.refresh_vae_list, infotext='VAE').info("choose VAE model: Automatic = use one with same filename as checkpoint; None = use VAE from checkpoint"),
    "sd_audio_vae": OptionInfo("Automatic", "Audio VAE", gr.Dropdown, lambda: {"choices": family_controls.role_items('audio_vae'), "allow_custom_value": True}, infotext='Audio VAE').info("for models that make audio; Automatic = the audio VAE the model family names"),
    "sd_latent_upscaler": OptionInfo("Automatic", "Latent upscaler", gr.Dropdown, lambda: {"choices": family_controls.role_items('latent_upscaler'), "allow_custom_value": True}, infotext='Latent upscaler').info("for models with a latent upscaler stage; Automatic = the latent upscaler the model family names"),
    "sd_clip_vision": OptionInfo("Automatic", "CLIP vision", gr.Dropdown, lambda: {"choices": family_controls.role_items('clip_vision'), "allow_custom_value": True}, infotext='CLIP vision').info("for models that can take a CLIP vision output, from models/clip_vision; Automatic = the one the model family names, none when it names none"),
    "sd_audio_encoder": OptionInfo("Automatic", "Audio encoder", gr.Dropdown, lambda: {"choices": family_controls.role_items('audio_encoder'), "allow_custom_value": True}, infotext='Audio encoder').info("for models that can take an audio encoder output, from models/audio_encoders; Automatic = the one the model family names, none when it names none"),
    "sd_vae_overrides_per_model_preferences": OptionInfo(True, "Selected VAE overrides per-model preferences").info("you can set per-model VAE either by editing user metadata for checkpoints, or by making the VAE have same name as checkpoint"),
    "auto_vae_precision_bfloat16": OptionInfo(False, "Automatically convert VAE to bfloat16").info("triggers when a tensor with NaNs is produced in VAE; disabling the option in this case will result in a black square image; if enabled, overrides the option below"),
    "auto_vae_precision": OptionInfo(True, "Automatically revert VAE to 32-bit floats").info("triggers when a tensor with NaNs is produced in VAE; disabling the option in this case will result in a black square image"),
    "vae_strip_decode": OptionInfo("Automatic", "VAE strip decoding (RAM offload)", gr.Radio, {"choices": ["Automatic", "Enabled", "Disabled"]}).info("Automatic keeps fast in-VRAM decoding and uses RAM-offloaded horizontal strip decoding instead of 2D tiled decode on OOM or Never OOM for batch-normalized 2D VAEs (preserves full-image GroupNorm and colors); Enabled always uses RAM-offloaded strip decoding; Disabled restores stock 2D tiled decode"),
    "vae_strip_height": OptionInfo(128, "VAE strip decoding height (rows)", gr.Slider, {"minimum": 16, "maximum": 1024, "step": 16}).info("output pixel rows decoded per strip when VAE strip decoding runs; smaller values use less VRAM"),
}))

options_templates.update(options_section(('model-paths', "Extra model directories", "sd"), {
    "model_dirs_status": OptionHTML(
        model_dirs.status_html,
        refresh=model_dirs.refresh_all_paths_and_status,
        hide_if_dir_config_hidden=True,
    ),
    "extra_ckpt_dirs": OptionInfo("", "Additional checkpoints directories", component_args={"lines": 2, "placeholder": "One directory path per line", **hide_dirs}, onchange=shared_items.refresh_extra_ckpt_dirs).info("one folder per line, scanned in addition to models/Stable-diffusion and --ckpt-dir"),
    "extra_diffusion_models_dirs": OptionInfo("", "Additional diffusion models directories", component_args={"lines": 2, "placeholder": "One directory path per line", **hide_dirs}, onchange=shared_items.refresh_extra_diffusion_dirs).info("one folder per line, scanned in addition to models/diffusion_models, models/unet and --diffusion-models-dir"),
    "extra_text_encoders_dirs": OptionInfo("", "Additional text encoder directories", component_args={"lines": 2, "placeholder": "One directory path per line", **hide_dirs}, onchange=shared_items.refresh_extra_te_dirs).info("one folder per line, scanned in addition to models/text_encoders and --text-encoders-dir"),
    "extra_vae_dirs": OptionInfo("", "Additional VAE directories", component_args={"lines": 2, "placeholder": "One directory path per line", **hide_dirs}, onchange=shared_items.refresh_extra_vae_dirs).info("one folder per line, scanned in addition to models/VAE and --vae-dir"),
    "extra_lora_dirs": OptionInfo("", "Additional LoRA directories", component_args={"lines": 2, "placeholder": "One directory path per line", **hide_dirs}, onchange=shared_items.refresh_extra_lora_dirs).info("one folder per line, scanned in addition to models/Lora and --lora-dir"),
    "extra_model_patches_dirs": OptionInfo("", "Additional model patches directories", component_args={"lines": 2, "placeholder": "One directory path per line", **hide_dirs}, onchange=shared_items.refresh_extra_role_dirs).info("one folder per line, scanned in addition to models/model_patches and --model-patches-dir"),
    "extra_clip_vision_dirs": OptionInfo("", "Additional CLIP vision directories", component_args={"lines": 2, "placeholder": "One directory path per line", **hide_dirs}, onchange=shared_items.refresh_extra_role_dirs).info("one folder per line, scanned in addition to models/clip_vision"),
    "extra_audio_encoders_dirs": OptionInfo("", "Additional audio encoder directories", component_args={"lines": 2, "placeholder": "One directory path per line", **hide_dirs}, onchange=shared_items.refresh_extra_role_dirs).info("one folder per line, scanned in addition to models/audio_encoders"),
    "extra_latent_upscale_dirs": OptionInfo("", "Additional latent upscale models directories", component_args={"lines": 2, "placeholder": "One directory path per line", **hide_dirs}, onchange=shared_items.refresh_extra_role_dirs).info("one folder per line, scanned in addition to models/latent_upscale_models"),
    "extra_geometry_estimation_dirs": OptionInfo("", "Additional geometry estimation directories", component_args={"lines": 2, "placeholder": "One directory path per line", **hide_dirs}, onchange=shared_items.refresh_extra_role_dirs).info("one folder per line, scanned in addition to models/geometry_estimation and --geometry-estimation-dir"),
    "extra_detection_dirs": OptionInfo("", "Additional detection directories", component_args={"lines": 2, "placeholder": "One directory path per line", **hide_dirs}, onchange=shared_items.refresh_extra_role_dirs).info("one folder per line, scanned in addition to models/detection and --detection-dir"),
    "extra_background_removal_dirs": OptionInfo("", "Additional background removal directories", component_args={"lines": 2, "placeholder": "One directory path per line", **hide_dirs}, onchange=shared_items.refresh_extra_role_dirs).info("one folder per line, scanned in addition to models/background_removal and --background-removal-dir"),
}))

options_templates.update(options_section(('anima_remap', "Anima Remap", "sd"), {
    "anima_lora_auto_remap": OptionInfo(True, "Auto-remap Anima LoRAs across 28/40/52-block models").info("automatically aligns block indices when applying an earlier-generation Anima LoRA onto a larger Anima model (28->40, 40->52, 28->52)"),
    "anima_lllite_auto_remap": OptionInfo(True, "Auto-remap Anima ControlNet-LLLite across 28/40/52-block models").info("routes Anima LLLite blocks to the matching physical blocks of the loaded Anima model without duplicating weights"),
    "anima_remap_manifest": OptionInfo(anima_remap.AUTO_MANIFEST_LABEL, "Anima remap manifest", gr.Dropdown, lambda: {"choices": anima_remap.list_manifest_choices()}).info("Auto selects the matching expand manifest per LoRA or ControlNet-LLLite; pick a specific JSON file to force it"),
    "anima_lora_mismatch_policy": OptionInfo(anima_remap.MISMATCH_ERROR, "When an Anima LoRA has more blocks than the model", gr.Radio, {"choices": list(anima_remap.MISMATCH_POLICIES)}).info("Error stops generation instead of silently dropping unmatched higher blocks"),
    "anima_lora_extend_to_new_layers": OptionInfo(False, "Extend remapped Anima LoRAs onto newly-inserted layers (experimental)").info("projects base block LoRA weights onto newly-inserted Anima blocks using neighbor blending"),
    "anima_lora_extend_strength": OptionInfo(0.5, "Anima LoRA extension strength", gr.Slider, {"minimum": 0.0, "maximum": 2.0, "step": 0.05}).info("multiplier applied to extended LoRA tensors on newly-inserted layers"),
    "anima_lora_extend_blend_ratio": OptionInfo(1.0, "Anima LoRA extension front/back blend ratio", gr.Slider, {"minimum": 0.0, "maximum": 1.0, "step": 0.05}).info("1.0 copies only the preceding base block; lower values blend in the following base block"),
    "anima_lora_save_remapped": OptionInfo(False, "Save remapped Anima LoRA copies to disk cache").info("writes a hashed _animaremap copy alongside the source LoRA for reuse across runs"),
    "anima_lllite_extend_to_new_layers": OptionInfo(False, "Extend remapped Anima ControlNet-LLLite onto newly-inserted layers (experimental)").info("routes each newly-inserted block to its preceding base LLLite module scaled by extension strength"),
    "anima_lllite_extend_strength": OptionInfo(0.5, "Anima ControlNet-LLLite extension strength", gr.Slider, {"minimum": 0.0, "maximum": 2.0, "step": 0.05}).info("strength multiplier for LLLite control on newly-inserted blocks"),
}))

options_templates.update(options_section(('classic-sd', "Classic SD1 / SD2 / SDXL", "sd"), {
    "sdxl_zero_neg": OptionInfo(True, "Zero text conditioning for empty SDXL negative prompts", infotext="SDXL zero negative").info("Turn off to use the encoded empty text instead. Applies to SDXL and its Refiner. Nonempty negative prompts keep their conditioning."),
    "sdxl_clip_l_skip": OptionInfo(False, "Clip skip SDXL", gr.Checkbox).info("Enable Clip skip for the secondary clip model in sdxl. Has no effect on SD 1.5 or SD 2.0/2.1."),
    "dynamic_clip_skip_enabled": OptionInfo(False, "Dynamic clip skip ramp", gr.Checkbox).info("Start sampling with a higher clip skip and decrease by 1 each step until reaching 2."),
    "dynamic_clip_skip_start": OptionInfo(4, "Dynamic clip skip: starting clip skip", gr.Slider, {"minimum": 2, "maximum": 12, "step": 1}).info("Only used when dynamic clip skip ramp is enabled; will clamp to model minimum and 2+."),
    "dynamic_clip_skip_use_schedule": OptionInfo(False, "Dynamic clip skip: use custom schedule", gr.Checkbox).info("Use a custom per-step clip skip schedule instead of the default ramp."),
    "dynamic_clip_skip_schedule_values": OptionInfo("", "Dynamic clip skip: schedule (comma-separated)", component_args={"placeholder": "e.g. 9,7,4,3,3,3,2"}).info("Numbers are clip-skip values per step; if steps exceed the list, the last value repeats."),
    "hires_fix_refiner_pass": OptionInfo("second pass", "Hires fix: which pass to enable refiner for", gr.Radio, {"choices": ["first pass", "second pass", "both passes"]}, infotext="Hires refiner"),
    "sdxl_crop_top": OptionInfo(0, "crop top coordinate"),
    "sdxl_crop_left": OptionInfo(0, "crop left coordinate"),
    "sdxl_refiner_low_aesthetic_score": OptionInfo(2.5, "SDXL low aesthetic score", gr.Number).info("used for refiner model negative prompt"),
    "sdxl_refiner_high_aesthetic_score": OptionInfo(6.0, "SDXL high aesthetic score", gr.Number).info("used for refiner model prompt"),
    "refiner_lora_replacement": OptionInfo("", "Default LoRA rules for Refiner", gr.Textbox, {"lines": 3}).info("Initial rules for the Refiner panel. One per line: old=new replaces a name, -name removes it, -* clears the list, name+0.8 adds a LoRA. Leave blank to inherit the base LoRAs.").needs_reload_ui(),
    "token_merging_ratio": OptionInfo(0.0, "Token merging ratio", gr.Slider, {"minimum": 0.0, "maximum": 0.9, "step": 0.05}, infotext='Token merging ratio').link("PR", "https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/9256").info("0=disable, higher=faster"),
    "token_merging_ratio_img2img": OptionInfo(0.0, "Token merging ratio for img2img", gr.Slider, {"minimum": 0.0, "maximum": 0.9, "step": 0.05}).info("only applies if non-zero and overrides above"),
    "token_merging_stride": OptionInfo(2, "Token merging stride", gr.Slider, {"minimum": 1, "maximum": 8, "step": 1}, infotext="Token merging stride").info("Spacing of the anchor grid in classic UNets. 1 disables merging. Requires a positive merging ratio."),
    "token_merging_downsample": OptionInfo(1, "Token merging maximum downsample", gr.Slider, {"minimum": 1, "maximum": 4, "step": 1}, infotext="Token merging downsample").info("Include attention at lower resolutions. Try 2 for SDXL. Larger values may affect detail."),
    "token_merging_no_rand": OptionInfo(False, "Use fixed token merging anchors", infotext="Token merging fixed anchors").info("Pick the top left token in each cell instead of sampling a random anchor."),
    "token_merging_ratio_hr": OptionInfo(0.0, "Token merging ratio for high-res pass", gr.Slider, {"minimum": 0.0, "maximum": 0.9, "step": 0.05}, infotext='Token merging ratio hr').info("only applies if non-zero and overrides above"),
    "sd_vae_encode_method": OptionInfo("Full", "VAE type for encode", gr.Radio, {"choices": ["Full", "TAESD"]}, infotext='VAE Encoder').info("method to encode image to latent (use in img2img, hires-fix or inpaint mask)"),
    "sd_vae_decode_method": OptionInfo("Full", "VAE type for decode", gr.Radio, {"choices": ["Full", "TAESD"]}, infotext='VAE Decoder').info("method to decode latent to image"),
    "epsilon_scaling_enabled": OptionInfo(False, "Enable epsilon scaling").info("Scale the guided prediction to mitigate exposure bias during sampling."),
    "epsilon_scaling_factor": OptionInfo(1.005, "Epsilon scaling factor", gr.Slider, {"minimum": 0.5, "maximum": 1.5, "step": 0.001}).info("Noise scaling multiplier from 'Elucidating the Exposure Bias in Diffusion Models'."),
}))

options_templates.update(options_section(('img2img', "img2img", "sd"), {
    "inpainting_mask_weight": OptionInfo(1.0, "Inpainting conditioning mask strength", gr.Slider, {"minimum": 0.0, "maximum": 1.0, "step": 0.01}, infotext='Conditional mask weight'),
    "initial_noise_multiplier": OptionInfo(1.0, "Noise multiplier for img2img", gr.Slider, {"minimum": 0.0, "maximum": 1.5, "step": 0.001}, infotext='Noise multiplier'),
    "img2img_extra_noise": OptionInfo(0.0, "Extra noise multiplier for img2img and hires fix", gr.Slider, {"minimum": 0.0, "maximum": 1.0, "step": 0.01}, infotext='Extra noise').info("0 = disabled (default); should be lower than denoising strength"),
    "img2img_color_correction": OptionInfo(False, "Apply color correction to img2img results to match original colors."),
    "img2img_fix_steps": OptionInfo(False, "With img2img, do exactly the amount of steps the slider specifies.").info("normally you'd do less with less denoising"),
    "img2img_background_color": OptionInfo("#ffffff", "With img2img, fill transparent parts of the input image with this color.", ui_components.FormColorPicker, {}),
    "img2img_editor_height": OptionInfo(720, "Height of the image editor", gr.Slider, {"minimum": 80, "maximum": 1600, "step": 1}).info("in pixels").needs_reload_ui(),
    "img2img_sketch_default_brush_color": OptionInfo("#ffffff", "Sketch initial brush color", ui_components.FormColorPicker, {}).info("default brush color of img2img sketch").needs_reload_ui(),
    "img2img_inpaint_mask_brush_color": OptionInfo("#ffffff", "Inpaint mask brush color", ui_components.FormColorPicker,  {}).info("brush color of inpaint mask").needs_reload_ui(),
    "img2img_inpaint_sketch_default_brush_color": OptionInfo("#ffffff", "Inpaint sketch initial brush color", ui_components.FormColorPicker, {}).info("default brush color of img2img inpaint sketch").needs_reload_ui(),
    "img2img_inpaint_mask_high_contrast": OptionInfo(False, "Use high-contrast brush for inpainting").info("use a checkerboard pattern instead of a solid color").needs_reload_ui(),
    "img2img_inpaint_mask_scribble_alpha": OptionInfo(75, "Inpaint mask alpha (transparency)", gr.Slider, {"minimum": 0, "maximum": 100, "step": 1}).info("only affects solid color brush").needs_reload_ui(),
    "return_mask": OptionInfo(False, "For inpainting, include the greyscale mask in results for web"),
    "return_mask_composite": OptionInfo(False, "For inpainting, include masked composite in results for web"),
    "img2img_batch_show_results_limit": OptionInfo(32, "Show the first N batch img2img results in UI", gr.Slider, {"minimum": -1, "maximum": 1000, "step": 1}).info('0: disable, -1: show all images. Too many images can cause lag'),
    "img2img_batch_use_original_name": OptionInfo(False, "Use input filenames in img2img Batch").info("Keep the source name even when using the default output directory. An explicit Batch output directory already uses the source name."),
    "img2img_batch_process_order": OptionInfo("Natural (A to Z)", "Batch img2img process order", gr.Dropdown, {"choices": IMG2IMG_BATCH_ORDER_CHOICES}),
    "overlay_inpaint": OptionInfo(True, "Overlay original for inpaint").info("when inpainting, overlay the original image over the areas that weren't inpainted."),
    "img2img_inpaint_precise_mask": OptionInfo(False, "High precision inpaint mask blur and compositing", infotext="High precision mask").info("Keep the mask in FP32 when blurring and blending. Uses more system RAM."),
    "img2img_autosize": OptionInfo(False, "Set img2img width and height on image upload").info("Use the new image size rounded to the model's resolution step. Applies to Resize to, including Sketch and Inpaint. Drawing a mask does not resize the output.").needs_reload_ui(),
    "img2img_scale_round_to_16": OptionInfo(False, "Round img2img Resize by scale dimensions to multiples of 16"),
}))

options_templates.update(options_section(('optimizations', "Optimizations", "sd"), {
    # "cross_attention_optimization": OptionInfo("Automatic", "Cross attention optimization", gr.Dropdown, lambda: {"choices": shared_items.cross_attention_optimizations()}),
    "s_min_uncond": OptionInfo(0.0, "Negative Guidance minimum sigma", gr.Slider, {"minimum": 0.0, "maximum": 15.0, "step": 0.01}, infotext='NGMS').link("PR", "https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/9177").info("skip negative prompt for some steps when the image is almost ready; 0=disable, higher=faster"),
    "s_min_uncond_all": OptionInfo(False, "Negative Guidance minimum sigma all steps", infotext='NGMS all steps').info("By default, NGMS above skips every other step; this makes it skip all steps"),
    "easycache_mode": OptionInfo("Off", "EasyCache mode", gr.Radio, {"choices": ["Off", "EasyCache", "LazyCache", "ForecastCache"]}, infotext="EasyCache mode").info("step caching recipe for native DiT/video models and SD1.5/SDXL; Off leaves sampling untouched; ForecastCache extrapolates skipped steps to preserve fine detail"),
    "easycache_reuse_threshold": OptionInfo(0.2, "EasyCache reuse threshold", gr.Slider, {"minimum": 0.0, "maximum": 3.0, "step": 0.01}, infotext="EasyCache reuse threshold").info("threshold for reusing cached denoising steps"),
    "easycache_start_percent": OptionInfo(0.15, "EasyCache start percent", gr.Slider, {"minimum": 0.0, "maximum": 1.0, "step": 0.01}, infotext="EasyCache start percent").info("relative sampling position to start caching"),
    "easycache_end_percent": OptionInfo(0.95, "EasyCache end percent", gr.Slider, {"minimum": 0.0, "maximum": 1.0, "step": 0.01}, infotext="EasyCache end percent").info("relative sampling position to stop caching"),
    "easycache_max_skip": OptionInfo(2, "ForecastCache max consecutive skipped steps", gr.Slider, {"minimum": 1, "maximum": 100, "step": 1}, infotext="ForecastCache max skip").info("maximum consecutive forecast steps in ForecastCache mode (2 recommended for video, higher tolerated on still images)"),
    "easycache_verbose": OptionInfo(False, "EasyCache verbose logging", infotext="EasyCache verbose").info("log verbose EasyCache/LazyCache information"),
    "pad_cond_uncond": OptionInfo(False, "Pad prompt/negative prompt", infotext='Pad conds').info("improves performance when prompt and negative prompt have different lengths; changes seeds"),
    "pad_cond_uncond_v0": OptionInfo(False, "Pad prompt/negative prompt (v0)", infotext='Pad conds v0').info("alternative implementation for the above; used prior to 1.6.0 for DDIM sampler; overrides the above if set; WARNING: truncates negative prompt if it's too long; changes seeds"),
    "persistent_cond_cache": OptionInfo(True, "Persistent cond cache").info("do not recalculate conds from prompts if prompts have not changed since previous calculation"),
    "sd_unet_dtype": OptionInfo("Automatic", "Diffusion model dtype", gr.Radio, {"choices": ["Automatic", "fp16", "bf16", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2", "int8_convrot", "sdnq"]}).info("storage dtype of the diffusion model weights; fp8_e4m3fn_fast enables fp8 optimizations / fast matrix multiplication; int8_convrot quantizes eligible linear weights on the fly at load time to per-channel ConvRot INT8 (halving weight VRAM and accelerating BF16/FP16 models on SM 7.5+ NVIDIA GPUs); sdnq quantizes eligible weights on the fly using SDNQ (configured in Settings -> SDNQ Quantization, requires optional sdnq package); Automatic follows the checkpoint and the command line flags; quantized files keep their format and a dtype the model does not support falls back to one it does, with a notice; the format of each part goes to the infotext as Weights format; changing it reloads the model"),
    "sd_text_encoder_dtype": OptionInfo("Automatic", "Text Encoder dtype", gr.Dropdown, {"choices": ["Automatic", "fp32", "fp16", "bf16", "fp8_e4m3fn", "fp8_e5m2", "sdnq"]}).info("dtype override when loading text encoders; sdnq quantizes eligible text encoder weights on the fly using Settings -> SDNQ Quantization; Automatic follows the model family and command line flags; changing it reloads the active model"),
    "sd_vae_dtype": OptionInfo("Automatic", "VAE dtype / device", gr.Dropdown, {"choices": ["Automatic", "fp32", "fp16", "bf16", "cpu"]}).info("precision or CPU offload for the VAE; Automatic follows the backend and command line flags; applies dynamically to active VAE"),
    "dynamic_vram": OptionInfo("Automatic", "Dynamic VRAM", gr.Radio, {"choices": ["Automatic", "Enabled", "Disabled"]}).info("startup default when no command line VRAM flag is passed").needs_restart(),
    "vram_headroom": OptionInfo(0.0, "Dynamic VRAM extra headroom (GB)", gr.Slider, {"minimum": 0.0, "maximum": 16.0, "step": 0.25}).info("0 = Automatic (CLI default); extra VRAM kept free by Dynamic VRAM when --vram-headroom is not passed").needs_restart(),
    "fast_features": OptionInfo([], "Comfy backend fast features", gr.CheckboxGroup, {"choices": ["fp16_accumulation", "fp8_matrix_mult", "cublas_ops", "autotune", "diffusion_graphs"]}).info("startup --fast features applied when --fast is not passed on the command line").needs_restart(),
    "attention_kernel": OptionInfo("Automatic", "Attention kernel", gr.Radio, {"choices": ["Automatic", "pytorch", "xformers", "flash", "sage", "sage3", "ck", "sdnq"]}).info("kernel of the attention of the diffusion model (UNet or DiT), the VAE and the text encoders keep the default; Automatic follows the command line flags; a kernel that is not installed (xformers also needs --xformers) falls back to Automatic with a notice; the kernel in use goes to the infotext as Attention when it is not the backend default; changing it reloads the model"),
    "attention_kernel_status": OptionHTML(_attention_kernel_status_html),
    "unlocked_fp32_linear_mode": OptionInfo("Automatic", "Unlocked FP32-accumulate Triton Linear", gr.Radio, {"choices": ["Automatic", "Force On", "Off"]}).info("accelerates dense BF16/FP16->FP32 linear layers via custom Triton GEMM on unlocked GeForce Turing/Ampere/Ada GPUs where cuBLAS heuristics stay capped at half rate; Automatic benchmarks Triton vs cuBLAS once on the active GPU and stays off with zero overhead when cuBLAS is already full rate; applies live without restart"),
    "unlocked_fp32_linear_dtypes": OptionInfo("BF16 + FP16", "Unlocked FP32 Linear dtypes", gr.Dropdown, {"choices": ["BF16 + FP16", "BF16 only", "FP16 only"]}).info("Turing uses FP16 only; FP16 automatically defers to cuBLAS when fp16_accumulation is enabled"),
    "unlocked_fp32_linear_min_speedup": OptionInfo(1.40, "Unlocked FP32 Linear auto speedup threshold", gr.Slider, {"minimum": 1.05, "maximum": 1.80, "step": 0.05}).info("minimum Triton/cuBLAS GEMM speedup factor required for Automatic mode to enable (1.40 = +40%)"),
    "unlocked_fp32_linear_status": OptionHTML(_unlocked_fp32_linear_status_html),
}))

options_templates.update(options_section(('sdnq', "SDNQ Quantization", "sd"), {
    "sdnq_status": OptionHTML(_sdnq_status_html),
    "sdnq_weights_dtype": OptionInfo("int8", "SDNQ weights dtype", gr.Dropdown, {"choices": ["int8", "uint8", "float8_e4m3fn", "int6", "uint6", "uint5", "uint4", "int4", "float4_e2m1fn", "uint3", "uint2"], "allow_custom_value": True}).info("storage format for diffusion model weights when Diffusion model dtype is set to sdnq; custom SDNQ dtype strings are accepted"),
    "sdnq_quantized_matmul": OptionInfo("disabled", "SDNQ quantized matmul", gr.Dropdown, {"choices": ["disabled", "auto", "int8", "uint8", "float8_e4m3fn", "float16"]}).info("Triton dynamic quantized matmul mode on CUDA; disabled dequantizes weights eagerly before matmul (compatible with torch.compile)"),
    "sdnq_weights_dtype_te": OptionInfo("Same as model", "SDNQ text encoder weights dtype", gr.Dropdown, {"choices": ["Same as model", "int8", "uint8", "float8_e4m3fn", "int6", "uint6", "uint5", "uint4", "int4", "float4_e2m1fn", "uint3", "uint2"], "allow_custom_value": True}).info("storage format for text encoder weights when Text Encoder dtype is set to sdnq; Same as model follows SDNQ weights dtype"),
    "sdnq_use_svd": OptionInfo(False, "SDNQ use SVDQuant low-rank residual", gr.Checkbox).info("store a low-rank SVD residual alongside quantized weights to preserve quality at low bitwidths (especially 4-bit and below)"),
    "sdnq_svd_rank": OptionInfo(32, "SDNQ SVD rank", gr.Slider, {"minimum": 8, "maximum": 256, "step": 8}).info("rank of the SVDQuant residual when SVDQuant is enabled"),
    "sdnq_quantize_on_gpu": OptionInfo(True, "SDNQ quantize weights on GPU", gr.Checkbox).info("perform load-time quantization on the target GPU for speed; automatically uses CPU when load device is CPU"),
    "sdnq_group_size": OptionInfo(0, "SDNQ group size", gr.Dropdown, {"choices": [0, -1, -2, 32, 64, 128, 256]}).info("per-group quantization size; 0 = SDNQ automatic, -1 = per-channel, -2 = per-tensor, or an explicit group size"),
    "sdnq_use_hadamard": OptionInfo(False, "SDNQ use Hadamard rotation", gr.Checkbox).info("apply block Hadamard rotation before quantization to suppress weight outliers"),
    "sdnq_hadamard_group_size": OptionInfo(256, "SDNQ Hadamard group size", gr.Dropdown, {"choices": [64, 128, 256, 512]}).info("block size for Hadamard rotation when enabled"),
    "sdnq_use_codebook": OptionInfo(False, "SDNQ use Lloyd-Max codebook", gr.Checkbox).info("use non-uniform Lloyd-Max codebook quantization for low-bit weights"),
    "sdnq_use_dynamic_quantization": OptionInfo(False, "SDNQ dynamic per-layer precision", gr.Checkbox).info("let SDNQ choose per-layer precision dynamically based on quantization error"),
    "sdnq_dynamic_loss_threshold": OptionInfo(-1.0, "SDNQ dynamic quantization loss threshold", gr.Number).info("error threshold for dynamic per-layer precision; -1.0 uses SDNQ default"),
    "sdnq_svd_steps": OptionInfo(8, "SDNQ SVD power-iteration steps", gr.Slider, {"minimum": 1, "maximum": 32, "step": 1}).info("number of randomized SVD power-iteration steps when SVDQuant is enabled"),
    "sdnq_dequantize_fp32": OptionInfo(True, "SDNQ dequantize in FP32", gr.Checkbox).info("compute dequantization intermediates in FP32 before casting to compute dtype"),
    "sdnq_lora_mode": OptionInfo("auto", "SDNQ LoRA mode", gr.Radio, {"choices": ["auto", "sidechannel", "requantize"]}).info("how LoRAs apply to SDNQ layers: auto uses lossless side-channel on <8-bit layers and requantize on >=8-bit layers; sidechannel forces lossless side-channel for standard LoRAs; requantize always merges and requantizes"),
    "sdnq_quantize_conv_layers": OptionInfo(False, "SDNQ quantize Conv2d layers", gr.Checkbox).info("also quantize eligible 4D Conv2d weights (helpful on classic SD1.5/SDXL UNets)"),
    "sdnq_quantize_embedding_layers": OptionInfo(False, "SDNQ quantize Embedding layers", gr.Checkbox).info("also quantize eligible 2D Embedding tables (helpful on large LLM text encoders)"),
    "sdnq_modules_to_not_convert": OptionInfo("", "SDNQ modules to not convert", gr.Textbox, {"placeholder": "Comma-separated module name substrings"}).info("additional comma-separated layer name substrings kept unquantized on top of built-in sensitive skip layers"),
    "sdnq_attn_dtype": OptionInfo("int8", "SDNQ attention dtype", gr.Radio, {"choices": ["int8", "float8_e4m3fn", "float16"]}).info("quantization dtype used by SDNQ Triton quantized FlashAttention when Attention kernel is set to sdnq"),
    "sdnq_attn_smooth_k": OptionInfo(True, "SDNQ attention Smooth-K", gr.Checkbox).info("enable key-channel smoothing in SDNQ quantized FlashAttention"),
    "sdnq_attn_hadamard": OptionInfo(False, "SDNQ attention Hadamard rotation", gr.Checkbox).info("enable Hadamard rotation in SDNQ quantized FlashAttention"),
}))

options_templates.update(options_section(multigpu.settings_section(), {
    "multigpu_status": OptionHTML(multigpu.gpu_summary_html()),
    "multigpu_show_bar": OptionInfo(False, "Show Offloading / MultiGPU / Devices bar at top of UI").info("collapsible quick bar above the tabs (hidden by default); enable here to display it and click Hide bar inside it anytime to hide it permanently"),
}))
options_templates.update(options_section(multigpu.multigpu_only_settings_section(), {
    "sd_primary_gpu": OptionInfo("Default", "Primary GPU", gr.Dropdown, lambda: {"choices": multigpu.device_choices(include_cpu=False, include_default=True), "allow_custom_value": True}).info("Active primary GPU for sampling and default component placement; changing it unloads VRAM and reloads the active checkpoint; Default follows --default-device or gpu:0"),
}))
options_templates.update(options_section(multigpu.settings_section(), {
    "sd_unet_device": OptionInfo("Default", "Diffusion model device", gr.Dropdown, lambda: {"choices": multigpu.device_choices(include_cpu=True, include_default=True), "allow_custom_value": True}).info("Device for diffusion checkpoint (UNet/DiT), including CPU offloading; Default follows Primary GPU"),
    "sd_text_encoder_device": OptionInfo("Default", "Text Encoder device", gr.Dropdown, lambda: {"choices": multigpu.device_choices(include_cpu=True, include_default=True), "allow_custom_value": True}).info("Device for text encoder(s), including CPU offloading; Default follows Primary GPU"),
    "sd_vae_device": OptionInfo("Default", "VAE device", gr.Dropdown, lambda: {"choices": multigpu.device_choices(include_cpu=True, include_default=True), "allow_custom_value": True}).info("Device for VAE, including CPU offloading; Default follows Primary GPU"),
}))
options_templates.update(options_section(multigpu.multigpu_only_settings_section(), {
    "multigpu_cfg_split": OptionInfo("Off", "MultiGPU CFG Split", gr.Dropdown, lambda: {"choices": multigpu.cfg_split_choices(), "allow_custom_value": True}).info("Parallelize CFG > 1 / batch / AND conditioning across multiple GPUs using deepclones (requires enough VRAM per GPU)"),
    "multigpu_shard_mode": OptionInfo("Off", "MultiGPU VRAM sharding mode", gr.Dropdown, lambda: {"choices": multigpu.SHARD_MODE_CHOICES}).info("Aggregate VRAM across multiple GPUs via Virtual VRAM Pool (Tier 1), Pipeline Parallel (Tier 2), or Tensor Parallel (Tier 3)"),
    "multigpu_shard_devices": OptionInfo("Auto (All GPUs)", "MultiGPU sharding devices", gr.Textbox, {"placeholder": "Auto (All GPUs) or e.g. gpu:0,gpu:1,gpu:2"}).info("Ordered comma-separated GPU list for VRAM sharding, or Auto (All GPUs) to use all visible GPUs not reserved by CFG Split"),
    "multigpu_te_shard_mode": OptionInfo("Off", "MultiGPU Text Encoder sharding", gr.Dropdown, lambda: {"choices": multigpu.TE_SHARD_MODE_CHOICES}).info("Shard large LLM text encoders across multiple GPUs using Pipeline Parallel or Tensor Parallel"),
    "multigpu_pp_microbatch": OptionInfo("Auto (1F1B CFG/Batch/Tiles)", "Pipeline Parallel microbatching", gr.Dropdown, lambda: {"choices": multigpu.PP_MICROBATCH_CHOICES}).info("Control 1F1B microbatch pipelining across CFG, batch, and tiled diffusion passes under Pipeline Parallel"),
    "multigpu_tp_balance": OptionInfo("Auto (Proportional / Asymmetric)", "Tensor Parallel GPU balance", gr.Dropdown, lambda: {"choices": multigpu.TP_BALANCE_CHOICES, "allow_custom_value": True}).info("Balance Tensor Parallel head and FFN splits proportionally to GPU capacity/compute, uniformly, or with a custom ratio like 2:1 or 3:1"),
    "multigpu_vram_pool_reserve_mb": OptionInfo(512, "Virtual VRAM peer reserve (MB)", gr.Slider, {"minimum": 128, "maximum": 8192, "step": 64}).info("Headroom reserved on each GPU when offloading or detecting overflow for Virtual VRAM Pool"),
    "multigpu_cpu_offload_mode": OptionInfo("Auto (Overflow to CPU)", "MultiGPU CPU offload mode", gr.Dropdown, lambda: {"choices": multigpu.CPU_OFFLOAD_MODE_CHOICES}).info("Control CPU RAM overflow when a sharded model exceeds combined usable GPU VRAM: Auto spills excess weights to CPU RAM (and falls back from TP to PP/Pool if needed); Off keeps GPUs-only placement; Force Hybrid keeps Dynamic VRAM / per-GPU budgets active even when the model fits on GPUs"),
    "multigpu_max_vram_per_gpu_gb": OptionInfo("", "MultiGPU max VRAM per GPU (GB)", gr.Textbox, {"placeholder": "Auto (empty/0) or e.g. 12 or 20,10"}).info("Optional per-GPU usable model VRAM cap in GiB: empty or 0 uses automatic free VRAM minus reserve; a single number like 12 caps each GPU; comma-separated values like 20,10 set asymmetric per-GPU caps matching shard device order"),
}))

options_templates.update(options_section(('compatibility', "Compatibility (Classic SD1 / SD2 / SDXL)", "sd"), {
    "auto_backcompat": OptionInfo(True, "Automatic backward compatibility").info("automatically enable options for backwards compatibility when importing generation parameters from infotext that has program version."),
    "use_old_emphasis_implementation": OptionInfo(False, "Use old emphasis implementation. Can be useful to reproduce old seeds."),
    "use_old_karras_scheduler_sigmas": OptionInfo(False, "Use old karras scheduler sigmas (0.1 to 10)."),
    "no_dpmpp_sde_batch_determinism": OptionInfo(False, "Do not make DPM++ SDE deterministic across different batch sizes."),
    "use_old_hires_fix_width_height": OptionInfo(False, "For hires fix, use width/height sliders to set final resolution rather than first pass (disables Upscale by, Resize width/height to)."),
    "hires_fix_use_firstpass_conds": OptionInfo(False, "For hires fix, calculate conds of second pass using extra networks of first pass."),
    "use_old_scheduling": OptionInfo(False, "Use old prompt editing timelines.", infotext="Old prompt editing timelines").info("For [red:green:N]; old: If N < 1, it's a fraction of steps (and hires fix uses range from 0 to 1), if N >= 1, it's an absolute number of steps; new: If N has a decimal point in it, it's a fraction of steps (and hires fix uses range from 1 to 2), othewrwise it's an absolute number of steps"),
    "use_downcasted_alpha_bar": OptionInfo(False, "Downcast model alphas_cumprod to fp16 before sampling. For reproducing old seeds.", infotext="Downcast alphas_cumprod"),
    "refiner_switch_by_sample_steps": OptionInfo(False, "Switch to refiner by sampling steps instead of model timesteps. Old behavior for refiner.", infotext="Refiner switch by sampling steps"),
    "use_old_clip_g_load_and_ztsnr_application": OptionInfo(False, "Use old (incorrect) CLIP G load and ztSNR application. For reproducing old seeds.", infotext="Old CLIP G load and ztSNR application"),
    "use_old_ztsnr_double_rescale": OptionInfo(False, "Rescale to zero terminal SNR again on checkpoints that already carry it (ztsnr key), as before. For reproducing old seeds.", infotext="Old ztsnr double rescale"),
}))

options_templates.update(options_section(('interrogate', "Interrogate"), {
    "interrogate_return_ranks": OptionInfo(False, "Include ranks of model tags matches in results.").info("booru only"),
    "interrogate_clip_num_beams": OptionInfo(1, "BLIP: num_beams", gr.Slider, {"minimum": 1, "maximum": 16, "step": 1}),
    "interrogate_clip_min_length": OptionInfo(24, "BLIP: minimum description length", gr.Slider, {"minimum": 1, "maximum": 128, "step": 1}),
    "interrogate_clip_max_length": OptionInfo(48, "BLIP: maximum description length", gr.Slider, {"minimum": 1, "maximum": 256, "step": 1}),
    "interrogate_clip_dict_limit": OptionInfo(1500, "CLIP: maximum number of lines in text file").info("0 = No limit"),
    "interrogate_clip_skip_categories": OptionInfo([], "CLIP: skip inquire categories", gr.CheckboxGroup, lambda: {"choices": interrogate.category_types()}, refresh=interrogate.category_types),
    "interrogate_deepbooru_score_threshold": OptionInfo(0.5, "deepbooru: score threshold", gr.Slider, {"minimum": 0, "maximum": 1, "step": 0.01}),
    "deepbooru_sort_alpha": OptionInfo(True, "deepbooru: sort tags alphabetically").info("if not: sort by score"),
    "deepbooru_use_spaces": OptionInfo(True, "deepbooru: use spaces in tags").info("if not: use underscores"),
    "deepbooru_escape": OptionInfo(True, "deepbooru: escape (\\) brackets").info("so they are used as literal brackets and not for emphasis"),
    "deepbooru_filter_tags": OptionInfo("", "deepbooru: filter out those tags").info("separate by comma"),
}))

options_templates.update(options_section(('extra_networks', "Extra Networks", "sd"), {
    "extra_networks_show_hidden_directories": OptionInfo(True, "Show hidden directories").info("directory is hidden if its name starts with \".\"."),
    "extra_networks_dir_button_function": OptionInfo(False, "Add a '/' to the beginning of directory buttons").info("Buttons will display the contents of the selected directory without acting as a search filter."),
    "extra_networks_hidden_models": OptionInfo("When searched", "Show cards for models in hidden directories", gr.Radio, {"choices": ["Always", "When searched", "Never"]}).info('"When searched" option will only show the item when the search string has 4 characters or more'),
    "extra_networks_default_multiplier": OptionInfo(1.0, "Default multiplier for extra networks", gr.Slider, {"minimum": 0.0, "maximum": 2.0, "step": 0.01}),
    "extra_networks_card_width": OptionInfo(0, "Card width for Extra Networks").info("in pixels"),
    "extra_networks_card_height": OptionInfo(0, "Card height for Extra Networks").info("in pixels"),
    "extra_networks_card_text_scale": OptionInfo(1.0, "Card text scale", gr.Slider, {"minimum": 0.0, "maximum": 2.0, "step": 0.01}).info("1 = original size"),
    "extra_networks_card_show_desc": OptionInfo(True, "Show description on card"),
    "extra_networks_card_description_is_html": OptionInfo(False, "Treat card description as HTML"),
    "extra_networks_card_order_field": OptionInfo("Path", "Default order field for Extra Networks cards", gr.Dropdown, {"choices": ['Path', 'Name', 'Date Created', 'Date Modified']}).needs_reload_ui(),
    "extra_networks_card_order": OptionInfo("Ascending", "Default order for Extra Networks cards", gr.Dropdown, {"choices": ['Ascending', 'Descending']}).needs_reload_ui(),
    "extra_networks_tree_view_style": OptionInfo("Tree", "Extra Networks directory view style", gr.Radio, {"choices": ["Tree", "Dirs"]}).needs_reload_ui(),
    "extra_networks_tree_view_default_enabled": OptionInfo(True, "Show the Extra Networks directory view by default").needs_reload_ui(),
    "extra_networks_tree_view_default_width": OptionInfo(180, "Default width for the Extra Networks directory tree view", gr.Number).needs_reload_ui(),
    "extra_networks_add_text_separator": OptionInfo(" ", "Extra networks separator").info("extra text to add before <...> when adding extra network to prompt"),
    "ui_extra_networks_tab_reorder": OptionInfo("", "Extra networks tab order").needs_reload_ui(),
    "textual_inversion_print_at_load": OptionInfo(False, "Print a list of Textual Inversion embeddings when loading model"),
    "textual_inversion_add_hashes_to_infotext": OptionInfo(True, "Add Textual Inversion hashes to infotext"),
    "textual_inversion_show_all": OptionInfo(False, "Always show all embeddings on the Textual Inversion page").info("otherwise, embeddings incompatible with the loaded checkpoint are hidden"),
    "textual_inversion_image_embedding_data_cache": OptionInfo(False, 'Cache the data of image embeddings').info('potentially increase TI load time at the cost some disk space'),
}))

options_templates.update(options_section(('ui_prompt_editing', "Prompt editing", "ui"), {
    "keyedit_precision_attention": OptionInfo(0.1, "Precision for (attention:1.1) when editing the prompt with Ctrl+up/down", gr.Slider, {"minimum": 0.01, "maximum": 0.2, "step": 0.001}),
    "keyedit_precision_extra": OptionInfo(0.05, "Precision for <extra networks:0.9> when editing the prompt with Ctrl+up/down", gr.Slider, {"minimum": 0.01, "maximum": 0.2, "step": 0.001}),
    "keyedit_delimiters": OptionInfo(r".,\/!?%^*;:{}=`~() ", "Word delimiters when editing the prompt with Ctrl+up/down"),
    "keyedit_delimiters_whitespace": OptionInfo(["Tab", "Carriage Return", "Line Feed"], "Ctrl+up/down whitespace delimiters", gr.CheckboxGroup, lambda: {"choices": ["Tab", "Carriage Return", "Line Feed"]}),
    "keyedit_move": OptionInfo(True, "Alt+left/right moves prompt elements"),
    "disable_token_counters": OptionInfo(False, "Disable prompt token counters"),
    "include_styles_into_token_counters": OptionInfo(True, "Count tokens of enabled styles").info("When calculating how many tokens the prompt has, also consider tokens added by enabled styles."),
}))

options_templates.update(options_section(('ui_gallery', "Gallery", "ui"), {
    "return_grid": OptionInfo(True, "Show grid in gallery"),
    "do_not_show_images": OptionInfo(False, "Do not show any images in gallery"),
    "gallery_auto_select": OptionInfo(
        "First individual image",
        "Auto-select image in gallery after generation",
        gr.Radio,
        {"choices": ["First individual image", "First gallery item (grid if enabled)", "Stay in grid view"]},
    ).info("First individual image skips the batch grid preview; First gallery item matches classic Gradio 3 behavior; Stay in grid view keeps Gradio 6 multi-column grid"),
    "js_modal_lightbox": OptionInfo(True, "Full page image viewer: enable"),
    "js_modal_lightbox_initially_zoomed": OptionInfo(True, "Full page image viewer: show images zoomed in by default"),
    "js_modal_lightbox_gamepad": OptionInfo(False, "Full page image viewer: navigate with gamepad"),
    "js_modal_lightbox_gamepad_repeat": OptionInfo(250, "Full page image viewer: gamepad repeat period").info("in milliseconds"),
    "sd_webui_modal_lightbox_icon_opacity": OptionInfo(1, "Full page image viewer: control icon unfocused opacity", gr.Slider, {"minimum": 0.0, "maximum": 1, "step": 0.01}, onchange=shared.reload_gradio_theme).info('for mouse only').needs_reload_ui(),
    "sd_webui_modal_lightbox_toolbar_opacity": OptionInfo(0.9, "Full page image viewer: tool bar opacity", gr.Slider, {"minimum": 0.0, "maximum": 1, "step": 0.01}, onchange=shared.reload_gradio_theme).info('for mouse only').needs_reload_ui(),
    "gallery_height": OptionInfo("", "Gallery height", gr.Textbox).info("can be any valid CSS value, for example 768px or 20em").needs_reload_ui(),
    "open_dir_button_choice": OptionInfo("Subdirectory", "What directory the [📂] button opens", gr.Radio, {"choices": ["Output Root", "Subdirectory", "Subdirectory (even temp dir)"]}),
    "txt2img_upscale_single_batch": OptionInfo(True, "Limit gallery upscale [✨] to one image").info("Turn off to create variants of the selected image using Batch count × Batch size."),
    "txt2img_upscale_same_seed": OptionInfo(True, "Use the selected image's seed for gallery upscale [✨]").info("Turn off to use the current Seed and Variation seed fields instead."),
    "hires_button_gallery_inset": OptionInfo(False, "Insert [✨] hires button results to gallery").info("when False the original first pass image is replaced by the results"),
}))

options_templates.update(options_section(('ui_alternatives', "UI alternatives", "ui"), {
    "xyz_use_cost": OptionInfo(True, "Optimize X/Y/Z plot execution order").info("Group expensive changes such as checkpoint swaps. Turn off to step through X first, then Y, then Z. The grid layout stays the same."),
    "prompt_box_style": OptionInfo("Default", "Prompt layout", gr.Radio, {"choices": ["Default", "Scrollable", "Accordion"]}).info("Use auto-growing prompts, resizable text areas with scrollbars, or one collapsible prompt panel. Works with Compact prompt layout.").needs_reload_ui(),
    "quicksettings_accordion": OptionInfo("Off", "Quicksettings accordion", gr.Radio, {"choices": ["Off", "Opened", "Closed"]}).info("Optionally collapse the top bar. This browser remembers changes to its initial state.").needs_reload_ui(),
    "show_refiner": OptionInfo(True, "Show the Refiner panel when inactive").info("An enabled Refiner always remains visible, including when restored from generation parameters."),
    "compact_prompt_box": OptionInfo(False, "Compact prompt layout").info("puts prompt and negative prompt inside the Generate tab, leaving more vertical space for the image on the right").needs_reload_ui(),
    "samplers_in_dropdown": OptionInfo(True, "Use dropdown for sampler selection instead of radio group").needs_reload_ui(),
    "dimensions_and_batch_together": OptionInfo(True, "Show Width/Height and Batch sliders in same row").needs_reload_ui(),
    "sd_modules_dropdown_use_short": OptionInfo(False, "Show short names in VAE and Text Encoder menus").info("Keep paths when names would collide. Full names remain in settings and presets.").needs_reload_ui(),
    "sd_checkpoint_dropdown_use_short": OptionInfo(False, "Checkpoint dropdown: use filenames without paths").info("models in subdirectories like photo/sd15.ckpt will be listed as just sd15.ckpt"),
    "hires_fix_show_sampler": OptionInfo(False, "Hires fix: show hires checkpoint and sampler selection").needs_reload_ui(),
    "hires_fix_show_prompts": OptionInfo(False, "Hires fix: show hires prompt and negative prompt").needs_reload_ui(),
    "txt2img_settings_accordion": OptionInfo(False, "Settings in txt2img hidden under Accordion").needs_reload_ui(),
    "img2img_settings_accordion": OptionInfo(False, "Settings in img2img hidden under Accordion").needs_reload_ui(),
    "family_accordion_state": OptionInfo("Open", "Model family accordion display", gr.Radio, {"choices": list(family_controls.FAMILY_ACCORDION_STATES)}).info("Controls the model family accordion. Shift, Mu and Zero Terminal SNR stay next to CFG Scale when supported, even if the accordion is hidden."),
    "interrupt_after_current": OptionInfo(True, "Don't Interrupt in the middle").info("when using Interrupt button, if generating more than one image, stop after the generation of an image has finished, instead of immediately"),
}))

options_templates.update(options_section(('ui_forgecanvas', "Forge Canvas", "ui"), {
    "forge_canvas_height": OptionInfo(512, "Canvas Height").info("in pixels, for canvases without a height of their own. img2img uses Height of the image editor").needs_reload_ui(),
    "forge_canvas_toolbar_always": OptionInfo(False, "Always Visible Toolbar").info("disabled: toolbar only appears when hovering the canvas").needs_reload_ui(),
    "forge_canvas_consistent_brush": OptionInfo(False, "Fixed Brush Size").info("disabled: the brush size is <b>pixel-space</b> and stays small when zoomed out. enabled: the brush size is <b>canvas-space</b> and stays big when zoomed in").needs_reload_ui(),
    "forge_canvas_plain": OptionInfo(False, "Plain Background").info("disabled: checkerboard pattern. enabled: solid color").needs_reload_ui(),
    "forge_canvas_plain_color": OptionInfo("#808080", "Solid Color for Plain Background", ui_components.FormColorPicker, {}).needs_reload_ui(),
    "forge_canvas_zoom_hotkey": OptionInfo("Scroll", "Zoom canvas with scroll wheel", gr.Radio, {"choices": ["Scroll", "Ctrl + Scroll", "Alt + Scroll", "Shift + Scroll", "Disable"]}).info("Modern default is Scroll; Gradio v3 / classic style uses Ctrl + Scroll or Alt + Scroll"),
    "forge_canvas_brush_size_hotkey": OptionInfo("W + Scroll", "Adjust brush width with scroll wheel", gr.Radio, {"choices": ["W + Scroll", "Scroll", "Ctrl + Scroll", "Alt + Scroll", "Shift + Scroll", "Disable"]}).info("Modern default is W + Scroll; set to Scroll (with Zoom on Ctrl + Scroll or Alt + Scroll) for classic wheel brush sizing"),
    "forge_canvas_opacity_hotkey": OptionInfo("A + Scroll", "Adjust brush opacity with scroll wheel", gr.Radio, {"choices": ["A + Scroll", "Ctrl + Scroll", "Alt + Scroll", "Shift + Scroll", "Disable"]}),
    "forge_canvas_softness_hotkey": OptionInfo("S + Scroll", "Adjust brush softness with scroll wheel", gr.Radio, {"choices": ["S + Scroll", "Ctrl + Scroll", "Alt + Scroll", "Shift + Scroll", "Disable"]}),
    "forge_canvas_hotkey_eraser": OptionInfo("Shift", "Hold key for eraser", gr.Radio, {"choices": ["Shift", "Alt", "Ctrl", "Disable"]}).info("Temporarily sets brush opacity to 0 while held"),
    "forge_canvas_hotkey_center": OptionInfo("R", "Center / reset view hotkey").info("Single key (e.g. R), modifier tap (Alt or Ctrl), or Disable"),
    "forge_canvas_hotkey_maximize": OptionInfo("F", "Maximize / fullscreen hotkey").info("Single key (e.g. F, or S for Gradio v3 style) or Disable"),
    "forge_canvas_hotkey_move": OptionInfo("Disable", "Hold key to pan canvas with cursor").info("Right-click drag always pans; set a key (e.g. F for Gradio v3 style, or Space) to pan while moving the pointer"),
    "forge_canvas_hotkey_color": OptionInfo("E", "Color picker hotkey").info("Single key (e.g. E) or Disable"),
    "forge_canvas_hotkey_shrink_brush": OptionInfo("", "Shrink brush width hotkey").info("Optional single key (e.g. Q or [); leave empty to disable"),
    "forge_canvas_hotkey_grow_brush": OptionInfo("", "Enlarge brush width hotkey").info("Optional single key (e.g. W or ]); leave empty to disable"),
}))

options_templates.update(options_section(('presets', "Presets", "ui"), {
    "reForge_preset": OptionInfo(
        user_presets.NONE_CHOICE,
        "Active preset",
        gr.Dropdown,
        lambda: {"choices": user_presets.list_preset_choices(), "allow_custom_value": True},
        refresh=user_presets.list_preset_choices,
    ).info("user-defined model and sampling preset from presets.json; None leaves settings unchanged"),
    "preset_quick_save_sync_tabs": OptionInfo(
        True,
        "Sync other target tabs on quick Save of active preset",
    ).info("When using the quickbar Save button to update the currently active preset, propagate the saved non-prompt settings to its other target tabs (e.g. img2img)."),
}))

options_templates.update(options_section(('ui_tabs', "Tabs", "ui"), {
    "ui_tab_order": OptionInfo([], "UI tab order", ui_components.DropdownMulti, lambda: {"choices": list(shared.tab_names)}).needs_reload_ui(),
    "hidden_tabs": OptionInfo([], "Hidden UI tabs", ui_components.DropdownMulti, lambda: {"choices": list(shared.tab_names)}).needs_reload_ui(),
}))

options_templates.update(options_section(('ui', "User interface", "ui"), {
    "localization": OptionInfo("None", "Localization", gr.Dropdown, lambda: {"choices": ["None"] + list(localization.localizations.keys()), "allow_custom_value": True}, refresh=lambda: localization.list_localizations(cmd_opts.localizations_dir)).needs_reload_ui(),
    "quicksettings_list": OptionInfo(["sd_model_checkpoint", "sd_vae", "sd_text_encoder", "sd_checkpoint_load_mode"], "Quicksettings list", ui_components.DropdownMulti, lambda: {"choices": [k for k, v in shared.opts.data_labels.items() if v.section[0] is not None and k != "reForge_preset"]}).js("info", "settingsHintsShowQuicksettings").info("setting entries that appear at the top of page rather than in settings tab").needs_reload_ui(),
    "quicksettings_show_presets_bar": OptionInfo(True, "Show Preset bar in Quicksettings").info("Show the Preset dropdown and quick editor button in Quicksettings. Presets remain available in Settings > Presets and the Presets tab.").needs_reload_ui(),
    "media_tab_extra_scripts_video": OptionInfo([], "Extra extensions enabled in Video tab", ui_components.DropdownMulti, lambda: {"choices": _media_opt_in_choices("video")}).info("Opt-in txt2img extensions shown in the Video tab. Extensions targeting image models may not work on video models.").needs_reload_ui(),
    "media_tab_extra_scripts_audio": OptionInfo([], "Extra extensions enabled in Audio tab", ui_components.DropdownMulti, lambda: {"choices": _media_opt_in_choices("audio")}).info("Opt-in txt2img extensions shown in the Audio tab. Extensions targeting image models may not work on audio models.").needs_reload_ui(),
    "ui_reorder_list": OptionInfo([], "UI item order for txt2img/img2img tabs", ui_components.DropdownMulti, lambda: {"choices": list(shared_items.ui_reorder_categories())}).info("selected items appear first").needs_reload_ui(),
    "gradio_theme": OptionInfo("Default", "Gradio theme", ui_components.DropdownEditable, lambda: {"choices": ["Default", "Gradio 6 Default"] + shared_gradio_themes.gradio_hf_hub_themes}).info("you can also manually enter any of themes from the <a href='https://huggingface.co/spaces/gradio/theme-gallery'>gallery</a>.").needs_reload_ui(),
    "gradio_themes_cache": OptionInfo(True, "Cache gradio themes locally").info("disable to update the selected Gradio theme"),
    "show_progress_in_title": OptionInfo(True, "Show generation progress in window title."),
    "send_seed": OptionInfo(True, "Send seed when sending prompt or image to other interface"),
    "send_cfg": OptionInfo(False, "Send CFG scale between image tabs").needs_reload_ui(),
    "send_sampling_params": OptionInfo(True, "Send sampling parameters between image tabs").info("Include sampling method, schedule type, shift/mu, and family variant when using Send to img2img, Inpaint, or txt2media.").needs_reload_ui(),
    "send_image_info_not_ui": OptionInfo(False, "Use the selected image's parameters for Send to").info("Read the gallery result instead of the current form in txt2media and img2img. Grids and results without parameters leave the destination fields unchanged.").needs_reload_ui(),
    "allow_i2i_send_info": OptionInfo(False, "Send parameters from img2img").info("Include generation fields when sending an img2img result to Inpaint or img2img, and show Send to txt2media.").needs_reload_ui(),
    "send_size": OptionInfo(True, "Send size when sending prompt or image to another interface"),
    "confirm_leave": OptionInfo(False, "Warn before leaving with unsaved edits").info("Ask before closing or refreshing a tab with unsubmitted prompts, unapplied settings or preset edits. The Reload UI button bypasses the warning."),
    "ctrl_enter_interrupt": OptionInfo(False, "Ctrl+Enter only interrupts while generating").info("Do not start a replacement job. When idle, Ctrl+Enter still generates."),
    "no_spellcheck": OptionInfo(False, "Disable spellcheck and autocorrect in prompts"),
    "undo_redo": OptionInfo(False, "Enable prompt undo and redo history").info("Ctrl+Z to undo. Ctrl+Y or Ctrl+Shift+Z to redo. History stays in memory for each prompt until this page is closed."),
    "res_step": OptionInfo(8, "Resolution step", gr.Radio, {"choices": [("Auto (8)", 8), ("16", 16), ("32", 32), ("64", 64), ("128", 128), ("256", 256)]}).info("Preferred width and height slider increment. Auto (8) follows the model. Larger required multiples always take precedence.").needs_reload_ui(),
    "queue_generate_on_shift_enter": OptionInfo(False, "Allow Shift+Enter in prompt box to queue additional generations while generating").info("When disabled (default), Shift+Enter inside a prompt box is ignored while a generation is already running (matching A1111 / Gradio 3 without triggering a false generating lock). Enable to queue multiple generations with repeated Shift+Enter. Takes effect immediately after Apply settings without reloading the UI."),
    "enable_reloading_ui_scripts": OptionInfo(False, "Reload UI scripts when using Reload UI option").info("useful for developing: if you make changes to UI scripts code, it is applied when the UI is reloded."),
}))


options_templates.update(options_section(('infotext', "Infotext", "ui"), {
    "infotext_explanation": OptionHTML("""
Infotext is what this software calls the text that contains generation parameters and can be used to generate the same picture again.
It is displayed in UI below the image. To use infotext, paste it into the prompt and click the ↙️ paste button.
"""),
    "strip_whitespaces": OptionInfo(True, "Trim spaces on each prompt line when reading generation parameters").info("Turn off to preserve indentation and blank lines in prompt metadata when saving and pasting."),
    "paste_safe_guard": OptionInfo(False, "Confirm before replacing a negative prompt").info("Ask before using the ↙️ button if the negative prompt contains text. Does not affect Send to or PNG Info."),
    "enable_pnginfo": OptionInfo(True, "Write infotext to metadata of the generated image"),
    "stealth_pnginfo_opt": OptionInfo("None", "Stealth infotext mode", gr.Radio, {"choices": ["Alpha", "RGB", "None"]}).info("Ignored if infotext is disabled. Real transparency uses RGB bits instead of alpha. Embedding in RGB forces lossless WebP."),
    "save_txt": OptionInfo(False, "Create a text file with infotext next to every generated image"),

    "add_model_name_to_info": OptionInfo(True, "Add model name to infotext"),
    "add_model_hash_to_info": OptionInfo(True, "Add model hash to infotext"),
    "add_vae_name_to_info": OptionInfo(True, "Add VAE name to infotext"),
    "add_vae_hash_to_info": OptionInfo(True, "Add VAE hash to infotext"),
    "add_user_name_to_info": OptionInfo(False, "Add user name to infotext when authenticated"),
    "add_version_to_infotext": OptionInfo(True, "Add program version to infotext"),
    "disable_modules_auto_swap": OptionInfo(False, "Ignore VAE and Text Encoder from pasted infotext").info("Keep your current modules when reading generation parameters. Explicit presets and API overrides still work."),
    "disable_weights_auto_swap": OptionInfo(True, "Disregard checkpoint information from pasted infotext").info("when reading generation parameters from text into UI"),
    "infotext_skip_pasting": OptionInfo([], "Disregard fields from pasted infotext", ui_components.DropdownMulti, lambda: {"choices": shared_items.get_infotext_names()}),
    "infotext_styles": OptionInfo("Apply if any", "Infer styles from prompts of pasted infotext", gr.Radio, {"choices": ["Ignore", "Apply", "Discard", "Apply if any"]}).info("when reading generation parameters from text into UI)").html("""<ul style='margin-left: 1.5em'>
<li>Ignore: keep prompt and styles dropdown as it is.</li>
<li>Apply: remove style text from prompt, always replace styles dropdown value with found styles (even if none are found).</li>
<li>Discard: remove style text from prompt, keep styles dropdown as it is.</li>
<li>Apply if any: remove style text from prompt; if any styles are found in prompt, put them into styles dropdown, otherwise keep it as it is.</li>
</ul>"""),

}))

options_templates.update(options_section(('ui_live_previews', "Live previews", "ui"), {
    "show_progressbar": OptionInfo(True, "Show progressbar"),
    "live_previews_enable": OptionInfo(True, "Show live previews of the created image"),
    "live_previews_image_format": OptionInfo("png", "Live preview file format", gr.Radio, {"choices": ["jpeg", "png", "webp"]}),
    "show_progress_grid": OptionInfo(True, "Show previews of all images generated in a batch as a grid"),
    "use_live_previews_percent": OptionInfo(False, "Set live preview interval by percentage").info("Calculate the interval separately for each sampling pass instead of using the step interval."),
    "show_progress_every_n_percent": OptionInfo(0.1, "Live preview fraction of sampling steps", gr.Slider, {"minimum": 0.01, "maximum": 1.0, "step": 0.01}).info("0.1 = 10% of each pass, at least one step. 1 = end of batch only."),
    "show_progress_every_n_steps": OptionInfo(10, "Live preview display period", gr.Slider, {"minimum": -1, "maximum": 32, "step": 1}).info("in sampling steps - show new live preview image every N sampling steps; -1 = only show after completion of batch"),
    "show_progress_type": OptionInfo("Approx NN", "Live preview method", gr.Radio, {"choices": ["Approx NN", "Approx cheap", "TAESD"]}).info("Approx NN: fast preview; TAESD = high-quality preview; Approx cheap = fastest but low-quality preview"),
    "live_preview_refresh_period": OptionInfo(1000, "Progressbar and preview update period").info("in milliseconds"),
    "live_preview_fast_interrupt": OptionInfo(False, "Return image with chosen live preview method on interrupt").info("makes interrupts faster"),
    "js_live_preview_in_modal_lightbox": OptionInfo(False, "Show Live preview in full page image viewer"),
    "prevent_screen_sleep_during_generation": OptionInfo(True, "Prevent screen sleep during generation"),
}))

options_templates.update(options_section(('sampler-params', "Sampler parameters", "sd"), {
    "hide_schedulers": OptionInfo([], "Hide schedulers in the user interface", gr.CheckboxGroup, lambda: {"choices": shared_items.scheduler_labels()}).info("Hide choices in generation menus. Saved selections and API access remain available.").needs_reload_ui(),
    "hide_samplers": OptionInfo([], "Hide samplers in user interface", gr.CheckboxGroup, lambda: {"choices": [x.name for x in shared_items.list_samplers()]}).needs_reload_ui(),
    "eta_ddim": OptionInfo(0.0, "Eta for DDIM", gr.Slider, {"minimum": 0.0, "maximum": 1.0, "step": 0.01}, infotext='Eta DDIM').info("noise multiplier; higher = more unpredictable results"),
    "eta_ancestral": OptionInfo(1.0, "Eta for k-diffusion samplers", gr.Slider, {"minimum": 0.0, "maximum": 1.0, "step": 0.01}, infotext='Eta').info("noise multiplier; applies to ancestral samplers (Euler a, DPM++ 2S a) and SDE samplers"),
    's_churn': OptionInfo(0.0, "sigma churn", gr.Slider, {"minimum": 0.0, "maximum": 100.0, "step": 0.01}, infotext='Sigma churn').info('amount of stochasticity; only applies to Euler, Heun, and DPM2'),
    's_tmin':  OptionInfo(0.0, "sigma tmin",  gr.Slider, {"minimum": 0.0, "maximum": 10.0, "step": 0.01}, infotext='Sigma tmin').info('enable stochasticity; start value of the sigma range; only applies to Euler, Heun, and DPM2'),
    's_tmax':  OptionInfo(0.0, "sigma tmax",  gr.Slider, {"minimum": 0.0, "maximum": 999.0, "step": 0.01}, infotext='Sigma tmax').info("0 = inf; end value of the sigma range; only applies to Euler, Heun, and DPM2"),
    's_noise': OptionInfo(1.0, "sigma noise", gr.Slider, {"minimum": 0.0, "maximum": 1.1, "step": 0.001}, infotext='Sigma noise').info('amount of additional noise to counteract loss of detail during sampling'),
    'dpmpp_sde_r': OptionInfo(0.5, "DPM++ SDE r value", gr.Slider, {"minimum": 0.0, "maximum": 1.0, "step": 0.01}, infotext='DPM++ SDE r').info("midpoint value for the SDE solver; only applies to DPM++ SDE sampler"),
    'dpmpp_2m_sde_solver': OptionInfo('midpoint', "DPM++ 2M SDE solver type", gr.Radio, {"choices": ['midpoint', 'heun']}, infotext='DPM++ 2M solver').info("solver algorithm type; only applies to DPM++ 2M SDE sampler"),
    'sigma_min': OptionInfo(0.0, "sigma min", gr.Number, infotext='Schedule min sigma').info("0 = default (~0.03); minimum noise strength for k-diffusion noise scheduler"),
    'sigma_max': OptionInfo(0.0, "sigma max", gr.Number, infotext='Schedule max sigma').info("0 = default (~14.6); maximum noise strength for k-diffusion noise scheduler"),
    'rho':  OptionInfo(0.0, "rho", gr.Number, infotext='Schedule rho').info("0 = default (7 for karras, 1 for polyexponential); higher values result in a steeper noise schedule (decreases faster)"),
    'eta_noise_seed_delta': OptionInfo(0, "Eta noise seed delta", gr.Number, {"precision": 0}, infotext='ENSD').info("ENSD; does not improve anything, just produces different results for ancestral samplers - only useful for reproducing images"),
    'always_discard_next_to_last_sigma': OptionInfo(False, "Always discard next-to-last sigma", infotext='Discard penultimate sigma').link("PR", "https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/6044"),
    'sgm_noise_multiplier': OptionInfo(False, "SGM noise multiplier", infotext='SGM noise multiplier').link("PR", "https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/12818").info("Match initial noise to official SDXL implementation - only useful for reproducing images"),
    'uni_pc_variant': OptionInfo("bh1", "UniPC variant", gr.Radio, {"choices": ["bh1", "bh2", "vary_coeff"]}, infotext='UniPC variant'),
    'uni_pc_skip_type': OptionInfo("time_uniform", "UniPC skip type", gr.Radio, {"choices": ["time_uniform", "time_quadratic", "logSNR"]}, infotext='UniPC skip type'),
    'uni_pc_order': OptionInfo(3, "UniPC order", gr.Slider, {"minimum": 1, "maximum": 50, "step": 1}, infotext='UniPC order').info("must be < sampling steps"),
    'uni_pc_lower_order_final': OptionInfo(True, "UniPC lower order final", infotext='UniPC lower order final'),
    'sd_noise_schedule': OptionInfo("Default", "Noise schedule for sampling", gr.Radio, {"choices": ["Default", "Zero Terminal SNR"]}, infotext="Noise Schedule").info("for use with zero terminal SNR trained models"),
    'ztsnr_pristine_sigma_max': OptionInfo(False, "Start schedules anchored on sigma max from the table without zero terminal SNR", infotext="ztsnr pristine sigma max").info("Karras, Exponential and the other schedules that start from sigma max begin at about 4518.8 on a zero terminal SNR table; with this they begin at the sigma max of the table before the rescale (about 14.6); A1111 samplers only"),
    'skip_early_cond': OptionInfo(0.0, "Ignore negative prompt during early sampling", gr.Slider, {"minimum": 0.0, "maximum": 1.0, "step": 0.01}, infotext="Skip Early CFG").info("disables CFG on a proportion of steps at the beginning of generation; 0=skip none; 1=skip all; can both improve sample diversity/quality and speed up sampling; XYZ plot: Skip Early CFG"),
    "batch_seed_exact_parity": OptionInfo(True, "Strict 1:1 batch seed parity (run batch rows sequentially)").info("Applies to both classic (SD1/SD2/SDXL) and native model families. Matches batch_size > 1 output 1:1 with standalone batch_size = 1 by running UNet/DiT and VAE decode row by row. Disable for higher batch throughput with identical prompts (may show minor GPU kernel drift between B>1 and B=1)."),
}))

SCHEDULER_PARAM_GROUPS = {
    "FlowMatch": ("use_beta_sigmas", "use_karras_sigmas", "use_exponential_sigmas", "use_dynamic_shifting"),
    "Karras": ("karras_rho", "reforge_karras_rho"),
    "Exponential": ("exponential_shrink_factor", "reforge_exponential_shrink_factor"),
    "Polyexponential": ("polyexponential_rho", "reforge_polyexponential_rho"),
    "Sinusoidal SF": ("sinusoidal_sf_factor", "reforge_sinusoidal_sf_factor"),
    "Invcosinusoidal SF": ("invcosinusoidal_sf_factor", "reforge_invcosinusoidal_sf_factor"),
    "React Cosinusoidal DynSF": ("react_cosinusoidal_dynsf_factor", "reforge_react_cosinusoidal_dynsf_factor"),
    "Beta": ("beta_dist_alpha", "beta_dist_beta", "reforge_beta_dist_alpha", "reforge_beta_dist_beta"),
    "Cosine": ("cosine_sf_factor", "reforge_cosine_sf_factor"),
    "Cosine-exponential Blend": ("cosexpblend_exp_decay", "reforge_cosexpblend_exp_decay"),
    "Phi": ("phi_power", "reforge_phi_power"),
    "Laplace": ("laplace_mu", "laplace_beta", "reforge_laplace_mu", "reforge_laplace_beta"),
    "Karras Dynamic": ("karras_dynamic_rho", "reforge_karras_dynamic_rho"),
    "Align Your Steps Custom": ("ays_custom_sigmas", "reforge_ays_custom_sigmas"),
    "Normal (SGM)": ("reforge_normal_sgm",),
}

REFORGE_SAMPLER_PARAM_GROUPS = {
    "Ancestral (global eta)": ("ancestral_eta",),
    "Euler": ("euler_og_s_churn", "euler_og_s_tmin", "euler_og_s_noise"),
    "Euler Ancestral": ("euler_ancestral_og_eta", "euler_ancestral_og_s_noise"),
    "Euler A2": ("euler_a2_eta", "euler_a2_s_noise", "euler_a2_extrapolation"),
    "Heun": ("heun_og_s_churn", "heun_og_s_tmin", "heun_og_s_noise"),
    "DPM++ 2S Ancestral": ("dpm_2s_ancestral_og_eta", "dpm_2s_ancestral_og_s_noise"),
    "DPM++ SDE": ("dpmpp_sde_og_eta", "dpmpp_sde_og_s_noise", "dpmpp_sde_og_r"),
    "DPM++ 2M SDE": ("dpmpp_2m_sde_og_eta", "dpmpp_2m_sde_og_s_noise", "dpmpp_2m_sde_og_solver_type"),
    "DPM++ 3M SDE": ("dpmpp_3m_sde_og_eta", "dpmpp_3m_sde_og_s_noise"),
    "HeunPP2": ("heunpp2_s_churn", "heunpp2_s_tmin", "heunpp2_s_noise"),
    "IPNDM": ("ipndm_max_order",),
    "IPNDM-V": ("ipndm_v_max_order",),
    "DEIS": ("deis_max_order", "deis_mode"),
    "Kohaku LoNyu Yog": ("kohaku_lonyu_yog_s_churn", "kohaku_lonyu_yog_s_tmin", "kohaku_lonyu_yog_s_noise", "kohaku_lonyu_yog_eta"),
    "Euler Ancestral CFG++": ("euler_ancestral_cfg_pp_eta", "euler_ancestral_cfg_pp_s_noise"),
    "DPM++ 2S Ancestral CFG++": ("dpmpp_2s_ancestral_cfg_pp_eta", "dpmpp_2s_ancestral_cfg_pp_s_noise"),
    "DPM++ SDE CFG++": ("dpmpp_sde_cfg_pp_eta", "dpmpp_sde_cfg_pp_s_noise", "dpmpp_sde_cfg_pp_r"),
    "DPM++ 2S Ancestral Dynamic CFG++": ("dpmpp_2s_ancestral_dyn_eta", "dpmpp_2s_ancestral_dyn_s_noise"),
    "DPM++ 2S Ancestral Internal CFG++": ("dpmpp_2s_ancestral_intern_eta", "dpmpp_2s_ancestral_intern_s_noise"),
    "DPM++ 3M SDE CFG++": ("dpmpp_3m_sde_cfg_pp_eta", "dpmpp_3m_sde_cfg_pp_s_noise"),
    "Euler DY": ("euler_dy_s_churn", "euler_dy_s_tmin", "euler_dy_s_noise"),
    "Euler SMEA DY": ("euler_smea_dy_s_churn", "euler_smea_dy_s_tmin", "euler_smea_dy_s_noise"),
    "Euler Negative": ("euler_negative_s_churn", "euler_negative_s_tmin", "euler_negative_s_noise"),
    "Euler DY Negative": ("euler_dy_negative_s_churn", "euler_dy_negative_s_tmin", "euler_dy_negative_s_noise"),
    "DPM++ 2M DY": ("dpmpp_2m_dy_s_noise", "dpmpp_2m_dy_s_dy_pow", "dpmpp_2m_dy_s_extra_steps"),
    "DPM++ 3M DY": ("dpmpp_3m_dy_s_noise", "dpmpp_3m_dy_s_dy_pow", "dpmpp_3m_dy_s_extra_steps"),
    "DPM++ 2M SDE DY": ("dpmpp_2m_sde_dy_eta", "dpmpp_2m_sde_dy_s_noise", "dpmpp_2m_sde_dy_solver_type", "dpmpp_2m_sde_dy_s_dy_pow", "dpmpp_2m_sde_dy_s_extra_steps"),
    "DPM++ 3M SDE DY": ("dpmpp_3m_sde_dy_eta", "dpmpp_3m_sde_dy_s_noise", "dpmpp_3m_sde_dy_s_dy_pow", "dpmpp_3m_sde_dy_s_extra_steps"),
    "Euler DY CFG++": ("euler_dy_cfg_pp_s_churn", "euler_dy_cfg_pp_s_tmin", "euler_dy_cfg_pp_s_noise", "euler_dy_cfg_pp_s_dy_pow", "euler_dy_cfg_pp_s_extra_steps"),
    "Euler SMEA DY CFG++": ("euler_smea_dy_cfg_pp_s_churn", "euler_smea_dy_cfg_pp_s_tmin", "euler_smea_dy_cfg_pp_s_noise", "euler_smea_dy_cfg_pp_s_dy_pow", "euler_smea_dy_cfg_pp_s_extra_steps"),
    "Euler Ancestral DY CFG++": ("euler_ancestral_dy_cfg_pp_eta", "euler_ancestral_dy_cfg_pp_s_noise", "euler_ancestral_dy_cfg_pp_s_dy_pow", "euler_ancestral_dy_cfg_pp_s_extra_steps"),
    "DPM++ 2M DY CFG++": ("dpmpp_2m_dy_cfg_pp_s_noise", "dpmpp_2m_dy_cfg_pp_s_dy_pow", "dpmpp_2m_dy_cfg_pp_s_extra_steps"),
    "ODE Bosh3": ("ode_bosh3_rtol", "ode_bosh3_atol", "ode_bosh3_max_steps"),
    "ODE Fehlberg2": ("ode_fehlberg2_rtol", "ode_fehlberg2_atol", "ode_fehlberg2_max_steps"),
    "ODE Adaptive Heun": ("ode_adaptive_heun_rtol", "ode_adaptive_heun_atol", "ode_adaptive_heun_max_steps"),
    "ODE Dopri5": ("ode_dopri5_rtol", "ode_dopri5_atol", "ode_dopri5_max_steps"),
    "ODE Custom": ("ode_custom_solver", "ode_custom_rtol", "ode_custom_atol", "ode_custom_max_steps"),
    "DPM2 Ancestral": ("dpm2_ancestral_s_noise",),
}

def _selector_option(default, label, groups):
    opt = OptionInfo(default, label, gr.Dropdown, {"choices": [*groups.keys(), "All"]}).info("choose which parameter group to display; All shows every entry")
    opt.do_not_save = True
    return opt

options_templates.update(options_section(('scheduler-params', "Scheduler parameters", "sd"), {
    "scheduler_params_selector": _selector_option("Karras", "Scheduler", SCHEDULER_PARAM_GROUPS),

    "use_beta_sigmas": OptionInfo(False, "FlowMatch · Beta sigmas").info("Choose one curve or leave all three off for Base. These defaults only affect FlowMatch."),
    "use_karras_sigmas": OptionInfo(False, "FlowMatch · Karras sigmas"),
    "use_exponential_sigmas": OptionInfo(False, "FlowMatch · Exponential sigmas"),
    "use_dynamic_shifting": OptionInfo(False, "FlowMatch · neutral shift (Neo dynamic mode)").info("Use mu = 0 for this schedule. The model's Shift and Mu settings are unchanged."),

    "karras_rho": OptionInfo(7.0, "Karras scheduler - rho", gr.Slider, {"minimum": 1.0, "maximum": 20.0, "step": 0.1}, infotext='Karras scheduler rho').info('Default = 7.0; controls the shape of the noise schedule'),
    "exponential_shrink_factor": OptionInfo(0.0, "Exponential scheduler - shrink factor", gr.Slider, {"minimum": -1.0, "maximum": 1.0, "step": 0.01}, infotext='Exponential scheduler shrink factor').info('Default = 0.0; controls the rate of decay in the noise schedule'),
    "polyexponential_rho": OptionInfo(1.0, "Polyexponential scheduler - rho", gr.Slider, {"minimum": 0.1, "maximum": 5.0, "step": 0.1}, infotext='Polyexponential scheduler rho').info('Default = 1.0; controls the curvature of the noise schedule'),
    "sinusoidal_sf_factor": OptionInfo(3.5, "Sinusoidal SF scheduler - factor", gr.Slider, {"minimum": 0.1, "maximum": 10.0, "step": 0.1}, infotext='Sinusoidal SF scheduler factor').info('Default = 3.5; controls the shape of the sinusoidal curve'),
    "invcosinusoidal_sf_factor": OptionInfo(3.5, "Invcosinusoidal SF scheduler - factor", gr.Slider, {"minimum": 0.1, "maximum": 10.0, "step": 0.1}, infotext='Invcosinusoidal SF scheduler factor').info('Default = 3.5; controls the shape of the inverse cosinusoidal curve'),
    "react_cosinusoidal_dynsf_factor": OptionInfo(2.15, "React Cosinusoidal DynSF scheduler - factor", gr.Slider, {"minimum": 0.1, "maximum": 10.0, "step": 0.05}, infotext='React Cosinusoidal DynSF scheduler factor').info('Default = 2.15; controls the dynamic scaling factor'),
    "beta_dist_alpha": OptionInfo(0.6, "Beta scheduler - alpha", gr.Slider, {"minimum": 0.01, "maximum": 2.0, "step": 0.01}, infotext='Beta scheduler alpha').info('Default = 0.6; the alpha parameter of the beta distribution used in Beta sampling'),
    "beta_dist_beta": OptionInfo(0.6, "Beta scheduler - beta", gr.Slider, {"minimum": 0.01, "maximum": 2.0, "step": 0.01}, infotext='Beta scheduler beta').info('Default = 0.6; the beta parameter of the beta distribution used in Beta sampling'),
    "cosine_sf_factor": OptionInfo(1.0, "Cosine scheduler - scale factor", gr.Slider, {"minimum": 0.1, "maximum": 5.0, "step": 0.1}, infotext='Cosine scheduler scale factor').info('Default = 1.0; controls the scaling of the cosine curve'),
    "cosexpblend_exp_decay": OptionInfo(0.9, "Cosine-exponential Blend scheduler - exponential decay", gr.Slider, {"minimum": 0.1, "maximum": 0.99, "step": 0.01}, infotext='Cosine-exponential Blend scheduler exponential decay').info('Default = 0.9; controls the rate of exponential decay'),
    "phi_power": OptionInfo(2.0, "Phi scheduler - power", gr.Slider, {"minimum": 1.0, "maximum": 5.0, "step": 0.1}, infotext='Phi scheduler power').info('Default = 2.0; controls the power of the phi-based curve'),
    "laplace_mu": OptionInfo(0.0, "Laplace scheduler - mu", gr.Slider, {"minimum": -1.0, "maximum": 1.0, "step": 0.1}, infotext='Laplace scheduler mu').info('Default = 0.0; controls the location parameter of the Laplace distribution'),
    "laplace_beta": OptionInfo(0.5, "Laplace scheduler - beta", gr.Slider, {"minimum": 0.1, "maximum": 2.0, "step": 0.1}, infotext='Laplace scheduler beta').info('Default = 0.5; controls the scale parameter of the Laplace distribution'),
    "karras_dynamic_rho": OptionInfo(7.0, "Karras Dynamic scheduler - base rho", gr.Slider, {"minimum": 1.0, "maximum": 20.0, "step": 0.1}, infotext='Karras Dynamic scheduler base rho').info('Default = 7.0; controls the base shape of the dynamic noise schedule'),
    "ays_custom_sigmas": OptionInfo("[14.615, 6.315, 3.771, 2.181, 1.342, 0.862, 0.555, 0.380, 0.234, 0.113, 0.029]", "Align Your Steps Custom - sigma values", gr.Textbox, {}, infotext='AYS Custom sigmas').info('Custom sigma values for the A1111 AYS custom scheduler. Modify to create your own schedule.'),
    "reforge_karras_rho": OptionInfo(7.0, "Reforge Karras scheduler - rho", gr.Slider, {"minimum": 1.0, "maximum": 20.0, "step": 0.1}, infotext='Reforge Karras scheduler rho').info('Default = 7.0; controls the shape of the noise schedule for reforge Karras scheduler'),
    "reforge_exponential_shrink_factor": OptionInfo(0.0, "Reforge Exponential scheduler - shrink factor", gr.Slider, {"minimum": -1.0, "maximum": 1.0, "step": 0.01}, infotext='Reforge Exponential scheduler shrink factor').info('Default = 0.0; controls the rate of decay in the noise schedule for reforge Exponential scheduler'),
    "reforge_polyexponential_rho": OptionInfo(1.0, "Reforge Polyexponential scheduler - rho", gr.Slider, {"minimum": 0.1, "maximum": 5.0, "step": 0.1}, infotext='Reforge Polyexponential scheduler rho').info('Default = 1.0; controls the curvature of the noise schedule for reforge Polyexponential scheduler'),
    "reforge_ays_custom_sigmas": OptionInfo("[14.615, 6.315, 3.771, 2.181, 1.342, 0.862, 0.555, 0.380, 0.234, 0.113, 0.029]", "Reforge Align Your Steps Custom - sigma values", gr.Textbox, {}, infotext='Reforge AYS Custom sigmas').info('Custom sigma values for the reforge AYS custom scheduler. Modify to create your own schedule.'),
    "reforge_normal_sgm": OptionInfo(False, "Reforge Normal scheduler - use SGM", gr.Checkbox, {}, infotext='Reforge Normal scheduler SGM').info('If checked, uses SGM uniform sampling for the reforge Normal scheduler'),
    "reforge_beta_dist_alpha": OptionInfo(0.6, "Reforge Beta scheduler - alpha", gr.Slider, {"minimum": 0.01, "maximum": 2.0, "step": 0.01}, infotext='Reforge Beta scheduler alpha').info('Default = 0.6; the alpha parameter of the beta distribution used in reforge Beta sampling'),
    "reforge_beta_dist_beta": OptionInfo(0.6, "Reforge Beta scheduler - beta", gr.Slider, {"minimum": 0.01, "maximum": 2.0, "step": 0.01}, infotext='Reforge Beta scheduler beta').info('Default = 0.6; the beta parameter of the beta distribution used in reforge Beta sampling'),
    "reforge_cosine_sf_factor": OptionInfo(1.0, "Reforge Cosine scheduler - scale factor", gr.Slider, {"minimum": 0.1, "maximum": 5.0, "step": 0.1}, infotext='Reforge Cosine scheduler scale factor').info('Default = 1.0; controls the scaling of the cosine curve for reforge Cosine scheduler'),
    "reforge_cosexpblend_exp_decay": OptionInfo(0.9, "Reforge Cosine-exponential Blend scheduler - exponential decay", gr.Slider, {"minimum": 0.1, "maximum": 0.99, "step": 0.01}, infotext='Reforge Cosine-exponential Blend scheduler exponential decay').info('Default = 0.9; controls the rate of exponential decay for reforge Cosine-exponential Blend scheduler'),
    "reforge_phi_power": OptionInfo(2.0, "Reforge Phi scheduler - power", gr.Slider, {"minimum": 1.0, "maximum": 5.0, "step": 0.1}, infotext='Reforge Phi scheduler power').info('Default = 2.0; controls the power of the phi-based curve for reforge Phi scheduler'),
    "reforge_laplace_mu": OptionInfo(0.0, "Reforge Laplace scheduler - mu", gr.Slider, {"minimum": -1.0, "maximum": 1.0, "step": 0.1}, infotext='Reforge Laplace scheduler mu').info('Default = 0.0; controls the location parameter of the Laplace distribution for reforge Laplace scheduler'),
    "reforge_laplace_beta": OptionInfo(0.5, "Reforge Laplace scheduler - beta", gr.Slider, {"minimum": 0.1, "maximum": 2.0, "step": 0.1}, infotext='Reforge Laplace scheduler beta').info('Default = 0.5; controls the scale parameter of the Laplace distribution for reforge Laplace scheduler'),
    "reforge_karras_dynamic_rho": OptionInfo(7.0, "Reforge Karras Dynamic scheduler - base rho", gr.Slider, {"minimum": 1.0, "maximum": 20.0, "step": 0.1}, infotext='Reforge Karras Dynamic scheduler base rho').info('Default = 7.0; controls the base shape of the dynamic noise schedule for reforge Karras Dynamic scheduler'),
    "reforge_sinusoidal_sf_factor": OptionInfo(3.5, "Reforge Sinusoidal SF scheduler - factor", gr.Slider, {"minimum": 0.1, "maximum": 10.0, "step": 0.1}, infotext='Reforge Sinusoidal SF scheduler factor').info('Default = 3.5; controls the shape of the sinusoidal curve for reforge Sinusoidal SF scheduler'),
    "reforge_invcosinusoidal_sf_factor": OptionInfo(3.5, "Reforge Invcosinusoidal SF scheduler - factor", gr.Slider, {"minimum": 0.1, "maximum": 10.0, "step": 0.1}, infotext='Reforge Invcosinusoidal SF scheduler factor').info('Default = 3.5; controls the shape of the inverse cosinusoidal curve for reforge Invcosinusoidal SF scheduler'),
    "reforge_react_cosinusoidal_dynsf_factor": OptionInfo(2.15, "Reforge React Cosinusoidal DynSF scheduler - factor", gr.Slider, {"minimum": 0.1, "maximum": 10.0, "step": 0.05}, infotext='Reforge React Cosinusoidal DynSF scheduler factor').info('Default = 2.15; controls the dynamic scaling factor for reforge React Cosinusoidal DynSF scheduler'),
}))

options_templates.update(options_section(('reforge-sampler-params', "reForge Sampler Parameters", "sd"), {
    "reforge_sampler_params_selector": _selector_option("Euler", "Sampler", REFORGE_SAMPLER_PARAM_GROUPS),

    "ancestral_eta": OptionInfo(1.0, "Ancestral sampling eta", gr.Slider, {"minimum": -1.0, "maximum": 3.0, "step": 0.01}, infotext='Ancestral eta').info("Controls noise levels in ancestral sampling. 0 = no noise, 1 = default, higher values = more noise. Applies only to ancestral samplers"),
    "euler_og_s_churn": OptionInfo(0.0, "Euler - s_churn", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.01}, infotext='Euler s_churn'),
    "euler_og_s_tmin": OptionInfo(0.0, "Euler - s_tmin", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.01}, infotext='Euler s_tmin'),
    "euler_og_s_noise": OptionInfo(1.0, "Euler - s_noise", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.1}, infotext='Euler s_noise'),
    "euler_ancestral_og_eta": OptionInfo(1.0, "Euler Ancestral - eta", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.01}, infotext='Euler Ancestral eta'),
    "euler_ancestral_og_s_noise": OptionInfo(1.0, "Euler Ancestral - s_noise", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.1}, infotext='Euler Ancestral s_noise'),
    "euler_a2_eta": OptionInfo(1.0, "Euler A2 - eta", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.01}, infotext='Euler A2 eta').info('Default = 1.0; noise scale factor used by Euler A2'),
    "euler_a2_s_noise": OptionInfo(1.0, "Euler A2 - s_noise", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.1}, infotext='Euler A2 s_noise').info('Default = 1.0; controls strength of added noise for Euler A2'),
    "euler_a2_extrapolation": OptionInfo(0.425, "Euler A2 - extrapolation", gr.Slider, {"minimum": 0.0, "maximum": 1.5, "step": 0.05}, infotext='Euler A2 extrapolation').info('Extra push along the averaged path; 0 = average only'),
    "heun_og_s_churn": OptionInfo(0.0, "Heun - s_churn", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.01}, infotext='Heun s_churn'),
    "heun_og_s_tmin": OptionInfo(0.0, "Heun - s_tmin", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.01}, infotext='Heun s_tmin'),
    "heun_og_s_noise": OptionInfo(1.0, "Heun - s_noise", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.1}, infotext='Heun s_noise'),
    "dpm_2s_ancestral_og_eta": OptionInfo(1.0, "DPM++ 2S Ancestral - eta", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.01}, infotext='DPM++ 2S Ancestral eta'),
    "dpm_2s_ancestral_og_s_noise": OptionInfo(1.0, "DPM++ 2S Ancestral - s_noise", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.1}, infotext='DPM++ 2S Ancestral s_noise'),
    "dpmpp_sde_og_eta": OptionInfo(1.0, "DPM++ SDE - eta", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.01}, infotext='DPM++ SDE eta'),
    "dpmpp_sde_og_s_noise": OptionInfo(1.0, "DPM++ SDE - s_noise", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.1}, infotext='DPM++ SDE s_noise'),
    "dpmpp_sde_og_r": OptionInfo(0.5, "DPM++ SDE - r", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.1}, infotext='DPM++ SDE r'),
    "dpmpp_2m_sde_og_eta": OptionInfo(1.0, "DPM++ 2M SDE - eta", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.01}, infotext='DPM++ 2M SDE eta'),
    "dpmpp_2m_sde_og_s_noise": OptionInfo(1.0, "DPM++ 2M SDE - s_noise", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.1}, infotext='DPM++ 2M SDE s_noise'),
    "dpmpp_2m_sde_og_solver_type": OptionInfo("midpoint", "DPM++ 2M SDE - solver_type", gr.Dropdown, {"choices": ["heun", "midpoint"]}, infotext='DPM++ 2M SDE solver_type'),
    "dpmpp_3m_sde_og_eta": OptionInfo(1.0, "DPM++ 3M SDE - eta", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.01}, infotext='DPM++ 3M SDE eta'),
    "dpmpp_3m_sde_og_s_noise": OptionInfo(1.0, "DPM++ 3M SDE - s_noise", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.1}, infotext='DPM++ 3M SDE s_noise'),
    "heunpp2_s_churn": OptionInfo(0.0, "HeunPP2 - s_churn", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.01}, infotext='HeunPP2 s_churn'),
    "heunpp2_s_tmin": OptionInfo(0.0, "HeunPP2 - s_tmin", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.01}, infotext='HeunPP2 s_tmin'),
    "heunpp2_s_noise": OptionInfo(1.0, "HeunPP2 - s_noise", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.1}, infotext='HeunPP2 s_noise'),
    "ipndm_max_order": OptionInfo(4, "IPNDM - max_order", gr.Slider, {"minimum": 1, "maximum": 4, "step": 1}, infotext='IPNDM max_order'),
    "ipndm_v_max_order": OptionInfo(4, "IPNDM-V - max_order", gr.Slider, {"minimum": 1, "maximum": 4, "step": 1}, infotext='IPNDM-V max_order'),
    "deis_max_order": OptionInfo(3, "DEIS - max_order", gr.Slider, {"minimum": 1, "maximum": 4, "step": 1}, infotext='DEIS max_order'),
    "deis_mode": OptionInfo("tab", "DEIS - mode", gr.Dropdown, {"choices": ["tab", "newton"]}, infotext='DEIS mode'),
    "kohaku_lonyu_yog_s_churn": OptionInfo(0.0, "Kohaku LoNyu Yog - s_churn", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.01}, infotext='Kohaku LoNyu Yog s_churn').info('Default = 0.0; amount of noise to add during sampling'),
    "kohaku_lonyu_yog_s_tmin": OptionInfo(0.0, "Kohaku LoNyu Yog - s_tmin", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.01}, infotext='Kohaku LoNyu Yog s_tmin').info('Default = 0.0; minimum sigma threshold for noise'),
    "kohaku_lonyu_yog_s_noise": OptionInfo(1.0, "Kohaku LoNyu Yog - s_noise", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.1}, infotext='Kohaku LoNyu Yog s_noise').info('Default = 1.0; noise scaling factor'),
    "kohaku_lonyu_yog_eta": OptionInfo(1.0, "Kohaku LoNyu Yog - eta", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.01}, infotext='Kohaku LoNyu Yog eta').info('Default = 1.0; eta parameter for controlling the stochastic sampling process'),
    "euler_ancestral_cfg_pp_eta": OptionInfo(1.0, "Euler Ancestral CFG++ - eta", gr.Slider, {"minimum": -1.0001, "maximum": 2.0, "step": 0.0001}, infotext='Euler Ancestral CFG++ eta'),
    "euler_ancestral_cfg_pp_s_noise": OptionInfo(1.0, "Euler Ancestral CFG++ - s_noise", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.1}, infotext='Euler Ancestral CFG++ s_noise'),
    "dpmpp_2s_ancestral_cfg_pp_eta": OptionInfo(1.0, "DPM++ 2S Ancestral CFG++ - eta", gr.Slider, {"minimum": -1.0001, "maximum": 2.0, "step": 0.0001}, infotext='DPM++ 2S Ancestral CFG++ eta'),
    "dpmpp_2s_ancestral_cfg_pp_s_noise": OptionInfo(1.0, "DPM++ 2S Ancestral CFG++ - s_noise", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.1}, infotext='DPM++ 2S Ancestral CFG++ s_noise'),
    "dpmpp_sde_cfg_pp_eta": OptionInfo(1.0, "DPM++ SDE CFG++ - eta", gr.Slider, {"minimum": -1.0001, "maximum": 2.0, "step": 0.0001}, infotext='DPM++ SDE CFG++ eta'),
    "dpmpp_sde_cfg_pp_s_noise": OptionInfo(1.0, "DPM++ SDE CFG++ - s_noise", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.1}, infotext='DPM++ SDE CFG++ s_noise'),
    "dpmpp_sde_cfg_pp_r": OptionInfo(0.5, "DPM++ SDE CFG++ - r", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.1}, infotext='DPM++ SDE CFG++ r'),
    "dpmpp_2s_ancestral_dyn_eta": OptionInfo(1.0, "DPM++ 2S Ancestral Dynamic CFG++ - eta", gr.Slider, {"minimum": -1.0001, "maximum": 2.0, "step": 0.0001}, infotext='DPM++ 2S Ancestral Dynamic CFG++ eta').info('Default = 1.0; eta for DPM++ 2S Ancestral Dynamic sampler'),
    "dpmpp_2s_ancestral_dyn_s_noise": OptionInfo(1.0, "DPM++ 2S Ancestral Dynamic CFG++ - s_noise", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.1}, infotext='DPM++ 2S Ancestral Dynamic CFG++ s_noise').info('Default = 1.0; s_noise for DPM++ 2S Ancestral Dynamic sampler'),
    "dpmpp_2s_ancestral_intern_eta": OptionInfo(1.0, "DPM++ 2S Ancestral Internal CFG++ - eta", gr.Slider, {"minimum": -1.0001, "maximum": 2.0, "step": 0.0001}, infotext='DPM++ 2S Ancestral Internal CFG++ eta').info('Default = 1.0; eta for DPM++ 2S Ancestral Internal sampler'),
    "dpmpp_2s_ancestral_intern_s_noise": OptionInfo(1.0, "DPM++ 2S Ancestral Internal CFG++ - s_noise", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.1}, infotext='DPM++ 2S Ancestral Internal CFG++ s_noise').info('Default = 1.0; s_noise for DPM++ 2S Ancestral Internal sampler'),
    "dpmpp_3m_sde_cfg_pp_eta": OptionInfo(1.0, "DPM++ 3M SDE CFG++ - eta", gr.Slider, {"minimum": -1.0001, "maximum": 2.0, "step": 0.0001}, infotext='DPM++ 3M SDE CFG++ eta').info('Default = 1.0; eta for DPM++ 3M SDE sampler with CFG++'),
    "dpmpp_3m_sde_cfg_pp_s_noise": OptionInfo(1.0, "DPM++ 3M SDE CFG++ - s_noise", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.1}, infotext='DPM++ 3M SDE CFG++ s_noise').info('Default = 1.0; s_noise for DPM++ 3M SDE sampler with CFG++'),
    "euler_dy_s_churn": OptionInfo(0.0, "Euler DY - s_churn", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.01}, infotext='Euler DY s_churn'),
    "euler_dy_s_tmin": OptionInfo(0.0, "Euler DY - s_tmin", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.01}, infotext='Euler DY s_tmin'),
    "euler_dy_s_noise": OptionInfo(1.0, "Euler DY - s_noise", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.1}, infotext='Euler DY s_noise'),
    "euler_smea_dy_s_churn": OptionInfo(0.0, "Euler SMEA DY - s_churn", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.01}, infotext='Euler SMEA DY s_churn'),
    "euler_smea_dy_s_tmin": OptionInfo(0.0, "Euler SMEA DY - s_tmin", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.01}, infotext='Euler SMEA DY s_tmin'),
    "euler_smea_dy_s_noise": OptionInfo(1.0, "Euler SMEA DY - s_noise", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.1}, infotext='Euler SMEA DY s_noise'),
    "euler_negative_s_churn": OptionInfo(0.0, "Euler Negative - s_churn", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.01}, infotext='Euler Negative s_churn').info('Default = 0.0; s_churn for Euler Negative sampler'),
    "euler_negative_s_tmin": OptionInfo(0.0, "Euler Negative - s_tmin", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.01}, infotext='Euler Negative s_tmin').info('Default = 0.0; s_tmin for Euler Negative sampler'),
    "euler_negative_s_noise": OptionInfo(1.0, "Euler Negative - s_noise", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.1}, infotext='Euler Negative s_noise').info('Default = 1.0; s_noise for Euler Negative sampler'),
    "euler_dy_negative_s_churn": OptionInfo(0.0, "Euler DY Negative - s_churn", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.01}, infotext='Euler DY Negative s_churn').info('Default = 0.0; s_churn for Euler DY Negative sampler'),
    "euler_dy_negative_s_tmin": OptionInfo(0.0, "Euler DY Negative - s_tmin", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.01}, infotext='Euler DY Negative s_tmin').info('Default = 0.0; s_tmin for Euler DY Negative sampler'),
    "euler_dy_negative_s_noise": OptionInfo(1.0, "Euler DY Negative - s_noise", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.1}, infotext='Euler DY Negative s_noise').info('Default = 1.0; s_noise for Euler DY Negative sampler'),
    "dpmpp_2m_dy_s_noise": OptionInfo(1.0, "DPM++ 2M DY - s_noise", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.1}, infotext='DPM++ 2M DY s_noise'),
    "dpmpp_2m_dy_s_dy_pow": OptionInfo(-1.0, "DPM++ 2M DY - dynamic power", gr.Slider, {"minimum": -2.0, "maximum": 5.0, "step": 0.1}, infotext='DPM++ 2M DY dynamic power'),
    "dpmpp_2m_dy_s_extra_steps": OptionInfo(True, "DPM++ 2M DY - extra steps", gr.Checkbox, {}, infotext='DPM++ 2M DY extra steps'),
    "dpmpp_3m_dy_s_noise": OptionInfo(1.0, "DPM++ 3M DY - s_noise", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.1}, infotext='DPM++ 3M DY s_noise'),
    "dpmpp_3m_dy_s_dy_pow": OptionInfo(-1.0, "DPM++ 3M DY - dynamic power", gr.Slider, {"minimum": -2.0, "maximum": 5.0, "step": 0.1}, infotext='DPM++ 3M DY dynamic power'),
    "dpmpp_3m_dy_s_extra_steps": OptionInfo(True, "DPM++ 3M DY - extra steps", gr.Checkbox, {}, infotext='DPM++ 3M DY extra steps'),
    "dpmpp_2m_sde_dy_eta": OptionInfo(1.0, "DPM++ 2M SDE DY - eta", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.01}, infotext='DPM++ 2M SDE DY eta').info('Default = 1.0; eta for DPM++ 2M SDE dynamic sampler'),
    "dpmpp_2m_sde_dy_s_noise": OptionInfo(1.0, "DPM++ 2M SDE DY - s_noise", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.1}, infotext='DPM++ 2M SDE DY s_noise').info('Default = 1.0; noise scaling for DPM++ 2M SDE dynamic sampler'),
    "dpmpp_2m_sde_dy_solver_type": OptionInfo("midpoint", "DPM++ 2M SDE DY - solver type", gr.Dropdown, {"choices": ["heun", "midpoint"]}, infotext='DPM++ 2M SDE DY solver type').info('Default = midpoint; solver type for DPM++ 2M SDE dynamic sampler'),
    "dpmpp_2m_sde_dy_s_dy_pow": OptionInfo(-1.0, "DPM++ 2M SDE DY - dynamic power", gr.Slider, {"minimum": -2.0, "maximum": 5.0, "step": 0.1}, infotext='DPM++ 2M SDE DY dynamic power').info('Default = -1.0; power for dynamic thresholding'),
    "dpmpp_2m_sde_dy_s_extra_steps": OptionInfo(True, "DPM++ 2M SDE DY - extra steps", gr.Checkbox, {}, infotext='DPM++ 2M SDE DY extra steps').info('Whether to use extra steps in DPM++ 2M SDE dynamic sampler'),
    "dpmpp_3m_sde_dy_eta": OptionInfo(1.0, "DPM++ 3M SDE DY - eta", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.01}, infotext='DPM++ 3M SDE DY eta').info('Default = 1.0; eta for DPM++ 3M SDE dynamic sampler'),
    "dpmpp_3m_sde_dy_s_noise": OptionInfo(1.0, "DPM++ 3M SDE DY - s_noise", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.1}, infotext='DPM++ 3M SDE DY s_noise').info('Default = 1.0; noise scaling for DPM++ 3M SDE dynamic sampler'),
    "dpmpp_3m_sde_dy_s_dy_pow": OptionInfo(-1.0, "DPM++ 3M SDE DY - dynamic power", gr.Slider, {"minimum": -2.0, "maximum": 5.0, "step": 0.1}, infotext='DPM++ 3M SDE DY dynamic power').info('Default = -1.0; power for dynamic thresholding'),
    "dpmpp_3m_sde_dy_s_extra_steps": OptionInfo(True, "DPM++ 3M SDE DY - extra steps", gr.Checkbox, {}, infotext='DPM++ 3M SDE DY extra steps').info('Whether to use extra steps in DPM++ 3M SDE dynamic sampler'),
    "euler_dy_cfg_pp_s_churn": OptionInfo(0.0, "Euler DY CFG++ - s_churn", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.01}, infotext='Euler DY CFG++ s_churn'),
    "euler_dy_cfg_pp_s_tmin": OptionInfo(0.0, "Euler DY CFG++ - s_tmin", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.01}, infotext='Euler DY CFG++ s_tmin'),
    "euler_dy_cfg_pp_s_noise": OptionInfo(1.0, "Euler DY CFG++ - s_noise", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.1}, infotext='Euler DY CFG++ s_noise'),
    "euler_dy_cfg_pp_s_dy_pow": OptionInfo(-1.0, "Euler DY CFG++ - dynamic power", gr.Slider, {"minimum": -2.0, "maximum": 5.0, "step": 0.1}, infotext='Euler DY CFG++ dynamic power'),
    "euler_dy_cfg_pp_s_extra_steps": OptionInfo(True, "Euler DY CFG++ - extra steps", gr.Checkbox, {}, infotext='Euler DY CFG++ extra steps'),
    "euler_smea_dy_cfg_pp_s_churn": OptionInfo(0.0, "Euler SMEA DY CFG++ - s_churn", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.01}, infotext='Euler SMEA DY CFG++ s_churn').info('Default = 0.0; amount of noise to add during sampling'),
    "euler_smea_dy_cfg_pp_s_tmin": OptionInfo(0.0, "Euler SMEA DY CFG++ - s_tmin", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.01}, infotext='Euler SMEA DY CFG++ s_tmin').info('Default = 0.0; minimum sigma threshold for noise'),
    "euler_smea_dy_cfg_pp_s_noise": OptionInfo(1.0, "Euler SMEA DY CFG++ - s_noise", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.1}, infotext='Euler SMEA DY CFG++ s_noise').info('Default = 1.0; noise scaling factor'),
    "euler_smea_dy_cfg_pp_s_dy_pow": OptionInfo(-1.0, "Euler SMEA DY CFG++ - dynamic power", gr.Slider, {"minimum": -2.0, "maximum": 5.0, "step": 0.1}, infotext='Euler SMEA DY CFG++ dynamic power').info('Default = -1.0; power for dynamic thresholding'),
    "euler_smea_dy_cfg_pp_s_extra_steps": OptionInfo(True, "Euler SMEA DY CFG++ - extra steps", gr.Checkbox, {}, infotext='Euler SMEA DY CFG++ extra steps').info('Whether to use extra steps in sampling'),
    "euler_ancestral_dy_cfg_pp_eta": OptionInfo(1.0, "Euler Ancestral DY CFG++ - eta", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.01}, infotext='Euler Ancestral DY CFG++ eta').info('Default = 1.0; eta parameter for noise schedule'),
    "euler_ancestral_dy_cfg_pp_s_noise": OptionInfo(1.0, "Euler Ancestral DY CFG++ - s_noise", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.1}, infotext='Euler Ancestral DY CFG++ s_noise').info('Default = 1.0; noise scaling factor'),
    "euler_ancestral_dy_cfg_pp_s_dy_pow": OptionInfo(-1.0, "Euler Ancestral DY CFG++ - dynamic power", gr.Slider, {"minimum": -2.0, "maximum": 5.0, "step": 0.1}, infotext='Euler Ancestral DY CFG++ dynamic power').info('Default = -1.0; power for dynamic thresholding'),
    "euler_ancestral_dy_cfg_pp_s_extra_steps": OptionInfo(True, "Euler Ancestral DY CFG++ - extra steps", gr.Checkbox, {}, infotext='Euler Ancestral DY CFG++ extra steps').info('Whether to use extra steps in sampling'),
    "dpmpp_2m_dy_cfg_pp_s_noise": OptionInfo(1.0, "DPM++ 2M DY CFG++ - s_noise", gr.Slider, {"minimum": -1.0, "maximum": 2.0, "step": 0.1}, infotext='DPM++ 2M DY CFG++ s_noise').info('Default = 1.0; noise scaling factor'),
    "dpmpp_2m_dy_cfg_pp_s_dy_pow": OptionInfo(-1.0, "DPM++ 2M DY CFG++ - dynamic power", gr.Slider, {"minimum": -2.0, "maximum": 5.0, "step": 0.1}, infotext='DPM++ 2M DY CFG++ dynamic power').info('Default = -1.0; power for dynamic thresholding'),
    "dpmpp_2m_dy_cfg_pp_s_extra_steps": OptionInfo(True, "DPM++ 2M DY CFG++ - extra steps", gr.Checkbox, {}, infotext='DPM++ 2M DY CFG++ extra steps').info('Whether to use extra steps in sampling'),
    "ode_bosh3_rtol": OptionInfo(-2.5, "ODE Bosh3 - log relative tolerance", gr.Slider, {"minimum": -7, "maximum": 0, "step": 0.1}, infotext='ODE Bosh3 rtol').info('Default = -2.5; log10 of relative tolerance for Bosh3 ODE solver'),
    "ode_bosh3_atol": OptionInfo(-3.5, "ODE Bosh3 - log absolute tolerance", gr.Slider, {"minimum": -7, "maximum": 0, "step": 0.1}, infotext='ODE Bosh3 atol').info('Default = -3.5; log10 of absolute tolerance for Bosh3 ODE solver'),
    "ode_bosh3_max_steps": OptionInfo(250, "ODE Bosh3 - max steps", gr.Slider, {"minimum": 1, "maximum": 500, "step": 1}, infotext='ODE Bosh3 max steps').info('Default = 250; maximum number of steps for Bosh3 ODE solver'),
    "ode_fehlberg2_rtol": OptionInfo(-4.0, "ODE Fehlberg2 - log relative tolerance", gr.Slider, {"minimum": -7, "maximum": 0, "step": 0.1}, infotext='ODE Fehlberg2 rtol').info('Default = -4.0; log10 of relative tolerance for Fehlberg2 ODE solver'),
    "ode_fehlberg2_atol": OptionInfo(-6.0, "ODE Fehlberg2 - log absolute tolerance", gr.Slider, {"minimum": -7, "maximum": 0, "step": 0.1}, infotext='ODE Fehlberg2 atol').info('Default = -6.0; log10 of absolute tolerance for Fehlberg2 ODE solver'),
    "ode_fehlberg2_max_steps": OptionInfo(250, "ODE Fehlberg2 - max steps", gr.Slider, {"minimum": 1, "maximum": 500, "step": 1}, infotext='ODE Fehlberg2 max steps').info('Default = 250; maximum number of steps for Fehlberg2 ODE solver'),
    "ode_adaptive_heun_rtol": OptionInfo(-2.5, "ODE Adaptive Heun - log relative tolerance", gr.Slider, {"minimum": -7, "maximum": 0, "step": 0.1}, infotext='ODE Adaptive Heun rtol').info('Default = -2.5; log10 of relative tolerance for Adaptive Heun ODE solver'),
    "ode_adaptive_heun_atol": OptionInfo(-3.5, "ODE Adaptive Heun - log absolute tolerance", gr.Slider, {"minimum": -7, "maximum": 0, "step": 0.1}, infotext='ODE Adaptive Heun atol').info('Default = -3.5; log10 of absolute tolerance for Adaptive Heun ODE solver'),
    "ode_adaptive_heun_max_steps": OptionInfo(250, "ODE Adaptive Heun - max steps", gr.Slider, {"minimum": 1, "maximum": 500, "step": 1}, infotext='ODE Adaptive Heun max steps').info('Default = 250; maximum number of steps for Adaptive Heun ODE solver'),
    "ode_dopri5_rtol": OptionInfo(-2.0, "ODE Dopri5 - log relative tolerance", gr.Slider, {"minimum": -7, "maximum": 0, "step": 0.1}, infotext='ODE Dopri5 rtol').info('Default = -2.0; log10 of relative tolerance for Dopri5 ODE solver'),
    "ode_dopri5_atol": OptionInfo(-3.0, "ODE Dopri5 - log absolute tolerance", gr.Slider, {"minimum": -7, "maximum": 0, "step": 0.1}, infotext='ODE Dopri5 atol').info('Default = -3.0; log10 of absolute tolerance for Dopri5 ODE solver'),
    "ode_dopri5_max_steps": OptionInfo(250, "ODE Dopri5 - max steps", gr.Slider, {"minimum": 1, "maximum": 500, "step": 1}, infotext='ODE Dopri5 max steps').info('Default = 250; maximum number of steps for Dopri5 ODE solver'),
    "ode_custom_solver": OptionInfo("dopri5", "ODE Custom - Solver", gr.Dropdown, {"choices": k_diffusion_sampling.ALL_SOLVERS}, infotext='ODE Custom solver').info('Choose the ODE solver method'),
    "ode_custom_rtol": OptionInfo(-3.0, "ODE Custom - log relative tolerance", gr.Slider, {"minimum": -7, "maximum": 0, "step": 0.1}, infotext='ODE Custom rtol').info('Default = -3.0; log10 of relative tolerance for adaptive ODE solvers'),
    "ode_custom_atol": OptionInfo(-4.0, "ODE Custom - log absolute tolerance", gr.Slider, {"minimum": -7, "maximum": 0, "step": 0.1}, infotext='ODE Custom atol').info('Default = -4.0; log10 of absolute tolerance for adaptive ODE solvers'),
    "ode_custom_max_steps": OptionInfo(250, "ODE Custom - max steps", gr.Slider, {"minimum": 1, "maximum": 500, "step": 1}, infotext='ODE Custom max steps').info('Default = 250; maximum number of steps for ODE solver'),
    "dpm2_ancestral_s_noise": OptionInfo(1.0, "DPM2 Ancestral s_noise", gr.Slider, {"minimum": 0.0, "maximum": 2.0, "step": 0.01}),
}))

options_templates.update(options_section(('custom-sampler-params', "Custom Sampler Parameters", "sd"), {
    # Common sampler parameters
    "custom_sampler_name": OptionInfo("euler_comfy", "Custom Sampler - Type", gr.Dropdown, {
        "choices": [
            "euler_comfy", "euler_ancestral_comfy", "euler_a2", "heun_comfy", 
            "dpmpp_2s_ancestral_comfy", "dpmpp_sde_comfy", "dpmpp_2m_comfy",
            "dpmpp_2m_sde_comfy", "dpmpp_3m_sde_comfy", "euler_ancestral_turbo",
            "dpmpp_2m_turbo", "dpmpp_2m_sde_turbo", "ddpm", "heunpp2",
            "ipndm", "ipndm_v", "deis", "euler_cfg_pp", "euler_ancestral_cfg_pp",
            "sample_euler_ancestral_RF", "dpmpp_2s_ancestral_cfg_pp",
            "sample_dpmpp_2s_ancestral_RF", "dpmpp_2s_ancestral_cfg_pp_dyn",
            "dpmpp_2s_ancestral_cfg_pp_intern", "dpmpp_sde_cfg_pp",
            "dpmpp_2m_cfg_pp", "dpmpp_3m_sde_cfg_pp", "dpmpp_2m_dy",
            "dpmpp_3m_dy", "dpmpp_3m_sde_dy", "euler_dy_cfg_pp",
            "euler_smea_dy_cfg_pp", "euler_ancestral_dy_cfg_pp",
            "dpmpp_2m_dy_cfg_pp", "clyb_4m_sde_momentumized",
            "res_solver", "kohaku_lonyu_yog_cfg_pp"
        ]
    }, infotext='Custom sampler type').info('The sampling algorithm to use'),

    # Sampler specific parameters
    "custom_sampler_eta": OptionInfo(1.0, "Custom Sampler - eta", gr.Slider, {"minimum": -2.0, "maximum": 2.0, "step": 0.01}, infotext='Custom sampler eta').info('Default = 1.0; Controls the scheduler randomness/noise level'),
    
    "custom_sampler_s_noise": OptionInfo(1.0, "Custom Sampler - s_noise", gr.Slider, {"minimum": -2.0, "maximum": 3.0, "step": 0.1}, infotext='Custom sampler s_noise').info('Default = 1.0; Controls the noise level during sampling'),
    
    "custom_sampler_solver_type": OptionInfo("midpoint", "Custom Sampler - solver type", gr.Dropdown, {"choices": ["midpoint", "heun"]}, infotext='Custom sampler solver type').info('Default = midpoint; The type of solver to use'),
    
    "custom_sampler_r": OptionInfo(0.5, "Custom Sampler - r value", gr.Slider, {"minimum": -2.0, "maximum": 2.0, "step": 0.1}, infotext='Custom sampler r').info('Default = 0.5; Controls the step size ratio'),

    # CFG parameters  
    "custom_cfg_conds": OptionInfo(8.0, "Custom Sampler - CFG scale", gr.Slider, {"minimum": -2.0, "maximum": 100.0, "step": 0.1}, infotext='Custom CFG scale').info('Default = 8.0; Controls the strength of the guidance'),
    
    "custom_cfg_cond2_negative": OptionInfo(8.0, "Custom Sampler - Secondary CFG scale", gr.Slider, {"minimum": -2.0, "maximum": 100.0, "step": 0.1}, infotext='Custom secondary CFG scale').info('Default = 8.0; Controls the strength of the secondary guidance'),
}))

options_templates.update(options_section(('postprocessing', "Postprocessing", "postprocessing"), {
    'postprocessing_enable_in_main_ui': OptionInfo([], "Enable postprocessing operations in txt2img and img2img tabs", ui_components.DropdownMulti, lambda: {"choices": [x.name for x in shared_items.postprocessing_scripts(filter_out_extra_only=True)]}),
    'postprocessing_disable_in_extras': OptionInfo([], "Disable postprocessing operations in extras tab", ui_components.DropdownMulti, lambda: {"choices": [x.name for x in shared_items.postprocessing_scripts(filter_out_main_ui_only=True)]}),
    'postprocessing_operation_order': OptionInfo([], "Postprocessing operation order", ui_components.DropdownMulti, lambda: {"choices": [x.name for x in shared_items.postprocessing_scripts(filter_out_main_ui_only=True)]}),
    'upscaling_max_images_in_cache': OptionInfo(5, "Maximum number of images in upscaling cache", gr.Slider, {"minimum": 0, "maximum": 10, "step": 1}),
    'postprocessing_existing_caption_action': OptionInfo("Ignore", "Action for existing captions", gr.Radio, {"choices": ["Ignore", "Keep", "Prepend", "Append"]}).info("when generating captions using postprocessing; Ignore = use generated; Keep = use original; Prepend/Append = combine both"),
}))

options_templates.update(options_section((None, "Hidden options"), {
    "disabled_extensions": OptionInfo([], "Disable these extensions"),
    "disable_all_extensions": OptionInfo("none", "Disable all extensions (preserves the list of disabled extensions)", gr.Radio, {"choices": ["none", "extra", "all"]}),
    "restore_config_state_file": OptionInfo("", "Config state file to restore from, under 'config-states/' folder"),
    "sd_checkpoint_hash": OptionInfo("", "SHA256 hash of the current checkpoint"),
    "sampling_host_mode": OptionInfo("a1111", "Sampling host mode", gr.Radio, {"choices": ["a1111", "nativo", "nativo-ab"]}),
    "torch_compile": OptionInfo("Command line", "torch.compile", gr.Radio, {"choices": ["Command line", "on", "off"]}),
    "torch_compile_mode": OptionInfo("Command line", "torch.compile mode", gr.Radio, {"choices": ["Command line", "default", "lite", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"]}),
    "torch_compile_backend": OptionInfo("Command line", "torch.compile backend", gr.Radio, {"choices": ["Command line", "inductor", "cudagraphs"]}),
    "torch_compile_cudagraphs": OptionInfo("Command line", "torch.compile CUDA graphs", gr.Radio, {"choices": ["Command line", "on", "off"]}),
    "torch_compile_static": OptionInfo("Command line", "torch.compile static shapes", gr.Radio, {"choices": ["Command line", "on", "off"]}),
    "torch_compile_emulate_precision_casts": OptionInfo("Command line", "torch.compile emulate precision casts", gr.Radio, {"choices": ["Command line", "Automatic", "on", "off"]}),
    "torch_compile_options": OptionInfo([], "torch.compile inductor options", gr.CheckboxGroup, {"choices": ["epilogue_fusion", "max_autotune", "fallback_random", "shape_padding", "trace.enabled", "trace.graph_diagram"]}),
    "torch_compile_eager": OptionInfo(False, "Run the compiled model eager for this generation"),
}))
