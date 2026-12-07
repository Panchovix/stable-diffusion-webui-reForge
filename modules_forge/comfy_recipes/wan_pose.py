# Recipes from ComfyUI comfy_extras/nodes_wan.py at 026ed501 (WanAnimateToVideo, lines 1118-1256, and
# WanAnimate2ToVideo, lines 1258-1384) and comfy_extras/nodes_scail.py at 026ed501 (_extract_mask_to_28ch, lines
# 110-138, and WanSCAILToVideo, lines 141-270). The helper is copied as it is. Each node recipe is the node method named
# above it without the node layer: it takes the positive and the negative and returns both with the latent and the
# integers of the node. WanAnimate2ToVideo reads its class constant CONTINUE_MOTION_FRAMES as the module constant,
# declared as its local_delta. tools/comfy_contract.json keeps the hash of every upstream body. wan_animate_to_video,
# wan_animate2_to_video and wan_scail_to_video are reForge's, not copies, and the contract keeps them as local functions
# with the hash of their source and the copies they call: they give the scalars the node requires their node defaults
# and run it for one segment, without continue_motion, previous_frames, clip vision or the SCAIL 2 identity masks.
import torch

import comfy.model_management
import comfy.utils
import node_helpers

# WanAnimate2ToVideo.CONTINUE_MOTION_FRAMES
CONTINUE_MOTION_FRAMES = 1


# WanAnimateToVideo.execute
def wan_animate_to_video_node(positive, negative, vae, width, height, length, batch_size, continue_motion_max_frames, video_frame_offset, reference_image=None, clip_vision_output=None, face_video=None, pose_video=None, continue_motion=None, background_video=None, character_mask=None):
    trim_to_pose_video = False
    latent_length = ((length - 1) // 4) + 1
    latent_width = width // 8
    latent_height = height // 8
    trim_latent = 0

    if reference_image is None:
        reference_image = torch.zeros((1, height, width, 3))

    image = comfy.utils.common_upscale(reference_image[:length].movedim(-1, 1), width, height, "area", "center").movedim(1, -1)
    concat_latent_image = vae.encode(image[:, :, :, :3])
    mask = torch.zeros((1, 4, concat_latent_image.shape[-3], concat_latent_image.shape[-2], concat_latent_image.shape[-1]), device=concat_latent_image.device, dtype=concat_latent_image.dtype)
    trim_latent += concat_latent_image.shape[2]
    ref_motion_latent_length = 0

    if continue_motion is None:
        image = torch.ones((length, height, width, 3)) * 0.5
    else:
        continue_motion = continue_motion[-continue_motion_max_frames:]
        video_frame_offset -= continue_motion.shape[0]
        video_frame_offset = max(0, video_frame_offset)
        continue_motion = comfy.utils.common_upscale(continue_motion[-length:].movedim(-1, 1), width, height, "area", "center").movedim(1, -1)
        image = torch.ones((length, height, width, continue_motion.shape[-1]), device=continue_motion.device, dtype=continue_motion.dtype) * 0.5
        image[:continue_motion.shape[0]] = continue_motion
        ref_motion_latent_length += ((continue_motion.shape[0] - 1) // 4) + 1

    if clip_vision_output is not None:
        positive = node_helpers.conditioning_set_values(positive, {"clip_vision_output": clip_vision_output})
        negative = node_helpers.conditioning_set_values(negative, {"clip_vision_output": clip_vision_output})

    if pose_video is not None:
        if pose_video.shape[0] <= video_frame_offset:
            pose_video = None
        else:
            pose_video = pose_video[video_frame_offset:]

    if pose_video is not None:
        pose_video = comfy.utils.common_upscale(pose_video[:length].movedim(-1, 1), width, height, "area", "center").movedim(1, -1)
        if not trim_to_pose_video:
            if pose_video.shape[0] < length:
                pose_video = torch.cat((pose_video,) + (pose_video[-1:],) * (length - pose_video.shape[0]), dim=0)

        pose_video_latent = vae.encode(pose_video[:, :, :, :3])
        positive = node_helpers.conditioning_set_values(positive, {"pose_video_latent": pose_video_latent})
        negative = node_helpers.conditioning_set_values(negative, {"pose_video_latent": pose_video_latent})

        if trim_to_pose_video:
            latent_length = pose_video_latent.shape[2]
            length = latent_length * 4 - 3
            image = image[:length]

    if face_video is not None:
        if face_video.shape[0] <= video_frame_offset:
            face_video = None
        else:
            face_video = face_video[video_frame_offset:]

    if face_video is not None:
        face_video = comfy.utils.common_upscale(face_video[:length].movedim(-1, 1), 512, 512, "area", "center") * 2.0 - 1.0
        face_video = face_video.movedim(0, 1).unsqueeze(0)
        positive = node_helpers.conditioning_set_values(positive, {"face_video_pixels": face_video})
        negative = node_helpers.conditioning_set_values(negative, {"face_video_pixels": face_video * 0.0 - 1.0})

    ref_images_num = max(0, ref_motion_latent_length * 4 - 3)
    if background_video is not None:
        if background_video.shape[0] > video_frame_offset:
            background_video = background_video[video_frame_offset:]
            background_video = comfy.utils.common_upscale(background_video[:length].movedim(-1, 1), width, height, "area", "center").movedim(1, -1)
            if background_video.shape[0] > ref_images_num:
                image[ref_images_num:background_video.shape[0]] = background_video[ref_images_num:]

    mask_refmotion = torch.ones((1, 1, latent_length * 4, concat_latent_image.shape[-2], concat_latent_image.shape[-1]), device=mask.device, dtype=mask.dtype)
    if continue_motion is not None:
        mask_refmotion[:, :, :ref_motion_latent_length * 4] = 0.0

    if character_mask is not None:
        if character_mask.shape[0] > video_frame_offset or character_mask.shape[0] == 1:
            if character_mask.shape[0] == 1:
                character_mask = character_mask.repeat((length,) + (1,) * (character_mask.ndim - 1))
            else:
                character_mask = character_mask[video_frame_offset:]
            if character_mask.ndim == 3:
                character_mask = character_mask.unsqueeze(1)
                character_mask = character_mask.movedim(0, 1)
            if character_mask.ndim == 4:
                character_mask = character_mask.unsqueeze(1)
            character_mask = comfy.utils.common_upscale(character_mask[:, :, :length], concat_latent_image.shape[-1], concat_latent_image.shape[-2], "nearest-exact", "center")
            if character_mask.shape[2] > ref_images_num:
                mask_refmotion[:, :, ref_images_num:character_mask.shape[2]] = character_mask[:, :, ref_images_num:]

    concat_latent_image = torch.cat((concat_latent_image, vae.encode(image[:, :, :, :3])), dim=2)


    mask_refmotion = mask_refmotion.view(1, mask_refmotion.shape[2] // 4, 4, mask_refmotion.shape[3], mask_refmotion.shape[4]).transpose(1, 2)
    mask = torch.cat((mask, mask_refmotion), dim=2)
    positive = node_helpers.conditioning_set_values(positive, {"concat_latent_image": concat_latent_image, "concat_mask": mask})
    negative = node_helpers.conditioning_set_values(negative, {"concat_latent_image": concat_latent_image, "concat_mask": mask})

    latent = torch.zeros([batch_size, 16, latent_length + trim_latent, latent_height, latent_width], device=comfy.model_management.intermediate_device())
    out_latent = {}
    out_latent["samples"] = latent
    return positive, negative, out_latent, trim_latent, max(0, ref_motion_latent_length * 4 - 3), video_frame_offset + length


# WanAnimate2ToVideo.execute, with cls.CONTINUE_MOTION_FRAMES as the module constant CONTINUE_MOTION_FRAMES
def wan_animate2_to_video_node(positive, negative, vae, width, height, length, batch_size, video_frame_offset, reference_image=None, pose_video=None, clip_vision_output=None, positive_pose=None, clip_vision_output_pose=None, continue_motion=None, pose_strength=1.0, pose_start_percent=0.0, pose_end_percent=1.0, reference_image_strength=1.0):
    if pose_start_percent > pose_end_percent:
        raise ValueError("pose_start_percent ({}) must not be greater than pose_end_percent ({}).".format(pose_start_percent, pose_end_percent))
    latent_length = ((length - 1) // 4) + 1
    latent_width = width // 8
    latent_height = height // 8

    if reference_image is None:
        reference_image = torch.zeros((1, height, width, 3))

    ref_image = comfy.utils.common_upscale(reference_image[:1].movedim(-1, 1), width, height, "area", "center").movedim(1, -1)
    ref_latent = vae.encode(ref_image[:, :, :, :3])
    trim_latent = ref_latent.shape[2]

    ref_motion_latent_length = 0
    if continue_motion is None:
        image = torch.ones((length, height, width, 3)) * 0.5
    else:
        continue_motion = continue_motion[-CONTINUE_MOTION_FRAMES:]
        video_frame_offset = max(0, video_frame_offset - continue_motion.shape[0])
        continue_motion = comfy.utils.common_upscale(continue_motion[-length:].movedim(-1, 1), width, height, "area", "center").movedim(1, -1)
        # 0.5 is mid-grey, matching upstream's zeros in [-1, 1] pixel space
        image = torch.ones((length, height, width, continue_motion.shape[-1]), device=continue_motion.device, dtype=continue_motion.dtype) * 0.5
        image[:continue_motion.shape[0]] = continue_motion
        ref_motion_latent_length += ((continue_motion.shape[0] - 1) // 4) + 1

    concat_latent_image = torch.cat((ref_latent, vae.encode(image[:, :, :, :3])), dim=2)

    # 1-channel, 0 == known; concat_cond inverts and repeats it to the 4 mask channels
    mask = torch.ones((1, 1, latent_length + trim_latent, latent_height, latent_width), device=concat_latent_image.device, dtype=concat_latent_image.dtype)
    mask[:, :, :trim_latent + ref_motion_latent_length] = 0.0

    positive = node_helpers.conditioning_set_values(positive, {"concat_latent_image": concat_latent_image, "concat_mask": mask})
    negative = node_helpers.conditioning_set_values(negative, {"concat_latent_image": concat_latent_image, "concat_mask": mask})

    if clip_vision_output is not None:
        positive = node_helpers.conditioning_set_values(positive, {"clip_vision_output": clip_vision_output})
        negative = node_helpers.conditioning_set_values(negative, {"clip_vision_output": clip_vision_output})

    # not windowed with the pose values: the reference frame is part of the latent on every step
    if reference_image_strength != 1.0:
        positive = node_helpers.conditioning_set_values(positive, {"reference_strength": reference_image_strength})
        negative = node_helpers.conditioning_set_values(negative, {"reference_strength": reference_image_strength})

    # set on the negative too: upstream runs the pose branch once, outside the CFG loop, so it never sees the negative prompt
    pose_values = {}
    if pose_video is not None:
        if pose_video.shape[0] <= video_frame_offset:
            raise ValueError("pose_video has {} frames but video_frame_offset is {} -- nothing left to read.".format(pose_video.shape[0], video_frame_offset))
        pose_video = pose_video[video_frame_offset:]
        pose_video = comfy.utils.common_upscale(pose_video[:length].movedim(-1, 1), width, height, "area", "center").movedim(1, -1)
        if pose_video.shape[0] < length:  # hold the last frame, as upstream pads its clips
            pose_video = torch.cat((pose_video,) + (pose_video[-1:],) * (length - pose_video.shape[0]), dim=0)
        pose_values["pose_video_latent"] = vae.encode(pose_video[:, :, :, :3])

    pose_clip = clip_vision_output_pose if clip_vision_output_pose is not None else clip_vision_output
    if pose_clip is not None:
        pose_values["clip_vision_output_pose"] = pose_clip

    pose_cond = positive_pose if positive_pose is not None else positive
    if len(pose_cond) > 0:
        pose_values["cross_attn_pose"] = pose_cond[0][0]

    if pose_strength != 1.0:
        pose_values["pose_strength"] = pose_strength

    if pose_start_percent > 0.0 or pose_end_percent < 1.0:
        # windowed via cond timestep ranges: the pose values ride a cond limited to the window, and complement conds without them cover the rest, where the model runs without the pose branch at all
        def windowed(cond):
            parts = node_helpers.conditioning_set_values(cond, {**pose_values, "start_percent": pose_start_percent, "end_percent": pose_end_percent})
            if pose_start_percent > 0.0:
                parts = parts + node_helpers.conditioning_set_values(cond, {"start_percent": 0.0, "end_percent": pose_start_percent})
            if pose_end_percent < 1.0:
                parts = parts + node_helpers.conditioning_set_values(cond, {"start_percent": pose_end_percent, "end_percent": 1.0})
            return parts
        positive = windowed(positive)
        negative = windowed(negative)
    else:
        positive = node_helpers.conditioning_set_values(positive, pose_values)
        negative = node_helpers.conditioning_set_values(negative, pose_values)

    latent = torch.zeros([batch_size, 16, latent_length + trim_latent, latent_height, latent_width], device=comfy.model_management.intermediate_device())
    out_latent = {}
    out_latent["samples"] = latent
    return positive, negative, out_latent, trim_latent, max(0, ref_motion_latent_length * 4 - 3), video_frame_offset + length


def _extract_mask_to_28ch(rgb_video):
    """Colored RGB mask (T, H, W, 3) in [0, 1] -> SCAIL-2 28-channel binary latent
    (1, T_lat, 28, H_lat, W_lat). 7 per-color binary channels (white/r/g/b/y/m/c)
    threshold-extracted at 225/255, 8x spatial downsample, 4-frame temporal stacking."""
    T, H, W, _ = rgb_video.shape
    _ON_THRESH = 225.0 / 255.0
    mask = rgb_video.movedim(-1, 1).float()
    R = (mask[:, 0:1] > _ON_THRESH).float()
    G = (mask[:, 1:2] > _ON_THRESH).float()
    B = (mask[:, 2:3] > _ON_THRESH).float()
    nR, nG, nB = 1 - R, 1 - G, 1 - B
    binary_7ch = torch.cat([
        R * G * B,    # white
        R * nG * nB,  # red
        nR * G * nB,  # green
        nR * nG * B,  # blue
        R * G * nB,   # yellow
        R * nG * B,   # magenta
        nR * G * B,   # cyan
    ], dim=1)
    H_lat, W_lat = H, W
    for _ in range(3):
        H_lat = (H_lat + 1) // 2
        W_lat = (W_lat + 1) // 2
    binary_7ch = torch.nn.functional.interpolate(binary_7ch, size=(H_lat, W_lat), mode='area')
    T_latent = (T - 1) // 4 + 1
    padded = torch.cat([binary_7ch[:1].repeat(4, 1, 1, 1), binary_7ch[1:]], dim=0)
    out = padded.view(T_latent, 28, H_lat, W_lat)
    return out.unsqueeze(0)


# WanSCAILToVideo.execute
def wan_scail_to_video_node(positive, negative, vae, width, height, length, batch_size, pose_strength, pose_start, pose_end,
            video_frame_offset, previous_frame_count, replacement_mode=False, reference_image=None, clip_vision_output=None, pose_video=None,
            pose_video_mask=None, reference_image_mask=None, previous_frames=None):
    latent = torch.zeros([batch_size, 16, ((length - 1) // 4) + 1, height // 8, width // 8], device=comfy.model_management.intermediate_device())
    noise_mask = None

    ref_mask_flag = not replacement_mode
    positive = node_helpers.conditioning_set_values(positive, {"ref_mask_flag": ref_mask_flag})
    negative = node_helpers.conditioning_set_values(negative, {"ref_mask_flag": ref_mask_flag})

    prev_trimmed = None
    if previous_frames is not None and previous_frames.shape[0] > 0:
        prev_trimmed = previous_frames[-previous_frame_count:]
        video_frame_offset -= prev_trimmed.shape[0]
        video_frame_offset = max(0, video_frame_offset)

    if reference_image is not None:
        ref_imgs = comfy.utils.common_upscale(reference_image.movedim(-1, 1), width, height, "bicubic", "center").movedim(1, -1)
        n_ref = ref_imgs.shape[0]
        # SCAIL-2 multi-reference: the first image is the primary ref, the rest are additional references.

        # Replacement Mode: composite each ref on black bg using its mask as alpha matte
        if replacement_mode and reference_image_mask is not None:
            rm = comfy.utils.common_upscale(reference_image_mask.movedim(-1, 1), width, height, "nearest-exact", "center").movedim(1, -1)
            rm = rm[[min(i, rm.shape[0] - 1) for i in range(n_ref)]]
            is_char = (rm[..., :3].max(dim=-1, keepdim=True).values > 0.1).to(ref_imgs.dtype)
            ref_imgs = ref_imgs * is_char
        # encode each ref individually so each stays a single latent frame (a batched encode would be treated as a video)
        ref_latents = [vae.encode(ref_imgs[i:i + 1, :, :, :3]) for i in range(n_ref)]
        positive = node_helpers.conditioning_set_values(positive, {"reference_latents": ref_latents}, append=True)
        negative = node_helpers.conditioning_set_values(negative, {"reference_latents": ref_latents}, append=True)

    if clip_vision_output is not None:
        positive = node_helpers.conditioning_set_values(positive, {"clip_vision_output": clip_vision_output})
        negative = node_helpers.conditioning_set_values(negative, {"clip_vision_output": clip_vision_output})

    if pose_video is not None:
        if pose_video.shape[0] <= video_frame_offset:
            pose_video = None
        else:
            pose_video = pose_video[video_frame_offset:]
    if pose_video_mask is not None:
        if pose_video_mask.shape[0] <= video_frame_offset:
            pose_video_mask = None
        else:
            pose_video_mask = pose_video_mask[video_frame_offset:]

    # Truncate pose+mask jointly to the shorter of the two, capped at length.
    ts = [v.shape[0] for v in (pose_video, pose_video_mask) if v is not None]
    if ts:
        T_kept = ((min(min(ts), length) - 1) // 4) * 4 + 1
        if pose_video is not None:
            pose_video = pose_video[:T_kept]
        if pose_video_mask is not None:
            pose_video_mask = pose_video_mask[:T_kept]

    if pose_video is not None:
        pose_video = comfy.utils.common_upscale(pose_video[:length].movedim(-1, 1), width // 2, height // 2, "area", "center").movedim(1, -1)
        pose_video_latent = vae.encode(pose_video[:, :, :, :3]) * pose_strength
        positive = node_helpers.conditioning_set_values_with_timestep_range(positive, {"pose_video_latent": pose_video_latent}, pose_start, pose_end)
        negative = node_helpers.conditioning_set_values_with_timestep_range(negative, {"pose_video_latent": pose_video_latent}, pose_start, pose_end)

    if pose_video_mask is not None:
        mask_video_hw = comfy.utils.common_upscale(pose_video_mask[:length].movedim(-1, 1), width // 2, height // 2, "area", "center").movedim(1, -1)
        driving_mask_28ch = _extract_mask_to_28ch(mask_video_hw)
        positive = node_helpers.conditioning_set_values(positive, {"driving_mask_28ch": driving_mask_28ch})
        negative = node_helpers.conditioning_set_values(negative, {"driving_mask_28ch": driving_mask_28ch})

    # The ref mask binds reference frames to identities, so it only applies when there's a reference image.
    if reference_image_mask is not None and reference_image is not None:
        ref_mask_hw = comfy.utils.common_upscale(reference_image_mask.movedim(-1, 1), width, height, "nearest-exact", "center").movedim(1, -1)
        n_masks = ref_mask_hw.shape[0]
        n_ref = reference_image.shape[0]

        add_masks = [_extract_mask_to_28ch(ref_mask_hw[min(i, n_masks - 1)][None]) for i in range(1, n_ref)]
        ref_mask_1f = _extract_mask_to_28ch(ref_mask_hw[:1])
        zeros = torch.zeros((1, latent.shape[2], 28, ref_mask_1f.shape[-2], ref_mask_1f.shape[-1]), device=ref_mask_1f.device, dtype=ref_mask_1f.dtype)
        ref_mask_28ch = torch.cat(add_masks + [ref_mask_1f, zeros], dim=1)
        positive = node_helpers.conditioning_set_values(positive, {"ref_mask_28ch": ref_mask_28ch})
        negative = node_helpers.conditioning_set_values(negative, {"ref_mask_28ch": ref_mask_28ch})

    if prev_trimmed is not None:
        pf = comfy.utils.common_upscale(prev_trimmed.movedim(-1, 1), width, height, "bicubic", "center").movedim(1, -1)
        prev_latent = vae.encode(pf[:, :, :, :3])
        prev_latent_frames  = min(prev_latent.shape[2], latent.shape[2])
        latent[:, :, :prev_latent_frames] = prev_latent[:, :, :prev_latent_frames].to(latent.dtype)
        noise_mask = torch.ones((1, 1, latent.shape[2], latent.shape[-2], latent.shape[-1]), device=latent.device, dtype=latent.dtype)
        noise_mask[:, :, :prev_latent_frames] = 0.0

    out_latent = {"samples": latent}
    if noise_mask is not None:
        out_latent["noise_mask"] = noise_mask
    return positive, negative, out_latent, video_frame_offset + length


# reForge's, not a copy: WanAnimateToVideo for one segment, its required scalars with their node defaults
def wan_animate_to_video(positive, negative, vae, width, height, length, batch_size, reference_image=None, face_video=None, pose_video=None, background_video=None, character_mask=None,
                         continue_motion_max_frames=5, video_frame_offset=0):
    return wan_animate_to_video_node(positive, negative, vae, width, height, length, batch_size, continue_motion_max_frames, video_frame_offset, reference_image=reference_image,
                                     face_video=face_video, pose_video=pose_video, background_video=background_video, character_mask=character_mask)


# reForge's, not a copy: WanAnimate2ToVideo for one segment, video_frame_offset with its node default and positive_pose
# left out, so the node uses the positive
def wan_animate2_to_video(positive, negative, vae, width, height, length, batch_size, reference_image=None, pose_video=None, video_frame_offset=0, pose_strength=1.0, pose_start_percent=0.0,
                          pose_end_percent=1.0, reference_image_strength=1.0):
    return wan_animate2_to_video_node(positive, negative, vae, width, height, length, batch_size, video_frame_offset, reference_image=reference_image, pose_video=pose_video,
                                      pose_strength=pose_strength, pose_start_percent=pose_start_percent, pose_end_percent=pose_end_percent, reference_image_strength=reference_image_strength)


# reForge's, not a copy: WanSCAILToVideo for one segment, its required scalars with their node defaults
def wan_scail_to_video(positive, negative, vae, width, height, length, batch_size, pose_video=None, reference_image=None, replacement_mode=False, pose_strength=1.0, pose_start=0.0, pose_end=1.0,
                       previous_frame_count=5, video_frame_offset=0):
    return wan_scail_to_video_node(positive, negative, vae, width, height, length, batch_size, pose_strength, pose_start, pose_end, video_frame_offset, previous_frame_count,
                                   replacement_mode=replacement_mode, reference_image=reference_image, pose_video=pose_video)
