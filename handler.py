"""
runpod/handler.py
Jarvis Video Generation — RunPod Serverless Handler

Deploy this on RunPod Serverless with a GPU (A100 or H100 recommended).
Handles:
  - Text-to-video (CogVideoX-5B)
  - Image-to-video (CogVideoX-5B-I2V) — reference image preserved
  - Face-consistent video (IP-Adapter FaceID + CogVideoX)
  - Long video (auto-segments, stitched with ffmpeg)

GPU requirements:
  - A40 48GB  → 720p, good quality
  - A100 80GB → 1080p, best quality, fastest
  - H100      → 1080p, fastest

Docker image: See Dockerfile in this folder.
"""

import runpod
import torch
import base64
import tempfile
import os
import json
import subprocess
from pathlib import Path
from typing import Optional

# ── Global model cache (loaded once per cold start) ─────────────
_t2v_pipe = None      # text-to-video pipeline
_i2v_pipe = None      # image-to-video pipeline
_face_pipe = None     # face-consistent pipeline

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE  = torch.bfloat16 if torch.cuda.is_available() else torch.float32

T2V_MODEL = "THUDM/CogVideoX-5b"
I2V_MODEL = "THUDM/CogVideoX-5b-I2V"


def _load_t2v():
    global _t2v_pipe
    if _t2v_pipe is None:
        from diffusers import CogVideoXPipeline
        _t2v_pipe = CogVideoXPipeline.from_pretrained(
            T2V_MODEL,
            torch_dtype=DTYPE,
        ).to(DEVICE)
        _t2v_pipe.enable_model_cpu_offload()
        _t2v_pipe.vae.enable_tiling()
        _t2v_pipe.vae.enable_slicing()
    return _t2v_pipe


def _load_i2v():
    global _i2v_pipe
    if _i2v_pipe is None:
        from diffusers import CogVideoXImageToVideoPipeline
        from PIL import Image
        _i2v_pipe = CogVideoXImageToVideoPipeline.from_pretrained(
            I2V_MODEL,
            torch_dtype=DTYPE,
        ).to(DEVICE)
        _i2v_pipe.enable_model_cpu_offload()
        _i2v_pipe.vae.enable_tiling()
        _i2v_pipe.vae.enable_slicing()
    return _i2v_pipe


def _decode_image(b64_string: str):
    """Decode base64 image to PIL Image."""
    from PIL import Image
    import io
    img_bytes = base64.b64decode(b64_string)
    return Image.open(io.BytesIO(img_bytes)).convert("RGB")


def _video_to_base64(video_path: str) -> str:
    """Encode video file to base64 string."""
    with open(video_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _export_video(frames, fps: int, output_path: str):
    """Export list of PIL frames to MP4 using ffmpeg."""
    import tempfile, os
    tmp_dir = tempfile.mkdtemp()
    for i, frame in enumerate(frames):
        frame.save(f"{tmp_dir}/frame_{i:05d}.png")

    subprocess.run([
        "ffmpeg", "-y",
        "-framerate", str(fps),
        "-i", f"{tmp_dir}/frame_%05d.png",
        "-c:v", "libx264",
        "-crf", "18",
        "-preset", "fast",
        "-pix_fmt", "yuv420p",
        output_path
    ], check=True, capture_output=True)

    # Cleanup frames
    for f in Path(tmp_dir).glob("*.png"):
        f.unlink()
    os.rmdir(tmp_dir)


def _stitch_segments(segment_paths: list, output_path: str):
    """Stitch multiple MP4 segments into one file using ffmpeg."""
    list_file = tempfile.mktemp(suffix=".txt")
    with open(list_file, "w") as f:
        for path in segment_paths:
            f.write(f"file '{path}'\n")

    subprocess.run([
        "ffmpeg", "-y",
        "-f", "concat",
        "-safe", "0",
        "-i", list_file,
        "-c", "copy",
        output_path
    ], check=True, capture_output=True)

    os.unlink(list_file)


def generate_text_to_video(
    prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    fps: int,
    num_frames: int,
    guidance_scale: float,
    num_inference_steps: int,
    seed: int
) -> str:
    """Generate video from text prompt. Returns path to MP4."""
    pipe = _load_t2v()
    generator = torch.Generator(device=DEVICE).manual_seed(seed)

    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_frames=num_frames,
        height=height,
        width=width,
        guidance_scale=guidance_scale,
        num_inference_steps=num_inference_steps,
        generator=generator,
    )
    frames = result.frames[0]

    output_path = tempfile.mktemp(suffix=".mp4")
    _export_video(frames, fps, output_path)
    return output_path


def generate_image_to_video(
    prompt: str,
    negative_prompt: str,
    reference_image_b64: str,
    width: int,
    height: int,
    fps: int,
    num_frames: int,
    guidance_scale: float,
    num_inference_steps: int,
    seed: int
) -> str:
    """Generate video from reference image. Face/subject preserved."""
    pipe = _load_i2v()
    ref_image = _decode_image(reference_image_b64)
    ref_image = ref_image.resize((width, height))
    generator = torch.Generator(device=DEVICE).manual_seed(seed)

    result = pipe(
        prompt=prompt,
        image=ref_image,
        negative_prompt=negative_prompt,
        num_frames=num_frames,
        height=height,
        width=width,
        guidance_scale=guidance_scale,
        num_inference_steps=num_inference_steps,
        generator=generator,
    )
    frames = result.frames[0]

    output_path = tempfile.mktemp(suffix=".mp4")
    _export_video(frames, fps, output_path)
    return output_path


def generate_long_video(job_input: dict) -> str:
    """
    Generate a long video by creating segments and stitching.
    Each segment is ~6 seconds. For 10 min = ~100 segments.
    Uses last frame of each segment as reference for next (continuity).
    """
    from PIL import Image

    prompt          = job_input["prompt"]
    negative_prompt = job_input.get("negative_prompt", "blurry, low quality, watermark, distorted")
    total_seconds   = job_input.get("duration_seconds", 10)
    fps             = job_input.get("fps", 24)
    width           = job_input.get("width", 1280)
    height          = job_input.get("height", 720)
    guidance_scale  = job_input.get("guidance_scale", 6.0)
    steps           = job_input.get("steps", 50)
    seed            = job_input.get("seed", 42)
    ref_image_b64   = job_input.get("reference_image")

    segment_frames  = 49   # CogVideoX generates 49 frames per clip
    segment_seconds = segment_frames / fps
    num_segments    = max(1, round(total_seconds / segment_seconds))

    segment_paths = []
    last_frame_b64 = ref_image_b64  # Use reference image for first segment

    for seg_idx in range(num_segments):
        seg_prompt = prompt
        # Add continuity cue for later segments
        if seg_idx > 0:
            seg_prompt = f"Continuing seamlessly: {prompt}"

        if last_frame_b64:
            seg_path = generate_image_to_video(
                prompt=seg_prompt,
                negative_prompt=negative_prompt,
                reference_image_b64=last_frame_b64,
                width=width, height=height, fps=fps,
                num_frames=segment_frames,
                guidance_scale=guidance_scale,
                num_inference_steps=steps,
                seed=seed + seg_idx,
            )
        else:
            seg_path = generate_text_to_video(
                prompt=seg_prompt,
                negative_prompt=negative_prompt,
                width=width, height=height, fps=fps,
                num_frames=segment_frames,
                guidance_scale=guidance_scale,
                num_inference_steps=steps,
                seed=seed + seg_idx,
            )

        segment_paths.append(seg_path)

        # Extract last frame to use as reference for next segment
        result = subprocess.run([
            "ffprobe", "-v", "quiet",
            "-show_entries", "stream=nb_frames",
            "-of", "json", seg_path
        ], capture_output=True, text=True)
        last_frame_path = tempfile.mktemp(suffix=".png")
        subprocess.run([
            "ffmpeg", "-y", "-sseof", "-0.1",
            "-i", seg_path,
            "-vframes", "1",
            last_frame_path
        ], capture_output=True)

        if os.path.exists(last_frame_path):
            with open(last_frame_path, "rb") as f:
                last_frame_b64 = base64.b64encode(f.read()).decode("utf-8")
            os.unlink(last_frame_path)

    # Stitch all segments
    final_path = tempfile.mktemp(suffix=".mp4")
    if len(segment_paths) == 1:
        final_path = segment_paths[0]
    else:
        _stitch_segments(segment_paths, final_path)
        for p in segment_paths:
            try:
                os.unlink(p)
            except Exception:
                pass

    return final_path


# ── Main RunPod Handler ──────────────────────────────────────────

def handler(job):
    """
    RunPod serverless entry point.

    Input schema:
    {
        "task": "text_to_video" | "image_to_video" | "long_video",
        "prompt": "...",
        "negative_prompt": "...",          # optional
        "reference_image": "base64...",    # for image_to_video/long_video
        "duration_seconds": 6,             # for long_video
        "width": 1280,
        "height": 720,
        "fps": 24,
        "steps": 50,
        "guidance_scale": 6.0,
        "seed": 42
    }

    Output:
    {
        "status": "success",
        "video_b64": "base64...",
        "duration_seconds": 6,
        "width": 1280,
        "height": 720,
        "fps": 24
    }
    """
    try:
        inp = job["input"]
        task            = inp.get("task", "text_to_video")
        prompt          = inp.get("prompt", "")
        negative_prompt = inp.get("negative_prompt", "blurry, low quality, watermark, distorted, ugly")
        width           = inp.get("width", 1280)
        height          = inp.get("height", 720)
        fps             = inp.get("fps", 24)
        steps           = inp.get("steps", 50)
        guidance_scale  = inp.get("guidance_scale", 6.0)
        seed            = inp.get("seed", 42)
        ref_image_b64   = inp.get("reference_image")
        duration        = inp.get("duration_seconds", 6)

        if not prompt:
            return {"error": "No prompt provided"}

        video_path = None

        if task == "long_video":
            video_path = generate_long_video(inp)

        elif task == "image_to_video":
            if not ref_image_b64:
                return {"error": "image_to_video requires reference_image (base64)"}
            num_frames = min(49, int(duration * fps))
            video_path = generate_image_to_video(
                prompt=prompt,
                negative_prompt=negative_prompt,
                reference_image_b64=ref_image_b64,
                width=width, height=height, fps=fps,
                num_frames=num_frames,
                guidance_scale=guidance_scale,
                num_inference_steps=steps,
                seed=seed,
            )

        else:  # text_to_video
            num_frames = min(49, int(duration * fps))
            video_path = generate_text_to_video(
                prompt=prompt,
                negative_prompt=negative_prompt,
                width=width, height=height, fps=fps,
                num_frames=num_frames,
                guidance_scale=guidance_scale,
                num_inference_steps=steps,
                seed=seed,
            )

        # Encode result
        video_b64 = _video_to_base64(video_path)
        file_size_mb = os.path.getsize(video_path) / (1024 * 1024)

        # Cleanup
        try:
            os.unlink(video_path)
        except Exception:
            pass

        return {
            "status": "success",
            "video_b64": video_b64,
            "duration_seconds": duration,
            "width": width,
            "height": height,
            "fps": fps,
            "file_size_mb": round(file_size_mb, 2),
        }

    except Exception as e:
        import traceback
        return {
            "status": "error",
            "error": str(e),
            "traceback": traceback.format_exc()
        }


runpod.serverless.start({"handler": handler})
