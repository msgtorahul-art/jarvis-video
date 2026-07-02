# Jarvis Video Generation — RunPod Serverless Container
# Base: RunPod's official PyTorch image with CUDA 12.1
FROM runpod/pytorch:2.3.0-py3.11-cuda12.1.0-devel-ubuntu22.04

WORKDIR /app

# System dependencies
RUN apt-get update && apt-get install -y \
    ffmpeg \
    git \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download models during build (bakes them into the image = faster cold starts)
# Comment these out to save image size and download at runtime instead
RUN python3 -c "\
from diffusers import CogVideoXPipeline, CogVideoXImageToVideoPipeline; \
import torch; \
print('Downloading CogVideoX-5B text-to-video model...'); \
CogVideoXPipeline.from_pretrained('THUDM/CogVideoX-5b', torch_dtype=torch.bfloat16); \
print('Downloading CogVideoX-5B-I2V image-to-video model...'); \
CogVideoXImageToVideoPipeline.from_pretrained('THUDM/CogVideoX-5b-I2V', torch_dtype=torch.bfloat16); \
print('Models downloaded successfully.') \
"

# Copy handler
COPY handler.py .

# RunPod serverless entry point
CMD ["python3", "-u", "handler.py"]
