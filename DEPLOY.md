# Deploy Jarvis Video Handler to RunPod

One-time setup to get 720p, 24fps, 10-minute, face-consistent video in Jarvis.

---

## Cost estimate
- A40 48GB: ~$0.76/hr → a 6-second video takes ~2-3 min = ~$0.04
- A100 80GB: ~$1.99/hr → a 6-second video takes ~1 min = ~$0.03
- You only pay while the GPU is actively working (serverless = no idle cost)

---

## Step 1 — Create RunPod account
1. Go to [runpod.io](https://runpod.io)
2. Sign up (free)
3. Add credits ($10 minimum)

---

## Step 2 — Get your API key
1. runpod.io → Account (top right) → API Keys
2. Click "+ API Key" → copy it
3. In Jarvis: type `set runpod key rp_xxxxxx`

---

## Step 3 — Deploy the container

### Option A: Use Docker Hub (easiest)
You can build and push the image yourself:

```bash
cd ~/Jarvis/runpod
docker build -t your-dockerhub-name/jarvis-video:latest .
docker push your-dockerhub-name/jarvis-video:latest
```

Then on RunPod: use `your-dockerhub-name/jarvis-video:latest` as the container image.

### Option B: Use RunPod's template (fastest, no Docker needed)
1. Go to runpod.io → Serverless → + New Endpoint
2. Container Image: `runpod/pytorch:2.3.0-py3.11-cuda12.1.0-devel-ubuntu22.04`
3. Container Start Command:
   ```
   pip install runpod diffusers transformers accelerate torch Pillow scipy && python handler.py
   ```
   (slower cold start but works immediately)
4. Upload handler.py via the "Container Disk" or paste the contents as a startup script

**Note**: Option A with pre-baked models gives much faster cold starts (~30s vs ~10min).

---

## Step 4 — Configure the endpoint

On RunPod Serverless endpoint settings:
- **GPU**: A40 48GB (recommended) or A100 80GB (fastest)
- **Min Workers**: 0 (serverless — only charges when used)
- **Max Workers**: 1 (increase if you want parallel jobs)
- **Idle Timeout**: 5 seconds (shuts down GPU when not in use)
- **Container Disk**: 50GB (for model storage)

---

## Step 5 — Get your endpoint ID
1. After creating, click on your endpoint
2. Copy the ID from the URL: `https://www.runpod.io/console/serverless/[ENDPOINT_ID]`
3. In Jarvis: type `set runpod endpoint [ENDPOINT_ID]`

---

## Step 6 — Test it
In Jarvis, type:
```
create a video of a sunset over the ocean, 6 seconds
```

Or with a reference image attached:
```
make a video of me walking on the beach [attach your photo]
```

---

## Troubleshooting

**"Job FAILED: CUDA out of memory"**
→ Switch to a larger GPU (A100 80GB) or reduce resolution (use 720×480)

**"Job timed out"**
→ The model is downloading for the first time. Try again — it will be cached.

**"No endpoint ID"**
→ Type `runpod status` in Jarvis to check configuration.

**Cold start is slow (first job)**
→ Normal for Option B. Option A (pre-baked Docker image) fixes this.

---

## Commands in Jarvis
- `set runpod key [key]` — save your API key
- `set runpod endpoint [id]` — save your endpoint ID
- `runpod status` — check current configuration
- `create video [prompt]` — generate a 6-second video
- `create long video [prompt]` — generate up to 10-minute video
- `video status` — see current video generation capabilities
