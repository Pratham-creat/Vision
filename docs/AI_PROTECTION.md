# AI face-privacy protection

Vision's `adversarial` mode is a built-in, local research baseline. It detects the largest face in an uploaded image, then optimizes small bounded RGB changes against two independently trained FaceNet identity encoders (VGGFace2 and CASIA-Webface). The protected face crop is restored into the original image; pixels outside that crop remain unchanged.

## Install

From the repository root, activate the project's virtual environment and install the optional models:

```powershell
python -m pip install -r backend/requirements-protection.txt
```

The first protection run downloads pretrained weights and may require an internet connection. The models run on CPU by default. This can take time, especially on an 8 GB laptop.

## Use

Start the backend and frontend as described in the main README. Upload a clear, front-facing image with one visible face, select **AI privacy protection (FaceNet)**, and run the protection. The default is a 4/255 maximum per-channel pixel budget, 40 optimization iterations, and four expectation-over-transformations samples. The original image is retained.

The endpoint is `POST /api/v1/protection/optimize`. It returns the protected image, difference map, PSNR, SSIM, CIEDE2000, maximum channel delta, and before/after surrogate identity objective.

## Scope and limitations

- The built-in objective targets identity embeddings from two FaceNet models. It is relevant to identity extraction and may transfer to some identity-conditioned face manipulation pipelines.
- It does **not** include a differentiable face-morphing or face-swap generator. It therefore does not establish protection against those systems. Morphing and swapping resistance must be measured against separate, held-out tools.
- Only the largest detected face is protected. Other faces and the rest of the image remain unchanged.
- Detection can fail on profiles, occlusion, very small faces, unusual lighting, or multiple overlapping faces.
- Recompression, resizing, cropping, screenshots, denoising, and adaptive preprocessing may weaken or remove the perturbation.
- No static image modification can guarantee failure across all AI systems. A lower FaceNet similarity score is not proof of universal protection.

## Evaluation

Use images with permission. Compare original and protected images using the same recognition, morphing, and face-swap systems and settings. Record identity verification rates, morph/swap success rates, face-detection/alignment failures, and image-quality metrics. Include held-out systems and JPEG/resize/crop robustness tests. Do not claim protection unless the measured attack success rate falls while human-visible quality remains acceptable.


## Black-box evaluation with ChatGPT and Gemini

The consumer ChatGPT and Gemini interfaces do not expose the image-generation gradients or model weights needed for direct end-to-end adversarial optimization. Vision therefore treats them as black-box evaluation targets.

For each trial:
1. Upload an original image to Vision and generate its protected PNG.
2. In ChatGPT, submit the protected PNG with the same editing prompt used for the control trial. Save the generated result.
3. Repeat with Gemini using the same prompt and settings.
4. Record the output in Vision using `POST /api/v1/evaluation/external` as multipart form data:
   - `image_id`: the Vision upload ID
   - `provider`: `chatgpt` or `gemini`
   - `outcome`: `distorted`, `successful_morph`, `unchanged`, or `uncertain`
   - `notes`: optional prompt/settings and observations
   - `file`: generated image file

The endpoint stores the generated image under the local storage directory and appends a JSONL trial record. It also reports Laplacian variance as a simple sharpness statistic. Sharpness is not a reliable standalone measure of morph success; use human review and consistent paired control trials.

Run paired controls using both original and protected inputs, identical prompts, identical output settings, and multiple trials. Record the tool/model version and date. Do not compare unrelated prompts or different generation settings. This harness records observations; it does not automatically establish that ChatGPT or Gemini was blocked.


## PhotoGuard-style modes (Stable Diffusion inpainting)

`POST /api/v1/protection/photoguard` implements the two attacks from Salman et al., 2023, "Raising the Cost of Malicious AI-Powered Image Editing", as an independent implementation (not copied from MIT's code):

- **`encoder`** - PGD (l_inf) that moves the image's VAE latent toward the latent of a neutral target (mid-gray by default). Cheaper; a GPU is still advisable.
- **`diffusion`** - PGD through a short differentiable inpainting run (DDIM, `VISION_PHOTOGUARD_DENOISE_STEPS`, default 4, UNet gradient checkpointing), pushing the *edited output* toward the target. Stronger in the paper, but needs far more VRAM and time. A random box mask is drawn each step because the attacker's mask is unknown.

Both perturb the **whole image** at a working resolution (long side `max_side`, default 512, multiples of 8) and upsample the perturbation to the original size, clamped to the per-channel `budget` (in 8-bit levels, default 12). Install with `pip install -r backend/requirements-photoguard.txt`. The checkpoint id is `VISION_PHOTOGUARD_MODEL_ID` (default `stable-diffusion-v1-5/stable-diffusion-inpainting`); Hub repositories move, so confirm it resolves.

### What is and is not verified

- Verified by the test suite, using tiny stand-in networks: the budget bound, loss reduction, deterministic seeding, resolution round-trip, and the API route.
- **Not verified:** any effect on real Stable Diffusion, or parity with MIT's published results. That requires running the attack with the real checkpoint on a GPU and comparing edits of original versus protected images with the same prompts, masks and seeds. Hyperparameters here (budget, steps, target, mask sampling, no classifier-free guidance in the attack chain) are reasonable choices, not MIT's exact settings.
- Like all such perturbations, the protection can be weakened by JPEG recompression, resizing, cropping, screenshots, or purification, and does not transfer reliably to other editing models or newer versions.


### Running on a CPU-only laptop (for example 8 GB RAM, integrated Intel graphics)

Use `mode: "encoder"`. It loads only the Stable Diffusion VAE (about 0.3 GB download) and runs on CPU. When `iterations` and `max_side` are omitted, CPU runs default to 100 iterations at 256 px; GPU runs default to 200 at 512 px.

Measured on a 2-thread cloud CPU with a random-weight VAE of Stable Diffusion's architecture (one forward plus backward pass; your laptop's timing will differ):

| `max_side` | seconds per iteration | peak RAM |
|---|---|---|
| 256 | about 2.2 | about 2.0 GB |
| 384 | about 5.0 | about 3.2 GB |
| 512 | about 10 | about 4.5 GB |

So the default (256 px, 100 iterations) is roughly 4 minutes on that CPU. 512 px is not recommended on 8 GB machines. A smaller working size gives a weaker perturbation than the paper's 512 px setting, so use a GPU when you need the strongest protection.

The `diffusion` mode is refused when no CUDA GPU is found, before any large model is loaded. Set `VISION_PHOTOGUARD_ALLOW_CPU_DIFFUSION=true` to override at your own risk (it needs the full ~4 GB model plus gradients, and will be extremely slow).

Windows PowerShell, from the repository root, in the Python 3.12 environment from the main README:

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install diffusers transformers accelerate
```
