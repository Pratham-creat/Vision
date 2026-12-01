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
