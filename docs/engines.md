<!--
SPDX-FileCopyrightText: 2026 vikworks UG (haftungsbeschränkt)

SPDX-License-Identifier: Apache-2.0
-->

# Engines

giq executes models through declared engines — one binary per runtime. Out of
the box that is `llama-server` / `sd-server` as found on PATH; declaring an
absolute path pins the exact build, and a declared binary that is missing
fails loudly instead of resolving to whatever else is installed. Set one in
`config.yaml` or with `GIQ_LLAMA_BINARY` / `GIQ_SDCPP_BINARY`:

```yaml
engines:
  llama.cpp: /path/to/llama.cpp/build/bin/llama-server
  sd.cpp: /path/to/stable-diffusion.cpp/build/bin/sd-server
```

`GET /engines` reports the build each one identifies as. That matters more
than it sounds: a llama.cpp binary can outlive the source tree it was built
from, and nothing else in the system would notice.

Note that recent llama.cpp builds link shared libraries with an absolute
RUNPATH into the build directory — point the config at the build, don't copy
the binary out of it.

Besides the two servers, two interpreters are declared as engines, so every
model in the catalog names what executes it: `python` (giq's own venv — the
audio stack, Kokoro, both OCR models and depth) and `vllm` (`envs/vllm`, the
second LLM engine, [below](#vllm)); `GIQ_VLLM_PYTHON` points elsewhere.
The decide child (giq-imajev) runs on its own interpreter, `imajev`
(`envs/imajev`, torch + PEFT + imajev at a pinned commit;
`GIQ_IMAJEV_PYTHON` points elsewhere). The text2music child (giq-music) runs
on `acestep` (`envs/acestep`, ACE-Step 1.5 at a pinned commit with the torch
and transformers it pins; set up once with `cd envs/acestep && uv sync`;
`GIQ_ACESTEP_PYTHON` points elsewhere). The text2sfx child (giq-sfx) runs
on `moss-sfx` (`envs/mosssfx`, MOSS-SoundEffect v2 at a pinned commit with
the transformers, diffusers and numpy it pins; set up once with
`cd envs/mosssfx && uv sync`; `GIQ_MOSSSFX_PYTHON` points elsewhere).

## Engine names

Each engine has one name, used alike in recipe files (`engine:`),
`config.yaml` (`engines:`), the catalog (`/recipes`: `engine`) and the dashboard:

| Engine | Runs | Executed by (`runtime`) |
|--------|------|-------------------------|
| `llama.cpp` | LLMs | `llama-server` |
| `vllm` | LLMs from vendor checkpoints (NVFP4, FP8), many users at once | `envs/vllm` |
| `sd.cpp` | `flux_klein`, `zimage`, `qwen-image-edit-2511` | `sd-server` |
| `transformers` | Unlimited-OCR, GLM-OCR, depth | `python` |
| `imajev` | decide (typed photo+record decisions) | `envs/imajev` (giq-imajev) |
| `acestep` | `ace-step-1.5-turbo`, `ace-step-1.5-xl-sft`, `ace-step-1.5-xl-base` (text to music) | `envs/acestep` (giq-music) |
| `moss-sfx` | `moss-soundeffect-v2` (text to sound effects) | `envs/mosssfx` (giq-sfx) |
| `skintokens` | `skintokens` (a mesh to a rig) | `envs/skintokens` (giq-rig) |
| `faster-whisper`, `faster-whisper+pyannote`, `speechbrain`, `kokoro` | speech to text, the audio stack, voiceprints, text to speech | `python` |

The old spelling `sdcpp` is still accepted wherever an engine is named and
read as `sd.cpp`, with a deprecation warning.

A recipe's runtime is its `engine`. A recipe's VRAM figure is measured
under its engine; switching engine means measuring again.

## sd.cpp

An sd.cpp recipe's files are its `weights.parts`: `diffusion`,
`text_encoder` and `vae`, and optionally `llm_vision` (the vision tower of
a GGUF text encoder, its mmproj file, which the edit models read the
reference image with) and `lora` (a LoRA every render applies, such as a
Lightning distillation) and `lora_camera` (a camera-control LoRA only the
tasks that ask for it apply; all of a recipe's LoRAs share one folder). An
sd.cpp recipe may set:

| Parameter | Meaning |
|-----------|---------|
| `max_render_pixels` | The largest render a request may ask for, in pixels (at least 65536). Peak VRAM grows with the render's area, so it is measured with the recipe's VRAM figure. Unset = the configured `image_generation` area: requests may change the aspect, not grow. |
| `steps`, `cfg_scale` | Sampling steps (1-100) and CFG (1-20), where the configured `image_generation` defaults don't suit the model. |
| `flow_shift` | The flow models' timestep shift; unset = sd.cpp's default for the model. |
| `model_args` | sd-server's `--model-args`, one `key=value` each, e.g. `qwen_image_zero_cond_t=true`, which Qwen-Image-Edit-2511 needs. |
| `lora_strength` | How strongly `weights.parts.lora` applies (default 1.0). |
| `lora_camera_strength` | How strongly `weights.parts.lora_camera` applies to a task that asks for it with `loras: ["camera"]` (default 0.9). |

Renders larger than the configured size decode the VAE in tiles; renders at
it decode untiled, as measured. See [the API](api.md#text2image-text2image)
for how a request names its size.

## acestep

An acestep recipe's `weights.path` is ACE-Step's own checkpoint layout —
the `ACE-Step/Ace-Step1.5` repository as it is, holding the turbo DiT, the
1.7B planner, the text encoder and the VAE — and its parameters name the
folders in it the child loads. ACE-Step checks for that whole root before
it loads anything, so every acestep recipe has it. A DiT that ACE-Step
publishes as a repository of its own (the XL ones) is the recipe's
`weights.parts.dit`, and joins the root under its `dit` name:

| Parameter | Meaning |
|-----------|---------|
| `dit` | The DiT's folder name (default `acestep-v15-turbo`): in `weights.path`, or the name `weights.parts.dit` loads under. It picks the model code ACE-Step syncs. |
| `lm` | The planner LM's folder (default `acestep-5Hz-lm-1.7B`); `null` loads none, and every task renders as given. |
| `steps` | Diffusion steps: 8 for the turbo DiTs (ACE-Step caps them there), 50 for base and sft. |
| `guidance` | Classifier-free guidance, 1-20 (default 7): how strictly base and sft follow the prompt. The turbo DiTs are distilled without it and ignore it. |
| `tasks` | What the DiT does with a task's source audio: `cover` (default; every DiT), and `lego` and `complete`, the base models' alone. |

ACE-Step downloads any part it finds missing and rewrites the DiT folder's
model code on load. The child keeps it from doing either to the model store:
it loads from a scratch root of links over `weights.path`, with the DiT's
code copied there, checks every folder before ACE-Step does, and runs with
the Hugging Face hub offline.

## moss-sfx

A moss-sfx recipe's `weights.path` is MOSS-SoundEffect's diffusers-style
layout — the `OpenMOSS-Team/MOSS-SoundEffect-v2.0` repository as it is:
`model_index.json`, `transformer/`, `vae/`, `text_encoder/`, `tokenizer/`
and `scheduler/`. The child checks every file it reads before it loads
anything and runs with the Hugging Face hub offline. The parameters are a
task's defaults and how the DiT runs:

| Parameter | Meaning |
|-----------|---------|
| `steps` | Flow-matching steps a task gets unless it names its own, 1-200 (default 100, MOSS's own). |
| `guidance` | Classifier-free guidance a task gets unless it names its own, 1-20 (default 4): how strictly the sound follows the prompt. 1 turns it off and halves the DiT passes. |
| `shift` | The flow-match schedule's shift, MOSS's `sigma_shift` (default 5): higher spends more of the steps on the noisy end. |
| `compile` | `torch.compile` with CUDA graphs over the DiT, as upstream ships it (default `false`). |

MOSS always denoises a full 30 s latent and crops it to the length a task
asks for, so a sound costs the same whatever its length, and a batch's
tasks render one after another.

`compile` is off because the recipe loads on demand and is evicted: each
load would compile the DiT again, minutes on a cold cache, and the CUDA
graphs hold memory of their own. With `compile: true` the child compiles at
load, with a two-step warm-up render, so no task waits on it; the start may
then take up to 20 minutes, and its kernels are cached under
`$XDG_CACHE_HOME/torchinductor` (the giq cache directory, when there is one)
so the next load finds them. It pays where the recipe is kept warm and
renders many sounds. A compiled recipe's VRAM figure needs measuring with
`compile: true`.

## pixal3d

Pixal3D is a checkout rather than a package, and it stands on TRELLIS.2's
compiled extensions, so the engine takes two steps to set up:

```bash
cd envs/pixal3d && uv sync     # torch 2.10 (CUDA 12.8) and what installs from an index
giq prepare pixal3d            # the checkout and the extensions, at pinned commits
giq add pixal3d                # the weights: 46 GB with the multi-view set, plus encoder, camera and matting
```

`giq prepare pixal3d` clones Pixal3D and TRELLIS.2, installs MoGe, compiles CuMesh,
FlexGEMM, O-Voxel and NATTEN against the environment's torch, and caches
the NAF upsampler. It needs `git`, `nvcc` and a C++ compiler. NATTEN alone
takes half an hour and about 20 GB of RAM with the six compile jobs the
step uses; `NATTEN_N_WORKERS` sets another number. A CUDA toolkit older than the card is enough:
the build targets an older architecture with PTX, which the driver compiles
for the card at load time. Verified with Ubuntu 24.04's CUDA 12.0 and
gcc 12 for an RTX 5090; set `GIQ_PIXAL3D_CUDA_ARCH` (torch's architecture
list form, `12.0`) for a toolkit that knows the card. Each step is skipped
when its result is already there.

`uv sync` removes what the lock file does not name, which is everything
`giq prepare pixal3d` installed: after a change to the environment, sync
with `uv sync --inexact`, or run the prepare step again.

The first start after a build is slow. The extensions are compiled as PTX,
and the driver compiles each kernel for the card when it is first loaded:
on an RTX 5090 that start ran past five minutes, where a warm one takes 45
seconds. The engine's start budget is 15 minutes for that reason. The
driver caches what it compiled (`~/.nv/ComputeCache`, 1 GiB unless
`CUDA_CACHE_MAXSIZE` says otherwise; giq gives the child 4 GiB), so it
happens once.

Three parts of the upstream pipeline are replaced, each for its licence:

| Upstream | giq | Why |
|----------|-----|-----|
| nvdiffrast, in the GLB export's texture bake | giq's own UV rasteriser | NVIDIA's licence allows research and evaluation only. The bake needs no depth test, perspective or gradients; on real atlases the two agree on 99.99% of texels. |
| nvdiffrec, in the preview renderer | not installed | Same licence; giq renders no previews. |
| `briaai/RMBG-2.0`, the background remover | `ZhengPeng7/BiRefNet` (MIT) | RMBG-2.0 is non-commercial. Same architecture, its own weights. |

The encoder is DINOv3 ViT-L/16 under Meta's DINOv3 licence, which does not
exclude commercial use, forbids military and weapons use, and has to travel
with the weights. Meta's repository for it is gated behind a form; the
recipe takes the same weights from timm's ungated redistribution
(`weights.parts.encoder`), and the child renames the parameters to
transformers' as it loads. `python -m giq_3d_child.dinov3 <folder>` on the
engine's interpreter checks that the two implementations return the same
tokens.

| Parameter | Meaning |
|-----------|---------|
| `pipeline` | Which model generates: `pixal3d` (default) or `trellis2`, Microsoft's TRELLIS.2, the backbone Pixal3D is built on. Same environment, extensions and substitutions; its own checkout (`envs/pixal3d/TRELLIS.2`) and weights. `trellis2` takes one picture only. |
| `resolution` | The voxel grid the cascade ends at: `1024` (default) or `1536`. The recipe's `vram` figure belongs to one of them. |
| `low_vram` | Keep the flow models on the CPU and move each to the card for its stage (default `true`). |
| `views` | What a task brings: `single` (default), one picture, or `multi`, four views round the object. They are different checkpoints of the one repository, each 23 GB in RAM, so a recipe loads one set. |
| `segment` | Load the recipe's `weights.parts.segmenter` beside the generator, so a task may ask for `parts` (default `false`; `trellis2` only). The segmenter is SegviGen (MIT), TRELLIS.2's texture model fine-tuned to paint an asset one colour a part; it runs on TRELLIS.2's decoders from giq's own sampling loop. |

Measured on an RTX 5090, one image, the child's own peak:

| Resolution | Mode | Generation | Peak VRAM |
|---|---|---|---|
| 1024 | low-VRAM | 19-32 s | 15.9 GB |
| 1536 | low-VRAM | 72 s | 25.7 GB |
| 1024 | all on the card | 84 s | 31.4 GB |
| 1536 | all on the card | — | out of memory |
| 1024, four views | low-VRAM | 83 s with a game-ready export | 18.4 GB |
| 1024, `trellis2` | low-VRAM | 45-85 s | 6.9-13.2 GB, by the object |
| 1024, `trellis2` with `parts` | low-VRAM | 343 s for a chest in two parts, from a cold start | 25.2 GB |

Pixal3D and TRELLIS.2 answer one picture differently. Pixal3D lifts the
picture's pixels into 3D, so its mesh is posed as the picture was taken and
its surface stays close to it. TRELLIS.2 conditions on the picture without
tying the mesh to it: the object comes out upright and squared to the axes,
with the far sides filled in, and a surface that takes more liberties. Tried
side by side on one prop, a crate: TRELLIS.2 stood it upright with handles
on both ends, Pixal3D kept its stripes and wear.

Low-VRAM mode is the faster one on a 32 GB card as well as the smaller:
with everything resident the card is full. 1536 adds about 4% faces to the
generated mesh. Loading takes about 45 s; the export after generation takes
about 50 s at full detail and 70 s for a game-ready asset, mostly on the CPU
(`docs/api.md`, Image2Mesh).

### Shape, then paint

TRELLIS.2 makes an asset in two stages, the shape and then its texture,
and a `trellis2` recipe serves them apart as well as together. The default
`image2mesh` task runs both in one, the steps in the order upstream's own
`run` takes them; `texture: false` stops after the shape and returns the
geometry with its shape latent; `mesh2texture` paints a mesh the client
brings (`docs/api.md`, Mesh2Texture). The two share the recipe's one
instance, and a paint loads only TRELLIS.2's shape encoder (0.7 GB, from
the same weights' `texturing_pipeline.json`) beside the models the
generator already holds.

- **The shape latent.** A sparse set of voxels on a 64 grid (96 at 1536),
  32 values each: what the shape decoder turns into the surface and the
  texture model is conditioned on. It goes to the client as `shape_b64`
  (coordinates as u16, values as f32, zlib, with a header naming the recipe
  and shape decoder and a SHA-256 of the payload) rather than into a store
  on the server: giq keeps no payloads between jobs, and an on-demand
  instance is evicted whenever another recipe needs the card, which is what
  happens while a client checks and heals a shape between the two jobs.
  134 bytes a voxel before base64, a few MB for an object.
- **Painting on a given shape.** The texture latent is sampled on the
  latent, both are decoded together as in a whole job, and each texel of
  the client's mesh reads the decoded surface behind it: the colour there,
  and its normal as a tangent-space normal map, exactly as the game export
  bakes its cage. The mesh is taken to be in the frame the shape job
  returned it in, the generator's cube turned Y up.
- **Painting on the mesh itself.** TRELLIS.2's texturing pipeline: the mesh
  is centred on its bounding box, scaled so its longest side is just under
  1, turned Z up, voxelised on a 1024 grid and encoded into a shape latent;
  the texture is sampled on that, decoded, and read where each texel lies.
  There is no more detailed surface to bake from, so no normal map.
- **The vertices stay the client's.** Only a copy goes into the model's
  frame; the GLB is written from the vertices, faces and UVs as read. The
  texture goes through the mesh's own atlas, or one xatlas makes (as for
  the cage) when it has none, which splits the vertices on its seams and
  says which is which (`vertex_map`). Upstream's texturing pipeline would
  return the mesh in its own cube and unwrap with CuMesh; giq does neither.

Measured on an RTX 5090 for one A-pose character with a 4,000-face game
cage, the child's own peak and the job's time: a shape-only job 7.8 GiB at
full detail (80 s with the load) and 5.2 GiB for the cage (57 s); a paint
of the cage on its latent 6.7 GiB (40 s), the cage encoded afresh 5.3 GiB
(37 s); the whole job 7.4 GiB (102 s). Shape, then paint, takes about as
long as the whole job, and neither half needs more VRAM than the recipe's
figure. The whole job comes out as before the stages were split: the same
vertices, faces and UVs, and textures equal up to the GPU's float atomics
(a few levels on the normal map). A paint on the latent bakes the face's
detail into the normal map as the whole job does; a paint on the encoded
mesh has the colours but no normal map, and its surface reads smoother.

The paint takes the mesh's faces to be wound outward, all of them: each
texel looks inward along the surface's normal for what lies behind it. A
mesh with faces wound both ways (a vertex-clustered copy whose thin parts
folded over, say) paints in speckles, its inward-facing faces reading the
inside of the object.

`plugins/giq-3d/scripts/smoke_shape_paint.py` measures the stages against
the one-job path on one picture: a client of a running giq, for a window
in which that giq serves nobody else.

```bash
uv run python plugins/giq-3d/scripts/smoke_shape_paint.py \
    --url http://127.0.0.1:8085 --image character.png --out /tmp/shape-paint --faces 4000
```

It writes the GLBs, `summary.json` and `summary.md`: per step, the seconds,
the child's peak VRAM sampled from `nvidia-smi` every 100 ms (`--gpu`, the
card the recipe is bound to), faces, vertices, size, and whether each paint
gave back the vertices and faces it was sent.

## skintokens

SkinTokens gives a mesh a skeleton and skin weights: TokenRig, a
transformer of Qwen3-0.6B's shape, generates both as one token sequence,
the weights as tokens of a learned codebook. It is a checkout rather than a
package, set up in three steps:

```bash
cd envs/skintokens && uv sync   # torch 2.10 (CUDA 12.8), a prebuilt flash-attn, Blender's bpy 5.0
giq prepare skintokens          # the checkout at a pinned commit, and an import check
giq add skintokens              # the weights: 1.6 GB of checkpoints, and the transformer's config
```

Nothing is compiled: flash-attn comes as a wheel built for this torch and
CUDA, and bpy, Blender as a Python module, from PyPI. Both are built for
Python 3.11, which the environment is. The import check runs without a
card. `GIQ_SKINTOKENS_SOURCE` names a checkout elsewhere; the step leaves
one at another commit alone and says so.

SkinTokens' code and weights are MIT. Its repository also carries a copy of
Michelangelo's shape encoder (`src/model/michelangelo/`), whose upstream
licence is GPL-3.0, so giq neither includes nor passes on SkinTokens' code:
`giq prepare skintokens` fetches it onto the machine that runs it. The
model was trained on ArticulationXL 2.0 (rigged models curated from
Objaverse), VRoid Hub characters and models from The Models Resource, which
collects models extracted from commercial games; the MIT grant on the
weights says nothing about the terms of those assets. The checkpoints are
pickled training states, which run code as they load, so the recipe pins
the revision they come from. Only the config of Qwen3-0.6B (Apache-2.0) is
fetched (`weights.parts.llm`): TokenRig's checkpoint holds all of its
weights.

Three things run differently from upstream's command line:

| Upstream | giq | Why |
|----------|-----|-----|
| bpy in a server process of its own on a fixed port (59876, all interfaces), sent pickles over HTTP | bpy in the child, on its main thread, with no data-loader workers | Nothing listens. A pickle endpoint runs whatever is sent to it, and a fixed port lets only one rigger run on a machine. |
| The model in training mode: the shape encoder samples the mesh's points from an unseeded generator | Eval mode, without gradients | A task's `seed` picks the skeleton: the same seed on the same card gives the same bones, across restarts. The skin weights agree to within a few hundredths on most vertices, not to the bit, and another card's kernels can draw another skeleton for the same seed. |
| The skin tokenizer and the transformer's config at paths relative to the checkout | The recipe's `weights.path` and `weights.parts.llm` | The weights live in the model store, the code in its checkout. |

| Parameter | Meaning |
|-----------|---------|
| `checkpoint` | The TokenRig checkpoint, a path inside `weights.path` (default `experiments/articulation_xl_quantization_256_token_4/grpo_1400.ckpt`, the GRPO-refined one upstream recommends). The skin tokenizer it was trained with is named inside it, relative to the same root. |

Measured through the queue, the child's own peak is 4,248 MiB on an RTX
5090 and 3,770 MiB on an RTX 5060 Ti, over game characters of 3,000 to
4,000 vertices, a 15,000-vertex giraffe and a batch of three. Upstream
asks for a 14 GB card; a 16 GB card has room to spare. A rig takes 5-9 s
warm on the 5090 and 11-16 s on the 5060 Ti; a cold start, the model load
included, takes about 30 s on either. The rig itself is computed on the
card; reading the mesh and writing the skinned one is Blender's, on the
CPU.

## Chat templates

Both LLM engines render a conversation with the checkpoint's own chat
template: llama-server runs `--jinja` over the GGUF's embedded template,
vllm uses the checkpoint's `chat_template.jinja`. A recipe can replace it
with `params.chat_template_file`, a Jinja file resolved like `weights.path`
(relative to `GIQ_MODELS_DIR`, `~` or absolute as written). llama.cpp gets
it as `--chat-template-file`, vllm as `--chat-template`:

```yaml
# a recipe file in GIQ_RECIPES_DIR
params:
  chat_template_file: templates/qwen-fixed.jinja
```

giq ships no template and neither fetches nor lists the file: it is the
operator's, like a recipe file, and is not part of the weights inventory.
Pin its content as you would a weights revision — keep its checksum next to
the recipe — since the template controls the whole prompt.

**Why it exists.** The stock Qwen 3.8 template (as shipped in the NVFP4
checkpoint) hurts agentic callers in two ways. It defaults the reasoning
effort to `xhigh` unless the caller passes `reasoning_effort`, which adds
about 42 prompt tokens to every plain turn and lets long thoughts eat the
generation budget before the answer starts. And an assistant turn whose
`tool_calls[].function.arguments` is a JSON string — the OpenAI wire
shape — fails the template's `| items`: rendered offline it raises
`TypeError`; through vllm the arguments become an empty object, so the
model calls the tool again instead of reading its result.
[froggeric/Qwen-Fixed-Chat-Templates](https://huggingface.co/froggeric/Qwen-Fixed-Chat-Templates)
(Apache-2.0) is a drop-in file for Qwen 3.5, 3.6 and 3.8 that fixes both:
`medium` effort by default with no injected tokens, and arguments accepted
as a mapping or a JSON string.

Checked with v22.5 of that file, through giq's own path (orchestrator,
runner, llama-server) on a Qwen3.8 GGUF:

| Request | Result |
|---|---|
| capital of France, default effort | `Paris`, `stop`, 24 prompt tokens |
| `2+2` with `enable_thinking: false` | `4`, `stop`, no reasoning |
| one `get_weather` tool call | the right call, `finish_reason: tool_calls` |
| history with JSON-string arguments and the tool's result | answers from the result (the stock template calls the tool again) |

A file containing only `raise_exception(...)` fails the start, so the file
on disk is the one rendered. On the NVFP4 checkpoint through vllm, a plain
turn's prompt drops from 66 to 24 tokens and the JSON-string history is
answered the same way.

**Opt-in, per recipe.** The built-in recipes' VRAM figures, reasoning
budgets and sampler settings were measured against the stock templates; a
recipe that switches template measures them again. There is no per-request
template either: vllm accepts one only with `--trust-request-chat-template`,
and a template is deployment configuration, versioned with the recipe, not
a client field. The fixed file's inline tags (`<|think_off|>` and the like)
let user content steer reasoning, which suits one operator and is a policy
question for a service shared by many users.

## vllm

A second LLM engine next to llama.cpp, for two things llama-server does not
do: vendor checkpoints that run natively only on vllm (NVIDIA's ModelOpt
NVFP4 and FP8), and many users at once — vllm's paged KV cache and
continuous batching serve up to `max_num_seqs` requests from one shared pool
where llama-server hands out fixed slots. A recipe does not have to be kept
warm for that: an instance loaded on demand takes the same number at once
for as long as it is up. Measured on an RTX 5090 with
NVIDIA's NVFP4 checkpoint of Qwen3.8-27B, 256 generated tokens per request:

| Parallel requests | vllm, fp8 KV | llama.cpp Q6_K through giq (one slot) |
|---|---|---|
| 1 | 72 tok/s, first token 0.1 s | 56 tok/s |
| 4 | 242 tok/s in total | 56 tok/s in total, first token 9.5 s (median) |
| 16 | 937 tok/s in total, first token 0.2 s | 56 tok/s in total, first token 37 s (median) |

On batch extraction — a ~3.1k-token document in, ~490 tokens of
schema-constrained JSON out, thinking off — the work is mostly reading, and
the card saturates early. Same card, same checkpoint:

| `qwen3.8-27b-nvfp4` | Documents/min | Input tok/s | Output tok/s | Slowest 5% |
|---|---|---|---|---|
| 16 parallel, no speculation | 71 | 3,640 | 580 | 27 s |
| 64 parallel, no speculation | 65–71 | 3,350–3,670 | 530–580 | ~140 s |
| 16 parallel, MTP 1 draft token | 47 | 2,400 | 380 | 112 s |
| 16 parallel, MTP 2 draft tokens | 66 | 3,400 | 540 | 70 s |

More than 16 parallel only lengthens the queue, and a larger
`max_num_batched_tokens` bought nothing (at 16k it ran out of memory under
load). One request at a time is a different matter — speculation is nearly
free there, and JSON drafts well:

| Single request, tok/s | none | MTP 1 | MTP 2 | MTP 3 |
|---|---|---|---|---|
| vllm, NVFP4 | 69 | 108 | 138 | 162 |
| llama.cpp, Q6_K (`--spec-type draft-mtp`) | 52 | 72 | 82 | 89 |

The two files are the same size (20.4 GiB), so a single request reads the
same bytes per token on both; the gap is the engine. Hence two recipes over
one checkpoint: `qwen3.8-27b-nvfp4` for batch, `qwen3.8-27b-nvfp4-chat`
(MTP, 3 draft tokens) for the fastest single answer.

The power limit matters to batch only: 72 documents a minute at 575 W
(481 W drawn), 67 at 400 W (396 W) — 13% more documents per kWh for 7%
fewer per minute. A single request drew ~410 W and ran at 162 tok/s at
every limit from 400 to 575 W.

What it costs: a start of minutes rather than seconds (192 s the first time,
64 s of it CUDA graph capture; 82 s once its compile cache is warm), and
memory claimed up front. A vllm recipe is meant to be pinned resident, not
loaded on some user's first request; the built-ins are not resident by
default so that pinning is the operator's decision.

### The interpreter: `envs/vllm`

vllm pins its own torch, transformers and fastapi ranges, so it has its own
uv project. giq's venv runs the same torch line (2.13 on CUDA 13). It is not
part of `make sync` —
several GB of wheels most installs do not need:

```bash
cd envs/vllm && uv sync     # or: deploy/install-debian.sh --with-vllm
```

`GIQ_VLLM_PYTHON` points at a different interpreter; `vllm serve` is the
console script next to it. The CUDA compiler parts in that env — `nvcc`,
`crt`, `nvvm` (cicc) and `nvjitlink` — are held on 13.0, the minor version of
torch's CUDA runtime headers: FlashInfer compiles kernels on first use with
that nvcc against those headers, libcudacxx refuses a compiler newer than
its headers, and a newer cicc emits PTX the pinned ptxas rejects. The system
toolkit plays no part — giq points `CUDA_HOME` at the env's `nvidia/cu13`.

### Prepare once: `giq prepare vllm`

FlashInfer's NVFP4 and FP8 GEMM modules, and the fused MoE module NVFP4
mixture-of-experts checkpoints run on (97 CUTLASS files), take minutes to
build and more than 20 GB of RAM, and vllm would build them inside the first
start — next to a model already loaded, whose host-side tables (Qwen4's
20 GB n-gram embedding) leave the compile no room. Build them ahead of time,
once per machine and vllm version:

```bash
giq prepare vllm             # every card, once per distinct compute capability
giq prepare vllm --gpu 0     # one card
```

It runs in a transient systemd scope capped at `--memory-max` (default 40G,
no swap) with two compile jobs — one `cicc` per job peaks near 10 GB, so the
cap is sized at ~15 GB per job. The build goes through ninja every time, so
what is current is left alone and an interrupted build resumes where it
stopped. Kernels are tied to the env they were built from — the build files
carry its absolute paths — so a second checkout, or a moved one, builds
again.

The GEMMs are the big part, not all of it: a first start still compiles
FlashInfer's attention and sampling modules for the model's shapes, runs
torch.compile and captures CUDA graphs — tens of minutes from an empty
cache (vllm 0.30 on an RTX 5090: 819 s in its warm-up run alone), longer
than a start may take. `--recipe` does one full start of an
instance with an hour to spare and stops it again, so every later start
finds the caches warm (82 s on an RTX 5090). It uses the card while it runs;
pause giq first if it is serving:

```bash
giq prepare vllm --gpu 0 --recipe qwen3.8-27b-nvfp4 --recipe qwen3.8-27b-nvfp4-chat
```

Compute capability 12.0 (RTX 50,
RTX PRO 6000 Blackwell) builds the `12.0f` family target; 10.x (B200, B300)
the `sm_100` modules. The kernels land in `$GIQ_HOME/cache/.cache/flashinfer`
(without a cache dir, `~/.cache/flashinfer`), where the server finds them.

### How giq runs it

Per instance, giq spawns `vllm serve <weights> --served-model-name <name>` on
a loopback port (8088, +10 per card index; a second vllm on the same card
takes a free port of that card's block, 8086-8095 on the first) with the
card's `CUDA_VISIBLE_DEVICES`, and proxies it like llama-server. The process
runs:

- **under a RAM ceiling** — `systemd-run --user --scope -p MemoryMax=<memory_max>
  -p MemorySwapMax=0`, so if anything balloons (a kernel compile the prepare
  step missed) the OOM killer can only take the engine. A process without a
  user systemd — giq as a system service — runs without a scope of its own
  and says so in the log; there the unit's own `MemoryMax` is the ceiling.
  (`RLIMIT_AS` is no substitute: a CUDA process maps far more address space
  than it touches.)
- **offline and quiet** — `HF_HUB_OFFLINE=1`, and vllm's usage statistics off.
- **with its caches under `$GIQ_HOME/cache`** — FlashInfer, vllm's compile
  cache and config, Triton.
- **with its output in `<state>/logs/vllm-<name>.log`**; a start that fails
  reports the log's last lines.

Ready means `/health` answers and `/v1/models` lists the name, within
`ready_timeout` (600 s). Stop sends SIGTERM to the process group, SIGKILL
after 30 s, then stops the scope, so the engine core that holds the card goes
with the API server. A giq that died without stopping it leaves the scope
behind; the next start (and giq's startup sweep) stops `giq-vllm-<port>.scope`.

vllm names the thinking channel `reasoning`; giq relays it as
`reasoning_content`, the name its llama.cpp path and API use. giq's loop
guard needs llama-server's control endpoint and does nothing on vllm.

### Parameters

| Parameter | Meaning |
|---|---|
| `kv_cache_memory` | KV cache size, e.g. `6G` (binary units) or bytes. **The preferred budget** |
| `gpu_memory_utilization` | The alternative: a fraction of the card for weights + activations + KV. Exactly one of the two is required |
| `max_model_len` | Context per request. Required — the native window may not fit the pool |
| `max_num_seqs` | Requests scheduled at once; giq dispatches exactly this many (the lane width is derived from it) |
| `max_num_batched_tokens` | Tokens per scheduler step; larger admits a long prefill sooner |
| `kv_cache_dtype` | `auto`, `fp8`, `fp8_e4m3`, `fp8_e5m2` |
| `speculative` | `{method: mtp, tokens: N}` — drafts with the checkpoint's own MTP head; refused for weights without one |
| `enforce_eager` | Skip CUDA graphs: faster start, slower decoding |
| `reasoning_parser`, `tool_call_parser` | vllm's parser names (`qwen3`, `qwen3_coder`, `qwen4`); a tool parser turns on automatic tool choice |
| `trust_remote_code` | Let vllm import the checkpoint's own Python files (Qwen4's tokenizer renders its chat protocol in Python). The code runs in the engine process: pin `weights.revision` with it. Default off |
| `indexer_kv_dtype` | `fp8` stores the sparse-attention indexer's keys (Qwen4) at half the size; unset keeps vllm's bf16 |
| `chat_template_file` | Jinja file under `GIQ_MODELS_DIR` replacing the checkpoint's own template; unset = the checkpoint's own ([Chat templates](#chat-templates)) |
| `structured_outputs` | Constrained decoding for `json_schema` requests: `{backend: xgrammar\|guidance\|auto, disable_any_whitespace: bool}`. Defaults to `{xgrammar, true}` — vllm's own default (`auto`, free whitespace) lets a large schema diverge into an unbounded whitespace run that never closes the object |
| `memory_max` | RAM ceiling of the engine process (default `40G`; `null` = none) |
| `ready_timeout` | Seconds a start may take (default 600) |

A multimodal checkpoint whose recipe does not list the `vision`
capability is started with `--language-model-only`.

**Why a KV size rather than a fraction.** `gpu_memory_utilization: 0.93` is
29 GB on a 32 GB card and 89 GB on a 96 GB one: on a big card shared with
other models it takes everything. A KV budget means the same on any card,
and giq's VRAM figure for the recipe is then the sum of three measured
parts — `vram.weights_gb` (vllm logs "Model loading took …") +
`kv_cache_memory` + `vram.overhead_gb` (CUDA context, activations, graphs,
the vision encoder's profile) — which the recipe file may state instead of
`vram.gb`. vllm still refuses to start unless free memory covers
`gpu_memory_utilization × card` (0.9 by default) even with a byte budget, so
giq passes the recipe's own figure over the card's size, and the check
means what it should.

### Profiles

A recipe names a profile and overrides single values under `params`;
the profile never sets the budget.

| Profile | Speculation | `max_num_seqs` | `max_num_batched_tokens` | KV |
|---|---|---|---|---|
| `interactive` | MTP, 2 draft tokens | 4 | 8192 | fp8 |
| `throughput` | none | 32 | vllm's default | fp8 |

The split is measured, not a preference. On the RTX 5090 with the NVFP4
Qwen3.8-27B, MTP with three draft tokens took one request from 72 to
117 tok/s, but the total at 16 parallel requests from 937 down to 750,
accepting 0.66, 0.37 and 0.17 drafts by position — the third is mostly
wasted, so `interactive` drafts two. MTP also lengthened the first token
under load through vllm's default scheduling budget, hence 8192. 16 parallel
requests was the measured point for `throughput`; 32 is only a ceiling over
the paged pool, so it suits a large card without costing a small one memory.

### The built-in recipes

`qwen3.8-27b-nvfp4` (throughput) and `qwen3.8-27b-nvfp4-chat`
(interactive) serve `nvidia/Qwen3.8-27B-NVFP4` from
`$GIQ_MODELS_DIR/nvidia-Qwen3.8-27B-NVFP4`. Their KV budgets keep them
loadable on a 32 GB card through giq's gate; on a larger card, replace the
file in your recipes directory with a larger `kv_cache_memory` (the VRAM
figure follows) — see [configuration.md](configuration.md#recipes):

```yaml
# ~/.config/giq/recipes/qwen3.8-27b-nvfp4.yaml — on a 96 GB card
name: qwen3.8-27b-nvfp4
modalities: [llm]
engine: vllm
weights:
  path: nvidia-Qwen3.8-27B-NVFP4
  format: modelopt
capabilities: [chat, vision]
profile: throughput
params:
  kv_cache_memory: 24G       # ~720k fp8 tokens
  max_model_len: 131072
  max_num_seqs: 64
  reasoning_parser: qwen3
  tool_call_parser: qwen3_coder
vram:
  weights_gb: 19.92          # measured, as in the built-in
  overhead_gb: 3.5           # measured, as in the built-in
  measured: false            # the sum was not observed at this budget
max_batch: 32
```

`qwen4-35b-a3b-nvfp4` serves RadixArk's NVFP4 Qwen4-35B-A3B
(`RadixArk/Qwen4-35B-A3B-NVFP4`, revision pinned) to several callers at
once: text only, a 128k window, MTP drafting two tokens. Its checkpoint
renders the chat protocol with its own Python tokenizer, so the recipe sets
`trust_remote_code`. It needs a vllm with Qwen4's renderer and parsers,
which no release carries yet while `envs/vllm` pins 0.30: build an env with
a vllm nightly and point `GIQ_VLLM_PYTHON` (or `engines: vllm:` in
`config.yaml`) at its interpreter, then run `giq prepare vllm` there — the fused MoE kernel it
builds is the one this checkpoint runs on. For one caller, vision and a
256k window, the llama.cpp recipe `qwen4-35b-a3b` serves the same model.
