# FooocusR

A Stable Diffusion image generation server written in Rust, inspired by
[Fooocus](https://github.com/lllyasviel/Fooocus) and built on
[candle](https://github.com/huggingface/candle).

It exposes an OpenAI-compatible HTTP API, an asynchronous job API and a small web UI.

**Status:** pre-release. Builds are published as GitHub pre-releases on every push to `main`.
The CUDA builds compile in CI but have not yet been validated on real GPUs.

## Features

- Stable Diffusion **1.5**, **2.1**, **SDXL 1.0** and **SDXL Turbo** (`.safetensors` weights)
- Samplers: **DPM++ 2M Karras** (default), **Euler ancestral**, **DDIM**
- Negative prompts, reproducible seeds, custom sizes, up to 4 images per request
- ~30 built-in styles plus user-defined styles; optional prompt expansion
- Job queue with progress reporting and cancellation
- API keys, rate limiting, CORS configuration, request size limits
- Generated images saved to disk with their parameters embedded in the PNG
- `/health` and `/ready` endpoints, Prometheus `/metrics`, structured logging, graceful shutdown
- CPU, CUDA 12 and CUDA 13 builds for Windows

## Download

Get a zip from the [releases page](https://github.com/FrApp42/FooocusR/releases):

| Zip | For |
|---|---|
| `fooocusr-windows-x64.zip` | CPU only (slow: minutes per image) |
| `fooocusr-windows-x64-cuda12.zip` | NVIDIA GPU, driver supporting CUDA 12.4+ |
| `fooocusr-windows-x64-cuda13.zip` | NVIDIA GPU, driver supporting CUDA 13.5+ |

The CUDA zips bundle the CUDA runtime DLLs (keep them next to `fooocusr.exe`); only an
NVIDIA driver is required. CUDA builds target **Turing (RTX 20xx, Quadro RTX, T4) or newer** GPUs.

To update an existing install, `*-update.zip` is much smaller: it holds `fooocusr.exe` and its
files plus only the DLLs that changed since the previous pre-release. Unzip it over the previous
install (overwrite). If you skipped a release, use the full zip. `*.files.txt` lists every file of
the full zip with its SHA-256.

## Model weights

**Automatic download:** start with `--download-models`, or set `"auto_download_models": true` in
`config.json`, and FooocusR downloads the missing files into `models_dir` (f16, diffusers format):
Juggernaut XL v9 + the fp16-fix VAE for `xl` (and for `auto` when the folder is empty), SDXL Turbo for
`xl_turbo`, SD 1.5 for `v1.5`. About 7 GB for SDXL. An interrupted download resumes where it stopped.
The proxy (`HTTPS_PROXY`) and the system certificate store are used; set `HF_TOKEN` for gated models.

**Recommended: Juggernaut XL** (SDXL fine-tune, the default model of Fooocus). Download every
`fooocusr-models-juggernaut-xl-part*.zip` from the
[models-juggernaut-xl release](https://github.com/FrApp42/FooocusR/releases/tag/models-juggernaut-xl), unzip them
all in the same folder (they make `models-xl/`) and start with `--models-dir models-xl`. SDXL is detected
automatically and the Fooocus defaults are used: 1152×896, 30 steps, CFG 4, DPM++ 2M SDE Karras. It needs a GPU
with 8 GB of memory (the text encoders run on the CPU, ~4 GB of RAM). Stable Diffusion 1.5 weights are also
available ([models-sd15](https://github.com/FrApp42/FooocusR/releases/tag/models-sd15)): much lighter, but far
less accurate (hands, anatomy, composition).

`.github/scripts/convert_sdxl_checkpoint.py` converts any other single-file SDXL checkpoint the same way.

Weights are not included in the program. Point `--models-dir` (or `models_dir` in `config.json`) to a
folder with this layout, using the Hugging Face *diffusers* file format:

```
models/
├── unet.safetensors          # unet/diffusion_pytorch_model(.fp16).safetensors
│                             #   (or unet-00001.safetensors, unet-00002.safetensors, ... shards)
├── vae.safetensors           # vae/diffusion_pytorch_model(.fp16).safetensors
├── clip/
│   ├── model.safetensors     # text_encoder/model(.fp16).safetensors
│   └── tokenizer.json
└── clip2/                    # SDXL only: second text encoder (OpenCLIP bigG)
    ├── model.safetensors     # text_encoder_2/model(.fp16).safetensors
    └── tokenizer.json
```

`sd_version` is detected automatically (`auto`: SDXL when `clip2/` exists, else SD 1.5); set it in `config.json`
or with `--sd-version` for SD 2.1 or SDXL Turbo.
Tokenizers: `openai/clip-vit-large-patch14` (`clip/`) and
`laion/CLIP-ViT-bigG-14-laion2B-39B-b160k` (`clip2/`). For SDXL, the
`madebyollin/sdxl-vae-fp16-fix` VAE is recommended.

If a file is missing, the server lists the missing files at startup and exits with code 2.

## Quick start

```sh
fooocusr --models-dir C:\models\sd15
```

Then open the web UI at <http://127.0.0.1:7860>, or call the API:

```sh
curl http://127.0.0.1:8080/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{"prompt": "a red apple on a wooden table, photo", "size": "512x512", "seed": 42}'
```

To check a GPU setup, run `fooocusr --self-test` (see [docs/SELFTEST.md](docs/SELFTEST.md)).

## Command-line arguments

Command-line arguments override the values from `config.json` when they are given.

| Argument | Description | Default |
|---|---|---|
| `-m`, `--models-dir <DIR>` | Models directory (see [Model weights](#model-weights)) | config `models_dir` |
| `-s`, `--steps <N>` | Default number of diffusion steps | config `default_steps` (model default) |
| `-c`, `--cfg <FLOAT>` | Default guidance scale (CFG) | config `default_cfg_scale` (model default) |
| `--sd-version <V>` | `auto`, `v1.5`, `v2.1`, `xl`, `xl_turbo` | config `sd_version` (`auto`) |
| `-d`, `--disable-ui` | Do not start the web UI | off |
| `--api-addr <ADDR>` | API listen address (`0.0.0.0` to expose on the network) | `127.0.0.1` |
| `--api-port <PORT>` | API listen port | `8080` |
| `--ui-addr <ADDR>` | Web UI listen address | `127.0.0.1` |
| `--ui-port <PORT>` | Web UI listen port | `7860` |
| `--enable-swagger` | Serve the OpenAPI spec (`/swagger.yaml`) and Swagger UI (`/docs`) | off |
| `--metrics` | Serve Prometheus metrics (`GET /metrics` on the API port), see [Metrics](#metrics) | off |
| `--self-test` | Run the self-test (device check + short generation) and exit | off |
| `--self-test-steps <N>` | Steps for the self-test generation | `8` |
| `--self-test-size <PX>` | Self-test image size (square, multiple of 64) | native resolution |
| `--gpus <all\|LIST>` | Devices to use: `all`, or indices such as `0,1` (overrides `gpu_ids`) | `gpu_ids` |
| `--download-models` | Download missing model weights from Hugging Face before starting (same as `auto_download_models`) | off |
| `--install-service` | Install as a system service started at boot, then exit (admin/root) | — |
| `--uninstall-service` | Stop and remove the system service, then exit (admin/root) | — |
| `--service-name <NAME>` | Service name for the two options above | `FooocusR` |
| `--workdir <DIR>` | Working directory (`config.json`, `models/`, `outputs/`) | current directory |
| `-h`, `--help` | Print help | |
| `-V`, `--version` | Print version | |

`--self-test` exit codes: `0` = OK, `1` = failure, `2` = device OK but weights missing.

### Environment variables

| Variable | Description |
|---|---|
| `FOOOCUSR_API_KEYS` | Comma-separated API keys; overrides `api_keys` from `config.json` |
| `RUST_LOG` | Log level / filter (default `info`, e.g. `RUST_LOG=debug`) |

## Prompts in other languages

Stable Diffusion only really understands English. FooocusR detects the language of the prompt and, when it is
not English, translates it locally before generating, with Helsinki-NLP opus-mt models (~150 MB each, CPU, no
network): dedicated models for French, Spanish, Italian, Portuguese, Romanian, Catalan (`romance`), German (`de`)
and Polish (`pl`), and a multilingual model (`mul`) for 100+ other languages.

Download `fooocusr-models-translate.zip` from the
[models-translate release](https://github.com/FrApp42/FooocusR/releases/tag/models-translate) and unzip it next to
`fooocusr.exe` (it adds `models/translate/`). Translation is on by default (`auto_translate` in `config.json`,
`translate` field per request, checkbox in the web UI); without the model, prompts are used as they are.
Translation quality is that of a small model: short, simple prompts work best.

## Multiple GPUs

FooocusR loads one copy of the model on each GPU listed in `gpu_ids` (all of them by default, or `--gpus all`).
The images of a request (`n` > 1) are generated in parallel on the free GPUs, and concurrent requests are
spread over them. Each GPU needs enough memory for a full model copy.

> A `config.json` created by an older version contains `"gpu_ids": [0]` and therefore uses a single GPU:
> set it to `[]` or start with `--gpus all`. A warning is logged when GPUs are left unused.

## Running as a service

```
# Windows (administrator terminal), from the folder containing fooocusr.exe, models\ and config.json
fooocusr.exe --install-service --gpus all
fooocusr.exe --uninstall-service

# Linux (systemd)
sudo ./fooocusr --install-service --gpus all
sudo ./fooocusr --uninstall-service
```

The service starts automatically at boot, runs in the folder where it was installed (or `--workdir`) and keeps
the other arguments given with `--install-service`. Logs go to `fooocusr.log` in that folder on Windows and to
`journalctl -u FooocusR` on Linux. Use `--service-name` to install several instances.

## Configuration file

On first start, `config.json` is created in the current directory with default values.
All fields are optional; missing fields take their default.

| Field | Description | Default |
|---|---|---|
| `models_dir` | Models directory | `models` |
| `output_dir` | Where generated images are saved (`YYYY-MM-DD/<timestamp>_<seed>.png`) | `outputs` |
| `save_outputs` | Save generated images to `output_dir` | `true` |
| `sd_version` | `auto`, `v1.5`, `v2.1`, `xl`, `xl_turbo` | `auto` |
| `scheduler` | `auto`, `dpmpp_2m_sde_karras`, `dpmpp_2m_karras`, `euler_a`, `ddim` | `auto` |
| `precision` | `f16`, `bf16`, `f32` | `f16` |
| `gpu_ids` | Devices to use; `[]` = every detected GPU. One model copy is loaded per device and images/jobs are spread over them | `[]` |
| `default_steps` | Default diffusion steps; `0` = model default (SDXL 30, SD 1.5 25) | `0` |
| `default_cfg_scale` | Default guidance scale; `0` = model default (SDXL 4, SD 1.5 7) | `0` |
| `default_seed` | Fixed default seed (`null` = random) | `null` |
| `default_width`, `default_height` | Default size; `0` = model default (SDXL 1152×896, SD 1.5 512×512) | `0` |
| `api_addr`, `api_port` | API listen address and port | `127.0.0.1`, `8080` |
| `ui_addr`, `ui_port` | Web UI listen address and port | `127.0.0.1`, `7860` |
| `disable_ui` | Do not start the web UI | `false` |
| `enable_swagger` | Serve `/swagger.yaml` and `/docs` | `false` |
| `metrics` | Serve Prometheus metrics on `/metrics` | `false` |
| `styles_dir` | Folder with user style files (`*.json`) | `<models_dir>/../styles` |
| `prompt_expansion` | Expand prompts by default | `false` |
| `auto_translate` | Translate non-English prompts to English (needs `models/translate/`) | `true` |
| `auto_download_models` | Download missing model weights from Hugging Face at startup (bool) | `false` |
| `api_keys` | API keys; if non-empty, `/v1/*`, `/api/*` and `/metrics` require one | `[]` |
| `cors_allowed_origins` | Allowed CORS origins (`[]` = same origin only, `["*"]` = any) | `[]` |
| `rate_limit_per_minute` | Max POST requests per minute per key or IP (`0` = unlimited) | `30` |
| `max_concurrent_jobs` | Generations running at the same time | `1` |
| `max_queue_size` | Max queued jobs before returning `429` | `16` |
| `job_ttl_secs` | How long finished jobs are kept in memory | `3600` |
| `max_finished_jobs` | Max finished jobs kept in memory | `64` |

`device_type` and `clip_skip` are present in the file but currently unused.

## HTTP API

The full specification is in [openapi.yaml](openapi.yaml) (also served at `/docs` with
`--enable-swagger`). When API keys are configured, send `Authorization: Bearer <key>`
or `X-API-Key: <key>`.

| Method | Path | Description |
|---|---|---|
| `POST` | `/v1/images/generations` | Generate images and wait for the result (OpenAI-compatible) |
| `POST` | `/v1/jobs` | Queue a generation; returns `202` with a job id |
| `GET` | `/v1/jobs/{id}` | Job status, queue position, progress and result |
| `DELETE` | `/v1/jobs/{id}` | Cancel a queued or running job |
| `GET` | `/v1/styles` | List available styles |
| `DELETE` | `/v1/outputs/{file}` | Delete a saved image (`file` = `data[].file` of a result) |
| `GET` | `/health` | Liveness probe |
| `GET` | `/ready` | Readiness probe (model, device, precision, uptime) |
| `GET` | `/metrics` | Prometheus metrics (needs `--metrics`, else `501`) |

### Generation request fields

| Field | Type | Description |
|---|---|---|
| `prompt` | string | **Required.** Text prompt (max 2000 characters) |
| `negative_prompt` | string | What to avoid in the image |
| `styles` | string[] | Styles applied in order (see `GET /v1/styles`) |
| `translate` | bool | Translate a non-English prompt to English first (default: `auto_translate`) |
| `style` | string | Single style (legacy, merged with `styles`) |
| `prompt_expansion` | bool | Append descriptive words to the prompt |
| `size` | `[w, h]` or `"WxH"` | Image size, multiples of 64, max 2048 |
| `n` | int | Number of images (1–4); image *i* uses `seed + i` |
| `seed` | int | Seed for reproducible results (random if omitted) |
| `steps` | int | Diffusion steps |
| `cfg` | float | Guidance scale |
| `scheduler` (alias `sampler`) | string | `dpmpp_2m_sde_karras`, `dpmpp_2m_karras`, `euler_a`, `ddim` |

The response contains the images as base64 PNG (`data[].b64_json`), with the final prompt
(`revised_prompt`) and the seed used for each image.

### Metrics

As in llama.cpp's server, `GET /metrics` returns Prometheus text and must be enabled with `--metrics`
(or `"metrics": true` in `config.json`). It requires an API key when keys are configured. Counters start
at zero when the server starts and include the generations made from the web UI.

| Metric | Type | Description |
|---|---|---|
| `fooocusr:jobs_total{status}` | counter | Finished jobs: `succeeded`, `failed`, `cancelled` |
| `fooocusr:jobs_rejected_total` | counter | Jobs refused because the queue was full |
| `fooocusr:images_generated_total` | counter | Images generated by succeeded jobs |
| `fooocusr:steps_total` | counter | Diffusion steps processed (updated during generation) |
| `fooocusr:generation_seconds_total` | counter | Time spent running jobs, summed over concurrent jobs (includes text encoding and VAE) |
| `fooocusr:steps_per_second` | gauge | Average steps/s per running job since startup (`steps_total / generation_seconds_total`) |
| `fooocusr:requests_processing` | gauge | Jobs running |
| `fooocusr:requests_deferred` | gauge | Jobs waiting in the queue |

```yaml
# prometheus.yml
scrape_configs:
  - job_name: fooocusr
    static_configs:
      - targets: ["127.0.0.1:8080"]
    # authorization: { credentials: "<api key>" }   # when api_keys is set
```

## Building from source

```sh
cargo build --release                  # CPU
cargo build --release --features cuda  # NVIDIA (needs the CUDA toolkit and MSVC/gcc)
cargo build --release --features metal # Apple Silicon (untested)
```

Run the tests with `cargo test`. Tests that need real weights are ignored by default:

```sh
FOOOCUSR_TEST_WEIGHTS=/path/to/sd15 cargo test --release -- --ignored
FOOOCUSR_TEST_WEIGHTS_XL=/path/to/sdxl cargo test --release -- --ignored
```

## Limitations

- SDXL runs without the extra pooled-text / size conditioning (not supported by candle's
  UNet), and the SDXL refiner is not implemented.
- Prompt expansion uses a built-in word list, not Fooocus' GPT-2 model.
- No inpainting, outpainting, upscaling, image prompts, ControlNet or LoRA yet.
- On CPU, a 512×512 image takes several minutes and SDXL at 1024×1024 needs more than 15 GB of RAM.

### SDXL sur deux GPU de 8 Go

Avec SDXL et au moins deux GPU, le UNet est réparti par défaut sur une paire de cartes
(environ 2,8 Go de poids sur l'une et 2,4 Go sur l'autre en f16, au lieu de 5,1 Go sur chacune), et le VAE va sur la seconde.
Réglage `"multi_gpu"` dans `config.json` :

- `"parallel"` : une copie complète du modèle par GPU, une image par GPU en parallèle (le plus rapide si chaque carte peut contenir tout le modèle) ;
- `"split"` : le UNet est réparti sur chaque paire de GPU, qui génère une image à la fois (SDXL sur des cartes de 8 Go) ;
- `"auto"` (défaut) : `"split"` pour SDXL, `"parallel"` sinon.
