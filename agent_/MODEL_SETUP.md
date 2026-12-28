# Offline model setup on Kaggle

Choose a checkpoint and backend per experiment. The agent's prompt grammar,
memory, controller runtime, and action validation stay the same when the model
changes. Flash-Next is one selectable profile based on cells 6, 8, 10, and 33 of
[gga-agent-0-429.ipynb](../gga-agent-0-429.ipynb). Its saved copy provides
setup source and attachment metadata. Startup, VRAM fit, and inference latency
still need a GPU run.

## 1. Choose a model and attach its offline inputs

For any candidate, attach the weights, tokenizer, and vision processor files
that its loader needs. Attach the matching backend environment and interpreter
if they are separate from the notebook image. Record their versions with the
checkpoint so that we can compare models and reproduce successful runs.

### Optional Flash-Next reference profile

1. **Main weights.** `dfranzen/intel-qwen3.8-flash-next-w4a16-autoround`.
   Cell 6 points to `transformers/default/1`. Cell 8 expects
   `config.json`, an indexed safetensors checkpoint, and AutoRound INT4
   quantization. Preserve the model's tokenizer and processor files.
2. **Server wheelhouse.** `dfranzen/pennyroyal-v253`. The reference installer
   expects `requirements.lock`, a `wheels/` directory with one SGLang wheel and
   one `uv` wheel, and the rest of the locked offline dependencies. The code
   expects the installed bundle to supply Torch and CUDA 13, including
   `nvidia/cu13/bin/nvcc`. The Kaggle image provides the GPU driver and host C
   and C++ compilers. Exact versions of transitive packages come from the
   mounted lockfile and wheels. The local notebook does not contain that lockfile.
3. **Server interpreter.** The reference wheelhouse targets Linux x86-64
   CPython 3.12. The notebook metadata records Python 3.13.16, so the server
   runs in a separate 3.12 environment and the notebook talks to it over
   loopback HTTP. Use an existing Kaggle Python 3.12 with `Python.h`, or attach
   a matching `python-build-standalone` tarball with headers. Cell 8 checks
   for the interpreter before it considers the prebuilt server archive.
4. **Optional prebuilt server and kernel cache.** The notebook names
   `ozertuu/gga-sglang-cache-builder` and looks for an attached file named
   `sgl-intel-prebuilt.tar*`. This can reduce startup work when the archived
   environment and compiled kernels match the Kaggle runtime. The reference
   still locates the wheelhouse and lockfile and can fall back to an offline
   install. Check the archive and ABI on Kaggle before relying on it.
5. **Optional speculative decoding.** `dfranzen/albucino-qwen3-8-flash-next-drafter`.
   The reference expects compressed-tensors symmetric INT4 group-size-32 MTP
   experts. It writes adapted metadata in its work directory and links the
   read-only shards. The optional FR-Spec optimization also needs the matching
   token map from the wheelhouse and the expected tokenizer. Keep this path
   separate so we can verify the main model first and measure the speedup later.

The Generalist Gaming Agent competition data is another input. The local
`kit/wheels` contains Playwright 1.60.0, a Linux `cp313` Greenlet wheel, Pyee,
Typing Extensions, Loguru, and compressed-tensors wheels. `kit/browsers` and
`kit/debs` carry the browser and Linux browser dependencies. This kit supplies
the browser side of the reference setup. The Windows workspace inventory did
not include the separate Pennyroyal bundle, model checkpoints, or prebuilt
server archive. Chromium and Xvfb are only needed in a session that runs the
local game harness. The competition gateway owns the browser in a scored rerun.

## 2. Preflight the mounts before starting GPU work

Select the accelerator for the experiment and disable Internet in Kaggle. The
Flash-Next reference names the competition RTX Pro 6000, but its saved
`isGpuEnabled` field is `false`, so check the setting explicitly.

For a different candidate with a standard safetensors checkpoint, run the
generic metadata check after staging the `agent_/` source in Kaggle:

```bash
python agent_/model_setup.py --model /kaggle/input/PATH-TO-CHECKPOINT
```

The generic check reads `config.json` and looks for `model.safetensors` or
`model.safetensors.index.json` and its shards. It accepts quantized and
unquantized metadata. Create a TOML profile when a candidate needs a specific
backend, interpreter, wheelhouse, or checkpoint layout. Set `model.path` and
optionally `model.required_files`, `model.config` for required metadata,
and `model.weights` to `auto`, `single`, or `indexed`. In `single` mode,
`model.weights_file` can name a different safetensors file. The `runtime`
section can declare the backend, served name, Python version, headers, and
offline wheel requirements. Set optional SGLang arguments and environment
variables under `server.args` and `server.env`. The preflight checks inputs.
The launcher uses the same profile to serve the selected checkpoint.

To use the exact requirements of the reference, select its
[TOML profile](model_profiles/flashnext.toml):

```bash
python agent_/model_setup.py --profile agent_/model_profiles/flashnext.toml
```

Use `--model` or `--wheelhouse` to override a profile's mounted paths. Use
`--python` for an existing interpreter or `--python-archive` to check for an
attached runtime archive. Select the optional draft explicitly with `--use-draft`
for the profile path or `--draft PATH` for its concrete checkpoint directory.
Add `--prebuilt PATH` to check a server cache archive. Presence checks do not
validate archive contents or establish that the checkpoint will fit in VRAM.

### Verify dependency versions

An attached wheelhouse supplies installable files. An unpacked server
environment supplies installed packages. Check each using the Python that
will actually run SGLang or the selected backend. For example, with the
Flash-Next profile:

```bash
python agent_/model_setup.py --profile agent_/model_profiles/flashnext.toml \
  --python /PATH/TO/python3.12 --audit-deps wheels
```

Once the server environment is available, run the same command with its
`venv/bin/python` and `--audit-deps both`. Use `--audit-deps installed` if you
only need to check installed metadata against the lock and explicit overrides.
The audit reads active `package==version` pins and evaluates environment
markers in the target Python. It checks package versions and wheel filename
tags against that interpreter and platform, and reports missing or mismatched
installed versions separately. Where compatible wheels are present, the
installed check compares full versions, including suffixes for builds such as
CUDA variants. The Flash-Next profile declares SGLang as a wheel override
because the notebook reinstalls the fork after applying its lockfile.

The checks are read-only. A pass covers active pins and declared overrides.
Wheel contents, runtime imports, CUDA linkage, and GPU kernels still need the
Kaggle smoke test. A profile pointing only to an archive needs a runnable
interpreter before the audit can determine its wheel compatibility. The actual
Pennyroyal lockfile and wheels are Kaggle inputs and are unavailable in this
workspace.

## 3. Bootstrap the selected backend and smoke-test on Kaggle

1. **Prepare the Python environment.** Use the already audited server venv.
   For the Flash-Next wheelhouse, this is the separate Python 3.12 environment.
   The notebook can keep using the image's Python to run the agent and the
   competition server.
2. **Load the weights.** Run [serve_model.py](serve_model.py) with the chosen
   profile or mounted checkpoint. The launcher verifies the checkpoint layout,
   finds the installed SGLang in that Python, and checks CUDA and GPU capability.
   SGLang loads the weights directly from the mounted directory. The Flash-Next
   profile retains its reference AutoRound, BF16 computation, FP8 KV cache, and
   CPU offload for its large embedding table. Other profiles can choose their
   own settings. The launcher prepares writable cache paths separately from
   the read-only inputs.
3. **Verify service.** The launcher waits for `/health`, checks the model name
   at `/v1/models`, and sends an embedded image to `/v1/chat/completions` before
   treating the server as ready. The output shows the image response. The
   CLI keeps the server running until interrupted and writes `serve.log` under
   the work directory. Give `--startup-timeout` the time actually available
   after dependency setup and leave room to start `GGAInferenceServer`.
4. **Measure before changing the profile.** Record cold startup, first actor
   request latency, warm latency, and VRAM use. The current launcher loads the
   main checkpoint. The optional MTP draft metadata and speculative launch
   path are separate work. Pass `--cache-dir` to reuse a compatible writable
   kernel cache that was prepared on Kaggle.

For the reference profile on Kaggle:

```bash
python agent_/serve_model.py --profile agent_/model_profiles/flashnext.toml \
  --python /tmp/sgl-intel/venv/bin/python \
  --work-dir /kaggle/working/model-server --startup-timeout 720
```

For a standard SGLang model, use `--model /kaggle/input/PATH-TO-CHECKPOINT`
instead of `--profile`. This uses the loader defaults and binds to
`http://127.0.0.1:8001`. Set `--served-name` or `--port` to change the local
endpoint configuration. Use `--dry-run` to check the launch command without
loading the model. For notebook wiring, import `load_config` and `launch` and
keep the returned server handle alive while the inference server runs. Close
the handle when the notebook is done. Actual GPU startup still needs to be
verified on Kaggle with the attached weights and runtime.
