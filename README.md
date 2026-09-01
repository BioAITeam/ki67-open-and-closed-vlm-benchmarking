# Open-Weight and Proprietary Vision-Language Models for Ki-67 Index Estimation in Breast Cancer Histopathology

This repository provides an end-to-end pipeline for a comparative study of Vision-Language Models (VLMs) for automated Ki-67 index estimation from breast cancer histopathology images using **BCData** and **SHIDC-B-Ki-67** datasets.

This work includes **open-weight** and **closed-source** models.

## Models included in this work

### Closed-source

- **OpenAI:** GPT-5.2, GPT-5.1, GPT-5 mini, GPT-5 nano
- **Google:** Gemini 3 Pro
- **xAI:** Grok-4-0709
- **Anthropic:** Claude Haiku 4.5

### Open-weight | Local

- **Qwen3-VL:** 32B / 8B / 4B _(LM Studio; exact 32B Instruct Q6_K also available via Ollama)_
- **Qwen2.5-VL:** 32B _(Executed via Ollama)_
- **Gemma 3:** 27B / 12B / 4B _(Executed via Ollama)_
- **LLaVA-Llama3:** 8B _(Executed via Ollama)_

---

## Project Structure

The project follows a step-by-step workflow, organized into logical directories:

- `1.data_access/`: Scripts and documentation for accessing and understanding the datasets.
- `2.preprocess/`: Tools for image conversion and annotation extraction.
- `3.vlm_processing/`: Core scripts for VLM inference and results extraction (for each model and provider).
- `4.utils/`: Utility scripts for metrics, validation, and results analysis.
- `5.results/`: Directory for outputs, including CSVs, and logs.

---

## 0. Getting Started: Environment Setup

Run every command in this document from the repository root. Repository files
are referenced with relative paths. Use Python 3.10 or newer, create and
activate a virtual environment, then install the dependencies:

```bash
export REPO_ROOT="$(pwd)"
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 0.1 Configure your environment variables

1. **Create your `.env` file**

   ```bash
   cp .env.example .env
   ```

2. **Edit `.env` and add your API keys**
   ```dotenv
   # .env
   OPENAI_API_KEY="sk-..."
   GOOGLE_API_KEY="AIza..."
   XAI_API_KEY="xai-..."
   ANTHROPIC_API_KEY="sk-ant-..."
   ```

---

## 1. Data Access

Download **BCData** and **SHIDC-B-Ki-67** using the sources documented in
`1.data_access/1.database_access.md`. The complete local datasets are stored in
`1.data_access/data_full_BCData/` and
`1.data_access/data_full_SHIDC-B-Ki-67/`; both directories are intentionally
excluded from version control. Small samples remain available under
`1.data_access/data_sample_BCData/` and
`1.data_access/data_sample_SHIDC-B-Ki-67/` for pipeline inspection.

---

## 2. Data Preprocessing

This repository contains two pipelines, one for **BCData** and another for **SHIDC-B-Ki-67**. All scripts live inside **`2.preprocess/`**.

### 2.1 BCData

#### 2.1.1 Convert images to JPG

```bash
python 2.preprocess/1.convert_images.py 1.data_access/data_sample_BCData/1.images/test 1.data_access/data_sample_BCData/3.data_processed
```

#### 2.1.2 Generate JSON annotations

```bash
python 2.preprocess/2.generate_json.py 1.data_access/data_sample_BCData/2.annotations/test/positive 1.data_access/data_sample_BCData/2.annotations/test/negative 1.data_access/data_sample_BCData/3.data_processed
```

Apply the same two scripts to the downloaded `train`, `validation`, and `test`
directories to build the complete processed dataset. For example, the training
partition is generated with:

```bash
python 2.preprocess/1.convert_images.py \
  1.data_access/data_full_BCData/1.images/train \
  1.data_access/data_full_BCData/3.data_processed/train

python 2.preprocess/2.generate_json.py \
  1.data_access/data_full_BCData/2.annotations/train/positive \
  1.data_access/data_full_BCData/2.annotations/train/negative \
  1.data_access/data_full_BCData/3.data_processed/train
```

---

### 2.2 SHIDC-B-Ki-67

#### 2.2.1 Remove `label_id == 3` and copy images

```bash
python 2.preprocess/3.delete_label_3.py 1.data_access/data_sample_SHIDC-B-Ki-67/1.bare_images/Test 1.data_access/data_sample_SHIDC-B-Ki-67/2.data_processed
```

#### 2.2.2 Reproduce the training/validation split

After placing the complete paired training files in `Train_full`, create the
image-level 80/20 split with seed 64 and remove `label_id == 3` from each
partition:

```bash
python 2.preprocess/4.split_shid_train_validation.py --dry-run
python 2.preprocess/4.split_shid_train_validation.py

python 2.preprocess/3.delete_label_3.py \
  1.data_access/data_full_SHIDC-B-Ki-67/1.bare_images/Train \
  1.data_access/data_full_SHIDC-B-Ki-67/2.data_processed/Train

python 2.preprocess/3.delete_label_3.py \
  1.data_access/data_full_SHIDC-B-Ki-67/1.bare_images/Validation \
  1.data_access/data_full_SHIDC-B-Ki-67/2.data_processed/Validation
```

---

## 3. VLM Processing and Evaluation

The `3.vlm_processing/` directory contains the core logic for evaluating the VLMs.

The local evaluators preserve the three historical output files:

- `ki67_results.csv`: prediction, reference, token counts, end-to-end time,
  server timing fields, cell counts, request settings, and response hash.
- `ki67_log.txt`: one compact historical-format line per image.
- `llm_responses.txt`: complete model text grouped by image name.

They also create `run_config.json`, `progress.json`, `responses/*.json`,
`failures/*.json`, `ki67_log_prediction.txt`, and the predicted-versus-true
plot. Each file in `responses/` contains the complete successful API response
and evaluation metadata. The three aggregate files are rebuilt from those
per-image records, so `--resume` does not duplicate rows or response blocks.

Clinical instruction pairs are selected with `--instruction-set 1`, `2`, or
`3`. Instruction 1 is the benchmark clinical instruction and remains the
default. Their canonical files are `system_instruction1.txt` through
`system_instruction3.txt` and `user_instruction1.txt` through
`user_instruction3.txt` under `3.vlm_processing/`. The selected
instruction-file paths and SHA-256 hashes are stored in `run_config.json`. The
Instruction 1 reference is read from
`5.results/qwen3vl_32b/`, while the additional instruction conditions are
stored in the historical result tree
`5.results/qwen3vl_32b_prompt_sensitivity/`. Its `prompt_1/` directory is a
synchronized copy of the primary benchmark for self-contained inspection. The
analysis continues to read the canonical benchmark directory and produces
image-level paired comparisons, metric summaries, and adjusted statistical
tests. Recompute those summaries with:

```bash
python 4.utils/analyze_instruction_sensitivity.py
```

The exact four commands for regenerating Instructions 2 and 3 on both datasets
are provided in the clinical-instruction-sensitivity subsection below. They use
repository-relative dataset and output paths and keep clinical instruction
formulation as the sole experimental change.

The first eight CSV columns retain the historical order. Token counts come
from the server response, `response_time_sec` measures the complete client
request, and all `server_*_time_sec` values are expressed in seconds. Ollama's
native nanosecond durations are converted to seconds. LM Studio server timing
cells remain empty when its OpenAI-compatible response does not provide those
statistics; the end-to-end time is always recorded. `completion_tokens_per_sec`
uses native Ollama generation time when available and otherwise uses the full
request time. The untouched server fields remain available in each raw
`responses/*.json` record.

---

### Closed-source Models (Type C)

Run the provider script:

- **OpenAI** → `3.vlm_processing/main_openai.py`
- **Google** → `3.vlm_processing/main_google.py`
- **xAI** → `3.vlm_processing/main_xai.py`
- **Anthropic** → `3.vlm_processing/main_anthropic.py`

#### Examples

```bash
# OpenAI - BCData
python 3.vlm_processing/main_openai.py 1.data_access/data_sample_BCData/3.data_processed 5.results

# Google - SHIDC-B-Ki-67
python 3.vlm_processing/main_google.py \
  1.data_access/data_sample_SHIDC-B-Ki-67/2.data_processed \
  5.results \
  --model gemini-3-pro-preview \
  --temperature 0

# xAI - BCData
python 3.vlm_processing/main_xai.py 1.data_access/data_sample_BCData/3.data_processed 5.results

# Anthropic - SHIDC-B-Ki-67
python 3.vlm_processing/main_anthropic.py 1.data_access/data_sample_SHIDC-B-Ki-67/2.data_processed 5.results
```

---

### Open-Weight / Local Models (Type O)

#### 1. Models via Ollama (`evaluation_ollama.py`)

The validated Ollama `0.32.6` launcher uses port `11435`. It enumerates the
physical GPUs, selects only one explicitly free GPU, and refuses to start when
all GPUs are occupied. A requested GPU must also pass the same free-memory,
utilization, and CUDA-process checks.

```bash
export OLLAMA_RUNTIME_DIR="${HOME}/ollama-v0.32.6"
GPU_FISICA=3 \
  "${OLLAMA_RUNTIME_DIR}/run-ollama-gpu.sh"
```

The installed `qwen3-vl-32b-instruct` alias uses the exact
`Qwen3-VL-32B-Instruct-Q6_K.gguf` artifact. Its model SHA-256 is
`4828ebe1ed6398a1cad8bf7410cf6c7ebd3efe7661a330386a6e06bc0ae63856`.
Evaluate BCData from a second terminal as follows:

```bash
python \
  3.vlm_processing/evaluation_ollama.py \
  1.data_access/data_full_BCData/3.data_processed/test \
  5.results \
  --host http://127.0.0.1:11435 \
  --model qwen3-vl-32b-instruct \
  --instruction-set 1 \
  --temperature 0 \
  --seed 64 \
  --num-predict 1024 \
  --no-think \
  --physical-gpu 3 \
  --gpu-offload max \
  --ollama-version 0.32.6 \
  --runtime-path "${OLLAMA_RUNTIME_DIR}/bin/ollama"
```

`--physical-gpu` and `--gpu-offload` are provenance labels; GPU visibility is
controlled by the launcher. `--num-gpu` and `--num-ctx` are optional Ollama
request settings and are omitted above so the validated server defaults remain
effective. The seed defaults to `64`, temperature to `0`, output length to
`1024`, and thinking is disabled.

Other installed vision models use the same evaluator by changing `--model`:

```bash
--model qwen2.5-vl:32b
--model gemma3:27b
--model gemma3:12b
--model gemma3:4b
--model llava-llama3:8b
```

To import the exact Q6_K artifact on another compatible Ollama installation:

```bash
OLLAMA_HOST=http://127.0.0.1:11435 ollama pull \
  hf.co/lmstudio-community/Qwen3-VL-32B-Instruct-GGUF:Q6_K
OLLAMA_HOST=http://127.0.0.1:11435 ollama cp \
  hf.co/lmstudio-community/Qwen3-VL-32B-Instruct-GGUF:Q6_K \
  qwen3-vl-32b-instruct
```

#### 2. Qwen3-VL via LM Studio (`evaluation_lmstudio.py`)

The exact server environment uses LM Studio `0.3.37+1`, the Linux CUDA AVX2 runtime
`llama.cpp-linux-x86_64-nvidia-cuda-avx2@1.101.0`, the Q6_K model, and the F16
vision projector. The server reproduction that matched all five historical
BCData responses used context `2048`, offload `0.20`, temperature `0`, maximum
output `1024`, a 640-pixel internal image limit, and no seed field. The image
limit is an LM Studio setting, not an image transformation performed by the
evaluator. In the isolated installation it is stored in
`home/.config/LM Studio/settings.json` as an enabled
`chat.imageInputs.userMaxImageDimensionPixels` value of `640`.

Define the external installation and artifact locations before starting the
server. These variables keep machine-specific paths outside the repository:

```bash
export LMSTUDIO_ROOT="${HOME}/lmstudio_0.3.37_runtime_1.101.0"
export LMS_COMMAND="${LMSTUDIO_ROOT}/lms.sh"
export LMSTUDIO_SETTINGS="${LMSTUDIO_ROOT}/home/.config/LM Studio/settings.json"
export QWEN3VL_MODEL_DIR="${LMSTUDIO_ROOT}/home/.lmstudio/models/lmstudio-community/Qwen3-VL-32B-Instruct-GGUF"
export QWEN3VL_MODEL_FILE="${QWEN3VL_MODEL_DIR}/Qwen3-VL-32B-Instruct-Q6_K.gguf"
export QWEN3VL_PROJECTOR_FILE="${QWEN3VL_MODEL_DIR}/mmproj-Qwen3-VL-32B-Instruct-F16.gguf"
```

First verify a physical GPU with `nvidia-smi`. Start LM Studio only with a GPU
that is explicitly free; this launcher does not perform the Ollama launcher's
automatic occupancy check.

```bash
cd "${LMSTUDIO_ROOT}"
env CUDA_VISIBLE_DEVICES=3 ./run-lmstudio.sh --run-as-service
```

From a second terminal, select the pinned runtime, load the exact historical
offload configuration, and start the API on port `1235`:

```bash
cd "${LMSTUDIO_ROOT}"
./lms.sh runtime select llama.cpp-linux-x86_64-nvidia-cuda-avx2@1.101.0
./lms.sh load qwen3-vl-32b-instruct \
  --context-length 2048 \
  --gpu 0.20 \
  --identifier qwen3-vl-32b-instruct \
  -y
./lms.sh server start --port 1235
./lms.sh ps
```

Run the five exact diagnostic images with repeated `--image` options:

```bash
cd "${REPO_ROOT}"
python \
  3.vlm_processing/evaluation_lmstudio.py \
  1.data_access/data_full_BCData/3.data_processed/test \
  5.results \
  --model qwen3-vl-32b-instruct \
  --base-url http://127.0.0.1:1235/v1 \
  --instruction-set 1 \
  --temperature 0 \
  --max-tokens 1024 \
  --context-length 2048 \
  --gpu-offload 0.20 \
  --physical-gpu 3 \
  --lmstudio-version 0.3.37+1 \
  --runtime llama.cpp-linux-x86_64-nvidia-cuda-avx2@1.101.0 \
  --lmstudio-settings "${LMSTUDIO_SETTINGS}" \
  --image-max-dimension 640 \
  --model-file "${QWEN3VL_MODEL_FILE}" \
  --expected-model-sha256 4828ebe1ed6398a1cad8bf7410cf6c7ebd3efe7661a330386a6e06bc0ae63856 \
  --projector-file "${QWEN3VL_PROJECTOR_FILE}" \
  --expected-projector-sha256 b0784e8bb0fbfb3651af5ad2724fcde3481923f1443eb5ea756e6e011c1a42bd \
  --image 0.jpg \
  --image 1.jpg \
  --image 2.jpg \
  --image 3.jpg \
  --image 4.jpg
```

Do not add `--seed` for the exact protocol. Remove all five `--image` options
to process the complete dataset. To compare full GPU offload, unload and reload
the model with `--gpu max`, write to a separate output parent, and record
`--gpu-offload max` in the evaluator command. That configuration is a separate
experiment and is not the exact 8 GB-equivalent reproduction.

To resume an interrupted run, invoke the same evaluator with every original
model, generation, clinical-instruction, and provenance option and replace the output parent
with `--resume Temp/reproduction/output_directory`. The evaluator checks the
stored identity before reusing any response.

#### 3. Qwen3-VL 32B clinical-instruction-sensitivity evaluation

Instruction 1 is the fixed reference from the primary benchmark in
`5.results/qwen3vl_32b/`. The synchronized copy under
`5.results/qwen3vl_32b_prompt_sensitivity/prompt_1/` is provided for inspection.
Instructions 2 and 3 change only the system and user clinical instruction
files. Model artifacts, runtime, context, image handling, temperature, maximum
output length, and GPU offload remain fixed.

`3.vlm_processing/evaluation_lmstudio.py` performs the image-level inference
and creates each Instruction 2 and Instruction 3 result directory.
`4.utils/analyze_instruction_sensitivity.py` does not contact LM Studio. It
reads the completed predictions, uses `5.results/qwen3vl_32b/` as the
Instruction 1 benchmark, and generates the aggregate metrics and paired
statistical comparisons.
The inference command validates the enabled 640-pixel limit against the LM
Studio settings file and records both the effective values and settings-file
hash in `run_config.json`. It stops before sending an image if they do not match.

The completed outputs are stored under:

```text
5.results/qwen3vl_32b_prompt_sensitivity/prompt_2/{bcdata,shid}
5.results/qwen3vl_32b_prompt_sensitivity/prompt_3/{bcdata,shid}
```

For a clean reproduction, write to `Temp` so that the archived results remain
unchanged. Start LM Studio with the pinned runtime, a 2,048-token context, and
GPU offload `0.20` as described above. From the repository root, prepare four
resumable output directories and define the common arguments:

```bash
mkdir -p \
  Temp/instruction_sensitivity_reproduction/instruction_2/bcdata \
  Temp/instruction_sensitivity_reproduction/instruction_2/shid \
  Temp/instruction_sensitivity_reproduction/instruction_3/bcdata \
  Temp/instruction_sensitivity_reproduction/instruction_3/shid

PYTHON=python

COMMON_LMSTUDIO_ARGS=(
  --model qwen3-vl-32b-instruct
  --base-url http://127.0.0.1:1235/v1
  --temperature 0
  --max-tokens 1024
  --timeout 900
  --max-attempts 3
  --context-length 2048
  --gpu-offload 0.20
  --physical-gpu 3
  --lmstudio-version 0.3.37+1
  --runtime llama.cpp-linux-x86_64-nvidia-cuda-avx2@1.101.0
  --lmstudio-settings "${LMSTUDIO_SETTINGS}"
  --image-max-dimension 640
  --model-file "${QWEN3VL_MODEL_FILE}"
  --expected-model-sha256 4828ebe1ed6398a1cad8bf7410cf6c7ebd3efe7661a330386a6e06bc0ae63856
  --projector-file "${QWEN3VL_PROJECTOR_FILE}"
  --expected-projector-sha256 b0784e8bb0fbfb3651af5ad2724fcde3481923f1443eb5ea756e6e011c1a42bd
)
```

Run Instruction 2 on both complete test sets:

```bash
"$PYTHON" 3.vlm_processing/evaluation_lmstudio.py \
  1.data_access/data_full_BCData/3.data_processed/test \
  --resume Temp/instruction_sensitivity_reproduction/instruction_2/bcdata \
  --instruction-set 2 \
  "${COMMON_LMSTUDIO_ARGS[@]}"

"$PYTHON" 3.vlm_processing/evaluation_lmstudio.py \
  1.data_access/data_full_SHIDC-B-Ki-67/2.data_processed/Test \
  --resume Temp/instruction_sensitivity_reproduction/instruction_2/shid \
  --instruction-set 2 \
  "${COMMON_LMSTUDIO_ARGS[@]}"
```

Run Instruction 3 on both complete test sets:

```bash
"$PYTHON" 3.vlm_processing/evaluation_lmstudio.py \
  1.data_access/data_full_BCData/3.data_processed/test \
  --resume Temp/instruction_sensitivity_reproduction/instruction_3/bcdata \
  --instruction-set 3 \
  "${COMMON_LMSTUDIO_ARGS[@]}"

"$PYTHON" 3.vlm_processing/evaluation_lmstudio.py \
  1.data_access/data_full_SHIDC-B-Ki-67/2.data_processed/Test \
  --resume Temp/instruction_sensitivity_reproduction/instruction_3/shid \
  --instruction-set 3 \
  "${COMMON_LMSTUDIO_ARGS[@]}"
```

No `--seed` argument is supplied because the validated LM Studio protocol omits
that request field. Each output directory records the clinical instruction
hashes, model and projector hashes, runtime, decoding settings, raw responses,
progress, and final CSV. Analyze a clean reproduction against the canonical
Instruction 1 benchmark with:

```bash
"$PYTHON" 4.utils/analyze_instruction_sensitivity.py \
  --benchmark-root 5.results/qwen3vl_32b \
  --variants-root Temp/instruction_sensitivity_reproduction \
  --output-dir Temp/instruction_sensitivity_reproduction
```

To regenerate the summaries shipped in `5.results/` without rerunning inference,
use:

```bash
python 4.utils/analyze_instruction_sensitivity.py
```

#### 4. Qwen3-VL 32B twelve-shot evaluation (`evaluation_lmstudio_few_shot.py`)

The independent few-shot evaluator sends twelve labeled demonstrations and one
target image in every request. Demonstrations must come from training data and
may be entered in `FEW_SHOT_CASES` inside
`3.vlm_processing/evaluation_lmstudio_few_shot.py`, or supplied with
`--demonstrations-json`. BCData and SHIDC-B-Ki-67 must each contribute exactly
two low (`<16%`), two medium (`16%` to `<30%`), and two high (`>=30%`)
examples. Every entry identifies its source dataset and contains an image path
and the path of its expert annotation JSON:

```python
{"source_dataset": "bcdata", "image": "1.data_access/data_full_BCData/3.data_processed/train/0.jpg", "annotation": "1.data_access/data_full_BCData/3.data_processed/train/0.json"}
```

The twelve demonstrations used in the reported experiment, their expert
annotations, hashes, and configuration are included under
`5.results/qwen3vl_32b_few_shot/demonstrations/` and
`5.results/qwen3vl_32b_few_shot/demonstrations.json`. Six come from the BCData
training partition and six from the SHIDC-B-Ki-67 training partition. Their
image hashes are disjoint from both complete test sets.
The script reconstructs positive cells, negative cells, and Ki-67 from each
JSON; demonstration answers are never obtained from model predictions.

The request order is fixed and exported to `message_structure.json`: system
message, twelve adjacent `user image -> assistant reference` pairs, and one final
`user target image`. Thus, each reference is associated with its image by its
conversation pair, source dataset, and ordinal, not by an ambiguous list of
thirteen images.

Before inference, load the exact Q6_K model with enough context for thirteen
images. Use only a physical GPU verified as free:

```bash
cd "${LMSTUDIO_ROOT}"
./lms.sh unload --all
./lms.sh load qwen3-vl-32b-instruct \
  --context-length 16384 \
  --gpu max \
  --identifier qwen3-vl-32b-instruct \
  -y
./lms.sh server start --port 1235
```

Validate the twelve demonstrations, per-dataset class balance, paths, hashes, target leakage,
and message structure without contacting LM Studio:

```bash
cd "${REPO_ROOT}"
python \
  3.vlm_processing/evaluation_lmstudio_few_shot.py \
  bcdata \
  1.data_access/data_full_BCData/3.data_processed/test/0.jpg \
  --demonstrations-json 5.results/qwen3vl_32b_few_shot/demonstrations.json \
  --instruction-set 1 \
  --validate-only \
  --output-dir Temp/5.results_temp/qwen3vl_32b_few_shot/bcdata_validation
```

Run one BCData target as a pilot in the temporary results directory:

```bash
python \
  3.vlm_processing/evaluation_lmstudio_few_shot.py \
  bcdata \
  1.data_access/data_full_BCData/3.data_processed/test/0.jpg \
  --demonstrations-json 5.results/qwen3vl_32b_few_shot/demonstrations.json \
  --instruction-set 1 \
  --omit-seed \
  --gpu-offload 1.0 \
  --context-length 16384 \
  --physical-gpu 3 \
  --output-dir Temp/5.results_temp/qwen3vl_32b_few_shot/bcdata_pilot
```

The positional target can also be a complete folder. These commands use the
production destinations requested for the final BCData and SHIDC-B-Ki-67
experiments:

```bash
python \
  3.vlm_processing/evaluation_lmstudio_few_shot.py \
  bcdata \
  1.data_access/data_full_BCData/3.data_processed/test \
  --demonstrations-json 5.results/qwen3vl_32b_few_shot/demonstrations.json \
  --instruction-set 1 \
  --omit-seed \
  --gpu-offload 1.0 \
  --context-length 16384 \
  --physical-gpu 3 \
  --output-dir 5.results/qwen3vl_32b_few_shot/bcdata

python \
  3.vlm_processing/evaluation_lmstudio_few_shot.py \
  shid \
  1.data_access/data_full_SHIDC-B-Ki-67/2.data_processed/Test \
  --demonstrations-json 5.results/qwen3vl_32b_few_shot/demonstrations.json \
  --instruction-set 1 \
  --omit-seed \
  --gpu-offload 1.0 \
  --context-length 16384 \
  --physical-gpu 3 \
  --output-dir 5.results/qwen3vl_32b_few_shot/shid
```

The reported experiment uses clinical instruction set `1`, temperature `0`,
maximum output `1024`, context `16384`, internal image dimension `640`, and full
GPU offload.
Outputs include the three historical aggregate files,
per-image raw responses, metrics, run configuration, demonstration and target
manifests, and the exact multimodal message structure. Repeating an identical
command resumes completed responses; a changed configuration requires a new
output directory. The paired analysis uses the Instruction 1 predictions in the
primary benchmark at `5.results/qwen3vl_32b/` as its zero-shot reference.
Recompute the analysis artifacts with:

```bash
python 4.utils/analyze_few_shot.py
```

Release the model and server when the experiment is complete:

```bash
cd "${LMSTUDIO_ROOT}"
./lms.sh unload qwen3-vl-32b-instruct
./lms.sh server stop
```

#### 5. Qwen3-VL 32B QLoRA adaptation

The QLoRA experiment uses the official 803/133 BCData training/validation
split. The 1,656 official SHIDC-B-Ki-67 training images are divided at image
level into 1,325 training and 331 validation images with seed 64. The combined
experiment therefore uses 2,128 training images and 464 disjoint validation
images. The 402 and 700 public test images remain held out. Training uses 4-bit
NF4, rank 8, alpha 16, dropout 0.05, three epochs, effective batch size 4,
learning rate `1e-4`, and seed 64. Store the generated adapter outside version
control in the checkpoint directory configured by
`5.results/qwen3vl_32b_qlora/qlora_config.json`. Its exact path and SHA-256
hashes are recorded in `5.results/qwen3vl_32b_qlora/adapter_manifest.json`.

The archived configuration preserves the original machine paths for
provenance. Before running the experiment on another machine, copy it to the
ignored `Temp/` directory and update `runtime_root`, `model_dir`, and
`checkpoint_dir` in that local copy. Dataset, instruction, manifest, report,
and result paths are already relative to the repository root.

Run all commands from the repository root and expose only a GPU verified as free:

```bash
python -m venv .venv-qlora
PYTHON=.venv-qlora/bin/python
mkdir -p Temp
cp 5.results/qwen3vl_32b_qlora/qlora_config.json Temp/qlora_config.local.json
CONFIG=Temp/qlora_config.local.json

"$PYTHON" -m pip install --index-url https://download.pytorch.org/whl/cu121 \
  torch==2.5.1 torchvision==0.20.1
"$PYTHON" -m pip install -r 3.vlm_processing/requirements_qlora.txt

"$PYTHON" 3.vlm_processing/prepare_qlora_datasets.py --config "$CONFIG"

CUDA_VISIBLE_DEVICES=3 PHYSICAL_GPU_INDEX=3 \
  "$PYTHON" 3.vlm_processing/train_qlora.py \
  --config "$CONFIG" --preflight-only

nohup env CUDA_VISIBLE_DEVICES=3 PHYSICAL_GPU_INDEX=3 \
  "$PYTHON" 3.vlm_processing/train_qlora.py --config "$CONFIG" \
  > 5.results/qwen3vl_32b_qlora/training/logs/training.log 2>&1 &
```

The trainer resumes the latest checkpoint in the configured checkpoint directory.
Progress is available in `training/reports/TRAINING_STATUS.json`. Evaluate the
saved adapter with one image per generation and rebuild the reported comparison:

```bash
PYTHON=.venv-qlora/bin/python
CONFIG=Temp/qlora_config.local.json

CUDA_VISIBLE_DEVICES=3 \
  "$PYTHON" 3.vlm_processing/evaluation_qlora.py \
  --config "$CONFIG" \
  --output-root 5.results/qwen3vl_32b_qlora \
  --datasets bcdata shid \
  --batch-size 1 \
  --max-new-tokens 128 \
  --resume

python 4.utils/analyze_qlora.py \
  --qlora-root 5.results/qwen3vl_32b_qlora \
  --output-dir 5.results/qwen3vl_32b_qlora/comparison
```

The result directory contains raw per-image responses, aggregate CSV files,
training reports, manifests, metrics, omnibus tests, and Holm-adjusted paired
comparisons against the Instruction 1 benchmark and twelve-shot experiment.

---

## 4. Utilities

The `4.utils/` directory houses a collection of auxiliary scripts designed to support various tasks related to data processing, results analysis, and validation.

### `calculate_ki_from_json.py`

This script processes a single JSON annotation file and calculates the Ki-67 index.

**Usage:**

```bash
python 4.utils/calculate_ki_from_json.py <json_path>
```

**Example:**

```bash
python 4.utils/calculate_ki_from_json.py 1.data_access/data_sample_BCData/3.data_processed/8.json
```

---

### `calculate_metrics.py`

Calculates key evaluation metrics (R², MSE, RMSE, MAE) from a results CSV.

**Usage:**

```bash
python 4.utils/calculate_metrics.py <results.csv>
```

**Examples:**

```bash
python 4.utils/calculate_metrics.py 5.results/gpt5.2/bcdata/ki67_results.csv
python 4.utils/calculate_metrics.py 5.results/gemini3-pro/bcdata/ki67_results.csv
python 4.utils/calculate_metrics.py 5.results/qwen3vl_32b/shid/ki67_results.csv
python 4.utils/calculate_metrics.py 5.results/gemma3_27b/shid/ki67_results.csv
```

---

### `preprocessing_experiment.py`

Evaluates Qwen3 VL 32B with resizing, RGB z-score normalization, CLAHE,
gray-world correction, and unsharp masking using Instruction 1. Start the validated
LM Studio server with the Q6_K model and run:

```bash
python 4.utils/preprocessing_experiment.py \
  --dataset bcdata \
  --physical-gpu 3 \
  --model-file "${QWEN3VL_MODEL_FILE}" \
  --projector-file "${QWEN3VL_PROJECTOR_FILE}"

python 4.utils/preprocessing_experiment.py \
  --dataset shid \
  --physical-gpu 3 \
  --model-file "${QWEN3VL_MODEL_FILE}" \
  --projector-file "${QWEN3VL_PROJECTOR_FILE}"
```

Outputs are written to `5.results/preprocessing/bcdata/` and
`5.results/preprocessing/shid/`. Each transformation is compared with the
official Instruction 1 benchmark predictions in `5.results/qwen3vl_32b/` using a
paired randomization test on absolute error and Holm correction. BCData is
tested at the ROI level and SHIDC-B-Ki-67 at the patient level. Recompute only
the metrics and statistical comparison from the stored predictions with:

```bash
python 4.utils/preprocessing_experiment.py --dataset bcdata --summary-only
python 4.utils/preprocessing_experiment.py --dataset shid --summary-only
```

---

### `statistical_model_comparison.py`

Computes bootstrap confidence intervals and paired model comparisons for BCData and SHIDC-B-Ki-67. BCData is resampled by ROI and SHIDC-B-Ki-67 by patient. Run the following command from the repository root to reproduce the statistical results:

```bash
python 4.utils/statistical_model_comparison.py \
  --results-root 5.results \
  --legacy-results-root ../../../LaTeX/coding/ki67-closed-vlm-benchmarking-main/5.results \
  --output-dir 5.results/stats \
  --bootstrap 20000 \
  --permutation 100000 \
  --batch-size 500 \
  --seed 20260701
```

The command writes the input audit, confidence intervals, planned paired comparisons, leader-versus-all comparisons, and execution metadata to `5.results/stats/`.

---

### `analyze_instruction_sensitivity.py`

Recomputes the complete Qwen3-VL 32B metrics, image-level clinical-instruction
variability, paired Wilcoxon tests, exact McNemar tests, and Holm adjustments.
Instruction 1 is read from the primary benchmark, while Instructions 2 and 3
are read from the historical sensitivity result directory:

```bash
python 4.utils/analyze_instruction_sensitivity.py
```

By default, Instruction 1 is read from `5.results/qwen3vl_32b/`, Instructions 2
and 3 are read from `5.results/qwen3vl_32b_prompt_sensitivity/`, and the derived
files are written to the latter directory. The result-tree name is retained as
a historical on-disk identifier.

---

### `analyze_few_shot.py`

Compares the Qwen3-VL 32B twelve-shot predictions with the Instruction 1 predictions
stored in the primary benchmark and writes complete metrics, paired tests,
image-level comparisons, and a machine-readable summary:

```bash
python 4.utils/analyze_few_shot.py
```

The default inputs and outputs are under
`5.results/qwen3vl_32b_few_shot/`.

---

### `create_error_analysis_figure.py`

Builds the representative Qwen3-VL 32B qualitative error-analysis panel from
the primary benchmark predictions, raw responses, test images, and JSON
annotations:

```bash
python 4.utils/create_error_analysis_figure.py
```

The command validates all 402 BCData and 700 SHIDC-B-Ki-67 prediction records,
checks that the displayed cell counts reproduce the stored Ki-67 values, and
writes the PDF, PNG, and selected-case manifest to
`5.results/qwen3vl_32b/error_analysis/`. All input paths are resolved relative
to the repository root. The manifest records the exact Q6_K artifact, its
SHA-256, and the benchmark files used by every panel. An alternative destination
can be selected with `--output-dir`.

---

### `calculate_time_average.py`

Benchmarks execution time and token usage for the supported API-based
Vision-Language Models.

**Usage:**

```bash
python 4.utils/calculate_time_average.py <processed_dataset> <output_parent_dir> [--model <model_id>] [--n <int|all>]
```

**Examples:**

```bash
python 4.utils/calculate_time_average.py 1.data_access/data_sample_BCData/3.data_processed 5.results --model gpt-5.2 --n 10
python 4.utils/calculate_time_average.py 1.data_access/data_sample_SHIDC-B-Ki-67/2.data_processed 5.results --model gemini-3-pro-preview --n all
```

---

### `calculate_time_from_csv.py`

Computes summary statistics of model response time from a CSV containing `response_time_sec`.

**Usage:**

```bash
python 4.utils/calculate_time_from_csv.py <csv_path>
```

**Example:**

```bash
python 4.utils/calculate_time_from_csv.py 5.results/gemma3_4b/bcdata/ki67_results.csv
```

---

### `check_duplicates_in_csv.py`

Verifies the integrity of a CSV file by checking for any duplicate entries.

**Usage:**

```bash
python 4.utils/check_duplicates_in_csv.py <results.csv>
```

**Example:**

```bash
python 4.utils/check_duplicates_in_csv.py 5.results/gpt5.2/bcdata/ki67_results.csv
```

---

### `check_duplicates_in_txt.py`

Verifies the integrity of a TXT file by checking for any duplicate entries.

**Usage:**

```bash
python 4.utils/check_duplicates_in_txt.py <ki67_log.txt>
```

**Example:**

```bash
python 4.utils/check_duplicates_in_txt.py 5.results/gemini3-pro/bcdata/ki67_log.txt
```

---

### `check_range_in_csv.py`

Ensures data completeness within the results CSV by checking a specified range of image IDs.

**Usage:**

```bash
python 4.utils/check_range_in_csv.py <results.csv> <start_id> <end_id>
```

**Example:**

```bash
python 4.utils/check_range_in_csv.py 5.results/qwen3vl_32b/bcdata/ki67_results.csv 0 401
```

---

### `compare_txt_vs_csv.py`

Compares raw `llm_responses.txt` against `ki67_results.csv` to identify non-logged responses.

**Usage:**

```bash
python 4.utils/compare_txt_vs_csv.py <results.csv> <llm_responses.txt>
```

**Example:**

```bash
python 4.utils/compare_txt_vs_csv.py 5.results/gemma3_12b/bcdata/ki67_results.csv 5.results/gemma3_12b/bcdata/llm_responses.txt
```

---

### `count_jsons.py`

Counts the total number of JSON files present within a given directory.

**Usage:**

```bash
python 4.utils/count_jsons.py <folder_with_jsons>
```

**Example:**

```bash
python 4.utils/count_jsons.py 1.data_access/data_sample_BCData/3.data_processed
```

---

### `count_dataset_cells.py`

Validates paired JPG/JSON files and prints image counts, positive cells,
negative cells, total cells, and average cells per image for every complete
train, validation, and test split:

```bash
python 4.utils/count_dataset_cells.py
```

---

### `evaluate_ki67_classification.py`

Classification Metrics Based on Cut-Off Ranges (e.g. Low < 16, Mid <= 30).

Low (Ki-67 $<16\%$), Medium ($16\%\leq$ Ki-67 $<30\%$), and High (Ki-67 $\geq30\%$)

**Usage:**

```bash
python 4.utils/evaluate_ki67_classification.py \
  --gt 1.data_access/data_full_BCData_summary.xlsx \
  --pred \
    5.results/gpt5.2/bcdata/ki67_results.csv \
    5.results/gemini3-pro/bcdata/ki67_results.csv \
    5.results/qwen3vl_32b/bcdata/ki67_results.csv \
    5.results/gemma3_27b/bcdata/ki67_results.csv \
  --labels "GPT-5.2,Gemini 3 Pro,Qwen3-VL-32B,Gemma3-27B" \
  --low 16 --mid 30 \
  --cm-out 5.results/conf_matrix_grid_bcdata.pdf \
  --cm-rows 1 --cm-cols 4
```

---

### `evaluate_ki67_classification_both_datasets.py`

Evaluates Ki-67 classification for two datasets at once (BCData + SHIDC-B-Ki-67) using two models per dataset, and exports a single multi-panel confusion-matrix PDF.

**Usage:**

```bash
python 4.utils/evaluate_ki67_classification_both_datasets.py \
  --gt \
    "1.data_access/data_full_BCData_summary.xlsx" \
    "1.data_access/data_full_SHIDC-B-Ki-67_summary.xlsx" \
  --pred \
    "5.results/gpt5.2/bcdata/ki67_results.csv" \
    "5.results/qwen3vl_32b/bcdata/ki67_results.csv" \
    "5.results/gpt5.2/shid/ki67_results.csv" \
    "5.results/qwen3vl_32b/shid/ki67_results.csv" \
  --labels "GPT-5.2 (BC),Qwen3-VL-32B (BC),GPT-5.2 (SHIDC),Qwen3-VL-32B (SHIDC)" \
  --low 16 --mid 30 \
  --cm-out "5.results/conf_matrix_grid_bcdata_shidc_2gt_4models.pdf" \
  --cm-rows 1 --cm-cols 4
```

---

### `fill_csv_from_txt.py`

Fills missing predictions in a results CSV using the raw `llm_responses.txt` file.

**Usage:**

```bash
python 4.utils/fill_csv_from_txt.py <results.csv> <llm_responses.txt> <json_folder>
```

**Example:**

```bash
python 4.utils/fill_csv_from_txt.py 5.results/gpt5.1/bcdata/ki67_results.csv 5.results/gpt5.1/bcdata/llm_responses.txt 1.data_access/data_sample_BCData/3.data_processed
```

---

### `plot_multiple_models.py`

Generates a consolidated graph visualizing the results from multiple models.

**Usage:**

```bash
python 4.utils/plot_multiple_models.py <csv1> [<csv2> ...] [--rows N] [--cols M] [--out <output.pdf>]
```

**Example:**

```bash
python 4.utils/plot_multiple_models.py \
  5.results/gpt5.2/bcdata/ki67_results.csv \
  5.results/gemini3-pro/bcdata/ki67_results.csv \
  5.results/qwen3vl_32b/bcdata/ki67_results.csv \
  5.results/gemma3_27b/bcdata/ki67_results.csv \
  --rows 1 --cols 4 \
  --out 5.results/ki67_comparison_plot.pdf
```

---

### `verify_images_in_csv.py`

Checks that every image file in a directory is listed in the results CSV.

**Usage:**

```bash
python 4.utils/verify_images_in_csv.py <image_folder> <results.csv>
```

**Example:**

```bash
python 4.utils/verify_images_in_csv.py 1.data_access/data_sample_BCData/3.data_processed 5.results/gpt5.2/bcdata/ki67_results.csv
```

## 5. Results

The `5.results` directory is dedicated to storing the outputs. After running the VLM processing and evaluation, this folder will contain the generated CSV files, logs, raw VLM responses, and the graphical plots.

Per-image `responses/*.json` directories from preprocessing, twelve-shot,
clinical-instruction sensitivity, and QLoRA experiments remain available in
local runs but are excluded from version control. Complete copies are preserved
in the corresponding ZIP archives under `5.results/`.
