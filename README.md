# Ki-67 Index Prediction in Breast Cancer Histopathology Images Using Open and Closed Vision-Language Models

This repository provides an end-to-end pipeline for a comparative study of Vision-Language Models (VLMs) for automated Ki-67 index estimation from breast cancer histopathology images using **BCData** and **SHIDC-B-Ki-67** datasets.

This work includes **open-source** models and also **closed-source** models.

## Models included in this work

### Closed-source

- **OpenAI:** GPT-5.2, GPT-5.1, GPT-5 mini, GPT-5 nano
- **Google:** Gemini 3 Pro
- **xAI:** Grok-4-0709
- **Anthropic:** Claude Haiku 4.5

### Open-source | Local

- **Qwen3-VL:** 32B / 8B / 4B _(Executed via LM Studio)_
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

Before running the project, it's recommended to set up a dedicated Python virtual environment to manage dependencies.

### 0.1 Create and Activate Virtual Environment

1. **Navigate to the project root directory** in your terminal or command prompt.

2. **Create the virtual environment:**

   ```bash
   python -m venv venv
   ```

3. **Activate the virtual environment:**
   - **On Windows:**
     ```bash
     .\venv\Scripts\activate
     ```
   - **On macOS/Linux:**
     ```bash
     source venv/bin/activate
     ```

### 0.2 Configure your environment variables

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

### 0.3 Install Dependencies

With your virtual environment activated, install all necessary project dependencies:

```bash
pip install -r requirements.txt
```

---

## 1. Data Access

To begin, download the **BCData** and **SHIDC-B-Ki-67** datasets. The `1.data_access/` directory includes all the necessary information and scripts. Please refer to the instructions provided in that folder.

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

---

### 2.2 SHIDC-B-Ki-67

#### 2.2.1 Remove `label_id == 3` and copy images

```bash
python 2.preprocess/3.delete_label_3.py 1.data_access/data_sample_SHIDC-B-Ki-67/1.bare_images/Test 1.data_access/data_sample_SHIDC-B-Ki-67/2.data_processed
```

---

## 3. VLM Processing and Evaluation

The `3.vlm_processing/` directory contains the core logic for evaluating the VLMs.

**Outputs produced:**

- `ki67_results.csv`
- `ki67_log.txt`
- `llm_responses.txt`
- Plots and visualizations.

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
python 3.vlm_processing/main_google.py 1.data_access/data_sample_SHIDC-B-Ki-67/2.data_processed 5.results

# xAI - BCData
python 3.vlm_processing/main_xai.py 1.data_access/data_sample_BCData/3.data_processed 5.results

# Anthropic - SHIDC-B-Ki-67
python 3.vlm_processing/main_anthropic.py 1.data_access/data_sample_SHIDC-B-Ki-67/2.data_processed 5.results
```

---

### Open-Source / Local Models (Type O)

#### 1. Models via Ollama (`evaluation_ollama.py`)

Ensure your Ollama server is running (e.g., on port 11430 or 11431).

**Qwen2.5 VL 32B**

```bash
OLLAMA_HOST=127.0.0.1:11430 ollama pull qwen2.5-vl:32b
OLLAMA_HOST=127.0.0.1:11430 nohup python -u 3.vlm_processing/evaluation_ollama.py \
  1.data_access/data_sample_BCData/3.data_processed \
  5.results \
  --model qwen2.5-vl:32b \
  > 5.results/run_bcdata_qwen2.5_vl_32b.log 2>&1 < /dev/null &
```

**Gemma 3 (27B)**

```bash
OLLAMA_HOST=127.0.0.1:11431 ollama pull gemma3:27b
OLLAMA_HOST=127.0.0.1:11431 nohup python -u 3.vlm_processing/evaluation_ollama.py \
  1.data_access/data_sample_SHIDC-B-Ki-67/2.data_processed \
  5.results \
  --model gemma3:27b \
  > 5.results/run_shid_gemma3_27b.log 2>&1 < /dev/null &
```

**Gemma 3 (12B)**

```bash
OLLAMA_HOST=127.0.0.1:11431 ollama pull gemma3:12b
OLLAMA_HOST=127.0.0.1:11431 nohup python -u 3.vlm_processing/evaluation_ollama.py \
  1.data_access/data_sample_SHIDC-B-Ki-67/2.data_processed \
  5.results \
  --model gemma3:12b \
  > 5.results/run_shid_gemma3_12b.log 2>&1 < /dev/null &
```

**Gemma 3 (4B)**

```bash
OLLAMA_HOST=127.0.0.1:11431 ollama pull gemma3:4b
OLLAMA_HOST=127.0.0.1:11431 nohup python -u 3.vlm_processing/evaluation_ollama.py \
  1.data_access/data_sample_SHIDC-B-Ki-67/2.data_processed \
  5.results \
  --model gemma3:4b \
  > 5.results/run_shid_gemma3_4b.log 2>&1 < /dev/null &
```

**LLaVA-Llama3 8B**

```bash
OLLAMA_HOST=127.0.0.1:11430 ollama pull llava-llama3:8b
OLLAMA_HOST=127.0.0.1:11430 nohup python -u 3.vlm_processing/evaluation_ollama.py \
  1.data_access/data_sample_BCData/3.data_processed \
  5.results \
  --model llava-llama3:8b \
  > 5.results/run_bcdata_llava_llama3.log 2>&1 < /dev/null &
```

#### 2. Qwen3-VL via LM Studio (`evaluation_lmstudio.py`)

These models are executed via LM Studio server.

**Step A: Setup & Model Loading (GUI)**

1.  **Open LM Studio**.
2.  **Search (Pull):** Go to the search tab (magnifying glass) and search for `qwen3-vl`.
    - _Recommendation:_ Look for `qwen/qwen3-vl-32b-instruct` (or 8b/4b).
    - Click "Download" on your preferred quantization.
3.  **Load Server:** Go to the **Local Server** tab.
4.  **Select Model:** In the top dropdown, select the model you just downloaded.
5.  **Start Server:** Click the **"Start Server"** button.
    - Ensure the URL is `http://127.0.0.1:1234` (default).

**Step B: Execution**

Once the server is running in the background, run the Python script:

**Qwen3 VL 32B**

```bash
# BCData
python 3.vlm_processing/evaluation_lmstudio.py 1.data_access/data_sample_BCData/3.data_processed 5.results --model qwen/qwen3-vl-32b

# SHIDC-B-Ki-67
python 3.vlm_processing/evaluation_lmstudio.py 1.data_access/data_sample_SHIDC-B-Ki-67/2.data_processed 5.results --model qwen/qwen3-vl-32b
```

**Qwen3 VL 8B**

```bash
# BCData
python 3.vlm_processing/evaluation_lmstudio.py 1.data_access/data_sample_BCData/3.data_processed 5.results --model qwen/qwen3-vl-8b

# SHIDC-B-Ki-67
python 3.vlm_processing/evaluation_lmstudio.py 1.data_access/data_sample_SHIDC-B-Ki-67/2.data_processed 5.results --model qwen/qwen3-vl-8b
```

**Qwen3 VL 4B**

```bash
# BCData
python 3.vlm_processing/evaluation_lmstudio.py 1.data_access/data_sample_BCData/3.data_processed 5.results --model qwen/qwen3-vl-4b

# SHIDC-B-Ki-67
python 3.vlm_processing/evaluation_lmstudio.py 1.data_access/data_sample_SHIDC-B-Ki-67/2.data_processed 5.results --model qwen/qwen3-vl-4b
```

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

### `calculate_time_average.py`

Benchmarks execution time and token usage for any supported Vision-Language Model (VLM).

**Usage:**

```bash
python 4.utils/calculate_time_average.py <processed_dataset> <output_parent_dir> [--model <model_id>] [--n <int|all>]
```

**Examples:**

```bash
python 4.utils/calculate_time_average.py 1.data_access/data_sample_BCData/3.data_processed 5.results --model gpt-5.2 --n 10
python 4.utils/calculate_time_average.py 1.data_access/data_sample_SHIDC-B-Ki-67/2.data_processed 5.results --model gemini-3-pro --n all
python 4.utils/calculate_time_average.py 1.data_access/data_sample_BCData/3.data_processed 5.results --model qwen2.5-vl:32b --n all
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
python 4.utils/check_duplicates_in_txt.py 5.results/gemini3-pro/BCData/ki67_log.txt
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
python 4.utils/check_range_in_csv.py 5.results/qwen3vl_32b/bcdata/ki67_results.csv 0 400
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
python 4.utils/fill_csv_from_txt.py 5.results/gpt5.1/bcdata/ki67_results.csv 5.results/gpt5.1/bcdata/llm_responses.txt 1.data_access/data_sample/3.data_processed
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
