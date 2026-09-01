# Qwen3-VL 32B twelve-shot protocol

## Scope

This experiment evaluates Qwen3-VL 32B on all 402 BCData and 700 SHIDC-B-Ki-67 test images. Every request contains twelve expert-labeled demonstrations and one target image. The demonstrations comprise two low, two medium, and two high Ki-67 cases from the training partition of each dataset.

## Demonstration selection

For each dataset and Ki-67 class, the selection procedure retains training images with at least 50 labeled positive-plus-negative cells. It sorts them by the exact expert-derived Ki-67 percentage and filename, then selects the one-third and two-thirds positions. Demonstrations are interleaved by source dataset within each class to avoid placing all examples from one dataset at the end of the context.

The class thresholds are low below 16%, medium from 16% to below 30%, and high from 30% onward. `demonstration_selection.json` records the source partition, counts, labels, percentages, paths, and SHA-256 identities. The evaluator independently rejects any target whose image content matches a demonstration by SHA-256.

## Inputs

- BCData demonstrations: `1.data_access/data_full_BCData/3.data_processed/train`
- SHIDC-B-Ki-67 demonstrations: `1.data_access/data_full_SHIDC-B-Ki-67/2.data_processed/Train`
- BCData targets: `1.data_access/data_full_BCData/3.data_processed/test`
- SHIDC-B-Ki-67 targets: `1.data_access/data_full_SHIDC-B-Ki-67/2.data_processed/Test`

## Configuration

- Model: Qwen3-VL-32B-Instruct Q6_K
- Vision projector: Qwen3-VL-32B-Instruct F16
- LM Studio: 0.3.37+1
- Runtime: llama.cpp CUDA AVX2 1.101.0
- Physical GPU: 3, selected only while explicitly free
- GPU offload: 1.0
- Context length: 16,384
- Images per request: 13
- Clinical instruction pair: 1
- Temperature: 0
- Seed field: omitted
- Maximum output tokens: 1,024
- Internal image limit: 640 pixels
- Maximum attempts per target: 3

The completed twelve-shot run used 2,388 input tokens per request, remaining well below the 16,384-token context. The validated context length was therefore retained instead of reserving additional GPU memory.

## Execution

From the repository root:

```bash
nohup ./Temp/qwen3vl_32b_twelve_shot_100/run_gpu3_background.sh \
  > ./Temp/qwen3vl_32b_twelve_shot_100/background_launcher.log 2>&1 &
echo $! > ./Temp/qwen3vl_32b_twelve_shot_100/background_launcher.pid
```

The launcher waits until physical GPU 3 has at least 48,000 MiB free and 0% utilization. It starts an isolated LM Studio service, processes BCData and SHIDC-B-Ki-67 sequentially, and releases only that service and its model when the queue ends.

## Outputs

- `results/bcdata`
- `results/shid`
- `logs`
- `inventory`
- `validation`
- `status.txt`
