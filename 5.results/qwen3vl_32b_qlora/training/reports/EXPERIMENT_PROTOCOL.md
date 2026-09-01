# Experiment Protocol

## Objective

Adapt Qwen3-VL 32B Instruct to estimate the Ki-67 proliferation index from IHC
images while preserving the official test partitions for the final comparison.

## Supervision

Each example contains one RGB image, Instruction 1, and an assistant target reconstructed
from the cell annotations. The target records positive cells, negative cells, the
calculation, and the Ki-67 percentage. Clinical instruction and image tokens are
masked from the loss. Only assistant response tokens contribute to optimization.

## Configuration

- Base model: `Qwen/Qwen3-VL-32B-Instruct`.
- Quantized training load: 4-bit NF4 with double quantization and FP16 compute.
- Adapter: LoRA over language-model `q_proj`, `k_proj`, `v_proj`, and `o_proj`.
- LoRA rank: 8. Alpha: 16. Dropout: 0.05.
- Epochs: 3.
- Effective batch size: 4 through batch size 1 and gradient accumulation 4.
- Optimizer: paged AdamW 8-bit.
- Learning rate: 0.0001 with cosine schedule and 0.1 warmup ratio.
- Seed: 64.
- Image budget: 3,136 to 50,176 pixels.
- Maximum multimodal sequence length: 1,536 tokens.
- Hardware assignment: physical GPU 3 only.

## Validation And Checkpoints

The combined 464-image validation partition is evaluated after each epoch using
teacher-forced assistant-token loss. One checkpoint is saved after each epoch, with
at most three checkpoints retained. Live state is written atomically after every
optimizer step and every five validation batches.
