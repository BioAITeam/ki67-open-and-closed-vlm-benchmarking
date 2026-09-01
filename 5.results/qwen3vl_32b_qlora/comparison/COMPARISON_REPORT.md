# Qwen3-VL 32B: benchmark vs. twelve-shot vs. QLoRA

All metrics use the same held-out test images and two-decimal reference Ki-67 values.
Absolute errors are compared with Friedman and paired Wilcoxon tests. Classification correctness is compared with Cochran's Q and exact McNemar tests. Pairwise p-values use Holm correction within each dataset and endpoint.

## bcdata

| Condition | R2 | MAE | RMSE | Accuracy | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Benchmark | 0.7953 | 6.8213 | 9.5375 | 0.8134 | 0.7706 |
| Twelve-shot | 0.8621 | 5.7093 | 7.8263 | 0.8209 | 0.8031 |
| QLoRA | 0.7945 | 6.1028 | 9.5550 | 0.8408 | 0.8144 |

### Omnibus tests

- Friedman (absolute_error): p = 0.044427.
- Cochran_Q (classification_correctness): p = 0.375387.

### Pairwise tests

- benchmark vs. twelve_shot, Wilcoxon_signed_rank: raw p = 0.0106498, Holm p = 0.0212996.
- benchmark vs. twelve_shot, McNemar_exact: raw p = 0.794844, Holm p = 0.794844.
- benchmark vs. qlora, Wilcoxon_signed_rank: raw p = 0.00317416, Holm p = 0.00952247.
- benchmark vs. qlora, McNemar_exact: raw p = 0.241645, Holm p = 0.724934.
- twelve_shot vs. qlora, Wilcoxon_signed_rank: raw p = 0.480787, Holm p = 0.480787.
- twelve_shot vs. qlora, McNemar_exact: raw p = 0.389052, Holm p = 0.778105.

## shid

| Condition | R2 | MAE | RMSE | Accuracy | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Benchmark | 0.3493 | 13.8304 | 20.1475 | 0.6171 | 0.5857 |
| Twelve-shot | 0.4565 | 12.4393 | 18.4139 | 0.6729 | 0.6613 |
| QLoRA | 0.5785 | 9.7082 | 16.2157 | 0.7657 | 0.7355 |

### Omnibus tests

- Friedman (absolute_error): p = 4.94304e-19.
- Cochran_Q (classification_correctness): p = 2.10572e-12.

### Pairwise tests

- benchmark vs. twelve_shot, Wilcoxon_signed_rank: raw p = 2.27298e-07, Holm p = 2.27298e-07.
- benchmark vs. twelve_shot, McNemar_exact: raw p = 0.00280273, Holm p = 0.00280273.
- benchmark vs. qlora, Wilcoxon_signed_rank: raw p = 8.778e-20, Holm p = 2.6334e-19.
- benchmark vs. qlora, McNemar_exact: raw p = 1.15292e-11, Holm p = 3.45875e-11.
- twelve_shot vs. qlora, Wilcoxon_signed_rank: raw p = 7.55876e-14, Holm p = 1.51175e-13.
- twelve_shot vs. qlora, McNemar_exact: raw p = 1.10099e-05, Holm p = 2.20197e-05.

## Interpretation boundary

The benchmark and twelve-shot conditions used the Q6_K GGUF model through LM Studio. QLoRA inference used the Hugging Face base model loaded in 4-bit NF4 with the trained adapter. Consequently, the QLoRA comparison measures the resulting adapted runtime as a whole and does not isolate adaptation from the quantization/runtime change.
