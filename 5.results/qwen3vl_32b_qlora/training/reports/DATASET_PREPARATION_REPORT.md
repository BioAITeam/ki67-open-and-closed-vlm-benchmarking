# Dataset Preparation Report

- Seed: `64`
- Training samples: `2128`
- Validation samples: `464`
- Test images used for training or validation: `0`
- Cross-split SHA-256 overlaps: `0`

| Dataset | Train | Validation | Test reserved |
|---|---:|---:|---:|
| BCData | 803 | 133 | 402 |
| SHIDC-B-Ki-67 | 1325 | 331 | 700 |

The manifests contain the image path, annotation path, cell counts, Ki-67 target,
clinical instruction messages, target assistant response, source split, and SHA-256 hashes for
every supervised sample. Training order uses seed 64. Validation order uses seed 65.
