**English** | [简体中文](README_zh.md)

# P2PNet-Pod

Point-based field soybean visible pod counting from oblique UAV imagery, including a multi-view plot cropping toolkit, an improved P2PNet counting model, and a 368-image annotated field dataset.

> **Release Status**: The `Crops/` and `Model/` codebases are publicly available. The field dataset (`datasets/`) will be publicly released upon publication of the associated paper; dataset statistics and annotation format are documented in [datasets/README.md](datasets/README.md).

## Structure

```text
P2PNet-Pod/
├── Crops/       # Multi-view oblique UAV plot cropping toolkit (`plot_crop`)
├── Model/       # P2PNet-Pod counting model (train / eval / inference / tests)
├── datasets/    # Field dataset documentation (368 images & 384,855 points; to be released after paper publication)
└── LICENSE      # Component licensing summary
```

## Quick Start

### 1. Plot Cropping (`Crops/`)

```bash
cd Crops
pip install -r requirements.txt
pytest tests/
```

See [Crops/README.md](Crops/README.md) for input schemas and `coverage` / `crop` / `qa` commands.

### 2. Pod Counting (`Model/`)

```bash
cd Model
pip install -r requirements.txt
pytest tests/

# Train (prepare train.list / val.list under --data_root)
python train.py \
  --data_root ../datasets \
  --fpn_fusion_levels 2 \
  --context_matching \
  --point_loss conf_weighted \
  --region_scale \
  --aug_hsv --aug_color_jitter --aug_blur \
  --batch_size 8 \
  --epochs 181

# Evaluate (prepare test.list under --data_root)
python eval_batch.py \
  --weight_path ./ckpt/best_mae.pth \
  --data_root ../datasets \
  --list_file test.list \
  --output_dir ./eval_out
```

See [Model/README.md](Model/README.md) and [datasets/README.md](datasets/README.md) for details.

## Test-Set Showcase (`Model/vis/`)

Results on 73 combined test images (55 self-built + 18 [SoybeanNet](https://www.kaggle.com/datasets/jiajiali/uav-based-soybean-pod-images), `r=5` dedup):

| Subset | Images | GT Pods | MAE $\downarrow$ | RMSE $\downarrow$ | $R^2$ $\uparrow$ | MAPE (%) $\downarrow$ |
|---|---:|---:|---:|---:|---:|---:|
| Ours (`Img*`) | 55 | 62,041 | 207.13 | 284.64 | 0.7898 | 20.20 |
| SoybeanNet (`DJI_*`) | 18 | 37,961 | 232.61 | 296.10 | 0.8811 | 11.97 |
| **Total** | **73** | **100,002** | **213.41** | **287.51** | **0.8730** | **18.17** |

Representative qualitative predictions from the self-built test subset (12 images) are provided in [Model/vis/](Model/vis/).

## License

| Component | Path | License |
|---|---|---|
| Plot Cropping | `Crops/` | [MIT](Crops/LICENSE) |
| Field Dataset | `datasets/` | [CC BY-NC 4.0](datasets/LICENSE) |
| Counting Model | `Model/` | [P2PNet License (Academic Research Only)](Model/LICENSE) |

See [LICENSE](LICENSE) for full details.
