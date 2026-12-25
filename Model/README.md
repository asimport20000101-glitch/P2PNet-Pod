**English** | [简体中文](README_zh.md)

# P2PNet-Pod (Model)

Point-based field soybean visible pod counting model built on **P2PNet** (`VGG16-BN` + 2-level FPN), integrating context-aware Hungarian matching, confidence-weighted localization loss, region-wise logit scaling (RLS), and radius-based greedy deduplication.

## Structure

```text
Model/
├── train.py / engine.py       # Training & validation (block-32 padding + clipping)
├── eval_batch.py              # Batch checkpoint evaluation (threshold & dedup sweep)
├── run_test.py                # Single-image inference
├── models/                    # backbone, fpn, matcher, region_scaling, p2pnet
├── crowd_datasets/SHHA/       # Dataset loader & augmentations
├── util/misc.py               # Collation, block-32 padding, distributed helpers
├── tests/                     # Unit tests (matching, point loss, RLS)
├── vis/                       # 12 qualitative images + vis/infer/ (73 per-image prediction CSVs)
├── requirements.txt
└── LICENSE
```

## Key Components

- **Backbone & 2-Level FPN** (`models/backbone.py`, `models/fpn.py`): `VGG16-BN` + `C4 + C5 -> P4` (stride 8) with block-32 zero-padding.
- **Context-Aware Matching** (`models/matcher.py`, `--context_matching`): Classification cost + uncertainty-weighted distance $D_p(1 + \phi(1 - p_{\text{fg}}))$ + KNN density difference penalty $1 - \exp(-\lambda|\rho_q - \rho_t|)$.
- **Confidence-Weighted Point Loss** (`models/p2pnet.py`, `--point_loss conf_weighted`): Foreground-confidence weighted squared coordinate error normalized by total matched confidence.
- **Region-Wise Logit Scaling** (`models/region_scaling.py`, `--region_scale`): $4 \times 4$ pooled spatial temperature $\tau \ge 1$ scaling per-anchor logits.
- **Greedy Radius Deduplication** (`eval_batch.py`, `--dedup_radii 5`): Score-descending k-d tree NMS within `5 px` on in-bounds points (`score > 0.5`).

## Usage

```bash
pip install -r requirements.txt
pytest tests/
```

Prepare `train.list`, `val.list`, and `test.list` under `--data_root` (see [datasets/README.md](../datasets/README.md); custom data or [SoybeanNet](https://www.kaggle.com/datasets/jiajiali/uav-based-soybean-pod-images) in the same format can be used directly), with one `image label` pair per line (each `.txt` stores one `x y` point per line):

```bash
# Train
python train.py \
  --data_root ../datasets \
  --fpn_fusion_levels 2 \
  --context_matching \
  --point_loss conf_weighted \
  --region_scale \
  --aug_hsv --aug_color_jitter --aug_blur \
  --batch_size 8 --epochs 181 \
  --output_dir ./log --checkpoints_dir ./ckpt --tensorboard_dir ./runs

# Batch evaluation (auto-detects FPN levels and RLS from checkpoint; outputs CSV/JSON)
python eval_batch.py \
  --weight_path ./ckpt/best_mae.pth \
  --data_root ../datasets --list_file test.list \
  --output_dir ./eval_out --threshold 0.5 --dedup_radii 5

# Single-image inference
python run_test.py \
  --img_path /path/to/image.jpg \
  --weight_path ./ckpt/best_mae.pth \
  --output_dir ./infer_out --threshold 0.5 --dedup_radius 5
```

## Showcase (`vis/`)

Test-set showcase on **73** combined images (55 self-built + 18 [SoybeanNet](https://www.kaggle.com/datasets/jiajiali/uav-based-soybean-pod-images), `threshold = 0.5`, `mean_gt = 1369.89`):

| Post-Processing | MAE | RMSE | $R^2$ | MAPE (%) | Mean Pred |
|---|---:|---:|---:|---:|---:|
| None (`r0`) | 214.79 | 289.57 | 0.8712 | 18.28 | 1344.96 |
| Greedy NMS (`r5`) | **213.41** | **287.51** | **0.8730** | **18.17** | 1312.67 |

- `vis/Img*_pred<N>.jpg`: 12 representative qualitative predictions from the self-built test subset.
- `vis/infer/*.csv`: Per-image deduplicated (`r=5`, `score > 0.5`) predicted pod coordinates and confidences (`x,y,confidence`) for all **73** combined test images (`55` `Img*.csv` + `18` `DJI_*.csv`).

## Acknowledgements & License

Built upon [P2PNet](https://arxiv.org/abs/2107.12746) (Song et al., ICCV 2021). Strictly for **academic research only** — see [LICENSE](LICENSE).
