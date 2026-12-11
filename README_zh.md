[English](README.md) | **简体中文**

# P2PNet-Pod

面向无人机倾斜影像的田间大豆可见豆荚点式计数项目，包含多视角小区裁剪工具、改进 P2PNet 计数模型以及 368 幅田间点标注数据集。

> **公开说明**：目前公开 `Crops/` 与 `Model/` 模块代码；自建田间数据集（`datasets/`）将在对应论文发表后正式公开，当前在 [datasets/README_zh.md](datasets/README_zh.md) 中提供统计信息与标注格式说明。

## 目录结构

```text
P2PNet-Pod/
├── Crops/       # 多视角无人机倾斜影像小区裁剪工具（plot_crop）
├── Model/       # P2PNet-Pod 计数模型（训练 / 评估 / 推理 / 单测）
├── datasets/    # 田间数据集说明（368 幅影像与 384,855 个点标注，论文发表后公开）
└── LICENSE      # 分层许可协议总说明
```

## 快速开始

### 1. 多视角小区裁剪（`Crops/`）

```bash
cd Crops
pip install -r requirements.txt
pytest tests/
```

输入格式与 `coverage` / `crop` / `qa` 用法见 [Crops/README_zh.md](Crops/README_zh.md)。

### 2. 豆荚点式计数（`Model/`）

```bash
cd Model
pip install -r requirements.txt
pytest tests/

# 训练（在 --data_root 下准备 train.list / val.list）
python train.py \
  --data_root ../datasets \
  --fpn_fusion_levels 2 \
  --context_matching \
  --point_loss conf_weighted \
  --region_scale \
  --aug_hsv --aug_color_jitter --aug_blur \
  --batch_size 8 \
  --epochs 181

# 批量评估（在 --data_root 下准备 test.list）
python eval_batch.py \
  --weight_path ./ckpt/best_mae.pth \
  --data_root ../datasets \
  --list_file test.list \
  --output_dir ./eval_out
```

详见 [Model/README_zh.md](Model/README_zh.md) 与 [datasets/README_zh.md](datasets/README_zh.md)。

## 测试集展示（`Model/vis/`）

73 幅联合测试集评估结果（55 幅自建 + 18 幅 [SoybeanNet](https://www.kaggle.com/datasets/jiajiali/uav-based-soybean-pod-images)，`r=5` 去重）：

| 子集 | 图像数 | 真值点数 | MAE $\downarrow$ | RMSE $\downarrow$ | $R^2$ $\uparrow$ | MAPE (%) $\downarrow$ |
|---|---:|---:|---:|---:|---:|---:|
| 自建数据（`Img*`） | 55 | 62,041 | 207.13 | 284.64 | 0.7898 | 20.20 |
| SoybeanNet（`DJI_*`） | 18 | 37,961 | 232.61 | 296.10 | 0.8811 | 11.97 |
| **总计** | **73** | **100,002** | **213.41** | **287.51** | **0.8730** | **18.17** |

自建测试子集的 12 张代表性预测可视化图见 [Model/vis/](Model/vis/)。

## 许可协议

| 模块 | 目录 | 许可协议 |
|---|---|---|
| 小区裁剪工具 | `Crops/` | [MIT](Crops/LICENSE) |
| 自建数据集 | `datasets/` | [CC BY-NC 4.0](datasets/LICENSE) |
| 计数模型代码 | `Model/` | [P2PNet 协议（仅限学术研究）](Model/LICENSE) |

完整说明见 [LICENSE](LICENSE)。
