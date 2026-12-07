[English](README.md) | **简体中文**

# P2PNet-Pod（模型）

基于 **P2PNet**（`VGG16-BN` + 2 层 FPN）的田间大豆可见豆荚点式计数模型，集成情景感知多因子匹配、置信度加权定位损失、逐区 Logit 缩放（RLS）与近邻贪心去重后处理。

## 目录结构

```text
Model/
├── train.py / engine.py       # 训练与验证（32 倍数填充与越界裁剪）
├── eval_batch.py              # 批量权重评估（支持阈值与去重半径扫描）
├── run_test.py                # 单图推理
├── models/                    # backbone / fpn / matcher / region_scaling / p2pnet
├── crowd_datasets/SHHA/       # 数据集加载与数据增强
├── util/misc.py               # 批处理对齐、32 倍数填充与工具函数
├── tests/                     # 单元测试（匹配、定位损失、RLS）
├── vis/                       # 测试集展示（12 张可视化图、73 份点明细与汇总表）
├── requirements.txt
└── LICENSE
```

## 核心组件

- **主干与 2 层 FPN**（`models/backbone.py`、`models/fpn.py`）：`VGG16-BN` + `C4 + C5 -> P4`（步长 8），32 倍数零填充。
- **情景感知匹配**（`models/matcher.py`，`--context_matching`）：联合分类置信度、不确定性加权距离 $D_p(1 + \phi(1 - p_{\text{fg}}))$ 与 KNN 局部密度惩罚 $1 - \exp(-\lambda|\rho_q - \rho_t|)$。
- **置信度加权定位损失**（`models/p2pnet.py`，`--point_loss conf_weighted`）：以前景 softmax 置信度加权坐标平方误差并归一化。
- **逐区 Logit 缩放**（`models/region_scaling.py`，`--region_scale`）：$4 \times 4$ 区域池化预测缩放因子 $\tau \ge 1$ 缩放分类 logits。
- **近邻贪心去重**（`eval_batch.py`，`--dedup_radii 5`）：对原图内 `score > 0.5` 候选点按置信度降序执行 `5 px` k-d tree 去重。

## 使用说明

```bash
pip install -r requirements.txt
pytest tests/
```

在 `--data_root`（默认 `../datasets`）下自行准备 `train.list`、`val.list` 与 `test.list`，每行格式为 `图像 标注`（`.txt` 每行一个 `x y` 坐标）：

```bash
# 训练
python train.py \
  --data_root ../datasets \
  --fpn_fusion_levels 2 \
  --context_matching \
  --point_loss conf_weighted \
  --region_scale \
  --aug_hsv --aug_color_jitter --aug_blur \
  --batch_size 8 --epochs 181 \
  --output_dir ./log --checkpoints_dir ./ckpt --tensorboard_dir ./runs

# 批量评估（自动识别权重中的 FPN 层数与 RLS；输出 CSV/JSON）
python eval_batch.py \
  --weight_path ./ckpt/best_mae.pth \
  --data_root ../datasets --list_file test.list \
  --output_dir ./eval_out --threshold 0.5 --dedup_radii 5

# 单图推理
python run_test.py \
  --img_path ../datasets/Img001.jpg \
  --weight_path ./ckpt/best_mae.pth \
  --output_dir ./infer_out --threshold 0.5 --dedup_radius 5
```

## 测试集展示（`vis/`）

**73** 幅联合测试集评估结果展示（55 幅自建 + 18 幅 [SoybeanNet](https://www.kaggle.com/datasets/jiajiali/uav-based-soybean-pod-images)，`threshold = 0.5`，真值均值 `1369.89`）：

| 后处理方式 | MAE | RMSE | $R^2$ | MAPE (%) | 预测均值 |
|---|---:|---:|---:|---:|---:|
| 无去重（`r0`） | 214.79 | 289.57 | 0.8712 | 18.28 | 1344.96 |
| 贪心近邻去重（`r5`） | **213.41** | **287.51** | **0.8730** | **18.17** | 1312.67 |

- `vis/Img*_pred<N>.jpg`：自建测试子集 12 张代表性可视化展示图。
- `vis/points/<name>.csv`、`vis/summary.csv`、`vis/summary.json`：全部 73 张测试图候选点明细（`x, y, score, kept_r5`）与整体指标。

## 致谢与许可

基于 [P2PNet](https://arxiv.org/abs/2107.12746)（Song et al., ICCV 2021）开发，**仅限学术研究使用**，详见 [LICENSE](LICENSE)。
