[English](README.md) | **简体中文**

# 田间大豆可见豆荚点标注数据集（`datasets/`）

基于约 12 m 航高无人机倾斜影像构建的自建田间大豆点标注数据集，覆盖常规冠层及倒伏、枯枝、杂草干扰等复杂小区场景。

> **公开说明**：本数据集的田间影像（`Img001.jpg` – `Img368.jpg`）与点标注文件（`Img001.txt` – `Img368.txt`）将在对应论文发表后正式公开。当前目录提供数据集统计信息与标注格式说明，供参考及组织同格式自定义数据使用。

## 数据统计

| 图像数 | 标注总点数 | 均值 | 中位数 | 范围 |
|---:|---:|---:|---:|---:|
| 368 | 384,855 | 1,045.8 | 995.0 | 148–3,862 |

## 数据格式

- **影像**：`Img001.jpg` – `Img368.jpg`（宽 `428–2143 px`，高 `285–1429 px`，已清除 EXIF/GPS/XMP 元数据）。
- **标注**：`Img001.txt` – `Img368.txt`，每行一个可见豆荚中心像素坐标 `x y`。
- **配合 `Model/` 使用**：按需自行构建 `train.list` / `val.list` / `test.list`（每行 `ImgXXX.jpg ImgXXX.txt`），也可按相同格式合并 [SoybeanNet](https://www.kaggle.com/datasets/jiajiali/uav-based-soybean-pod-images) 等外部数据。

## 许可协议

采用 [CC BY-NC 4.0](LICENSE) 协议发布。
