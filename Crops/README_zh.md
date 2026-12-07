[English](README.md) | **简体中文**

# 多视角无人机倾斜影像小区裁剪（`plot_crop`）

基于相机位姿、镜头畸变参数与小区地理坐标，实现候选帧筛选、镜头去畸变与多视角小区裁剪的轻量化工具包。

## 目录结构

```text
Crops/
├── plot_crop/           # geo / camera / plot / index / select / crop / cli
├── tests/               # 单元测试与合成数据端到端测试
├── vis/                 # 四视角裁剪展示图（sample_plot_{h,q,y,z}.jpg）
├── requirements.txt
└── LICENSE
```

## 流程说明

1. **空三预处理（推荐）**：先使用 COLMAP / OpenDroneMap 等结合 GCP/RTK 精化外参（`Lat`, `Lon`, `AbsAlt`, `Yaw`, `Pitch`, `Roll`），消除 POS 基准偏差后更新 `metadata.csv`。
2. **`coverage`**：将小区三维角点投影至 `--max-dist` 内候选帧，按可见性/尺寸/边距过滤并多因子打分、方位角分桶去冗。
3. **`crop`**：对选中原帧去畸变，按外接框外扩 `--margin`（默认 `120` px）裁剪，可选四边形掩膜（`--no-mask` 关闭）并输出同名 `.json`。
4. **`qa`**：在去畸变整图上叠加投影角点与小区边界，用于对齐抽检。

## 环境安装

```bash
pip install -r requirements.txt
```

## 输入格式

> 以下示例中的坐标与位姿均为虚拟示例值。

**1. 帧元数据表（`--meta`）**——原图路径按 `{img_root}/{area}/{camera}/{FileName}` 解析；`DewarpData` 格式为 `{date};{fx},{fy},{cx_offset},{cy_offset},{k1},{k2},{p1},{p2},{k3}`：

```csv
area,camera,FileName,Lat,Lon,AbsAlt,Yaw,Pitch,Roll,ImageWidth,ImageHeight,DewarpData
0001,h,frame_h.JPG,31.500100,120.000100,22.0,0.0,-50.0,0.0,6000,4000,"2025-01-01;9000.0,9000.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0"
```

**2. 小区边界表（`--plots`）**——高斯-克吕格平面坐标（米），支持显式四角点（`sw`/`se`/`ne`/`nw`）或矩形范围字段：

```csv
plot_id,row,col,nw_e,nw_n,nw_z,sw_e,sw_n,sw_z,se_e,se_n,se_z,ne_e,ne_n,ne_z,center_e,center_n,center_z
sample_plot,1,1,499998.8,3500001.5,10.0,499998.8,3499998.5,10.0,500001.2,3499998.5,10.0,500001.2,3500001.5,10.0,500000.0,3500000.0,10.0
```

## 使用命令

```bash
# 覆盖评估与视角筛选
python -m plot_crop.cli coverage \
  --meta metadata.csv --plots plots.csv --img-root raw_images \
  --out ./outputs/coverage --lon0 120.0

# 多视角小区裁剪（每视角取最优帧）
python -m plot_crop.cli crop \
  --meta metadata.csv --plots plots.csv --img-root raw_images \
  --out ./outputs/crops --plot-ids sample_plot --lon0 120.0 \
  --margin 120 --flat --no-mask

# QA 边界抽检图
python -m plot_crop.cli qa \
  --meta metadata.csv --plots plots.csv --img-root raw_images \
  --out ./outputs/qa --plot-ids sample_plot --lon0 120.0

# 单元测试
pytest tests/
```

## 展示与许可

- `vis/sample_plot_{h,q,y,z}.jpg`：示例小区四视角裁剪展示（已清除元数据）。
- 采用 [MIT 许可协议](LICENSE)。
