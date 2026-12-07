**English** | [简体中文](README_zh.md)

# Multi-View UAV Oblique Plot Cropping (`plot_crop`)

Lightweight toolkit for multi-view frame selection, lens undistortion, and field plot cropping from oblique UAV imagery.

## Structure

```text
Crops/
├── plot_crop/           # geo / camera / plot / index / select / crop / cli
├── tests/               # Unit and synthetic end-to-end tests
├── vis/                 # 4-view crop showcase (sample_plot_{h,q,y,z}.jpg)
├── requirements.txt
└── LICENSE
```

## Pipeline

1. **Aerial Triangulation (recommended before running)**: Refine onboard POS (`Lat`, `Lon`, `AbsAlt`, `Yaw`, `Pitch`, `Roll`) with GCPs/RTK via COLMAP/OpenDroneMap to align poses to the plot datum, then update `metadata.csv`.
2. **`coverage`**: Project 3D plot corners into nearby frames (`--max-dist`), filter by visibility/size/margin, score views, and deduplicate across azimuth bins.
3. **`crop`**: Undistort selected frames, crop the expanded bounding box (`--margin`, default `120`), optionally apply a plot polygon mask (`--no-mask` disables), and save sidecar `.json`.
4. **`qa`**: Render projected corners and plot boundaries onto undistorted full frames.

## Installation

```bash
pip install -r requirements.txt
```

## Input Format

> All numeric coordinates and poses in the examples below are synthetic.

**1. Frame Metadata CSV (`--meta`)** — images are resolved as `{img_root}/{area}/{camera}/{FileName}`; `DewarpData` is `{date};{fx},{fy},{cx_offset},{cy_offset},{k1},{k2},{p1},{p2},{k3}`:

```csv
area,camera,FileName,Lat,Lon,AbsAlt,Yaw,Pitch,Roll,ImageWidth,ImageHeight,DewarpData
0001,h,frame_h.JPG,31.500100,120.000100,22.0,0.0,-50.0,0.0,6000,4000,"2025-01-01;9000.0,9000.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0"
```

**2. Plot Boundary CSV (`--plots`)** — Gauss-Kruger meters, supporting explicit 4 corners (`sw`/`se`/`ne`/`nw`) or `min/max` bounding columns:

```csv
plot_id,row,col,nw_e,nw_n,nw_z,sw_e,sw_n,sw_z,se_e,se_n,se_z,ne_e,ne_n,ne_z,center_e,center_n,center_z
sample_plot,1,1,499998.8,3500001.5,10.0,499998.8,3499998.5,10.0,500001.2,3499998.5,10.0,500001.2,3500001.5,10.0,500000.0,3500000.0,10.0
```

## Usage

```bash
# Coverage & view selection
python -m plot_crop.cli coverage \
  --meta metadata.csv --plots plots.csv --img-root raw_images \
  --out ./outputs/coverage --lon0 120.0

# Multi-view cropping (best view per camera)
python -m plot_crop.cli crop \
  --meta metadata.csv --plots plots.csv --img-root raw_images \
  --out ./outputs/crops --plot-ids sample_plot --lon0 120.0 \
  --margin 120 --flat --no-mask

# QA overlays
python -m plot_crop.cli qa \
  --meta metadata.csv --plots plots.csv --img-root raw_images \
  --out ./outputs/qa --plot-ids sample_plot --lon0 120.0

# Unit tests
pytest tests/
```

## Showcase & License

- `vis/sample_plot_{h,q,y,z}.jpg`: Example 4-view crops (metadata stripped).
- Licensed under the [MIT License](LICENSE).
