**English** | [简体中文](README_zh.md)

# Field Soybean Visible Pod Dataset (`datasets/`)

Self-built oblique UAV field soybean point-annotation dataset (~12 m altitude, covering upright, lodged, dry-stalk, and weed-interference plots).

## Statistics

| Split | Images | Total Points | Mean | Median | Min–Max |
|---|---:|---:|---:|---:|---:|
| `train.list` | 256 | 263,140 | 1,027.9 | 1,008.5 | 148–3,862 |
| `val.list` | 57 | 59,674 | 1,046.9 | 986.0 | 230–2,213 |
| `test.list` | 55 | 62,041 | 1,128.0 | 983.0 | 210–3,089 |
| **Total** | **368** | **384,855** | **1,045.8** | **995.0** | **148–3,862** |

## Format

- **Images**: `Img001.jpg` – `Img368.jpg` (width `428–2143 px`, height `285–1429 px`, EXIF/GPS/XMP stripped).
- **Labels**: `Img001.txt` – `Img368.txt`, one visible pod center `x y` per line.
- **Lists**: `train.list` / `val.list` / `test.list`, one `ImgXXX.jpg ImgXXX.txt` pair per line (external datasets such as [SoybeanNet](https://www.kaggle.com/datasets/jiajiali/uav-based-soybean-pod-images) can be appended in the same format).

## License

Released under [CC BY-NC 4.0](LICENSE).
