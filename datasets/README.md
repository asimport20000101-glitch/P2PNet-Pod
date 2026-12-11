**English** | [简体中文](README_zh.md)

# Field Soybean Visible Pod Dataset (`datasets/`)

Self-built oblique UAV field soybean point-annotation dataset (~12 m altitude, covering upright, lodged, dry-stalk, and weed-interference plots).

> **Availability**: The field images (`Img001.jpg` – `Img368.jpg`) and point annotations (`Img001.txt` – `Img368.txt`) will be publicly released upon publication of the associated paper. This directory currently provides dataset statistics and format documentation for reference.

## Statistics

| Images | Total Points | Mean | Median | Min–Max |
|---:|---:|---:|---:|---:|
| 368 | 384,855 | 1,045.8 | 995.0 | 148–3,862 |

## Format

- **Images**: `Img001.jpg` – `Img368.jpg` (width `428–2143 px`, height `285–1429 px`, EXIF/GPS/XMP stripped).
- **Labels**: `Img001.txt` – `Img368.txt`, one visible pod center `x y` per line.
- **Usage with `Model/`**: Create custom `train.list` / `val.list` / `test.list` (`ImgXXX.jpg ImgXXX.txt` per line); external data such as [SoybeanNet](https://www.kaggle.com/datasets/jiajiali/uav-based-soybean-pod-images) can be combined in the same format.

## License

Released under [CC BY-NC 4.0](LICENSE).
