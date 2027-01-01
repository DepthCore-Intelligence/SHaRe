<div align="center">

<h1>SHaRe: Stereo 3D Hand Reconstruction<br>from Egocentric Videos in the Wild</h1>

<p>
  Xinhai Chang<sup>1,2</sup>&nbsp;&nbsp;
  Ziyi Zhao<sup>1</sup>&nbsp;&nbsp;
  Yang Bai<sup>1</sup>&nbsp;&nbsp;
  Tianle Chen<sup>1,2</sup>&nbsp;&nbsp;
  Tianyi Yang<sup>1,2</sup><br>
  Yuehan Liu<sup>1</sup>&nbsp;&nbsp;
  Yuluyang Xie<sup>1</sup>&nbsp;&nbsp;
  Jiaheng Li<sup>1,2</sup>&nbsp;&nbsp;
  Wenzheng Chen<sup>1,2&dagger;</sup>
</p>

<p>
  <sup>1</sup>Peking University &nbsp;&nbsp;&nbsp;
  <sup>2</sup>DepthCore &nbsp;&nbsp;&nbsp;
  <sup>&dagger;</sup>Corresponding author
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.49221"><img alt="Paper" src="https://img.shields.io/badge/Paper-arXiv-b31b1b"></a>
  <a href="https://depthcore-intelligence.github.io/SHaRe/"><img alt="Project website" src="https://img.shields.io/badge/Project-Website-1f6feb"></a>
  <a href="https://huggingface.co/WalkerCH/SHaRe"><img alt="Models" src="https://img.shields.io/badge/Models-Hugging%20Face-ffd21e"></a>
</p>

<p align="center">
  <img src="assets/teaser.png" width="100%" alt="SHaRe hand reconstructions from egocentric video">
</p>

</div>

**SHaRe** reconstructs the wearer’s hands from stereo or monocular video. It returns 3D joints and a MANO mesh for each hand, in metres relative to the left camera.

## Installation

Use Python 3.11 or later with PyTorch 2.4 or later.

```bash
git clone https://github.com/DepthCore-Intelligence/SHaRe.git
cd SHaRe
python -m pip install -e .
python -m pip install git+https://github.com/facebookresearch/dinov3.git
```

Download the [MANO hand models](https://mano.is.tue.mpg.de/) and place `MANO_LEFT.pkl` and `MANO_RIGHT.pkl` in `assets/mano/`.

## Models

| Model | Input | Depth estimator |
| --- | --- | --- |
| [SHaRe](https://huggingface.co/WalkerCH/SHaRe/tree/main/dense) | Stereo or monocular video | [StereoViT](https://github.com/cvg/stereovit) for stereo |
| [SHaRe Sparse](https://huggingface.co/WalkerCH/SHaRe/tree/main/sparse) | Stereo video | None |

For dense stereo, install StereoViT and download SHaRe.

```bash
python -m pip install git+https://github.com/cvg/stereovit.git
hf download WalkerCH/SHaRe --include "dense/*" --local-dir checkpoints
```

## Inference

### Stereo video

Use synchronized, undistorted videos. Set `K_l` and `K_r` to the camera intrinsics in pixels and `T_r2l` to the right-to-left rigid transform with translation in metres. For example, a rectified pair with a 65 mm baseline could use this `calib.json`.

```json
{
  "K_l": [[360, 0, 256], [0, 360, 192], [0, 0, 1]],
  "K_r": [[360, 0, 256], [0, 360, 192], [0, 0, 1]],
  "T_r2l": [[1, 0, 0, 0.065], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
}
```

```bash
python scripts/infer_video.py --ckpt checkpoints/dense \
  --left-video left.mp4 --right-video right.mp4 --calib calib.json \
  --rectify-stereo --out-npz hands.npz --out-video overlay.mp4
```

For sparse stereo, download `sparse/*` with the same `hf download` command and change `--ckpt` to `checkpoints/sparse`.

### Monocular video

Use the dense checkpoint with the left camera intrinsics. This mode skips StereoViT.

```bash
python scripts/infer_video.py --ckpt checkpoints/dense \
  --left-video left.mp4 --calib calib.json \
  --mode mono_left --backend none --out-npz hands_mono.npz
```

### Python

Pass RGB arrays of shape `(N, H, W, 3)` and dtype `uint8`. Set `fps` to the capture rate.

```python
from share import SHaReRunner

model = SHaReRunner("checkpoints/dense", device="cuda:0")
hands = model.predict_clip(
    left_rgb=left_rgb, right_rgb=right_rgb,
    K_l=K_l, K_r=K_r, T_r2l=T_r2l,
    mode="clean", fps=30.0, rectify_stereo=True,
)
```

### Outputs

The Python API and NPZ files use the same hand order, left then right.

| Field | Shape | Description |
| --- | --- | --- |
| `joints_op21` | `(N, 2, 21, 3)` | 3D joints in OpenPose order |
| `verts` | `(N, 2, 778, 3)` | MANO mesh vertices |
| `score` | `(N, 2)` | Hand presence probability |
| `valid` | `(N, 2)` | Hand presence mask |

## Evaluation

See the [paper](https://arxiv.org/abs/2612.49221) for the benchmark protocols and [share/metrics.py](share/metrics.py) for the 3D metrics. For [Human-1M Glove](https://huggingface.co/datasets/WalkerCH/Human-1M-Glove), see the [evaluation command](benchmarks/val_glove/README.md).

## Citation

```bibtex
@misc{chang2026share,
  title  = {{SHaRe}: Stereo {3D} Hand Reconstruction
            from Egocentric Videos in the Wild},
  author = {Xinhai Chang and Ziyi Zhao and Yang Bai and
            Tianle Chen and Tianyi Yang and Yuehan Liu and
            Yuluyang Xie and Jiaheng Li and Wenzheng Chen},
  year   = {2026},
  eprint = {2612.49221},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url    = {https://arxiv.org/abs/2612.49221}
}
```

## License

The [code](LICENSE) and [model weights](LICENSE_WEIGHTS.md) are available for non-commercial research, education and evaluation only. For a commercial license, contact [DepthCore](https://github.com/DepthCore-Intelligence).
