<h1 align="center">TECU-Net</h1>

<p align="center">
  <strong>Target-Time Event Conditioning and Color Unmixing for Intra-Exposure Image Reconstruction</strong><br>
  Xingzhen Song, Chun Xie, Qingyu Wang, Kaihang Zhang, and Masato Tsukada<br>
  VISAPP 2027 &middot; Official PyTorch implementation
</p>

<p align="center"><strong>Code coming soon</strong><br>
  The installation and usage instructions below are a preview of the upcoming release.
</p>

<p align="center">
  <a href="#architecture">Architecture</a> &middot;
  <a href="#results">Results</a> &middot;
  <a href="#installation">Installation</a> &middot;
  <a href="#pretrained-weights">Pretrained weights</a> &middot;
  <a href="#inference">Inference</a> &middot;
  <a href="#datasets">Datasets</a> &middot;
  <a href="#training">Training</a> &middot;
  <a href="#citation">Citation</a>
</p>

![TECU-Net reconstructs a red street cart on GoPro and a checkerboard on HighREV. Each row shows the blurred image, events and reconstructed frames.](assets/teaser.gif)

TECU-Net reconstructs sharp RGB frames at arbitrary times within a single exposure. It takes one motion-blurred image and the events recorded during that exposure. To reconstruct multiple frames, it encodes the events once and reuses those features for each target time.

## Architecture

![TECU-Net architecture showing event conditioning at two resolutions, a four-scale restoration backbone, and target-time color unmixing](assets/figure2.png)

<p align="center"><em>Figure 2. Overview of TECU-Net.</em></p>

TECU-Net uses three modules to recover detail and color at the requested time.

- **Target-Time Alignment and Motion Context Encoding (TAMCE)** aligns features from eight event bins to the target time. It combines the aligned features with the sampling offsets to describe motion at full and quarter resolution.
- **Event-Conditioned Spatial-Frequency Fusion (ECSF)** uses this motion context to guide spatial convolutions and local Fourier processing on overlapping 16-by-16 patches.
- **Target-Time Color Unmixing (TTCU)** samples the blurred image at the target pixel and eight learned locations. It combines these colors with signed weights and pairs the resulting chrominance with the luminance restored by the backbone.

## Results

Full-resolution results from Table 1 of the paper. The grayscale scores use the same RGB predictions converted to grayscale after reconstruction.

| Dataset | RGB PSNR (dB) | RGB SSIM | Gray PSNR (dB) | Gray SSIM |
| :-- | --: | --: | --: | --: |
| GoPro | 33.26 | 0.959 | 33.81 | 0.941 |
| HighREV | 35.18 | 0.966 | 35.84 | 0.953 |

The model has **2.465 M parameters**. RGB SSIM follows [REFID](https://github.com/AHupuJR/REFID/blob/main/basicsr/metrics/psnr_ssim.py) and uses a 3D Gaussian filter over height, width and color channels on 8-bit images. Grayscale SSIM uses a 2D Gaussian filter on floating-point luminance.

## Installation

Use a fresh Python 3.12 environment and run the commands from the repository root. Choose one installation option.

### Linux x86-64 with CUDA 12.4

`requirements.txt` pins all 26 packages in the reference training environment, including PyTorch 2.5.1, CUDA runtime libraries, cuDNN and Triton. GPU execution requires a compatible NVIDIA driver on the host.

```bash
python -m pip install -r requirements.txt
python -m pip check
```

### CPU or another PyTorch build

Install the [PyTorch 2.5.1 build](https://pytorch.org/get-started/previous-versions/#v251) for your platform first. Then use `-c` to apply the pinned versions to NumPy, Pillow and PyYAML without installing the CUDA packages. For CPU inference on Linux x86-64, run the following commands.

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c requirements.txt numpy Pillow PyYAML
python -m pip check
```

| Package | Reference version | Used for |
| :-- | :-- | :-- |
| PyTorch | 2.5.1 | Network layers, FFTs, sampling, data loading, training and inference |
| NumPy | 2.0.0 | Event files, voxelization and image preprocessing |
| Pillow | 12.3.0 | RGB image loading, cropping and PNG output |
| PyYAML | 6.0.1 | Training and fine-tuning configurations |

Both scripts select CUDA when available. Pass `--device cpu` to run on the CPU. The training script uses BF16 on supported CUDA devices and FP32 otherwise.

## Pretrained weights

Both files contain the exponential moving average (EMA) weights used for the results in Table 1.

| Dataset | Weights | Size |
| :-- | :-- | --: |
| GoPro | `TECU-Net-GoPro.pt` | 9.64 MiB |
| HighREV | `TECU-Net-HighREV.pt` | 9.64 MiB |

## Inference

Supply a blurred RGB image and the events for the **entire exposure**. Replace the input filenames below with your own. For HighREV, use `--checkpoint weights/TECU-Net-HighREV.pt`.

```bash
python inference.py \
  --checkpoint weights/TECU-Net-GoPro.pt \
  --blur blur.png \
  --events events.npz \
  --times 0 0.373 0.5 1 \
  --output outputs
```

Target times are normalized from `0` (exposure start) to `1` (exposure end). Omit `--times` to reconstruct only the midpoint. The command above writes four RGB PNGs, including `outputs/frame_001_t0.373000.png`.

### Event formats

Choose one input format for `--events`. The event coordinates and image must share the same pixel grid.

| File | Contents |
| :-- | :-- |
| `events.npz` | An array named `events` with one row per event. The four columns are zero-based pixel column, zero-based pixel row, normalized exposure time, and polarity. Use `1` for ON and `0` or `-1` for OFF. |
| `events.npy` | A precomputed voxel grid with shape `[8, 2, H, W]`. The axes are time bin, polarity (OFF then ON), image height and image width. |

The voxelizer distributes each event between adjacent time bins. For NPZ input, the script applies `log1p` to the accumulated counts. For NPY input, supply the values after this operation.

### Checkpoints

The model loader accepts a plain PyTorch state dictionary or a checkpoint containing `ema_state_dict` or `model_state_dict`. It prefers EMA weights and checks all parameter names and shapes.

## Datasets

Pass a local JSON Lines file to `--data`. Each line describes one sample. Keep the original files in place and list their paths relative to the JSONL file.

| Field | Contents |
| :-- | :-- |
| `frames` | An array of sharp RGB image paths in chronological order. |
| `events` | An array of NPZ paths in the same order, one per pair of adjacent frames. |
| `blur` | The corresponding blurred RGB image path for HighREV. Omit this field for GoPro. |

### GoPro

Use sharp frames from [GOPRO_Large_all](https://seungjunnah.github.io/Datasets/gopro) and simulate events with [ESIM](https://github.com/uzh-rpg/rpg_esim). The GoPro loader averages the supplied frames and rounds the result to 8-bit intensities. Each NPZ must contain an `events` array with columns `x, y, time, polarity`. Measure time in seconds from the preceding frame at 240 fps.

### HighREV

Use the provided blurred images, sharp frames and real events from [HighREV](https://github.com/AHupuJR/REFID#highrev-dataset). The HighREV loader reads the NPZ fields `x`, `y`, `timestamp` and `polarity`. It maps sensor `x` to image rows and sensor `y` to columns and normalizes timestamps before cropping.

## Training

TECU-Net uses AdamW and RGB Charbonnier loss. Each update uses one exposure, an aligned 256-by-256 crop and randomly selected target frames without replacement. Choose a separate output directory without existing checkpoints for each run.

### GoPro training

```bash
python train.py \
  --config configs/train_gopro.yml \
  --data data/GoPro/samples.jsonl \
  --output checkpoints/gopro
```

### HighREV fine-tuning

Use the included GoPro weights or pass your own GoPro checkpoint to `--pretrained`.

```bash
python train.py \
  --config configs/finetune_highrev.yml \
  --data data/HighREV/samples.jsonl \
  --pretrained weights/TECU-Net-GoPro.pt \
  --output checkpoints/highrev
```

To enable early stopping, pass a local JSONL file with `--validation-data`.

## Citation

If you use TECU-Net in your research, please cite our paper.

```bibtex
@inproceedings{song2027tecunet,
  author    = {Song, Xingzhen and Xie, Chun and Wang, Qingyu and Zhang, Kaihang and Tsukada, Masato},
  title     = {{TECU-Net}: Target-Time Event Conditioning and Color Unmixing for Intra-Exposure Image Reconstruction},
  booktitle = {Proceedings of the International Conference on Computer Vision Theory and Applications (VISAPP)},
  year      = {2027}
}
```

## Acknowledgements

We thank the authors of [REFID](https://github.com/AHupuJR/REFID), [CompEvent](https://github.com/YuXie1/CompEvent), and [FSM-Net](https://github.com/ThuanLy-0092/FSMNet-Efficient-Real-World-Deblurring) for making their implementations publicly available.
