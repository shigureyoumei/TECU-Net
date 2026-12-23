<h1 align="center">TECU-Net</h1>

<p align="center">
  <strong>Target-Time Event Conditioning and Color Unmixing for Intra-Exposure Image Reconstruction</strong><br>
  Xingzhen Song, Chun Xie, Qingyu Wang, Kaihang Zhang, and Masato Tsukada<br>
  VISAPP 2027 &middot; Official PyTorch implementation
</p>

<p align="center"><strong>Code coming soon</strong></p>

<p align="center">
  <a href="#architecture">Architecture</a> &middot;
  <a href="#results">Results</a> &middot;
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
