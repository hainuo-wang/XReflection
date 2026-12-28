# XReflection - An Easy-to-use Toolbox for Single-image Reflection Removal


<div align="center"><img src="./docs/_static/XReflection_logo.png" alt="XReflection Logo" width="50%" height="50%"/></div>

<!-- ---
## <div align="center"><b><a href="README.md">English</a> | <a href="README_CN.md">简体中文</a></b></div>
-->

<br>

XReflection is a neat toolbox tailored for single-image reflection removal(SIRR). We offer state-of-the-art SIRR solutions for training and inference, with a high-performance data pipeline, multi-GPU/TPU support, and more!


---
## 🏆 Awards & Competition Highlights

### NTIRE 2025 Challenge on Single Image Reflection Removal in the Wild
Equipped with XReflection, our team won the **1st place** in the NTIRE 2025 Challenge on Single Image Reflection Removal in the Wild.

<div align="center"><img src="docs/_static/NTIRE.png" alt="NTIRE 2025 Award" width="80%"/></div>

<br>

### NTIRE 2026 Challenge on Single Image Reflection Removal in the Wild
In the [NTIRE 2026 Challenge on Single Image Reflection Removal in the Wild](https://arxiv.org/abs/2604.10321) (CVPRW 2026, [Leaderboard](https://github.com/caijie0620/OpenRR-5k)), **5 out of the 6 award-winning teams** (including all Top-3 winners) built upon **XReflection** and/or its core **RDNet** architecture.

#### Top-2 Winners

<table>
  <tr>
    <td align="center" valign="top" width="50%">
      <br>
      <a href="https://www.intsig.com/en/">
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="./docs/_static/logo_intsig_dark.svg">
          <img src="./docs/_static/logo_intsig.svg" alt="INTSIG Logo" height="44">
        </picture>
      </a>
      <br><br>
      <strong>🥇 1st Prize (Rank 1) — RRay</strong><br>
      <sub>Intsig Information Co., Ltd.</sub><br><br>
      <code>RdNafNet</code> (RDNet + NAFNet, using XReflection data &amp; resources)<br>
      <strong>1st</strong> Subjective (4.45) &amp; <strong>1st</strong> PSNR (36.17 dB)
      <br><br>
    </td>
    <td align="center" valign="top" width="50%">
      <br>
      <a href="https://mp.weixin.qq.com/s/OwkKXKNkT_8pbc2LRtFQuA">
        <img src="./docs/_static/logo_xiaomi.svg" alt="Xiaomi Logo" height="44">
      </a>
      <br><br>
      <strong>🥈 2nd Prize (Rank 2) — Xreflect Master</strong><br>
      <sub>MiLM Plus, Xiaomi Inc.</sub><br><br>
      Built on <strong>XReflection</strong> + RDNet (FocalNet-XL) &amp; Diffusion Distillation<br>
      <strong>1st</strong> SSIM (0.9776), LPIPS (0.0210), DISTS (0.0127) · Subjective 4.31
      <br><br>
    </td>
  </tr>
</table>

#### Other Teams Built on XReflection / RDNet

<table>
  <thead>
    <tr>
      <th align="center">Prize / Rank</th>
      <th align="center">Team</th>
      <th align="center">Affiliation</th>
      <th align="left">Usage &amp; Highlights</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center">🥈 2nd Prize<br><sub>(Rank 3)</sub></td>
      <td align="center"><strong>AIIALab</strong></td>
      <td align="center">
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="./docs/_static/logo_hit_dark.svg">
          <img src="./docs/_static/logo_hit.svg" alt="HIT Logo" height="34">
        </picture><br>
        <sub>Harbin Institute of Technology</sub>
      </td>
      <td><strong>XReflection</strong> framework + RDNet · <code>MS-RDNet</code> with adversarial perception &amp; depth-consistency merging (Subjective 4.23, PSNR 35.38 dB)</td>
    </tr>
    <tr>
      <td align="center">🥉 3rd Prize<br><sub>(Rank 5)</sub></td>
      <td align="center"><strong>YuFans</strong></td>
      <td align="center">
        <img src="./docs/_static/logo_nus.svg" alt="NUS Logo" height="32">&nbsp;
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="./docs/_static/logo_zju_dark.svg">
          <img src="./docs/_static/logo_zju.svg" alt="ZJU Logo" height="32">
        </picture><br>
        <sub>NUS &amp; Zhejiang University</sub>
      </td>
      <td>RDNet (XReflection model zoo) · Frequency-aware fine-tuning (FFL) + SWA + 8× TTA on OpenRR-5k only (Subjective 3.59, PSNR 34.91 dB)</td>
    </tr>
    <tr>
      <td align="center">🥉 3rd Prize<br><sub>(Rank 6)</sub></td>
      <td align="center"><strong>KLETech-CEVI</strong></td>
      <td align="center">
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="./docs/_static/logo_kle_dark.png">
          <img src="./docs/_static/logo_kle.png" alt="KLE Tech Logo" height="28">
        </picture><br>
        <sub>KLE Technological University (CEVI)</sub>
      </td>
      <td><strong>XReflection</strong> framework (<a href="https://github.com/CeviKle/NTIRE2026-KLETech-CEVI-SIRR">Code</a>) · Hierarchical encoder–decoder (Subjective 3.57, PSNR 34.54 dB)</td>
    </tr>
    <tr>
      <td align="center">Late Sub.</td>
      <td align="center"><strong>ACVLAB</strong></td>
      <td align="center">
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="./docs/_static/logo_nycu_dark.svg">
          <img src="./docs/_static/logo_nycu.svg" alt="NYCU Logo" height="28">
        </picture>&nbsp;
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="./docs/_static/logo_ncku_dark.svg">
          <img src="./docs/_static/logo_ncku.svg" alt="NCKU Logo" height="28">
        </picture>&nbsp;
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="./docs/_static/logo_nvidia_dark.svg">
          <img src="./docs/_static/logo_nvidia.svg" alt="NVIDIA Logo" height="22">
        </picture><br>
        <sub>NYCU, NCKU &amp; NVIDIA</sub>
      </td>
      <td>RDNet (XReflection model zoo) · <code>RDNet+</code> with frozen DINOv2 semantic prior (PSNR 31.69 dB)</td>
    </tr>
  </tbody>
</table>

<br>

---
## 📰 News and Updates
- **[2026-06-02]** DIRS, built upon XReflection, is now open-sourced: https://github.com/mingcv/DIRS
- **[2026-05-18]** Xiaomi achieved the runner-up award in the NTIRE 2026 Challenge using our XReflection. Read more: https://mp.weixin.qq.com/s/OwkKXKNkT_8pbc2LRtFQuA
- **[2025-10-26]** XReflection is now production-ready and have been applied to multiple research projects inside our team. DSIT is available in the model zoo. More models are on the way!
- **[2025-07-16]** DSRNet is available in the model zoo. More models are on the way!
- **[2025-05-26]** Release a training/testing pipeline. 

---
## 💡 Key Features

+ All-in-one intergration for the state-of-the-art SIRR solutions. We aim to create an out-of-the-box experience for SIRR research.
+ Multi-GPU/TPU support via PyTorchLightning. 
+ Pretrained model zoo.
+ Fast data synthesis pipeline.
---
## 📝 Introduction

Please visit the [documentation](https://xreflection.readthedocs.io/en/latest/) for more features and usage.

---

## 🚀 Installation


### Installation Commands
```bash
# Build from source
git clone https://github.com/hainuo-wang/XReflection.git
cd XReflection

# Install dependencies
pip install -r requirements.txt
python setup.py develop
```

---

## 📦 Getting Started

### Testing a Pretrained Model
```python
python tools/train.py --config configs/train_config.yaml --test_only pretrained.ckpt
```

### Training a Model
```bash
python tools/train.py --config configs/train_config.yaml
```

### Resume Training
#### from the last checkpoint
```python
python tools/train.py --config configs/train_config.yaml --resume
```
#### from the a specific checkpoint
```python
python tools/train.py --config configs/train_config.yaml --resume your_checkpoint_path.ckpt
```

### Data Preparation
#### Training dataset
* 7,643 images from the
  [Pascal VOC dataset](http://host.robots.ox.ac.uk/pascal/VOC/), center-cropped as 224 x 224 slices to synthesize training pairs;
* 90 real-world training pairs provided by [Zhang *et al.*](https://github.com/ceciliavision/perceptual-reflection-removal);
* 200 real-world training pairs provided by [IBCLN](https://github.com/JHL-HUST/IBCLN).

#### Testing dataset
* 45 real-world testing images from [CEILNet dataset](https://github.com/fqnchina/CEILNet);
* 20 real testing pairs provided by [Zhang *et al.*](https://github.com/ceciliavision/perceptual-reflection-removal);
* 20 real testing pairs provided by [IBCLN](https://github.com/JHL-HUST/IBCLN);
* 454 real testing pairs from [SIR^2 dataset](https://sir2data.github.io/), containing three subsets (i.e., Objects (200), Postcard (199), Wild (55)). 

Download all in one from https://checkpoints.mingjia.li/sirs.zip

---

## 🌟 Features in Detail

### Pretrained Model Zoo
The performance of previous methods are improved with our new training pipeline.
Access pretrained models for various SIRR algorithms. More are on the way.

|Model| Link| PSNR(dB)|
|---|---|---|
|DSRNet|https://checkpoints.mingjia.li/dsr-25.8915.ckpt|25.8915|
|DSIT|https://checkpoints.mingjia.li/dsit-26.6959.ckpt| 26.6959|
|RDNet|https://checkpoints.mingjia.li/rdnet-26.4849.ckpt| 26.4849|
<!-- ---

## 📄 Citation

If you find XReflection useful in your research or work, please consider citing:
```bibtex
@misc{xreflection2024,
  title={XReflection: A Toolbox for Single-image Reflection Removal},
  author={Your Name},
  year={2024},
  howpublished={\url{https://github.com/your-username/XReflection}}
}
``` -->

---
## 🙏 License and Acknowledgement

This project (both source code and the pretrained checkpoints released by the XReflection team) is licensed under the Apache License 2.0. See the [LICENSE](LICENSE) file for details.

Please note that third-party code components retain their respective open-source licenses (e.g., Apache 2.0 / MIT), and the released pretrained checkpoints are trained/initialized using publicly available academic datasets (e.g., Pascal VOC, Zhang *et al.*, IBCLN) and upstream pretrained backbones. Users planning commercial distribution should independently verify compliance with the terms of those upstream datasets and pretrained components.

The authors would express gratitude to the computational resource support from Google's TPU Research Cloud.






