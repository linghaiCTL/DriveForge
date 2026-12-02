<div align="center">

<h1>DriveForge</h1>
<h3>An Open Foundation for Multi-Camera Driving Video Synthesis and Real-Time Simulation</h3>

<p>
  <strong>Tianle Chen</strong><sup>1</sup>,
  <strong>Yizao Tang</strong><sup>1</sup>,
  <strong>Junhao Wang</strong><sup>1</sup>,
  <strong>Suzhe Xu</strong><sup>2</sup>,
  <strong>Yiyang Tian</strong><sup>1</sup>,
  <strong>Qiyu Dai</strong><sup>1</sup>,<br>
  <strong>Mengyu Chu</strong><sup>1</sup>,
  <strong>Pengshuai Wang</strong><sup>1</sup>,
  <strong>Baoquan Chen</strong><sup>1</sup>,
  <strong>Wenzheng Chen</strong><sup>1&dagger;</sup>
</p>

<p>
  <sup>1</sup>Peking University &emsp;
  <sup>2</sup>Huaqiao University &emsp;
  <sup>&dagger;</sup>Corresponding author
</p>

<p>
  <a href="https://linghaictl.github.io/DriveForge"><img src="https://img.shields.io/badge/Project_Page-DriveForge-1d4ed8?style=for-the-badge" alt="Project Page"></a>
  <a href="https://huggingface.co/Magnefic/DriveForge"><img src="https://img.shields.io/badge/Hugging_Face-Weights-f59e0b?style=for-the-badge" alt="Hugging Face Weights"></a>
  <a href="#citation"><img src="https://img.shields.io/badge/arXiv-Coming_Soon-b91c1c?style=for-the-badge" alt="arXiv Paper"></a>
  <img src="https://img.shields.io/badge/Tech_Report-Coming_Soon-64748b?style=for-the-badge" alt="Technical Report Coming Soon">
</p>

<img src="assets/teaser.jpg" width="100%" alt="DriveForge synchronized five-camera driving video generation">

</div>

## Overview

**DriveForge** is a multi-camera driving video model family supporting both high-fidelity controllable data synthesis and real-time autoregressive simulation.

Starting from a pretrained video diffusion model (`Wan2.2-TI2V-5B`), DriveForge introduces terrain-aware world-scenario ControlNet conditioning, calibrated ray geometry (**GeoRay**), motion-aware captions, and adjacent-view cross-view attention to build a bidirectional multi-camera world model. A three-stage distillation pipeline—causalization, Causal Consistency Distillation (Causal CD), and on-policy Self-Forcing DMD—then transfers these capabilities into a four-step causal generator capable of **real-time 10 FPS five-camera streaming** on four NVIDIA A800 GPUs.

## Release Roadmap

- [x] **Project Page** — Interactive five-camera rollouts & native 720p world editing ([linghaictl.github.io/DriveForge](https://linghaictl.github.io/DriveForge))
- [ ] **arXiv Paper** — Full manuscript and appendices *(releasing shortly)*
- [ ] **Inference Code** — Clean multi-camera inference pipeline for bidirectional and causal autoregressive generation
- [ ] **Pretrained Model Weights** — Dataset-specific weights hosted on [Hugging Face](https://huggingface.co/Magnefic/DriveForge) (PAV Bi, PAV AR, nuScenes Bi, Waymo Bi)
- [ ] **Technical Report** — Detailed engineering and system report *(coming soon)*

## Model Family

| Model | Type | Resolution (per view) | Steps | Camera Rig | Status |
| :--- | :--- | :---: | :---: | :--- | :---: |
| **DriveForge-PAV-Bi** | Bidirectional | 1280 × 704 | 50 | 5-view PAV | Coming soon |
| **DriveForge-PAV-AR** | Causal Autoregressive | 832 × 480 | 4 | 5-view PAV (10 FPS on 4×A800) | Coming soon |
| **DriveForge-nuScenes-Bi** | Bidirectional | 1280 × 704 | 50 | 5-view nuScenes (excl. `CAM_BACK`) | Coming soon |
| **DriveForge-Waymo-Bi** | Bidirectional | 1280 × 704 | 50 | 5-view Waymo (with side cameras) | Coming soon |

> **Note:** Checkpoints are dataset-specific adaptations for their respective camera rigs. External base assets (e.g., `Wan2.2` VAE, `UMT5-XXL` text encoder, and `TAEW2.2-Super` decoder) remain subject to their original upstream licenses.

## Citation

If you find DriveForge useful for your research, please consider citing:

```bibtex
@article{chen2026driveforge,
  title   = {DriveForge: An Open Foundation for Multi-Camera Driving Video Synthesis and Real-Time Simulation},
  author  = {Tianle Chen and Yizao Tang and Junhao Wang and Suzhe Xu and Yiyang Tian and Qiyu Dai and Mengyu Chu and Pengshuai Wang and Baoquan Chen and Wenzheng Chen},
  journal = {arXiv preprint arXiv:2612.xxxxx},
  year    = {2026}
}
```
