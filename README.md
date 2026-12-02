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

<br>

<img src="assets/driveforge-teaser.jpg" width="100%" alt="DriveForge synchronized five-camera driving video generation">

</div>

<br>

## News

- **[2026-12]** Project page is live at [linghaictl.github.io/DriveForge](https://linghaictl.github.io/DriveForge) with interactive synchronized 5-camera rollouts and native 720p world editing!
- **[Coming Soon]** arXiv preprint, multi-camera inference code, pretrained model weights on [Hugging Face](https://huggingface.co/Magnefic/DriveForge), and technical report.

## Overview

**DriveForge** is an open multi-camera driving video model family that unifies **high-fidelity controllable data synthesis** and **real-time autoregressive simulation** within a single training framework.

- **Controllable Multi-Camera Conditioning:** Augments a pretrained video diffusion backbone (`Wan2.2-TI2V-5B`) with terrain-aware world-scenario ControlNet residuals (3D traffic boxes + world-anchored ground grid), calibrated Plücker ray geometry (**GeoRay**), trajectory-guided motion-aware captions, and neighbor-only ring cross-view attention.
- **Three-Stage Causal Distillation:** Progressively converts the 50-step bidirectional world model into a 4-step causal autoregressive generator via causalization, Causal Consistency Distillation (Causal CD), and on-policy Self-Forcing DMD—achieving a **13.2×** single-GPU speedup.
- **Real-Time 10 FPS Five-Camera Simulation:** Combines chunk-wise KV-cache reuse, three-GPU sequence-parallel denoising, and a dedicated `TAEW2.2-Super` decoder GPU to stream five synchronized `832×480` camera views at **10 FPS** with ~1.0 s end-to-end latency on 4× NVIDIA A800 GPUs.
- **Versatile Downstream Applications:** Supports counterfactual rare & safety-critical scenario synthesis, novel-viewpoint generation, world appearance editing, and interactive simulation across PAV, nuScenes, and Waymo.

## Architecture

<div align="center">
  <img src="assets/architecture.jpg" width="100%" alt="Overview of DriveForge architecture and three-stage distillation">
</div>

## Release Plan

- [x] **Project Page** — Interactive multi-dataset rollouts & native 720p world editing ([linghaictl.github.io/DriveForge](https://linghaictl.github.io/DriveForge))
- [ ] **arXiv Paper** — Full manuscript and appendices
- [ ] **Inference Code** — Clean inference scripts and dataset-specific configs for bidirectional and real-time autoregressive generation
- [ ] **Pretrained Model Weights** — Released on [Hugging Face](https://huggingface.co/Magnefic/DriveForge)
- [ ] **Technical Report** — Detailed engineering and system report

## Model Family

| Model | Mode | Resolution (per view) | Steps | Camera Rig | Status |
| :--- | :--- | :---: | :---: | :--- | :---: |
| **DriveForge-PAV-Bi** | Bidirectional | 1280 × 704 | 50 | 5-view PAV | Coming soon |
| **DriveForge-PAV-AR** | Causal Autoregressive | 832 × 480 | 4 | 5-view PAV (10 FPS on 4×A800) | Coming soon |
| **DriveForge-nuScenes-Bi** | Bidirectional | 1280 × 704 | 50 | 5-view nuScenes (excl. `CAM_BACK`) | Coming soon |
| **DriveForge-Waymo-Bi** | Bidirectional | 1280 × 704 | 50 | 5-view Waymo (with side cameras) | Coming soon |

> **Note:** Each released checkpoint is adapted to its respective camera rig and configuration. External upstream dependencies (`Wan2.2` VAE, `UMT5-XXL` text encoder, and `TAEW2.2-Super` decoder) remain subject to their original licenses.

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

## Acknowledgements

DriveForge builds upon open-source foundations including [Wan2.2](https://github.com/Wan-Video/Wan2.2), [TAEHV / TAEW2.2-Super](https://github.com/madebyollin/taehv), and public driving benchmarks including PhysicalAI Autonomous Vehicles (PAV), nuScenes, and Waymo Open Dataset.
