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
  <a href="https://arxiv.org/abs/2612.03708"><img src="https://img.shields.io/badge/arXiv-2612.03708-b91c1c?style=for-the-badge" alt="arXiv Paper"></a>
  <img src="https://img.shields.io/badge/Tech_Report-Coming_Soon-64748b?style=for-the-badge" alt="Technical Report Coming Soon">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-16a34a?style=for-the-badge" alt="Apache-2.0 License"></a>
</p>

<br>

<img src="assets/driveforge-teaser.jpg" width="100%" alt="DriveForge synchronized five-camera driving video generation">

</div>

<br>

## News

- **[2026-12]** All 4 pretrained BF16 checkpoints (`DriveForge-PAV-AR`, `DriveForge-PAV-Bi`, `DriveForge-nuScenes-Bi`, `DriveForge-Waymo-Bi`) are live on [Hugging Face](https://huggingface.co/Magnefic/DriveForge)!
- **[2026-12]** Preprint is live on arXiv: [arXiv:2612.03708](https://arxiv.org/abs/2612.03708)!
- **[2026-12]** Multi-camera **inference code** (`driveforge`) is released under Apache-2.0, supporting bidirectional 720p synthesis (`DriveForge-*-Bi`), 4-step causal autoregressive rollout (`DriveForge-PAV-AR`), multi-GPU Ulysses Sequence Parallelism, and `TAEW2.2-Super` streaming decoding.
- **[2026-12]** Project page is live at [linghaictl.github.io/DriveForge](https://linghaictl.github.io/DriveForge) with interactive synchronized 5-camera rollouts and native 720p world editing!
- **[Coming Soon]** Detailed technical report.

## Overview

**DriveForge** is an open multi-camera driving video model family that unifies **high-fidelity controllable data synthesis** and **real-time autoregressive simulation** within a single framework.

- **Controllable Multi-Camera Conditioning:** Augments a pretrained video diffusion backbone (`Wan2.2-TI2V-5B`) with terrain-aware world-scenario ControlNet residuals (3D traffic boxes + world-anchored ground grid), calibrated Plücker ray geometry (**GeoRay**), trajectory-guided motion-aware captions, and neighbor-only ring cross-view attention.
- **Three-Stage Causal Distillation:** Progressively converts the 50-step bidirectional world model into a 4-step causal autoregressive generator via causalization, Causal Consistency Distillation (Causal CD), and on-policy Self-Forcing DMD—achieving a **13.2×** single-GPU speedup.
- **Real-Time 10 FPS Five-Camera Simulation:** Combines chunk-wise KV-cache reuse, multi-GPU sequence-parallel denoising, and a dedicated `TAEW2.2-Super` decoder GPU to stream five synchronized `832×480` camera views at **10 FPS** with ~1.0 s end-to-end latency on 4× NVIDIA A800 GPUs.
- **Versatile Downstream Applications:** Supports counterfactual rare & safety-critical scenario synthesis, novel-viewpoint generation, world appearance editing, and interactive simulation across PAV, nuScenes, and Waymo.

## Architecture

<div align="center">
  <img src="assets/architecture.jpg" width="100%" alt="Overview of DriveForge architecture and three-stage distillation">
</div>

## Release Plan

- [x] **Project Page** — Interactive multi-dataset rollouts & native 720p world editing ([linghaictl.github.io/DriveForge](https://linghaictl.github.io/DriveForge))
- [x] **Inference & WS Rendering Code** — Clean Apache-2.0 inference package (`driveforge`), terrain-aware world-anchored ground-grid WS renderer (`scripts/render_ws.py`), and CLIs for bidirectional & causal autoregressive generation
- [x] **Pretrained Model Weights** — 4 verified BF16 checkpoints released on [Hugging Face](https://huggingface.co/Magnefic/DriveForge)
- [x] **arXiv Paper** — Full manuscript and appendices ([arXiv:2612.03708](https://arxiv.org/abs/2612.03708))
- [ ] **Technical Report** — Detailed engineering and system report

## Model Family

All checkpoints are standalone pure `BF16` `.safetensors` files (`7.009B` parameters, `14.018 GB` each) hosted at [Magnefic/DriveForge](https://huggingface.co/Magnefic/DriveForge):

| Model | File | Mode | Resolution | Steps / CFG | Camera Rig | SHA256 (prefix) |
| :--- | :--- | :--- | :---: | :---: | :--- | :---: |
| **DriveForge-PAV-Bi** | `pav_bi/model.safetensors` | Bidirectional | 1280 × 704 | 50 / 5.0 | 5-view PAV | `b2b23b9ba839` |
| **DriveForge-PAV-AR** | `pav_ar/model.safetensors` | Causal AR | 832 × 480 | 4 / 1.0 | 5-view PAV | `3ea6064122bb` |
| **DriveForge-nuScenes-Bi** | `nuscenes_bi/model.safetensors` | Bidirectional | 1280 × 704 | 50 / 5.0 | 5-view nuScenes (`configs/nuscenes-camera-rig.json`) | `c9f995453cc9` |
| **DriveForge-Waymo-Bi** | `waymo_bi/model.safetensors` | Bidirectional | 1280 × 704 | 50 / 5.0 | 5-view Waymo (`configs/waymo-camera-rig.json`) | `ff882e2d386f` |

> **Note:** Each checkpoint is adapted to its corresponding camera rig and projection model. External upstream dependencies (`Wan2.2_VAE.pth`, `models_t5_umt5-xxl-enc-bf16.pth`, `google/umt5-xxl`, and optional `TAEW2.2-Super`) remain subject to their original licenses.

## Quickstart

### 1. Installation

Requires Python ≥ 3.10, PyTorch ≥ 2.5 (CUDA), and `ffmpeg` on `PATH`.

```bash
git clone https://github.com/linghaiCTL/DriveForge.git
cd DriveForge
pip install -e .
```

### 2. Download Weights & Upstream Auxiliary Components

```bash
# Download DriveForge-PAV-AR + upstream Wan2.2 VAE & UMT5-XXL tokenizer/encoder
python scripts/download_weights.py --models pav_ar --download-aux --out-dir weights --aux-dir weights/wan-aux

# Or download all four DriveForge checkpoints
python scripts/download_weights.py --models all --out-dir weights
```

See [DATA.md](DATA.md) for the exact scene manifest JSON schema, camera projection models (`ftheta`, `pinhole_rectified`, `pinhole_brown`), and optional `TAEW2.2-Super` setup.

### 3. Bidirectional 720p Synthesis (`DriveForge-*-Bi`)

A self-contained 5-camera PAV example scene is bundled in [`examples/pav_sample/`](examples/pav_sample/) (`first_frame/*.jpg` + 101-frame `ws/*.mp4` + `scene.json`) so you can test inference immediately:

```bash
# PAV 5-camera 720p using the bundled example scene (101 frames, 50 steps, CFG=5.0)
python scripts/infer_bi.py \
  --preset pav_bi \
  --checkpoint weights/pav_bi/model.safetensors \
  --aux-dir weights/wan-aux \
  --scene examples/pav_sample/scene.json \
  --seed 10223 \
  --output-dir outputs/pav_bi

# nuScenes 5-camera 720p
python scripts/infer_bi.py \
  --preset nuscenes_bi \
  --checkpoint weights/nuscenes_bi/model.safetensors \
  --aux-dir weights/wan-aux \
  --scene /path/to/nuscenes_scene.json \
  --output-dir outputs/nuscenes_bi

# Waymo 5-camera 720p
python scripts/infer_bi.py \
  --preset waymo_bi \
  --checkpoint weights/waymo_bi/model.safetensors \
  --aux-dir weights/wan-aux \
  --scene /path/to/waymo_scene.json \
  --output-dir outputs/waymo_bi
```

Pass `--prompt "..."` to override the scene text prompt for world appearance editing (e.g., weather, lighting, season).

### 4. Causal 4-Step Autoregressive Simulation (`DriveForge-PAV-AR`)

```bash
# Single GPU on the bundled example scene (with CPU KV-cache offload for low VRAM)
python scripts/infer_ar.py \
  --checkpoint weights/pav_ar/model.safetensors \
  --aux-dir weights/wan-aux \
  --scene examples/pav_sample/scene.json \
  --seed 10223 \
  --kv-cache-cpu \
  --output-dir outputs/pav_ar

# Single GPU with TAEW2.2-Super streaming decoder
python scripts/infer_ar.py \
  --checkpoint weights/pav_ar/model.safetensors \
  --aux-dir weights/wan-aux \
  --scene examples/pav_sample/scene.json \
  --seed 10223 \
  --decoder super --taew22-weights /path/to/taew2_2_super.pth \
  --output-dir outputs/pav_ar_super

# Multi-GPU Ulysses Sequence Parallelism (e.g. 3 or 4 GPUs, GPU-resident KV cache)
torchrun --nproc_per_node=4 scripts/infer_ar.py \
  --checkpoint weights/pav_ar/model.safetensors \
  --aux-dir weights/wan-aux \
  --scene examples/pav_sample/scene.json \
  --seed 10223 \
  --output-dir outputs/pav_ar_sp4
```

### 5. Rendering Terrain-Aware World-Scenario Conditioning (`scripts/render_ws.py`)

DriveForge conditions on a custom **terrain-aware, world-anchored ground grid** combined with 3D heading-gradient traffic bounding boxes and optional HD-map polylines. Use the built-in pure-CPU renderer (`driveforge.world_scenario`, no OpenGL/EGL drivers required) to synthesize compatible multi-camera World-Scenario videos for custom trajectories, counterfactual edits, or new datasets:

```bash
# Quick synthetic 5-camera demo (uses PAV f-theta calibration from examples/pav_sample/scene.json)
python scripts/render_ws.py --demo-synthetic --output-dir outputs/ws_demo

# Render from custom 3D annotations JSON (ego_poses, camera_params, objects_per_frame, optional hdmap)
python scripts/render_ws.py \
  --annotations /path/to/scene_3d.json \
  --output-dir outputs/ws_custom
```

See [DATA.md](DATA.md) for the exact 3D annotation JSON schema and camera model formats.

## License

DriveForge inference code and model weights are released under the [Apache-2.0 License](LICENSE).

## Citation

If you find DriveForge useful for your research, please consider citing:

```bibtex
@article{chen2026driveforge,
  title   = {DriveForge: An Open Foundation for Multi-Camera Driving Video Synthesis and Real-Time Simulation},
  author  = {Tianle Chen and Yizao Tang and Junhao Wang and Suzhe Xu and Yiyang Tian and Qiyu Dai and Mengyu Chu and Pengshuai Wang and Baoquan Chen and Wenzheng Chen},
  journal = {arXiv preprint arXiv:2612.03708},
  year    = {2026}
}
```

## Acknowledgements

DriveForge builds upon open-source foundations including [Wan2.2](https://github.com/Wan-Video/Wan2.2), [TAEHV / TAEW2.2-Super](https://github.com/madebyollin/taehv), and public driving benchmarks including PhysicalAI Autonomous Vehicles (PAV), nuScenes, and Waymo Open Dataset.
