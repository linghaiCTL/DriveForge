/**
 * DriveForge Project Page — Clean Media & Content Manifest
 * To upgrade any sequence to Scheme A native 720p (3840x1408), set layout: "grid2x3"
 * and point src/poster to the packed MP4/JPG.
 * To add live application videos from OSS, set videoSrc on any item in `applications`.
 */

window.DRIVEFORGE_CONFIG = {
  meta: {
    title: "DriveForge",
    subtitle: "An Open Foundation for Multi-Camera Driving Video Synthesis and Real-Time Simulation",
    lead: "Starting from a pretrained video diffusion model, DriveForge unifies high-fidelity controllable five-camera driving video synthesis with three-stage causal distillation for real-time 10 FPS autoregressive simulation.",
    authors: [
      { name: "Tianle Chen", affiliation: "1" },
      { name: "Yizao Tang", affiliation: "1" },
      { name: "Junhao Wang", affiliation: "1" },
      { name: "Suzhe Xu", affiliation: "2" },
      { name: "Yiyang Tian", affiliation: "1" },
      { name: "Qiyu Dai", affiliation: "1", breakAfter: true },
      { name: "Mengyu Chu", affiliation: "1" },
      { name: "Pengshuai Wang", affiliation: "1" },
      { name: "Baoquan Chen", affiliation: "1" },
      { name: "Wenzheng Chen", affiliation: "1†", corresponding: true }
    ],
    affiliations: [
      { id: "1", name: "Peking University" },
      { id: "2", name: "Huaqiao University" }
    ],
    links: {
      paper: "https://arxiv.org/abs/2612.03708",
      code: "https://github.com/linghaiCTL/DriveForge",
      weights: "https://huggingface.co/Magnefic/DriveForge"
    }
  },

  highlights: [
    { value: "5 Views", label: "Synchronized Surround Video" },
    { value: "10 FPS", label: "Real-Time Streaming" },
    { value: "13.2×", label: "Distillation Speedup" },
    { value: "Open", label: "Inference Code & Weights" }
  ],

  // Hero: Pure multi-camera driving rollouts (no appearance editing)
  heroClips: [
    {
      id: "waymo-1",
      tabLabel: "Waymo",
      layout: "strip1x5",
      src: "assets/videos/waymo-case-000142.mp4",
      poster: "assets/videos/waymo-case-000142.jpg",
      cameras: ["Side-Left", "Front-Left", "Front", "Front-Right", "Side-Right"],
      width: 3200,
      height: 352
    },
    {
      id: "pav-bi-1",
      tabLabel: "PAV",
      layout: "strip1x5",
      src: "assets/videos/pav-bi-000450.mp4",
      poster: "assets/videos/pav-bi-000450.jpg",
      cameras: ["Rear-Left", "Left", "Front", "Right", "Rear-Right"],
      width: 3200,
      height: 352
    },
    {
      id: "pav-ar-1",
      tabLabel: "PAV Real-Time",
      layout: "strip1x5",
      src: "assets/videos/pav-ar-000450.mp4",
      poster: "assets/videos/pav-ar-000450.jpg",
      cameras: ["Rear-Left", "Left", "Front", "Right", "Rear-Right"],
      width: 3200,
      height: 370
    },
    {
      id: "nuscenes-1",
      tabLabel: "nuScenes",
      layout: "strip1x5",
      src: "assets/videos/nuscenes-scene-0798.mp4",
      poster: "assets/videos/nuscenes-scene-0798.jpg",
      cameras: ["Back-Left", "Front-Left", "Front", "Front-Right", "Back-Right"],
      width: 3200,
      height: 352
    }
  ],

  // Native 720p (Scheme A 3840x1408) World Editing — 6 synchronized worlds
  worldEditingCameras: ["Left", "Front", "Right", "Rear-Left", "Rear-Right"],
  worldEditing: [
    { id: "rainy", label: "Rainy", swatch: "#3B82F6", src: "assets/videos/720p/appearance-rainy.mp4", poster: "assets/videos/720p/appearance-rainy.jpg" },
    { id: "snowy", label: "Snowy", swatch: "#0EA5E9", src: "assets/videos/720p/appearance-snowy.mp4", poster: "assets/videos/720p/appearance-snowy.jpg" },
    { id: "historic", label: "Historic", swatch: "#B45309", src: "assets/videos/720p/appearance-historic.mp4", poster: "assets/videos/720p/appearance-historic.jpg" },
    { id: "industrial", label: "Industrial", swatch: "#475569", src: "assets/videos/720p/appearance-industrial.mp4", poster: "assets/videos/720p/appearance-industrial.jpg" },
    { id: "sci-fi", label: "Sci-Fi", swatch: "#6366F1", src: "assets/videos/720p/appearance-sci-fi.mp4", poster: "assets/videos/720p/appearance-sci-fi.jpg" },
    { id: "fantasy", label: "Fantasy", swatch: "#9333EA", src: "assets/videos/720p/appearance-fantasy.mp4", poster: "assets/videos/720p/appearance-fantasy.jpg" }
  ],

  // Matched Bidirectional vs Real-Time Autoregressive pairs
  biVsArPairs: [
    {
      title: "Scene 1",
      cameras: ["Rear-Left", "Left", "Front", "Right", "Rear-Right"],
      bi: { label: "Bidirectional · 50 steps", src: "assets/videos/pav-bi-000450.mp4", poster: "assets/videos/pav-bi-000450.jpg" },
      ar: { label: "Autoregressive · 4 steps (13.2× faster)", src: "assets/videos/pav-ar-000450.mp4", poster: "assets/videos/pav-ar-000450.jpg" }
    },
    {
      title: "Scene 2",
      cameras: ["Rear-Left", "Left", "Front", "Right", "Rear-Right"],
      bi: { label: "Bidirectional · 50 steps", src: "assets/videos/pav-bi-000474.mp4", poster: "assets/videos/pav-bi-000474.jpg" },
      ar: { label: "Autoregressive · 4 steps (13.2× faster)", src: "assets/videos/pav-ar-000474.mp4", poster: "assets/videos/pav-ar-000474.jpg" }
    }
  ],

  // Multi-dataset sequences (clean visual browsing — no raw dataset IDs shown)
  gallery: [
    { group: "PAV", layout: "strip1x5", src: "assets/videos/pav-bi-000271.mp4", poster: "assets/videos/pav-bi-000271.jpg", cameras: ["Rear-Left", "Left", "Front", "Right", "Rear-Right"], width: 3200, height: 352 },
    { group: "PAV", layout: "strip1x5", src: "assets/videos/pav-bi-000450.mp4", poster: "assets/videos/pav-bi-000450.jpg", cameras: ["Rear-Left", "Left", "Front", "Right", "Rear-Right"], width: 3200, height: 352 },
    { group: "PAV", layout: "strip1x5", src: "assets/videos/pav-bi-000306.mp4", poster: "assets/videos/pav-bi-000306.jpg", cameras: ["Rear-Left", "Left", "Front", "Right", "Rear-Right"], width: 3200, height: 352 },
    { group: "PAV", layout: "strip1x5", src: "assets/videos/pav-bi-000466.mp4", poster: "assets/videos/pav-bi-000466.jpg", cameras: ["Rear-Left", "Left", "Front", "Right", "Rear-Right"], width: 3200, height: 352 },
    { group: "PAV", layout: "strip1x5", src: "assets/videos/pav-bi-000474.mp4", poster: "assets/videos/pav-bi-000474.jpg", cameras: ["Rear-Left", "Left", "Front", "Right", "Rear-Right"], width: 3200, height: 352 },
    { group: "PAV", layout: "strip1x5", src: "assets/videos/pav-bi-000419.mp4", poster: "assets/videos/pav-bi-000419.jpg", cameras: ["Rear-Left", "Left", "Front", "Right", "Rear-Right"], width: 3200, height: 352 },

    { group: "PAV Real-Time", layout: "strip1x5", src: "assets/videos/pav-ar-000342.mp4", poster: "assets/videos/pav-ar-000342.jpg", cameras: ["Rear-Left", "Left", "Front", "Right", "Rear-Right"], width: 3200, height: 370 },
    { group: "PAV Real-Time", layout: "strip1x5", src: "assets/videos/pav-ar-000450.mp4", poster: "assets/videos/pav-ar-000450.jpg", cameras: ["Rear-Left", "Left", "Front", "Right", "Rear-Right"], width: 3200, height: 370 },
    { group: "PAV Real-Time", layout: "strip1x5", src: "assets/videos/pav-ar-000474.mp4", poster: "assets/videos/pav-ar-000474.jpg", cameras: ["Rear-Left", "Left", "Front", "Right", "Rear-Right"], width: 3200, height: 370 },
    { group: "PAV Real-Time", layout: "strip1x5", src: "assets/videos/pav-ar-000518.mp4", poster: "assets/videos/pav-ar-000518.jpg", cameras: ["Rear-Left", "Left", "Front", "Right", "Rear-Right"], width: 3200, height: 370 },
    { group: "PAV Real-Time", layout: "strip1x5", src: "assets/videos/pav-ar-000560.mp4", poster: "assets/videos/pav-ar-000560.jpg", cameras: ["Rear-Left", "Left", "Front", "Right", "Rear-Right"], width: 3200, height: 370 },
    { group: "PAV Real-Time", layout: "strip1x5", src: "assets/videos/pav-ar-000562.mp4", poster: "assets/videos/pav-ar-000562.jpg", cameras: ["Rear-Left", "Left", "Front", "Right", "Rear-Right"], width: 3200, height: 370 },

    { group: "nuScenes", layout: "strip1x5", src: "assets/videos/nuscenes-scene-0522.mp4", poster: "assets/videos/nuscenes-scene-0522.jpg", cameras: ["Back-Left", "Front-Left", "Front", "Front-Right", "Back-Right"], width: 3200, height: 352 },
    { group: "nuScenes", layout: "strip1x5", src: "assets/videos/nuscenes-scene-0798.mp4", poster: "assets/videos/nuscenes-scene-0798.jpg", cameras: ["Back-Left", "Front-Left", "Front", "Front-Right", "Back-Right"], width: 3200, height: 352 },
    { group: "nuScenes", layout: "strip1x5", src: "assets/videos/nuscenes-scene-0968.mp4", poster: "assets/videos/nuscenes-scene-0968.jpg", cameras: ["Back-Left", "Front-Left", "Front", "Front-Right", "Back-Right"], width: 3200, height: 352 },

    { group: "Waymo", layout: "strip1x5", src: "assets/videos/waymo-case-000107.mp4", poster: "assets/videos/waymo-case-000107.jpg", cameras: ["Side-Left", "Front-Left", "Front", "Front-Right", "Side-Right"], width: 3200, height: 352 },
    { group: "Waymo", layout: "strip1x5", src: "assets/videos/waymo-case-000142.mp4", poster: "assets/videos/waymo-case-000142.jpg", cameras: ["Side-Left", "Front-Left", "Front", "Front-Right", "Side-Right"], width: 3200, height: 352 },
    { group: "Waymo", layout: "strip1x5", src: "assets/videos/waymo-case-000177.mp4", poster: "assets/videos/waymo-case-000177.jpg", cameras: ["Side-Left", "Front-Left", "Front", "Front-Right", "Side-Right"], width: 3200, height: 352 }
  ],

  methodFigure: {
    pdfSrc: "assets/figures/Pipeline.pdf",
    fallbackSrc: "assets/figures/fallback/Pipeline.png",
    title: "Overview of DriveForge"
  },

  applications: [
    {
      id: "rare-safety",
      tabLabel: "Rare & Safety-Critical",
      title: "Rare & Safety-Critical Scenarios",
      description: "DriveForge transforms ordinary driving logs into long-tail conditions—such as flooded or muddy roads via initial-frame editing, and sudden truck cut-ins or pedestrian crossings via edited world-scenario trajectories—rolled out consistently across all five cameras.",
      pdfSrc: "assets/figures/Application1.pdf",
      fallbackSrc: "assets/figures/fallback/Application1.png",
      videoSrc: null
    },
    {
      id: "novel-view",
      tabLabel: "Novel Viewpoints",
      title: "Alternative-Vehicle Viewpoint Generation",
      description: "Using an approximate Blender scene proxy and a virtual camera rig placed at a target vehicle pose, DriveForge projects world-scenario conditions into unobserved perspectives and synthesizes synchronized five-camera videos beyond the original recording vehicle.",
      pdfSrc: "assets/figures/Application2.pdf",
      fallbackSrc: "assets/figures/fallback/Application2.png",
      videoSrc: null
    },
    {
      id: "realtime-sim",
      tabLabel: "Real-Time Simulation",
      title: "Real-Time 10 FPS Multi-Camera Streaming",
      description: "Combining chunk-wise causal rollout with KV-cache reuse, three-GPU sequence-parallel denoising, and a dedicated TAEW2.2-Super decoder GPU, DriveForge streams five synchronized 832×480 camera views at 10 FPS with roughly one second of end-to-end latency on four A800 GPUs.",
      pdfSrc: "assets/figures/Application3.pdf",
      fallbackSrc: "assets/figures/fallback/Application3.png",
      videoSrc: null
    }
  ],

  bibtex: `@article{chen2026driveforge,
  title   = {DriveForge: An Open Foundation for Multi-Camera Driving Video Synthesis and Real-Time Simulation},
  author  = {Tianle Chen and Yizao Tang and Junhao Wang and Suzhe Xu and Yiyang Tian and Qiyu Dai and Mengyu Chu and Pengshuai Wang and Baoquan Chen and Wenzheng Chen},
  journal = {arXiv preprint arXiv:2612.03708},
  year    = {2026}
}`
};
