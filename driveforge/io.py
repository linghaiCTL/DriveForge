"""Scene I/O helpers: video/JPEG-tar frame decoding, multi-view saving, and preview rendering."""

import io
import json
import subprocess
import tarfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from PIL import Image, ImageDraw

from driveforge.models.modules.utils.data import save_video


def _resize_center_crop(img: Image.Image, width: int, height: int) -> Image.Image:
    """Aspect-preserving bilinear resize + rounded center crop (matches camera_geometry.py rays)."""
    w, h = img.size
    if w == width and h == height:
        return img
    scale = max(width / w, height / h)
    rw, rh = round(w * scale), round(h * scale)
    img = img.resize((rw, rh), Image.Resampling.BILINEAR)
    left, top = round((rw - width) / 2), round((rh - height) / 2)
    return img.crop((left, top, left + width, top + height))


def load_frames_from_entry(
    entry: dict,
    data_root: Optional[Path],
    width: int,
    height: int,
    first_only: bool = False,
    num_frames: int = 101,
) -> List[Image.Image]:
    """Load selected RGB frames from an MP4 video or a JPEG-tar container."""
    raw_path = Path(entry["path"])
    path = raw_path if raw_path.is_absolute() else (data_root / raw_path if data_root else raw_path)
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Input media file not found: {path}")

    if path.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
        im = _resize_center_crop(Image.open(path).convert("RGB"), width, height)
        return [im] if first_only else [im] * num_frames

    indices = entry.get("frame_indices")
    if indices is None:
        indices = [0] if first_only else list(range(num_frames))
    else:
        indices = list(indices[:1] if first_only else indices)

    if entry.get("container") == "jpeg_tar" or path.suffix == ".tar":
        with tarfile.open(path, "r") as tf:
            members = sorted(
                (m for m in tf.getmembers() if m.isfile() and m.name.lower().endswith((".jpg", ".jpeg", ".png"))),
                key=lambda m: m.name,
            )
            cache: Dict[int, Image.Image] = {}
            frames: List[Image.Image] = []
            for idx in indices:
                if idx not in cache:
                    blob = tf.extractfile(members[idx]).read()
                    im = Image.open(io.BytesIO(blob)).convert("RGB")
                    cache[idx] = _resize_center_crop(im, width, height)
                frames.append(cache[idx])
            return frames

    # Video container via ffmpeg select filter (supports repeated indices cleanly via unique decode + map).
    unique_sorted = sorted(set(indices))
    expr = "+".join(f"eq(n\\,{x})" for x in unique_sorted)
    cmd = [
        "ffmpeg", "-v", "error", "-threads", "1", "-i", str(path),
        "-vf", f"select={expr}", "-vsync", "0",
        "-frames:v", str(len(unique_sorted)),
        "-f", "image2pipe", "-vcodec", "ppm", "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    decoded: Dict[int, Image.Image] = {}
    try:
        for idx in unique_sorted:
            header = proc.stdout.readline().strip()
            if header != b"P6":
                raise RuntimeError(f"Failed to decode frame {idx} from {path}")
            line = proc.stdout.readline()
            while line.startswith(b"#"):
                line = proc.stdout.readline()
            w, h = map(int, line.split())
            if proc.stdout.readline().strip() != b"255":
                raise RuntimeError(f"Unexpected PPM maxval from {path}")
            buf = bytearray()
            expected = w * h * 3
            while len(buf) < expected:
                chunk = proc.stdout.read(expected - len(buf))
                if not chunk:
                    raise RuntimeError(f"Truncated frame {idx} from {path}")
                buf.extend(chunk)
            im = Image.frombytes("RGB", (w, h), bytes(buf))
            decoded[idx] = _resize_center_crop(im, width, height)
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg exited with non-zero status on {path}")
    finally:
        proc.stdout.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    return [decoded[idx] for idx in indices]


def load_scene_manifest(path: str | Path, index: int = 0) -> dict:
    """Load a scene dict from either a single-scene ``.json`` or a ``.jsonl`` manifest."""
    p = Path(path)
    if p.suffix == ".jsonl":
        with p.open("r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                if i == index:
                    return json.loads(line)
        raise IndexError(f"Scene index {index} out of range in {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data[index]
    return data


def save_multiview_videos(
    videos: Dict[str, List[Image.Image]],
    out_dir: str | Path,
    fps: int = 10,
    quality: int = 8,
) -> Dict[str, Path]:
    """Save per-camera RGB frame lists as MP4 videos."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, Path] = {}
    for cam, frames in videos.items():
        mp4 = dest / f"{cam}.mp4"
        save_video(frames, str(mp4), fps=fps, quality=quality)
        saved[cam] = mp4
    return saved


def save_preview_grid(
    videos: Dict[str, List[Image.Image]],
    display_order: Sequence[str],
    out_jpg: str | Path,
    title: str = "DriveForge Multi-View Output",
    timestamps: Sequence[int] = (0, 25, 50, 75, 100),
    fps: int = 10,
) -> Path:
    """Render a multi-timestamp x 5-camera contact sheet JPEG for quick inspection."""
    tw, th, pad, header_h, col_h = 384, 216, 4, 34, 22
    n_frames = len(next(iter(videos.values())))
    picked = [f for f in timestamps if 0 <= f < n_frames]
    if not picked:
        picked = [0, n_frames - 1]
    width = len(display_order) * tw + (len(display_order) + 1) * pad + 60
    height = header_h + col_h + len(picked) * (th + pad) + pad
    canvas = Image.new("RGB", (width, height), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 10), title, fill=(240, 244, 248))
    for ci, cam in enumerate(display_order):
        x = 60 + pad + ci * (tw + pad)
        draw.text((x + 6, header_h + 4), cam, fill=(180, 210, 255))
    for ri, fidx in enumerate(picked):
        y = header_h + col_h + ri * (th + pad)
        draw.text((8, y + th // 2 - 8), f"f={fidx:03d}\n{fidx / fps:.1f}s", fill=(210, 215, 220))
        for ci, cam in enumerate(display_order):
            x = 60 + pad + ci * (tw + pad)
            thumb = videos[cam][fidx].resize((tw, th), Image.Resampling.BILINEAR)
            canvas.paste(thumb, (x, y))
    out = Path(out_jpg)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, quality=92)
    return out


def save_preview_mp4(
    saved_videos: Dict[str, Path],
    display_order: Sequence[str],
    out_mp4: str | Path,
    fps: int = 10,
) -> Path:
    """Stitch 5 saved camera MP4s into a 2-row 1920x720 synchronized preview MP4."""
    if len(display_order) != 5:
        raise ValueError(f"save_preview_mp4 expects 5 cameras, got {len(display_order)}")
    paths = [Path(saved_videos[c]) for c in display_order]
    out = Path(out_mp4)
    out.parent.mkdir(parents=True, exist_ok=True)
    fc = (
        "[0:v]scale=640:360[v0];"
        "[1:v]scale=640:360[v1];"
        "[2:v]scale=640:360[v2];"
        "[3:v]scale=640:360[v3];"
        "[4:v]scale=640:360[v4];"
        "[v0][v1][v2]hstack=inputs=3[top];"
        f"color=c=black:s=320x360:r={fps}[padl];"
        f"color=c=black:s=320x360:r={fps}[padr];"
        "[padl][v3][v4][padr]hstack=inputs=4:shortest=1[bot];"
        "[top][bot]vstack=inputs=2[out]"
    )
    cmd = ["ffmpeg", "-y", "-v", "error"]
    for p in paths:
        cmd += ["-i", str(p)]
    cmd += [
        "-filter_complex", fc, "-map", "[out]",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
        "-shortest", str(out),
    ]
    subprocess.check_call(cmd)
    return out
