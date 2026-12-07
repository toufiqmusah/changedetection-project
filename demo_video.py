import json
import shutil
import tempfile
import argparse
import subprocess
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from dataloader import CDNetSequence
from prepare_features import feature_source_id
from project_utils import confusion_counts, fingerprint, frame_features, metrics, model_scores, write_csv

QUIET_SECONDS = 5
FOREGROUND_SECONDS = 10


def select_clip(frame_ids, states, fps=10):
    
    """Select from GT states only: 0=quiet, 1=foreground, -1=unavailable.

    Prefer the earliest continuous 5+10 second transition. Otherwise use the
    earliest quiet excerpt followed by a later foreground excerpt, with an
    explicit edit. Never repeat frames or treat missing annotations as quiet.
    """

    if fps < 1 or len(frame_ids) != len(states):
        raise ValueError("Need positive FPS and aligned frame IDs/states")
    before, after = QUIET_SECONDS * fps, FOREGROUND_SECONDS * fps
    ids, states = np.asarray(frame_ids), np.asarray(states)
    quiet_ends, foreground_starts = [], []
    quiet_run = foreground_run = 0
    for i, state in enumerate(states):
        if i and ids[i] != ids[i-1] + 1:
            quiet_run = foreground_run = 0
        quiet_run = quiet_run + 1 if state == 0 else 0
        foreground_run = foreground_run + 1 if state == 1 else 0
        if quiet_run >= before:
            quiet_ends.append(i + 1)  # Exclusive endpoint.
        if foreground_run >= after:
            foreground_starts.append(i - after + 1)
    quiet_ends_set = set(quiet_ends)
    for onset in foreground_starts:
        if onset in quiet_ends_set:
            return {"mode": "continuous", "frame_ids": ids[onset-before:onset+after].tolist(),
                    "onset_frame_id": int(ids[onset]), "foreground_start_frame_id": int(ids[onset]),
                    "cut_at_5_seconds": False}
    if quiet_ends:
        quiet_end = quiet_ends[0]
        for onset in foreground_starts:
            if onset >= quiet_end:
                return {"mode": "edited_excerpts",
                        "frame_ids": np.concatenate([ids[quiet_end-before:quiet_end], ids[onset:onset+after]]).tolist(),
                        "onset_frame_id": None, "foreground_start_frame_id": int(ids[onset]),
                        "cut_at_5_seconds": True}
    return None


def scan_labels(sequence):
    """Only annotations determine the clip; prediction quality is never inspected."""
    states, records = [], []
    for index, frame_id in enumerate(sequence.frame_ids, 1):
        path = sequence.targets.get(frame_id)
        valid_pixels = foreground_pixels = 0
        if path is not None:
            with Image.open(path) as image:
                labels = np.asarray(image.convert("L"))
            if labels.shape != sequence.roi.shape:
                raise ValueError(f"Ground-truth/ROI shape mismatch at {frame_id}")
            valid = sequence.roi & np.isin(labels, [0, 50, 255])
            valid_pixels = int(valid.sum())
            foreground_pixels = int(np.count_nonzero(valid & (labels == 255)))
        state = -1 if valid_pixels == 0 else int(foreground_pixels > 0)
        states.append(state)
        records.append({"frame_id": frame_id, "valid_pixels": valid_pixels,
                        "foreground_pixels": foreground_pixels, "gt_state": state})
        if index % 1000 == 0:
            print(f"Demo annotation scan {sequence.path.name}: {index}/{len(sequence)}", flush=True)
    return states, records


def ffmpeg_executable():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        executable = shutil.which("ffmpeg")
        if executable:
            return executable
        raise RuntimeError("Video export needs imageio-ffmpeg. Install requirements.txt or use --no-video.") from None


def font(size):
    for name in ["/System/Library/Fonts/Supplemental/Arial.ttf", "DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def render_frame(sample, prediction, index, fps, clip):
    """Minimal black canvas, four panels, and one compact error legend."""
    image = (sample["image"] * 255).astype(np.uint8)
    valid, target = sample["valid"], sample["mask"].astype(bool)
    prediction = prediction.astype(bool)
    truth = np.repeat(np.where(valid, target * 255, 128).astype(np.uint8)[..., None], 3, axis=-1)
    predicted_mask = np.repeat(np.where(valid, prediction * 255, 128).astype(np.uint8)[..., None], 3, axis=-1)
    false_positive = (239, 68, 68)
    true_positive = (34, 197, 94)
    false_negative = (59, 130, 246)
    errors = np.full_like(image, 128)
    errors[valid] = 0
    errors[valid & target & prediction] = true_positive
    errors[valid & ~target & prediction] = false_positive
    errors[valid & target & ~prediction] = false_negative
    w = 480
    h = max(2, int(round(image.shape[0] * w / image.shape[1] / 2)) * 2)
    margin, gap, heading, footer = 16, 16, 24, 72
    width = 2*w + 2*margin + gap
    canvas = Image.new("RGB", (width, margin + 2*(h+heading) + gap + footer), "black")
    draw = ImageDraw.Draw(canvas)
    quiet = index < QUIET_SECONDS * fps
    panels = [(image, "Scene"), (truth, "Ground truth"),
              (predicted_mask, "Prediction"), (errors, "Errors")]
    for i, (data, label) in enumerate(panels):
        x, y = margin + (i % 2)*(w+gap), margin + (i // 2)*(h+heading+gap)
        draw.text((x, y), label, font=font(16), fill=(200, 200, 200))
        resized = Image.fromarray(data).resize((w, h), Image.Resampling.NEAREST if i in [1, 2, 3] else Image.Resampling.BILINEAR)
        canvas.paste(resized, (x, y+heading))
    legend = [(false_positive, "False positive"), (true_positive, "True positive"),
              (false_negative, "False negative")]
    legend_font = font(16)
    item_widths = [14+8+draw.textlength(label, font=legend_font) for _, label in legend]
    x = (width - sum(item_widths) - 2*28) / 2
    y = canvas.height-footer+12
    for (color, label), item_width in zip(legend, item_widths):
        draw.rectangle((int(x), y+2, int(x)+13, y+15), fill=color)
        draw.text((int(x)+22, y), label, font=legend_font, fill=(225, 225, 225))
        x += item_width+28
    info_y = canvas.height-28
    draw.text((margin, info_y), "GT: no foreground" if quiet else "GT: foreground", font=font(14), fill=(185, 185, 185))
    note = f"Onset 5s | {fps} fps playback" if clip["mode"] == "continuous" else f"Edited cut 5s | {fps} fps playback"
    draw.text((width/2, info_y), note, font=font(14), fill=(150, 150, 150), anchor="ma")
    draw.text((width-margin, info_y), f"{index/fps:.1f} / 15.0s", font=font(14), fill=(205, 205, 205), anchor="ra")
    left, right, y = margin, width-margin, canvas.height-6
    mark = left + (right-left)*QUIET_SECONDS/(QUIET_SECONDS+FOREGROUND_SECONDS)
    draw.rectangle((left, y, right, y+1), fill=(45, 45, 45))
    pointer = left + (right-left)*index/(15*fps-1)
    draw.rectangle((left, y, pointer, y+1), fill=(210, 210, 210))
    draw.line((mark, y-3, mark, y+2), fill=(175, 175, 175), width=1)
    return np.asarray(canvas)


def export_run_videos(run_dir, data_root=None, fps=10, overwrite=False):
    """Append demos to a saved run without changing model selection or scores."""
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "config.json").read_text())
    if config["feature_source_id"] != feature_source_id():
        raise ValueError("Feature code differs from the saved run; do not reinterpret an old model")
    bundle = joblib.load(run_dir / "model.joblib")
    root = Path(data_root) if data_root else Path(config["training_metadata"]["data_root"])
    category = config["category"]
    output = run_dir / "videos"
    output.mkdir(exist_ok=True)
    statuses = []
    for video in config["split"]["test"]:
        metadata_path = output / f"{video}.json"
        if metadata_path.exists() and not overwrite:
            raise FileExistsError(f"Demo already exists: {metadata_path}; preserve or move it before re-exporting")
        sequence = CDNetSequence(root / category / video)
        states, records = scan_labels(sequence)
        clip = select_clip(sequence.frame_ids, states, fps)
        write_csv(output / f"{video}_annotation_scan.csv", records)
        metadata = {"category": category, "video": video, "fps": fps, "duration_seconds": 15,
                    "quiet_seconds": 5, "foreground_seconds": 10, "source_fps": None,
                    "timing_note": "Presentation playback only; source recording FPS is not supplied by the JPEG sequence.",
                    "selection_policy": "Earliest continuous 5s quiet + 10s foreground; otherwise clearly labelled chronological edited excerpts.",
                    "gt_policy": "Quiet = zero foreground among valid ROI pixels; foreground = at least one labelled foreground pixel. Missing labels never count as quiet.",
                    "model_used_for_selection": False, "main_evaluation_metrics_changed": False,
                    "inference_history": "Real original preceding frames, including at any edit; never the previously displayed excerpt frame.",
                    "ui_style": "minimal_black_v2"}
        if clip is None:
            if overwrite:
                (output / f"{video}.mp4").unlink(missing_ok=True)
            metadata.update(status="skipped", reason="No sufficiently long annotated quiet interval followed by a sustained annotated foreground interval; no frames were manufactured.")
            metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
            statuses.append(metadata)
            print(f"No qualifying quiet-to-foreground demo for {category}/{video}", flush=True)
            continue
        metadata.update(clip)
        metadata["clip_id"] = fingerprint({"video": f"{category}/{video}", "fps": fps, "frames": clip["frame_ids"]})
        video_path = output / f"{video}.mp4"
        partial = output / f"{video}.partial.mp4"
        encoder = ffmpeg_executable()
        frame_rows = []
        process = None
        try:
            with tempfile.TemporaryFile() as log:
                for index, frame_id in enumerate(clip["frame_ids"]):
                    sample = sequence.load_frame(frame_id)
                    features = frame_features(sequence, sample, bundle["feature_set"])
                    prediction = np.zeros(sample["valid"].shape, dtype=np.uint8)
                    prediction[sample["valid"]] = (model_scores(bundle["model"], features[sample["valid"]]) >= bundle["threshold"])
                    rendered = render_frame(sample, prediction, index, fps, clip)
                    if process is None:
                        h, w = rendered.shape[:2]
                        command = [encoder, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                   "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264",
                                   "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(partial)]
                        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log)
                    process.stdin.write(rendered.tobytes())
                    frame_rows.append({"playback_seconds": index/fps, "source_frame": frame_id,
                                       "phase": "quiet" if index < 5*fps else "foreground",
                                       **metrics(confusion_counts(sample["mask"][sample["valid"]], prediction[sample["valid"]]))})
                    if index % 50 == 0:
                        print(f"Rendering {category}/{video}: {index}/{15*fps} demo frames", flush=True)
                process.stdin.close()
                returncode = process.wait(timeout=120)
                if returncode:
                    log.seek(0)
                    raise RuntimeError(log.read().decode(errors="replace"))
            if len(frame_rows) != 15*fps:
                raise RuntimeError("Incomplete demo")
            partial.replace(video_path)
        except Exception:
            if process is not None and process.poll() is None:
                process.kill()
                process.wait()
            partial.unlink(missing_ok=True)
            raise
        write_csv(output / f"{video}_frames.csv", frame_rows)
        metadata.update(status="created", encoded_frames=len(frame_rows), file=video_path.name,
                        encoded_width=w, encoded_height=h, codec="H.264 / yuv420p")
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
        statuses.append(metadata)
        print(f"Saved 15-second demo: {video_path} ({clip['mode']})", flush=True)
    return statuses


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Existing run folder containing config.json and model.joblib")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--fps", type=int, default=10, help="Presentation FPS, not an assertion about source recording FPS")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate existing generated demos using the current visual style")
    args = parser.parse_args()
    if args.fps < 1:
        parser.error("fps must be positive")
    export_run_videos(args.run, args.data_root, args.fps, overwrite=args.overwrite)
