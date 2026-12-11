# 3D CNN on Kaggle

One small residual 3D U-Net learns from raw RGB clips and predicts foreground for
**the newest frame**. Default: 32 sampled frames, stride 2, resize 128×192,
base width 8. Encoder downsamples time and space; decoder restores skip sizes.

**Loss already included soft Dice.** It is now FP32 masked BCE + weighted soft
Dice (`--dice-weight 1`), including under mixed precision. Labels 85/170 are
ignored; 50 is background. There is no fixed initialization window or handcrafted
feature extraction. All valid pixels at the training resize contribute to loss.

## Setup

1. Create a Kaggle Notebook, select a **GPU**, and attach CDnet as an input.
2. Enable Internet for the clone/install cells, then run:

```python
!git clone https://github.com/toufiqmusah/changedetection-project.git /kaggle/working/changedetection-project
%cd /kaggle/working/changedetection-project
%pip install -q -r cnn3d/requirements.txt

import torch
assert torch.cuda.is_available(), "Enable a GPU before the main run"
DATA_ROOT = "/kaggle/input/cdnet2014/dataset"  # contains baseline/, badWeather/, ...
```

If Internet is unavailable, attach the prepared code archive as an input and
copy/extract its `changedetection-project` folder into `/kaggle/working` instead
of cloning. If Kaggle already extracted the archive, copy that folder directly.

Keep Kaggle's existing CUDA-enabled PyTorch installation. The requirements do not
force an upgrade when it already satisfies the minimum. This simple trainer uses
one GPU even when more are available. [Kaggle notebook docs](https://www.kaggle.com/docs/notebooks).

## Run

First check paths/memory with a tiny run (its metrics are not project results):

```python
!python -m cnn3d.train --data-root "{DATA_ROOT}" --device cuda \
  --categories badWeather --epochs 1 --train-frames 2 --validation-frames 2 \
  --test-frames 2 --no-video --output /kaggle/working/cnn_smoke
```

Then start the main run in a **fresh** output directory:

```python
!python -m cnn3d.train --data-root "{DATA_ROOT}" --device cuda \
  --clip-length 32 --batch-size 2 --epochs 20 --workers 2 \
  --train-frames 300 --validation-frames 100 --test-frames 0 \
  --output /kaggle/working/cnn32
```

For **64 frames**, replace `--clip-length 32 --batch-size 2` with
`--clip-length 64 --batch-size 1 --accumulation 2`. Use those same settings in the
smoke test first. AMP is automatic on CUDA. If memory is insufficient, lower
`--height`/`--width` or `--base-channels` before starting the main run and record
that change. Actual GPU memory/runtime must be checked on your selected GPU.

Stride 2 means 32 observations span 63 source frames; 64 span 127. Use
`--temporal-stride 1` for consecutive frames. Early history repeats the first
available RGB image. `--train-frames 0` uses every labelled training frame,
which can substantially increase runtime. No percentage pixel sampling is used.
If data-loader workers fail in your environment, set `--workers 0`.

## Selection, outputs, restart

Default is **one pooled model across all five conditions**, using the existing
video split in `splits.json`. Add `--categories badWeather` for a matched
within-condition run. Older SVM/MLP models were fitted per condition, so a pooled
CNN is a different training protocol; report that distinction.

Training samples evenly spaced **labelled** frames per video; all-ignored frames
are skipped. Checkpoint and one global threshold are selected on pooled
validation F1, then frozen before test labels are opened. Test logits are resized
back to native resolution before sigmoid/threshold; all valid native pixels are
scored. `--test-frames 0` evaluates every labelled test frame.

Save/download the output folder (use Kaggle **Save Version** to retain outputs).
It includes `best.pt`, resumable `last.pt`, loss/validation curves, per-condition
and per-video/frame metrics, sample error overlays, and optional 15-second demos.
A demo is skipped with a reason if the required labelled quiet/foreground clip
cannot be found. `--no-video` skips exports. No post-processing is applied.

Resume with the original main-run command plus `--resume /path/to/last.pt`.
`--epochs` is the total desired epoch count. Clip, split and training settings
must match; save the checkpoint off the session before restarting. To rerun only
test/export, use `--eval-only --resume /path/to/best.pt --data-root ... --output ...`;
architecture/clip settings are recovered from the checkpoint.

CPU checks: `python -m unittest cnn3d.test_cnn3d -v`.
