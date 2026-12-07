# CDnet change detection

Run commands from this directory after installing `requirements.txt`.

## Prepare and train

```bash
python3 prepare_features.py --categories badWeather
python3 train_svm.py --category badWeather --features adjacent
python3 train_svm.py --category badWeather --features temporal
python3 summarize_results.py
```

Training now samples **20% of all valid ROI pixels per selected frame**, uniformly
without replacement. The seed defaults to 42. The sample count rounds down, with
at least one sample for a nonempty valid frame. Pixels labelled 85 and 170 are
excluded, labels 0 and 50 are background, and label 255 is foreground. The class
proportions are approximately preserved rather than balanced by sampling.

Preparation defaults to 200 evenly spaced eligible frames per training video.
For a smaller first experiment, use `--train-frames 20`. To change the pixel
fraction, use `--train-pixel-fraction 0.5`; use `1.0` for every valid pixel.
This replaces the previous `--pixels-per-class` option.

Validation retains its existing policy: up to 5,000 uniformly sampled valid pixels
per selected frame, with 100 frames per validation video by default. Test scoring
uses every valid pixel in each selected test frame, with 100 frames per test video
by default. Pass `--test-frames 0` to score every eligible test frame.

The cache stores all 16 features on the same sampled pixels. The adjacent mode
uses its first six columns, and temporal mode uses all 16. Reuse that cache across
classifiers for a consistent comparison. Complete videos remain disjoint across
training, validation and test according to `splits.json`.

The JSON cache metadata records the training fraction and actual per-frame sample
counts. Existing caches do not change automatically. Prepare fresh caches for the
new sampling policy, using `--output-dir` if the default location already exists,
and pass the matching `--cache-dir` to the trainer. Existing run directories also
require a fresh `--output` path.

Sampling 20% can produce many more examples than the previous 300-pixel cap.
Feature preparation and sklearn fitting currently hold the examples in memory.
