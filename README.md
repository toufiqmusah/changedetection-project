# CDnet change detection

Run commands from this directory after installing `requirements.txt`.

The separate [3D CNN baseline](cnn3d/README.md) learns from raw video clips using
a lightweight residual-encoder U-Net. It has its own PyTorch environment and
training entry point, alongside the sklearn experiments below.

## Prepare and train

```bash
python3 prepare_features.py --categories badWeather
python3 train_svm.py --category badWeather --features adjacent
python3 train_svm.py --category badWeather --features temporal
python3 summarize_results.py
```

## Features

Each pixel becomes a vector of measurements that the classifier uses to predict
background or foreground. We compare two feature sets:

### Adjacent: 6 features per pixel

In `features.py`, we compare the current frame with the immediately preceding
frame. For each pixel, we extract:

- Absolute differences in the red, green and blue channels (3 features).
- Absolute grayscale difference (1 feature).
- The mean and standard deviation of grayscale differences in a surrounding
  5 × 5 neighbourhood (2 features).

These describe immediate change and whether nearby pixels change together.
However, snow or lighting variation can also produce strong differences, while
a slowly moving object's interior may change very little between frames.

### Temporal: 16 features per pixel

In `temporal_features.py`, we **keep all 6 adjacent features** and add 10 features
that describe longer-term change and local appearance. We estimate a background
by taking the pixel-wise RGB median of five earlier frames, at offsets of
5, 15, 30, 60 and 120 source frames. The added features are:

| Added measurements                                                     | Count | Purpose                                                    |
| ---------------------------------------------------------------------- | ----: | ---------------------------------------------------------- |
| RGB differences from the estimated background                          |     3 | Detect departures from the scene reference                 |
| Grayscale background difference, normalized by past variability        |     1 | Give less weight to changes at locations that already vary |
| Grayscale differences from 15 and 60 frames earlier                    |     2 | Capture change over longer intervals                       |
| Current grayscale intensity, edge strength and local texture variation |     3 | Describe the pixel's appearance and surroundings           |
| Mean grayscale background difference in a 5 × 5 neighbourhood          |     1 | Capture nearby evidence of change                          |

## All five conditions

```bash
# No --categories means all five entries from the manifest.
python3 prepare_features.py

for category in baseline badWeather thermal dynamicBackground nightVideos; do
  python3 train_svm.py --category "$category" --features adjacent
  python3 train_svm.py --category "$category" --features temporal
done

python3 summarize_results.py
```

![Skating Change Detection](assets/skating.gif)


### 3D CNN: longer clips and Kaggle

See [cnn3d/README.md](cnn3d/README.md) for the 32/64-frame trainer, masked BCE +
soft Dice loss, checkpoint resume, native-resolution evaluation, and Kaggle commands.
