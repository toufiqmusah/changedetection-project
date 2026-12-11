# LEARNING FROM MULTIPLE REPRESENTATIONS FOR ROBUST VIDEO CHANGE DETECTION

![ChangeDetection](assets/changedetection.gif)

## Data Preparation and Training Example (training SVM on badWeather)

```bash
python3 prepare_features.py --categories badWeather
python3 train_svm.py --category badWeather --features adjacent
python3 train_svm.py --category badWeather --features temporal
python3 summarize_results.py
```

You can run all the other models (with exception of 3d_cnn) by swapping out which python file you run. e.g. if you want to do ridge instead of SVM, just run:

```bash
python3 prepare_features.py --categories badWeather
python3 train_ridge.py --category badWeather --features adjacent
python3 train_ridge.py --category badWeather --features temporal
python3 summarize_results.py
```

Results will appear in a "results" directory unless otherwise specified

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

## Run All Five Conditions

```bash
# No --categories means all five entries from the manifest.
python3 prepare_features.py

for category in baseline badWeather thermal dynamicBackground nightVideos; do
  python3 train_svm.py --category "$category" --features adjacent
  python3 train_svm.py --category "$category" --features temporal
done
```

## Arguments for running prepare_features.py

 -------------------------------------------------------------------------------------------------
  Argument                                        Default Description
  -------------------------- ---------------------------- -----------------------------------------
  `--data-root`                  `../dataset2014/dataset` Root directory containing the video
                                (relative to the script's dataset. The script expects each selected
                                        parent directory) video at
                                                          `<data-root>/<category>/<video>/input`.

  `--splits`                 `splits.json` (in the script JSON file defining the protocol,
                                               directory) categories, and each category's `train`
                                                          and `validation` video lists.

  `--categories`                        Every category in one or more category names to process.
                                            `splits.json` Each name must exist in `splits.json`,
                                                          and names must be distinct. If omitted,
                                                          all configured categories are processed.

  `--output-dir`                          `data/features` Directory in which the script writes one
                                                          `.npz` feature cache and one `.json`
                                                          metadata file per category. Created
                                                          automatically if it does not exist.

  `--train-frames`                                  `200` Number of eligible frames selected per
                                                          training video. Set to `0` to use all
                                                          eligible frames.

  `--validation-frames`                             `100` Number of eligible frames selected per
                                                          validation video. Set to `0` to use all
                                                          eligible frames.

  `--train-pixel-fraction`                         `0.20` Fraction of valid ROI pixels sampled from
                                                          each selected training frame. For
                                                          example, `0.20` samples approximately 20%
                                                          of the valid pixels. Sampling is uniform
                                                          and without replacement; there is no
                                                          class balancing.

  `--validation-pixels`                            `5000` Maximum number of valid ROI pixels
                                                          sampled from each selected validation
                                                          frame. The script samples the smaller of
                                                          this value and the number of valid pixels
                                                          in the frame.
                                                          
  `--seed`                                           `42` Random seed used for frame/pixel sampling
                                                          wherever the called sampling functions
                                                          use the supplied random generator. The
                                                          generator is reset for each category, so
                                                          processing a subset of categories does
                                                          not change another category's samples.


  -------------------------------------------------------------------------------------------------

  ## Arugments for running train_[model].py

  ----------------------------------------------------------------------------------------------
  Argument                Required / default                             Description
  ----------------------- ---------------------------------------------- -----------------------
  `--category`            Required                                       Dataset category to
                                                                         train and evaluate,
                                                                         such as a category
                                                                         listed under
                                                                         `categories` in
                                                                         `splits.json`. The
                                                                         category determines
                                                                         which fixed train,
                                                                         validation, and test
                                                                         video lists are used.

  `--features`            Required                                       Feature set to use. The
                                                                         accepted values are the
                                                                         entries in
                                                                         `FEATURE_SETS` in
                                                                         `project_utils.py`. The
                                                                         selected feature set
                                                                         determines how many
                                                                         leading columns are
                                                                         taken from the cached
                                                                         feature matrix and
                                                                         which feature names are
                                                                         recorded in the
                                                                         results.

  `--cache-dir`           `data/features`                                Directory containing
                                                                         the prepared feature
                                                                         cache for the selected
                                                                         category. The script
                                                                         expects
                                                                         `<category>.npz` and
                                                                         `<category>.json` in
                                                                         this directory. These
                                                                         are produced by the
                                                                         feature-preparation
                                                                         script.

  `--splits`              `splits.json` beside this script               JSON file defining the
                                                                         experiment protocol and
                                                                         the fixed train,
                                                                         validation, and test
                                                                         video assignments. The
                                                                         script checks that the
                                                                         cache was prepared
                                                                         using the same protocol
                                                                         and split.

  `--data-root`           Uses the data root recorded in the cache       Optional override for
                          metadata                                       the root directory
                                                                         containing the original
                                                                         dataset videos. The
                                                                         selected test videos
                                                                         are loaded from this
                                                                         location during test
                                                                         evaluation. This does
                                                                         not change the feature
                                                                         cache used for training
                                                                         and validation.

  `--output`              `results/<MODEL_NAME>/<category>/<features>`   Directory in which this
                                                                         run's model,
                                                                         configuration, metrics,
                                                                         CSV files, and figures
                                                                         are saved. If omitted,
                                                                         the default path is
                                                                         assembled from
                                                                         `MODEL_NAME`, the
                                                                         selected category, and
                                                                         the feature set. The
                                                                         directory must not
                                                                         already exist.

  `--test-frames`         `100`                                          Number of eligible
                                                                         frames selected per
                                                                         test video for
                                                                         evaluation. Set to `0`
                                                                         to evaluate all
                                                                         eligible frames. This
                                                                         is a per-video frame
                                                                         count, not a total
                                                                         frame limit across the
                                                                         category.

  `--no-video`            Off by default                                 If supplied, skips
                                                                         exporting the
                                                                         qualitative 15-second
                                                                         demo video(s). The
                                                                         model evaluation and
                                                                         other result files are
                                                                         still produced. This is
                                                                         a switch: it takes no
                                                                         value.

  `--video-fps`           `10`                                           Playback frame rate
                                                                         used when exporting the
                                                                         demo video(s). This
                                                                         controls the playback
                                                                         speed/number of frames
                                                                         per second in the
                                                                         exported demo; it is
                                                                         not the frame rate of
                                                                         the original source
                                                                         recording. Must be a
                                                                         positive integer. It is
                                                                         relevant only when
                                                                         video export is
                                                                         enabled.
                                                                         
  ----------------------------------------------------------------------------------------------

  ## Instructions for running cnn3d
