# CDnet change detection

Run commands from this directory after installing `requirements.txt`.

## Prepare and train

```bash
python3 prepare_features.py --categories badWeather
python3 train_svm.py --category badWeather --features adjacent
python3 train_svm.py --category badWeather --features temporal
python3 summarize_results.py
```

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
