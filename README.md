# henceforth

Streaming anomaly detection on ESA-ADB (Mission 1), comparing continual-learning
strategies that adapt the model as telemetry streams in. Master's thesis code.

Requires Python >= 3.14 and [uv](https://docs.astral.sh/uv/).

```sh
uv run henceforth new experiments/my-exp    # writes config.toml from a template
uv run henceforth run experiments/my-exp --data-root data
uv run henceforth summary experiments/my-exp
uv run henceforth plot experiments --data-root data
```

## Saving per-channel errors

To try different thresholds offline, add `save_errors = true` above `[data]`
in the experiment's `config.toml`. It defaults to `false`.

Each dev and full arm then writes `errors.npy` beside `scores.npy`. It contains
the float32 errors after horizon aggregation and before thresholding, with one
row per score and one column per target. The run's `channels.json` lists the
columns in order. For a 58-channel Mission 1 run, allow about 1.7 GB per dev
arm and 3.4 GB per full arm.

## License

GPL-2.0-or-later, see [LICENSE](LICENSE).
