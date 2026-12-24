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

## License

GPL-2.0-or-later, see [LICENSE](LICENSE).
