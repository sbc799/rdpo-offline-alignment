# Paper Report Assets

Generate tables, figures, and the metrics snapshot with:

```bash
python scripts/make_report_assets.py --methods sft,dpo,simpo,rdpo,reward_probe
```

On the local Windows workspace, the `py310` conda environment has `matplotlib`:

```powershell
& 'D:\envs\miniconda3\envs\py310\python.exe' scripts/make_report_assets.py --methods sft,dpo,simpo,rdpo,reward_probe
```

Outputs:

- `report/main.tex`: Overleaf-ready paper-style report draft.
- `report/tables/*.tex`: LaTeX tabular files included by `main.tex`.
- `report/figures/*.pdf`: Generated plots, if `matplotlib` is installed.
- `report/data/metrics.json`: Full collected metrics snapshot.

If your SFT UltraFeedback preference metrics were computed manually, create:

```bash
report/manual_metrics.json
```

Use the format shown in:

```bash
report/manual_metrics.example.json
```

Then rerun `make_report_assets.py`.
