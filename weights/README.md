# Route B adapters

27 PyTorch state dicts: `{variant}_f{percent}_s{seed}.pt`, variant in `mlp`, `gat_road`, `gat_rewired`,
percent of the training period in 3, 10, 100, seed in 0, 1, 2. Trained by notebook 02 with the settings in
`docs/analysis_plan.md` (logged 16 Dec 2026, before training). To score them on test, copy this folder's `.pt`
files to `MyDrive/ai651_d1/routeB/weights/` and run notebook 04. Load with
`routeb_lib.Adapter(graph=(variant != "mlp")).load_state_dict(torch.load(path))`.
