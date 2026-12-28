# Kaggle-first development

Use the local machine to edit and package source. Use Kaggle for GPU model runs
and competition evaluation. Local CUDA, Chromium, WSL, and model weights are not
required for this workflow.

## Build the notebook

From the project directory in PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts/build_kaggle_notebook.py
```

The builder uses only Python's standard library and works in the existing 3.11
environment. It checks source syntax and generates:

- `build/gga-submission.ipynb`: upload this notebook to Kaggle.
- `build/gga-submission.manifest.json`: source hashes and an artifact identifier.

Edit `submission/agent.py` and its Python helper modules, then rebuild for each
experiment. Only Python files under `submission/` are packaged. Model weights,
configuration files, and extra dependencies need an explicit packaging/bootstrap
step when introduced. The large reference notebook is not included or executed.

## First website setup

1. Sign in and join [Generalist Gaming Agent](https://www.kaggle.com/competitions/generalist-gaming-agent).
   Accept the competition rules in your own account.
2. Create a notebook from the competition and import `build/gga-submission.ipynb`
   using the editor's notebook import/upload option.
3. Confirm the Generalist Gaming Agent competition data is attached. If importing
   replaces the input settings, attach it again through Add Input.
4. Disable Internet. Keep the notebook private. The starter policy needs no
   accelerator; when we introduce a model, select the competition's GPU and attach
   its offline weights and dependency datasets.
5. Run the cells. Confirm the Python version is at least 3.12, exactly one harness
   is discovered, and the source snapshot is written successfully.
6. Use **Save Version → Save & Run All**. Check that the saved version succeeds
   and its outputs include `submission.parquet`, `build-manifest.json`, and
   `environment.json`.
7. Submit that saved notebook version to the competition through Kaggle's
   submission controls. Select `submission.parquet` if prompted.
8. Wait for the competition rerun to finish. Record the notebook version,
   artifact ID, submission ID, status, public score, and runtime in
   `experiments/results.csv`.

The first submission is a pipeline check using the organizer's starter policy.
Its score is a baseline, not a model benchmark. We have not added a model yet.

## What the outputs prove

An ordinary notebook run constructs Agent and starts the organizer server. Outside
evaluation, that server writes a placeholder `submission.parquet`. This confirms
startup and enables submission, but does not run the games. The hidden-game
evaluation happens only after submitting the saved notebook version.

The trusted gateway owns game execution and scoring. Do not expect its per-game
logs or hidden-game data in participant notebook outputs. Record only information
Kaggle actually makes available.

## Iteration

Keep each experiment to one clear change. Rebuild and save a new notebook version;
match its output manifest to the local artifact ID before recording the score.
Use repeated scored runs when needed to distinguish gains from timing variation,
within the competition's submission limits.

No API credentials are needed for website uploads. Do not put credentials in
notebooks or source files.

References: [Kaggle notebooks](https://www.kaggle.com/docs/notebooks),
[Kaggle competitions](https://www.kaggle.com/docs/competitions), and the local
`kaggle_evaluation/gga/gga_inference_server.py` implementation.
