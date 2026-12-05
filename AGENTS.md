# AGENTS.md

## Project shape

- Notebook suite under `src/`: Part 0 is split into data/EDA and split/baselines notebooks; Modules A–D and Part E each have one notebook. Start with `00_part0_data_and_exploration.ipynb`.
- Shared data/feature/split/metric code is in `src/bc_proxy_common.py`; notebooks orchestrate and add analysis.
- The root `bc_proxy_starter.ipynb` is the original reference. Do not edit it; work in `src/`.
- No test suite. Keep the project notebook-based unless the user asks otherwise.
- Assignment is **Option 2**: complete Part 0, Modules A–D, and Part E. No reports. D4 is optional.
- The PDF is the task spec; the notebook sections mirror it.

## Environment

- Always run Python through Pixi: `pixi run python ...`. System Python 3.15 does not have project dependencies.
- `pixi install` recreates the environment; `pixi.lock` is committed.
- Python 3.12 with numpy, pandas, scikit-learn, scipy, statsmodels, matplotlib, seaborn, jupyterlab, ipykernel, nbconvert.
- Do not add PyTorch until Module D begins; the current environment is deliberately lightweight.
- CPU-only machine (12 cores, ~15 GB RAM). Keep models CPU-sized; subsample before GP/kernel work.
- Start the UI with `pixi run lab` → `http://localhost:8888/lab?token=bc-proxy-dev`.
- No tests exist. Verify by executing the relevant notebook top-to-bottom, e.g. `pixi run jupyter nbconvert --to notebook --execute --output-dir /tmp/opencode/executed src/00_part0_data_and_exploration.ipynb`.

## MCP tooling

- `opencode.jsonc` configures **context7** (library docs) and **jupyter**.
- Jupyter MCP uses `mcp-jupyter-notebook` in local-kernel mode; it does **not** require JupyterLab to be running.
- It opens `src/00_part0_data_and_exploration.ipynb` via `--notebook-path`. Use `notebook_open` for the other notebooks; update the default if the entry notebook changes.
- The config uses absolute paths to this checkout. Moving the repo requires updating the `uvx`/`python` paths.
- `JUPYTER_PATH` points at `.pixi/envs/default/share/jupyter` so the MCP server finds the `python3` kernelspec. Do not remove it.
- Prefer Jupyter MCP tools for notebook reads, edits, and execution. Do not hand-edit `.ipynb` JSON while it is open; use `notebook_code_execute` for quick checks that should not add cells.
- Check server state with `opencode mcp list`. If Jupyter stays `pending`, verify `.pixi/envs/default` exists and `JUPYTER_PATH` points to its `share/jupyter` directory.

## Dataset

- Use `Report-2-BlackCarbon-proxy-data-clean.csv`; it is already cleaned.
- Format: `;`-separated, ISO UTC dates, short column names (`BC`, `UFP`, `PM10`, …, `T`, `RH`), 4,196 rows, no missing values.
- The PDF says 4,223 rows; the actual CSV has 4,196.
- **Do not run** the starter's Section 1.1 `parse_mixed_dates` or Section 1.2 `blank_repeated_blocks`. They target the old messy file: the date parser fails on ISO timestamps and the block cleaner can mutate already-clean data.
- `src/bc_proxy_common.py` already loads the clean CSV and parses with `pd.to_datetime(..., utc=True)`; do not reintroduce the old starter path.
- There are 47 gaps longer than one hour, including a 96-day April–July break and a 20-day August gap. Use `segment`; skip windows that cross segment boundaries.

### Fixed split (do not change)

| Split | Period |
|---|---|
| Train | 2019-01-01 → 2019-09-09 20:00 |
| Validation | 2019-09-09 21:00 → 2019-10-07 09:00 |
| Test | 2019-10-07 10:00 → 2019-11-05 21:00 |

- Tune only on train/validation with `TimeSeriesSplit`; touch the test set once, in Part E.
- `USE_LOG_TARGET` is the only split-related setting that may change. BC is right-skewed (mean 1.31, median 0.97); log target is the sensible default.
- Metrics are reported in BC units after back-transformation. Remember `exp()` predicts the conditional median, not the mean.

## Data relationships to expect

- `NOx ≈ 1.009·NO2 + 1.529·NO`; NO/NO2/NOx are nearly collinear. Expect huge condition numbers/VIF and unstable coefficients.
- `PM1 ⊂ PM2.5 ⊂ PM10`; expect multicollinearity and diluted tree importances.
- Do not silently drop these columns before the experiment that is meant to expose the problem.

## Working conventions

- Keep the shared pipeline in `src/bc_proxy_common.py`; keep module-specific code and analysis in the notebooks. No `pytest`.
- Keep the bootstrap cell in each notebook: it adds `src/` to `sys.path` and calls `prepare()`.
- Notebooks have separate kernels. Part E must refit final models or load saved artifacts; it cannot see module-notebook variables.
- Preserve the notebook order documented in `src/README.md` and add markdown interpretation under figures and experiments.
- Fix seeds (`SEED = 42`); fit scalers inside training folds/CV pipelines only.
- Use UTC for hour/day-of-week features.
- `.pixi/` and Jupyter checkpoints are ignored by Git.
