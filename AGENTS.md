# AGENTS.md

## Project shape

- Notebook suite under `src/`: one Part 0 notebook (`0_common_core.ipynb`), one notebook per module A–D (`A_linear_models.ipynb` … `D_neural_networks.ipynb`), and one Part E notebook (`E_synthesis.ipynb`).
- Part 0 is complete and executed. It keeps the starter's Part 0 section order but includes the clean-CSV loader, completed EDA answers, BC-unit baselines, and the six-protocol linear/RF experiment. Module A material lives in `A_linear_models.ipynb`.
- Modules A, B, and C are complete and executed with markdown interpretations. Module D is complete and executed (including optional D4). Part E is in progress: E1–E3 are complete; E4 remains.
- Modules A–D and Part E use shared code from `src/bc_proxy_common.py`.
- The root `bc_proxy_starter.ipynb` is the original reference. Do not edit it; work in `src/`.
- No test suite. Keep the project notebook-based unless the user asks otherwise.
- Assignment is **Option 2**: complete Part 0, Modules A–D, and Part E. No reports. D4 is optional.
- The PDF is the task spec; the notebook sections mirror it.

## Environment

- Always run Python through Pixi: `pixi run python ...`. System Python 3.15 does not have project dependencies.
- `pixi install` recreates the environment; `pixi.lock` is committed.
- Python 3.12 with numpy, pandas, scikit-learn, scipy, statsmodels, matplotlib, seaborn, jupyterlab, ipykernel, nbconvert, uv, and pytorch-cpu (CPU-only).
- CPU-only machine (12 cores, ~15 GB RAM). Keep models CPU-sized; subsample before GP/kernel work.
- Start the UI with `pixi run lab` → `http://localhost:8888/lab?token=bc-proxy-dev`.
- VS Code: the Pixi env is registered as the user kernelspec `portfolio-ml` (display name "Python (portfolio-ML)"). `D_neural_networks.ipynb` and `E_synthesis.ipynb` pin it in `metadata.kernelspec`; `0_common_core.ipynb`, `A_linear_models.ipynb`, `B_kernel_methods.ipynb`, and `C_ensembles.ipynb` currently use `python3` (re-pin if automatic selection is needed). `pixi run kernel` re-registers it after a move or env rebuild; `.vscode/settings.json` sets the interpreter path. Open the repo over WSL Remote, not via `\\wsl$`.
- No tests exist. Verify by executing the relevant notebook top-to-bottom, e.g. `pixi run jupyter nbconvert --to notebook --execute --output-dir /tmp/opencode/executed src/0_common_core.ipynb`.

## MCP tooling

- `opencode.jsonc` configures **context7** (library docs) and **jupyter**.
- Do not install or re-enable OpenCode plugins (including the removed auto-resume plugin). Keep no project plugins and `"plugins": []` in the global config; MCP servers in `opencode.jsonc` are separate and stay configured.
- Jupyter MCP uses `mcp-jupyter-notebook` in local-kernel mode; it does **not** require JupyterLab to be running.
- It opens `src/0_common_core.ipynb` via `--notebook-path`. Use `notebook_open` for the other notebooks; update the default if the entry notebook changes.
- The config uses absolute paths to this checkout. Moving the repo requires updating the `uvx`/`python` paths.
- `JUPYTER_PATH` points at `.pixi/envs/default/share/jupyter` so the MCP server finds the `python3` kernelspec. Do not remove it.
- Prefer Jupyter MCP tools for notebook reads, edits, and execution. Do not hand-edit `.ipynb` JSON while it is open; use `notebook_code_execute` for quick checks that should not add cells.
- Check server state with `opencode mcp list`. If Jupyter stays `pending`, verify `.pixi/envs/default` exists and `JUPYTER_PATH` points to its `share/jupyter` directory.

## Dataset

- Use `Report-2-BlackCarbon-proxy-data-clean.csv`; it is already cleaned.
- Format: `;`-separated, ISO UTC dates, short column names (`BC`, `UFP`, `PM10`, …, `T`, `RH`), 4,196 rows, no missing values.
- The PDF says 4,223 rows; the actual CSV has 4,196.
- Part 0 keeps the starter's original `parse_mixed_dates` function for reference but does not call it; the clean file is parsed with `pd.to_datetime(..., utc=True)`.
- The original `blank_repeated_blocks` audit runs on the clean file and should flag zero copied values.
- `src/bc_proxy_common.py` loads the clean CSV for the module notebooks; Part 0 has its own loader.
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

- Part 0 is standalone; keep its split code as the reference. Modules A–D and Part E use `src/bc_proxy_common.py`; keep the shared split consistent with Part 0. No `pytest`.
- Keep the bootstrap cell in the module notebooks: it adds `src/` to `sys.path` and calls `prepare()`. Part 0 does not use it.
- Notebooks have separate kernels. Part E must refit final models or load saved artifacts; it cannot see module-notebook variables.
- Preserve the notebook order documented in `src/README.md` and add markdown interpretation under figures and experiments.
- Fix seeds (`SEED = 42`); never fit scalers on validation/test data. The module notebooks currently scale once on the training split (`Xs_train`); if a CV experiment must be strictly fold-isolated, wrap the scaler in a pipeline.
- Kernel methods: `KernelRidge` RBF uses `gamma = 1/(2*l**2)` to match GP `RBF(length_scale=l)`. `KernelRidge` accepts pairwise-kernel strings/callables; `GaussianProcessRegressor` uses kernel objects from `sklearn.gaussian_process.kernels`. Do not double-count noise: use GP `alpha` or `WhiteKernel`, with tiny `alpha` only as numerical jitter when `WhiteKernel` is present.
- Use UTC for hour/day-of-week features.
- `.pixi/` and Jupyter checkpoints are ignored by Git.
