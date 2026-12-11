# Portfolio notebooks

Run these in order. Each notebook can be opened and executed independently.

| Notebook | Part |
|---|---|
| `00_part0_common_core.ipynb` | Part 0: data, EDA, split, metrics, baselines, validation protocols |
| `02_module_a_linear_models.ipynb` | Module A |
| `03_module_b_kernel_methods.ipynb` | Module B |
| `04_module_c_ensembles.ipynb` | Module C |
| `05_module_d_neural_networks.ipynb` | Module D |
| `06_part_e_synthesis.ipynb` | Part E |

Part 0 keeps the original starter structure and code, with only the minimum loader changes needed for `Report-2-BlackCarbon-proxy-data-clean.csv` (ISO dates and the clean-file path).

Modules A–D and Part E use shared loading, feature, split, scaling, metric and protocol helpers from `bc_proxy_common.py`. Keep the bootstrap cell in those notebooks: it adds this directory to `sys.path` and calls `prepare()`.

Launch JupyterLab from the repository root:

```sh
pixi run lab
```

## VS Code (one-time setup)

The Pixi environment is registered as a user Jupyter kernel called **Python (portfolio-ML)**, and every notebook here pins it in `metadata.kernelspec`, so VS Code selects it automatically — no kernel picking per notebook.

1. Re-register the kernel only if the checkout moved or the environment was recreated: `pixi run kernel`.
2. Open the folder over **WSL Remote** (`Ctrl+Shift+P` → `WSL: Reopen Folder in WSL`). The kernel is a Linux binary, so do not open the folder through a Windows `\\wsl$\...` path.
3. Install the recommended extensions when prompted (`ms-vscode-remote.remote-wsl`, `ms-python.python`, `ms-toolsai.jupyter`).

`.vscode/settings.json` points `python.defaultInterpreterPath` at `.pixi/envs/default/bin/python` and pins `jupyter.notebookFileRoot` to the repository root. Data paths resolve from the notebook/helper file location, so the working directory does not matter.

The original `bc_proxy_starter.ipynb` at the repository root is kept as a reference.

Notebooks have separate kernels. Part E must refit final models or load saved artifacts; it cannot see variables from the module notebooks.
