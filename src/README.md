# Portfolio notebooks

Run these in order. Each notebook can be opened and executed independently.

| Notebook | Part |
|---|---|
| `0_common_core.ipynb` | Part 0: data, EDA, split, metrics, baselines, validation protocols |
| `A_linear_models.ipynb` | Module A |
| `B_kernel_methods.ipynb` | Module B |
| `C_ensembles.ipynb` | Module C |
| `D_neural_networks.ipynb` | Module D |
| `E_synthesis.ipynb` | Part E |

Part 0 is complete and uses `Report-2-BlackCarbon-proxy-data-clean.csv`. It includes the EDA answers, BC-unit baselines, and the six-protocol linear/RF validation experiment.

Modules A–D and Part E use shared loading, feature, split, scaling, metric and protocol helpers from `bc_proxy_common.py`. Keep the bootstrap cell in those notebooks: it adds this directory to `sys.path` and calls `prepare()`.

Launch JupyterLab from the repository root:

```sh
pixi run lab
```

## VS Code (one-time setup)

The Pixi environment is registered as a user Jupyter kernel called **Python (portfolio-ML)**. `C_ensembles.ipynb`, `D_neural_networks.ipynb`, and `E_synthesis.ipynb` pin it in `metadata.kernelspec`; `0_common_core.ipynb`, `A_linear_models.ipynb`, and `B_kernel_methods.ipynb` currently use `python3` (re-pin if you want VS Code to select it automatically).

1. Re-register the kernel only if the checkout moved or the environment was recreated: `pixi run kernel`.
2. Open the folder over **WSL Remote** (`Ctrl+Shift+P` → `WSL: Reopen Folder in WSL`). The kernel is a Linux binary, so do not open the folder through a Windows `\\wsl$\...` path.
3. Install the recommended extensions when prompted (`ms-vscode-remote.remote-wsl`, `ms-python.python`, `ms-toolsai.jupyter`).

`.vscode/settings.json` points `python.defaultInterpreterPath` at `.pixi/envs/default/bin/python` and pins `jupyter.notebookFileRoot` to the repository root. Data paths resolve from the notebook/helper file location, so the working directory does not matter.

The original `bc_proxy_starter.ipynb` at the repository root is kept as a reference.

Notebooks have separate kernels. Part E must refit final models or load saved artifacts; it cannot see variables from the module notebooks.
