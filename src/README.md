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

The original `bc_proxy_starter.ipynb` at the repository root is kept as a reference.

Notebooks have separate kernels. Part E must refit final models or load saved artifacts; it cannot see variables from the module notebooks.
