# Portfolio notebooks

Run these in order. Each notebook can be opened and executed independently.

| Notebook | Part |
|---|---|
| `00_part0_data_and_exploration.ipynb` | Data audit + Part 0.1 EDA |
| `01_part0_split_baselines_protocols.ipynb` | Part 0.2–0.4: time features, split, metrics, baselines, validation protocols |
| `02_module_a_linear_models.ipynb` | Module A |
| `03_module_b_kernel_methods.ipynb` | Module B |
| `04_module_c_ensembles.ipynb` | Module C |
| `05_module_d_neural_networks.ipynb` | Module D |
| `06_part_e_synthesis.ipynb` | Part E |

Shared loading, feature, split, scaling, metric and protocol helpers are in `bc_proxy_common.py`. Keep the bootstrap cell in each notebook: it adds this directory to `sys.path` and calls `prepare()`.

Launch JupyterLab from the repository root:

```sh
pixi run lab
```

The original `bc_proxy_starter.ipynb` at the repository root is kept as a reference and is not part of the split suite.

Notebooks have separate kernels. Part E must refit final models or load saved artifacts; it cannot see variables from the module notebooks.
