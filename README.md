# GNN Graphene Band Structure Predictor

Predicts the electronic band structure of strained 2D graphene along the $\Gamma \to K \to M \to \Gamma$ high-symmetry path using a PyTorch Geometric Graph Neural Network (`EdgeConv` + global lattice conditioning) trained on tight-binding physics simulations.

## Overview

1. **Physics-Based Dataset Generation (`src/dataset.py`)**
   - Generates strained graphene unit cells by applying random 2D strain tensors ($\varepsilon_{11}, \varepsilon_{22}, \varepsilon_{12}$) and small atomic perturbations.
   - Computes nearest-neighbor bond vectors across periodic boundary shifts (`(0, 0)`, `(-1, 0)`, `(0, -1)`), reciprocal lattice vectors $(b_1, b_2)$, and the tight-binding Hamiltonian $H(k)$ with exponential hopping decay $t = t_0 \exp(-\beta (d - d_0) / d_0)$.
   - Represents each crystal as a PyTorch Geometric `Data` graph:
     - **Nodes (`x`)**: 2 carbon atoms with 2D coordinates and atomic number `[x, y, 6.0]`
     - **Edges (`edge_index`, `edge_attr`)**: 6 directed periodic bonds with `[distance, sx, sy]`
     - **Global features (`u`)**: Strained lattice vectors `[a1_x, a1_y, a2_x, a2_y]`
     - **Target (`y`)**: Valence and conduction band energies along $\Gamma \to K \to M \to \Gamma$

2. **Model Architecture (`src/model.py`)**
   - Linear node embedding followed by two custom `EdgeConv` (`MessagePassing`) layers that incorporate bond distance and periodic shift features.
   - `global_mean_pool` over atoms concatenated with the global strained lattice vectors `u`, passed through a 3-layer MLP to predict the full band structure.

3. **Visualization (`src/visualize.py`)**
   - Plots the 3×3 periodic strained crystal lattice alongside the predicted vs. ground-truth (or pristine vs. strained) band structure.

## Project Structure

```text
GNN_Graphene/
├── src/
│   ├── __init__.py
│   ├── dataset.py          # GrapheneDatasetGenerator (tight-binding + PyG Data)
│   ├── model.py            # EdgeConv & BandPredictorGNN
│   └── visualize.py        # Crystal & band structure plotting
├── generate_dataset.py     # CLI to generate and save .pt dataset
├── train.py                # CLI to train, evaluate, and plot predictions
├── main.ipynb              # Original exploratory notebook
├── requirements.txt
└── .gitignore
```

## Quickstart

```bash
pip install -r requirements.txt
```

### 1. Generate Dataset
```bash
python generate_dataset.py --num-samples 10000 --strain-range 0.08 --n-points-segment 25 --output data/graphene_dataset.pt --plot-sample outputs/sample.png
```

### 2. Train & Evaluate
```bash
python train.py --dataset data/graphene_dataset.pt --epochs 1000 --batch-size 64 --lr 1e-4
```

If `--dataset` does not exist yet, `train.py` will automatically generate and save it before training.

## Results (Kaggle GPU Run)

- **Dataset:** 10,000 samples (`Train=8,000`, `Val=1,000`, `Test=1,000`), up to 8% strain, 25 k-points/segment
- **Model:** `BandPredictorGNN` (70,682 parameters)
- **Best Validation MSE (Epoch 297):** `0.011978 eV²` (RMSE ≈ `0.110 eV`)
- **Final Test MSE:** `0.012074 eV²` (RMSE ≈ `0.110 eV`)

> **Units:** Band energies are in eV (tight-binding hopping $t_0 = -2.7$ eV) and are not normalized before training, so the MSE loss is in eV². The RMSE is the typical per-point error of a predicted band energy, compared with a band range of roughly ±8 eV.

### Sample Strained Graphene & Band Structure
![Strained Graphene Sample](assets/cell_3_plot_1.png)

### Test Set Prediction vs. Ground Truth
![Test Sample 1 Prediction](assets/cell_9_plot_2.png)
