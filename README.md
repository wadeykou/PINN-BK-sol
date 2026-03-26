# PINN-QCD: Gluon Saturation & $F_2$ Structure Function

This repository contains the PyTorch implementation for solving QCD evolution equations and fitting the proton $F_2$ structure function using Physics-Informed Neural Networks (PINNs). 

By combining the Color Dipole Model with deep learning, this code extracts the dipole scattering amplitude and quantifies physical uncertainties using Bootstrap ensembling.

## ✨ Key Features
* **Physics-Informed Neural Networks:** Uses QCD evolution equations (incorporating linear growth, non-linear recombination, and diffusion) as a PDE loss function to train the network.
* **Color Dipole Model Integration:** Calculates the $F_2$ structure function by convoluting the predicted dipole amplitude with the photon-quark wavefunction.
* **Uncertainty Quantification:** Employs a Bootstrap method to train multiple models on subsampled data, providing robust $2\sigma$ error bands for predictions.
* **Automated Parameter Fitting:** Dynamically optimizes phenomenological parameters during training.

## 🚀 Quick Start

**1. Install Dependencies**
Ensure you have Python installed, then install the required packages:
```bash
pip install torch pandas numpy matplotlib
```

**2. Prepare the Data**
Make sure your experimental data file is located at `data/F2_ALL_avg_totalerr_ivar.csv`. 

**3. Run the Code**
```bash
BK-F2-PINN-test3-b.py
```
*Note: The script will automatically use a GPU if available, otherwise it will run on the CPU.*

## 📂 Repository Structure
* `BK-F2-PINN-test3-b.py`: The core script containing the PINN model, physics calculator, and training loop.
* `data/`: Directory for input datasets (e.g., HERA cross-section data).
* `output_new1/`: Automatically generated folder containing output plots (`.pdf`), loss history, and saved model weights (`.pth`).

## 📖 Citation

If you use this code in your research, please cite our paper:

```bibtex
@article{Kou:2026iau,
    author = "Kou, Wei and Chen, Xurong",
    title = "{Universality of Gluon Saturation from Physics-Informed Neural Networks}",
    eprint = "2601.16391",
    archivePrefix = "arXiv",
    primaryClass = "hep-ph",
    month = "1",
    year = "2026"
}
```
