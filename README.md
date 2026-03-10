# Simple Denoising Diffusion Probabilistic Model

This project trains a small DDPM on MNIST in `main.ipynb`, saves the trained checkpoint, and generates sample images by starting from Gaussian noise and running reverse diffusion.

## What the notebook does
- trains `DDPMUnet` on MNIST
- automatically downloads MNIST into `data/` if it is not already present
- saves the trained weights and optimizer state to `models/ddpm_mnist.pt`
- generates 16 samples from random Gaussian noise
- saves a grid image to `models/samples/generated_grid.png`
- saves individual generated images to `models/samples/sample_01.png`, `sample_02.png`, and so on
- reloads the saved checkpoint and generates another grid at `models/samples/generated_grid_reloaded.png`

## Requirements
- Python 3.10+ recommended
- `pip`
- Jupyter Notebook, JupyterLab, or an IDE that can run `.ipynb` files such as PyCharm

Install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

## How to run
This repository is notebook-based. The entrypoint is `main.ipynb`.

### Option 1: Run in PyCharm
1. Open the project folder.
2. Open `main.ipynb`.
3. Select your Python interpreter or virtual environment.
4. Run the cells from top to bottom.

### Option 2: Run with Jupyter
Start Jupyter from the project root:

```bash
jupyter lab
```

or:

```bash
jupyter notebook
```

Then open `main.ipynb` and run all cells in order.

## Notebook execution order
Run the notebook top to bottom without skipping cells:
1. device selection
2. hyperparameter setup
3. dataset and dataloader creation
4. diffusion schedule creation
5. model definition
6. training loop
7. checkpoint save and sample generation
8. checkpoint reload and second sample generation

## What happens during execution
- The code chooses `cuda`, `mps`, or `cpu` automatically.
- MNIST is loaded with values scaled to `[-1, 1]`.
- The training section fits the model for the configured number of epochs.
- After training, the notebook saves the checkpoint and writes generated sample images to disk.
- The final cells show how to reload the saved model and sample again without retraining.

## Outputs
The notebook creates these folders automatically if they do not already exist:
- `models/`
- `models/samples/`

Expected output structure:

```text
models/
├── ddpm_mnist.pt
└── samples/
    ├── generated_grid.png
    ├── generated_grid_reloaded.png
    ├── sample_01.png
    ├── sample_02.png
    └── ...
```

## Notes
- Training on CPU will work, but it can be slow.
- If you already have the MNIST files under `data/MNIST/`, they will be reused.
- You can change `epochs`, `batch_size`, `T`, and other hyperparameters near the top of `main.ipynb`.

## Reload a saved model later
The notebook includes `save_checkpoint(...)`, `load_checkpoint(...)`, and `sample_from_noise(...)` helpers so you can restore the saved model in a fresh session and generate new samples without retraining.
