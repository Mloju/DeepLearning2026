# Make Understanding Fun: makemore

My work through Andrej Karpathy's *makemore* series: character-level language models that learn from ~32,000 names and generate new, name-like ones. It goes from a counting bigram model to an MLP to an MLP with BatchNorm. Every experiment is tracked in MLflow.

The write-up of what I learned and the results is in **[Report.md](Report.md)**.

## Folder layout

```
Makeunderstandingfun/
├── README.md                 ← you are here
├── Report.md                 ← learning report and results
├── data/
│   └── names.txt             ← dataset: one name per line (32,033 names)
├── notebooks/                ← run these in order (see below)
├── models/                   ← saved model checkpoints (.pt)
├── reference/                ← Karpathy's original makemore.py and its README
├── makemore_mlflow.db        ← MLflow tracking database (all runs)
└── mlruns/                   ← MLflow artifacts (saved files attached to runs)
```

## Notebooks

| # | Notebook | What it covers |
|---|---|---|
| 1 | [01_bigrams_guided.ipynb](notebooks/01_bigrams_guided.ipynb) | Bigram model: counting character pairs, probabilities, sampling names, loss |
| 2 | [02_mlp_guided.ipynb](notebooks/02_mlp_guided.ipynb) | MLP with a 3-character context: embeddings, hidden layer, training loop. Ends with the **size sweep** and the **interactive experiment panel** |
| 2b | [02_mlp_size_experiments.ipynb](notebooks/02_mlp_size_experiments.ipynb) | Focused experiment: Model A vs. Model B, then the sweep of embedding size, hidden size and training steps |
| 2c | [02_mlp_checkpoint.ipynb](notebooks/02_mlp_checkpoint.ipynb) | Compact MLP baseline that saves `models/mlp.pt`, reloads it and reports test loss |
| 3 | [03_batchnorm_guided.ipynb](notebooks/03_batchnorm_guided.ipynb) | Activations, gradients, Kaiming init, BatchNorm, a deeper 6-layer network |
| 3b | [03_batchnorm_comparison.ipynb](notebooks/03_batchnorm_comparison.ipynb) | MLP with vs. without BatchNorm, saturation and gradient checks, and the final model comparison |

All notebooks expect to be opened from the `notebooks/` folder (VS Code and Jupyter do this by default). They read `../data/names.txt`, save to `../models/` and log to `../makemore_mlflow.db`.

## Saved models (`models/`)

| File | Made by | Contents |
|---|---|---|
| `mlp.pt` | `02_mlp_checkpoint` | MLP weights (`C, W1, b1, W2, b2`) plus `stoi` / `itos` |
| `batchnorm_with_curve.pt` | `03_batchnorm_comparison` | MLP + BatchNorm weights, running statistics and the validation curve |
| `batchnorm.pt`, `bigram.pt` | earlier sessions | Earlier BatchNorm and bigram checkpoints |

Load one with `torch.load("../models/mlp.pt", weights_only=True)`.

## Experiment tracking with MLflow

Every training run logs its settings, loss curve and final train / validation / test loss to `makemore_mlflow.db`.

| MLflow experiment | Filled by |
|---|---|
| `Makemore_Language_Model` | the guided notebooks, the size sweep and the experiment panel |
| `Makemore` | `02_mlp_checkpoint` and `03_batchnorm_comparison` |

**Open the UI.** Either run the last cell of `02_mlp_guided.ipynb`, or from this folder run:

```bash
mlflow ui --backend-store-uri sqlite:///makemore_mlflow.db
```

Then open http://127.0.0.1:5000. If port 5000 is busy, add `--port 5001`. Running `mlflow ui` from a different folder will show an empty database.

Useful filters in the UI search box:
- `tags.sweep = "hidden_size"` (or `"embedding_size"`, `"training_steps"`): one sweep
- `tags.source = "ui"`: runs from the interactive panel

## Quick start

```bash
pip install torch matplotlib pandas ipywidgets mlflow
```

Open `notebooks/01_bigrams_guided.ipynb` and work forward. For the fastest way to experiment, run `02_mlp_guided.ipynb` top to bottom and use the **experiment panel** at the end. It has sliders for embedding size, hidden size, training steps and learning rate.

## Reference

`reference/makemore.py` is Karpathy's original single-file implementation (bigram → Transformer), included for comparison. See [reference/README.md](reference/README.md). It also needs `tensorboard` (`pip install tensorboard`). Example run, from the `reference/` folder:

```bash
python makemore.py -i ../data/names.txt -o names --type mlp --max-steps 5000
```
