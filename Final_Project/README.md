# Final Project: Automating the Training of a CNN on Fashion-MNIST

BA-64061-002 Advanced Machine Learning, Fall 2026. Shujath Ali Ansari Mohammed.

I train a small CNN on Fashion-MNIST and measure what three automated tools add: monitoring (TensorBoard, CSVLogger), early stopping, and Hyperband hyperparameter search with Keras Tuner. The notebook was run on Kaggle (GPU T4).

## Experiments

| Experiment | What it does |
|---|---|
| E1 | Baseline CNN, fixed 30 epochs |
| E2 | Same CNN with `EarlyStopping` (patience 3, restore best weights) |
| E3 | Keras Tuner `Hyperband` search, 30 trials (max 12 epochs, factor 3) |
| E4 | Best E3 model retrained with `EarlyStopping` + `ReduceLROnPlateau` |

## Results (held-out test set, 10,000 images)

| Model | Test accuracy | Test loss | Training time | Total compute |
|---|---:|---:|---:|---:|
| E1 Baseline | 90.79% | 0.604 | 89.0 s | 89.0 s |
| E2 Early stopping | 91.40% | 0.251 | 29.9 s | 29.9 s |
| E4 Tuned | **91.68%** | 0.252 | 59.8 s | 565.0 s (incl. 505.2 s search) |

Early stopping cut training time by 66% and test loss by 58%. The tuned model was the most accurate, but the full search-and-retrain pipeline used about 19 times the compute of early stopping for 0.28 extra percentage points.

## Files

| File | Description |
|---|---|
| `Final_Project_Report.pdf` | Final report (submitted on Canvas) |
| `Final_Project_Report.docx` | Editable copy of the report |
| `Final_Project_Notebook.ipynb` | The executed Kaggle notebook with its original outputs |
| `Final_Project_Notebook.html` | Same notebook as a web page |
| `fashion_cnn_experiments.py` | Readable source of the experiments (identical to the code run in the notebook) |
| `make_figures.py` | Builds every figure in the report from `results.json` |
| `results.json` | All results from the Kaggle run, including full training histories |
| `figures/` | The seven report figures |

## How to reproduce

```
pip install tensorflow keras-tuner matplotlib
python fashion_cnn_experiments.py          # writes results.json, logs/ and the saved model
python make_figures.py results.json figures
tensorboard --logdir logs/tb               # view the training curves
```

A GPU is recommended (about 12 minutes on a Kaggle T4). Results can vary slightly between runs because GPU training is not fully deterministic.
