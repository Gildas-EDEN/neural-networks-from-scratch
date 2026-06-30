# Neural Networks from Scratch

Building neural networks from first principles, from a single neuron up to a deep
network trained with modern tricks. Demonstrates the fundamentals rather than
just calling a high-level API.

## Highlights

- **Exercise 1 — Single neuron**: manual implementation, training, learning
  curve, decision boundary.
- **Exercise 2 — Multilayer Perceptron**: with learning-rate schedulers
  (step decay, exponential decay) and a comparison of their convergence.
- **Exercise 3 — Deep Neural Network (PyTorch)**: mini-batch training, LR decay,
  early stopping, evaluation (test accuracy, confusion matrix, per-class
  accuracy, misclassified digits).

## Dataset

| | |
|---|---|
| **Name** | Digits (8×8 handwritten digit images) |
| **Source** | `sklearn.datasets.load_digits()` — bundled with scikit-learn |
| **Reproducibility** | 100% reproducible, no external download |

```python
from sklearn.datasets import load_digits
X, y = load_digits(return_X_y=True)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

## Author

Gildas Edenakpo — M2 Econometrics & Data Science, Aix-Marseille School of Economics.
