# CNN Image Classification

A convolutional neural-network project for classifying images from a ten-class subset of CIFAR-10. The repository contains the training code, validation previews, saved metrics, plots, and the project report.

## Contents

- CNN training and evaluation in [`main.py`](main.py).
- Dataset preview utility in [`view_dataset.py`](view_dataset.py).
- Saved learning curves, confusion matrices, classification reports, and comparison charts in [`results/`](results/).
- A PDF report in [`Project2_CNN_Report.pdf`](Project2_CNN_Report.pdf).

## Project structure

```text
.
├── dataset_preview/       # Small visual dataset previews
├── results/               # Metrics, plots, and evaluation reports
├── main.py                # Training and evaluation entry point
├── view_dataset.py        # Preview helper
├── requirements.txt
├── Project2_CNN_Report.pdf
└── README.md
```

## How to run

Python 3.10+ is recommended.

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run training and evaluation:

```bash
python main.py
```

The generated metrics and plots are written to `results/`. The PDF report summarizes the experiment and its results.
