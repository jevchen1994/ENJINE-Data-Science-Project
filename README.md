# ENJINE Data Challenge

This project explores company-level sales prediction using financial, momentum, and time-based features. The notebook compares several regression approaches, including tree-based models, recurrent neural networks, and XGBoost.

## Project structure

```text
.
├── data/
│   └── data_science_challenge_dataset.csv
├── ENJINE Data Challenge.ipynb
├── enjine_helpers.py
├── enjine_models.py
├── requirements.txt
└── README.md
```

## Setup

Python 3.11 is recommended.

From the project directory, create and activate a virtual environment, then install the dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run the notebook

Open `ENJINE Data Challenge.ipynb` in VS Code, select the `.venv` Python interpreter as the notebook kernel, and run the cells from top to bottom. Start VS Code or Jupyter from this project directory so the notebook can find the data and `enjine_helpers.py`.

The notebook expects the dataset at:

```text
data/data_science_challenge_dataset.csv
```

## Analysis overview

The notebook cleans missing values, compares two approaches for imputing momentum data, examines feature relationships, and evaluates linear regression, Ridge, Lasso, decision tree, random forest, Keras LSTM, PyTorch LSTM, and XGBoost models. It also uses randomized search to tune random-forest hyperparameters.

Reusable momentum conversion and sequence-preparation functions are defined in `enjine_helpers.py`. The experimental PyTorch LSTM architecture is defined in `enjine_models.py`.

## Data use

The dataset is expected to be present in `data/`. Confirm that its license and challenge terms permit redistribution before publishing the CSV in a public repository.
