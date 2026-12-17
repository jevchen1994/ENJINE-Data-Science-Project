# ENJINE Data Challenge

This project explores company-level sales prediction using financial, momentum, and time-based features. The notebook compares several regression approaches, including tree-based models, recurrent neural networks, and XGBoost.

## Project structure

```text
.
├── data/
│   └── data_science_challenge_dataset.csv
├── ENJINE Data Challenge.ipynb
├── enjine_helpers.py
├── enjine_imports.py
├── enjine_models.py
├── requirements.txt
└── README.md
```

## Setup

Python 3.11 is recommended.
The notebook was run end to end with Python 3.11.9, pandas 3.1.2, scikit-learn 1.9.1, TensorFlow 2.22.0, PyTorch 2.15.0, and XGBoost 3.2.0. Dependencies are not pinned, so other versions may behave differently.

From the project directory, create and activate a virtual environment, then install the dependencies. The short path helps avoid Windows path-length errors when installing TensorFlow:

```powershell
python -m venv "$HOME\.venvs\enjine-data-challenge"
& "$HOME\.venvs\enjine-data-challenge\Scripts\Activate.ps1"
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run the notebook

Open `ENJINE Data Challenge.ipynb` in VS Code, select the `enjine-data-challenge` Python interpreter as the notebook kernel, and run the cells from top to bottom. Start VS Code or Jupyter from this project directory so the notebook can find the data and `enjine_helpers.py`.

If the environment is not listed, choose **Select Another Kernel**, then **Python Environments**, and browse to `.venvs\enjine-data-challenge\Scripts\python.exe` inside your Windows user folder.

The notebook includes computationally intensive model tuning and neural-network training. Existing saved outputs may reflect an earlier run; rerun the notebook to refresh them.

The notebook expects the dataset at:

```text
data/data_science_challenge_dataset.csv
```

## Analysis overview

The notebook cleans missing values, compares two approaches for imputing momentum data, examines feature relationships, and evaluates linear regression, Ridge, Lasso, decision tree, random forest, Keras LSTM, PyTorch LSTM, and XGBoost models. It also uses randomized search to tune random-forest hyperparameters.

Notebook dependencies are collected in `enjine_imports.py`; run the setup cell before the analysis cells. This loads the dependencies for all model sections. Reusable momentum conversion and sequence-preparation functions are defined in `enjine_helpers.py`. The experimental PyTorch LSTM architecture is defined in `enjine_models.py`.

The analysis is exploratory, not a validated forecasting pipeline. In particular, some preprocessing is fitted before the train/test split, and the Keras sequence windows can cross company boundaries. The reported scores may therefore be optimistic or difficult to compare across experiments.

### Evaluation limitations

- The asset imputation ratio, momentum imputer, and feature scalers are fitted before splitting. The Keras sales scaler is also fitted on all targets. Test or validation data therefore influence preprocessing.
- The Keras LSTM builds windows from adjacent dataset rows without grouping by company. These windows are not necessarily one company's history. The experimental PyTorch model instead uses market-level averages, predicts the final step of each input window, and reports training loss without a held-out evaluation.
- The model sections use different splits and metrics. For example, the Keras plot reports MAE on scaled sales, while XGBoost reports R².

For a more reliable comparison, split by date first, fit preprocessing only on each training partition, and tune only within that partition. Build Keras windows separately for each company in date order, with the target after its input window. Evaluate models on the same held-out dates using MAE or RMSE in original sales units and R², alongside a simple baseline such as the company's last observed sales. Separately holding out entire companies tests generalization to unseen companies. These checks are proposed; the current notebook does not yet implement them.

Run the focused preprocessing checks from the project directory:

```powershell
python -m unittest discover -s tests
```

## Data use

The dataset is expected to be present in `data/`. Confirm that its license and challenge terms permit redistribution before publishing the CSV in a public repository.
