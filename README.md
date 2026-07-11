# QS Score Tier Predictor

A university-ranking analysis project that classifies each institution into a QS-style performance tier (**Low**, **Medium** or **High**) from its QS component scores and rank columns. The repository holds three modelling notebooks that compare different algorithms, a written report and a Streamlit decision-support app that turns the chosen model into an interactive dashboard.

The work uses the QS World University Rankings data (`QS_world_ranking.xlsx`). The final model is a Multi-Layer Perceptron (MLP) neural-network classifier, selected after a like-for-like comparison against regression and SVM approaches (see [Why MLP](#why-mlp)).

## The three tiers

Every institution is assigned one of three tiers derived from its overall QS score. The notebooks train on these bands:

| Tier | Overall score range | Meaning |
|------|--------------------|---------|
| **Low** | 11 – 18 | Lower-performing institutions on the QS pillars |
| **Medium** | 19 – 28 | Mid-table institutions |
| **High** | 29 – 100 | Top-performing institutions |

The tiers are contiguous bands of one underlying score, so most residual errors sit between neighbouring tiers (Low↔Medium, Medium↔High) rather than jumping a band.

## Repository contents

### Notebooks

Each notebook follows the same method so the models can be compared fairly: it loads the cleaned data, derives the three-tier target from `overall_score`, cleans the eight banded `*_rank` columns (stripping `+` from values such as `501+`), and evaluates two feature sets, **without ranks** (12 features) and **with ranks** (20 features). `overall_score` and the overall `rank` are excluded from the features to avoid target leakage.

- **`QS_World_Ranking_MLP.ipynb`** — the chosen model. A `MLPClassifier` (feed-forward neural network) that predicts the tier label directly. `GridSearchCV` tunes the architecture (`hidden_layer_sizes`), activation (`relu`/`tanh`), the L2 penalty `alpha` and the Adam learning rate `learning_rate_init`. Includes grid-search heatmaps, training-vs-validation loss curves for over-fitting analysis, 10-fold cross-validation and a 2-D decision-boundary plot.
- **`QS_World_Ranking_SVM.ipynb`** — a Support Vector Machine classifier (`SVC`) predicting the tier directly. `GridSearchCV` tunes `kernel` (linear/rbf/poly), `C` and `gamma`, with RBF heatmaps, 10-fold cross-validation and a decision-boundary plot.
- **`QS_World_Ranking_Regression.ipynb`** — four regressions (Linear, Ridge, Lasso, Elastic Net) each predict the continuous `overall_score`, then bin the prediction into tiers using the cut-offs above. Includes hold-out evaluation, 10-fold cross-validation and confusion matrices.

### Application and data

- **`QS_Score_Tier_predictor.py`** — the Streamlit decision-support app. Users enter expected scores on 0–100 sliders and get a tier read-out, then explore a country-level choropleth map and drill into per-university metadata by year.
- **`QS Score Tier predictor.py`** — a small launcher that runs the Streamlit app headless via a subprocess.
- **`QS Score Tier predictor.cmd`** — a Windows batch launcher for the app.
- **`QS_world_ranking.xlsx`** — the source workbook; the app and notebooks read the `Cleaned_Data` sheet.
- **`Stl_Sharma_Widhani_Mukherjee_report.pdf`** — the written project report.
- **`requirements.txt`** — Python dependencies.

## Why MLP

All three approaches were evaluated on the same tiers, the same feature sets and the same 10-fold cross-validation, so the comparison is like for like. On the stronger **with ranks** feature set the MLP came out ahead on every metric:

| Model | Hold-out test accuracy | 10-fold CV mean accuracy |
|-------|:---------------------:|:------------------------:|
| **MLP (neural network)** | **0.9494** | **0.9363** |
| SVM (RBF kernel) | 0.9370 | 0.9295 |
| Regression + binning (best of four) | ~0.90 | ~0.892 |

Reasons for choosing the MLP:

- **Highest accuracy.** It leads on both the hold-out test set (94.9%) and the more reliable 10-fold cross-validated mean (93.6%).
- **Classifies tiers directly.** Like the SVM and unlike the regression models, it predicts the tier label directly rather than predicting a score and binning it, which avoids errors introduced at the binning step.
- **Captures non-linear structure.** The hidden layers with `relu` activation let the network model non-linear interactions between the QS pillars that a linear regression cannot.
- **Controlled over-fitting.** The L2 penalty (`alpha`) and loss-based early stopping keep the network from over-fitting; the training-vs-validation loss curves confirm good generalisation.

Best hyperparameters found (with ranks): `activation='relu'`, `alpha=0.01`, `hidden_layer_sizes=(25, 50)`, `learning_rate_init=0.001`, `solver='adam'`.

## Run the app

Activate the bundled virtual environment (`.venv`) from the project folder:

```powershell
# PowerShell
.\.venv\Scripts\Activate.ps1
```

```bat
:: cmd.exe
.venv\Scripts\activate.bat
```

```bash
# Git Bash / WSL
source .venv/Scripts/activate
```

Install the dependencies (first run only):

```bash
pip install -r requirements.txt
```

From the project folder, run:

```bash
streamlit run "QS_Score_Tier_predictor.py"
```

On Windows you can also launch the included batch file:

```bat
QS Score Tier predictor.cmd
```

> Disclaimer: some values in the demo app are synthetic or mathematically approximated and may not represent exact real-world institutional data.
