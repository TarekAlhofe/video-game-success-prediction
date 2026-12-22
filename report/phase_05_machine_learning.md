# Phase 05 — Machine Learning Model Report

## Goal

Build a classifier that predicts whether a **game-platform release** will sell at least **1 million copies worldwide**. This is our working definition of “successful”; it does not measure profit. We used one model, **K-Nearest Neighbors (KNN)**, as required for this stage.

The implementation and executed outputs are in [the machine learning notebook](../notebooks/04_machine_learning.ipynb).

## Data and target

The input was `data/vgsales_cleaned.csv`: **16,325 rows**, **11 original columns**, and **no missing values**. We created a binary target from `Global_Sales`:

| Target | Meaning | Records | Share |
|---|---|---:|---:|
| 0 | Fewer than 1 million units | 14,267 | 87.39% |
| 1 | At least 1 million units | 2,058 | 12.61% |

This class imbalance matters: a model can achieve high accuracy by predicting class 0 most of the time.

## How we built the model

We selected four features known before a release: `Platform`, `Genre`, `Publisher`, and `Year`. We excluded `Global_Sales`, regional sales, and `Rank` because they are outcomes or reveal information about sales. We used `Name` only to organize the train/test split.

We split game names into training and test groups with `GroupShuffleSplit`, using an approximately **80/20** split and `random_state=42`. This produced **13,074 training rows** and **3,251 test rows**, with **zero overlapping normalized game names**. The success rates were **12.76%** in training and **12.00%** in testing.

The model is a scikit-learn `Pipeline`:

1. `OneHotEncoder(handle_unknown="ignore")` converts platform, genre, and publisher into numeric indicators.
2. `StandardScaler` scales the release year so its raw size does not dominate distance calculations.
3. `KNeighborsClassifier(n_neighbors=5, metric="euclidean")` predicts from the five nearest training records.

Calling `model.fit(X_train, y_train)` fitted the preprocessing steps **only on training data** and stored the transformed training records for KNN. We then called `model.predict(X_test)` on the held-out data. The pipeline applies the same learned transformations to test rows automatically.

## Test results

| Measure | Result |
|---|---:|
| KNN accuracy | **87.36%** |
| Majority-class baseline accuracy | **88.00%** |
| Difference from baseline | **−0.65 percentage points** |
| Precision for successful releases | **46.18%** |
| Recall for successful releases | **32.56%** |
| F1-score for successful releases | **38.20%** |

The baseline always predicts the majority training class, “Not Successful.” KNN's overall accuracy was slightly lower than that simple baseline.

### Confusion matrix

Rows are the actual result; columns are the prediction.

| Actual / predicted | Not Successful (0) | Successful (1) |
|---|---:|---:|
| Not Successful (0) | 2,713 true negatives | 148 false positives |
| Successful (1) | 263 false negatives | 127 true positives |

KNN correctly found **127 of 390** successful releases in the test set and missed **263**. Its recall of **32.56%** means it found about one-third of the successful releases. Of the **275** releases it predicted as successful, **127** were actually successful.

## Example prediction

For a hypothetical release with `Platform=PS4`, `Genre=Action`, `Publisher=Ubisoft`, and `Year=2015`, the model predicted **Not Successful**. Three of its five nearest neighbors voted for class 0 and two voted for class 1. These vote shares (**60% / 40%**) are not calibrated probabilities or a guarantee about real-world sales.

The fitted pipeline was saved to [`models/knn_model.pkl`](../models/knn_model.pkl), and the charts are in [`figures/`](../figures/), including the target distribution and confusion matrix.

## Interpretation and limitations

This stage demonstrates a complete classification workflow, but this first KNN model is **weak at identifying high-sales releases**. Accuracy alone hides that weakness because most records are below the threshold. The model should not be used by itself to make publishing decisions.

The data is historical and lacks marketing budgets, development costs, franchise information, and other important pre-release signals. The one-million-unit threshold describes sales, not profitability. Grouping by exact normalized game name prevents those records from crossing the split, but related games in a franchise can still appear on both sides. The split also does not test how well the model predicts releases from future years. The threshold and `K=5` were chosen as initial settings, not established as optimal.
