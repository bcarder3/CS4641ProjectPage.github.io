# CS4641 Final Report

## Repository Structure

- `/README.md`: This file. Contains the final report and a description of the repository's files.
- `/main.ipynb`: Main project notebook. Downloads the Spotify Tracks dataset from Kaggle, runs exploratory data analysis, groups 30 of the 114 genre tags into 8 genre families, removes duplicate and multi-family tracks, and builds the 80/20 stratified train/test split. Trains and evaluates Logistic Regression (baseline) and XGBoost, and produces the confusion matrices, model comparison chart, and feature importance plot.
- `/GanttChart-1.xlsx`: Gantt chart of each member's planned responsibilities for the full project.
- `/experiments.py`: Artist-grouped split experiment and K-Means clustering.
- `/extra_checks.py`: XGBoost tuning, Random Forest comparison, training times, selection bias, genre feature profiles, and the all-tag comparison.

To run: download `dataset.csv` from the Kaggle link below, install pandas, numpy, scikit-learn and xgboost, then run `python experiments.py dataset.csv` and `python extra_checks.py dataset.csv`.

---

## 1. Introduction and Background

**The main goal of this project is to predict a song’s genre from features like loudness, tempo, danceability and energy, using both supervised and unsupervised learning.**

### Literature Review

- The first study compares supervised learning models for Spotify genre classification. Random Forest achieved the highest accuracy at 79.40%, followed by Decision Tree (79.30%), Bayes (77.28%), and k-nearest neighbors (60.74%). These results motivate our evaluation of tree-based models [1].

- The second article examines how the GTZAN dataset became a benchmark for automatic music genre classification and how its feature-based view of genre influenced music technology [2]. Related work also examines dataset faults and their effects on genre classification evaluation [4].

- Another study compared a deep learning CNN approach, trained end-to-end, with traditional ML methods that relied on ‘hand-crafted’ time and frequency domain audio features [3].

### Dataset Description

The dataset we used is the Spotify track dataset from Kaggle. It contains data from Spotify’s API and contains 114,000 rows representing 89,741 unique tracks. For each song, there is qualitative information such as artist, album, song name, genre, and some quantitative characteristics describing the songs’ audio features. These characteristics include energy, loudness, speechiness, acousticness, instrumentalness, liveness, valence, tempo, duration, musical key, danceability, mode, and a popularity score. For this project, we focused on predicting genre families.

Dataset Link: [Link](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)

---

## 2. Problem Definition

### Problem

The genre of a song can be hard to classify and is an important part of song recommendations on streaming services. Being able to automate genre classification can help organize large libraries and improve insights. Machine learning provides a way to identify patterns from the audio features, and how that impacts the genre a song will fall into. This can also give insight into how genres differ musically. We evaluate both classification performance and generalization to tracks by previously unseen first-listed artists, as well as whether genres naturally cluster in audio-feature space.

---

## 3. Methods

### Data Preprocessing

We started with the Spotify Tracks dataset: 114,000 rows that cover 114 genre tags. Exploring it showed that the same song appears once for every genre tag it carries. Only 89,741 track_ids are unique, and 16,299 tracks have multiple labels.

To get a cleaner prediction target, we grouped 30 related genre tags into 8 broader families: Rock, Metal, Electronic, Hip-Hop, Pop, Classical, Jazz, and Country. We excluded all other tags, which left 30,000 rows. We then removed tracks that fell into more than one family and kept one row per track. That gave a final dataset of 25,791 tracks.

We selected 12 numerical audio features, such as danceability, energy, loudness, and tempo. We split the data 80/20 with stratification, giving 20,632 training tracks and 5,159 test tracks, and reused that split for the supervised model comparison. We also used five-fold stratified group cross-validation based on each track’s first-listed artist. For Logistic Regression, StandardScaler was fit only on the training portion of each split; the tree-based models used unscaled features. Genre labels were numerically encoded for supervised evaluation. For the exploratory K-Means analysis, features were standardized across the dataset.

### Implemented Solution: Genre-Family Classification

Our solution predicts a song’s genre family from 12 Spotify audio features, using the preprocessed data described above (25,791 tracks, 8 families, an 80/20 stratified split). We implemented three supervised models on the same split and features so they could be compared directly. We also implemented K-Means clustering to evaluate whether the audio features naturally separate songs into genre families.

### Logistic Regression, XGBoost, Random Forest and K-Means

We used scikit-learn’s LogisticRegression in a pipeline with StandardScaler, so features on different scales don’t dominate training. We chose it because it is fast and simple, and it gives a baseline that other models must beat. We used XGBClassifier with 200 trees and max depth 5 on the unscaled features. We chose it because genre likely depends on non-linear combinations of features, which boosted trees capture well. Prior work also found tree-based models strongest [1]. We also used scikit-learn’s RandomForestClassifier with 300 trees on the unscaled features. We chose it as a second tree-based model, to check whether XGBoost’s results come from boosting specifically or from tree-based models in general. Finally, we used scikit-learn’s KMeans on the standardized features, trying k = 2 to 12 with 10 initializations per k. We chose it because it is unsupervised: it tests whether songs naturally cluster like genres, using the genre labels only to score the clusters afterward.

## 4. Results

### Results Visualizations

<img width="984" height="584" alt="image" src="https://github.com/user-attachments/assets/0607cecc-28fb-47af-825a-6e5d0be3f660" />

*Figure 1: Number of tracks in each genre family after cleaning (25,791 total). The classes are imbalanced: Electronic has 5,996 tracks while Jazz has only 969. This is why we report macro-F1 alongside accuracy.*

<img width="881" height="784" alt="image" src="https://github.com/user-attachments/assets/4d2bd551-1437-4f1a-ac29-6976acb79038" />

*Figure 2: Logistic Regression confusion matrix, normalized by true genre (each row sums to 1). The diagonal is strong for Classical, Electronic, and Metal, but Pop is almost never predicted correctly (5% recall), and 52% of Hip-Hop tracks are misclassified as Electronic.*

<img width="884" height="484" alt="image" src="https://github.com/user-attachments/assets/1b1fda76-50af-4d29-a370-40fc615660b5" />

*Figure 3: Earlier comparison of Logistic Regression and XGBoost on the random split. The figure predates the final reported metrics; see the quantitative results below for the updated comparison including Random Forest.*

### Quantitative Metrics

All scores are on 8 genre families. Random-split scores use the held-out test set of 5,159 tracks; unseen-artist scores use 5-fold artist-grouped cross-validation.

### Random split

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Logistic Regression | 0.556 | 0.458 |
| XGBoost | 0.684 | 0.662 |
| Random Forest | **0.712** | **0.694** |

### Unseen artists (artist-grouped)

| Model | Accuracy | Macro-F1 | Random-Split Fit Time |
|---|---|---|---|
| Logistic Regression | 0.543 | 0.433 | 0.13 s |
| XGBoost | 0.607 | 0.526 | 3.21 s |
| XGBoost (tuned) | **0.609** | **0.531** | not timed |
| Random Forest | 0.607 | 0.510 | 3.49 s |

### K-Means (k = 8, unsupervised)

| Metric | Value |
|---|---|
| Adjusted Rand Index (ARI) | 0.152 |
| Normalized Mutual Information (NMI) | ~0.24 |
| Silhouette | ~0.14 |

### Analysis of Models

#### Logistic Regression

Logistic regression reached 55.6% accuracy and 0.458 macro-F1. It does well on Classical, Electronic, and Metal (F1 about 0.72) but poorly on Pop (F1 0.08) and Jazz (F1 0.21). It draws straight-line boundaries, so it cannot capture the feature combinations that define genre, and it favors the large families. For example, 52% of Hip-Hop tracks are labeled Electronic. It works as a baseline, but a linear model is not enough.

#### XGBoost

XGBoost reached 68.4% accuracy and 0.662 macro-F1 on the random split, 12.8 percentage points in accuracy and 0.204 in macro-F1 above the baseline. It helps most on Jazz (F1 0.21 to 0.72) and Hip-Hop (0.30 to 0.57), because trees capture non-linear feature interactions. Pop (32% of tracks correctly classified, mostly confused with Rock at 29% and Electronic at 15%) and Rock (56%) remain hardest, since they share sounds with other families. Acousticness is the most important feature (about 0.20), followed by danceability and instrumentalness. The random split may overestimate performance on unfamiliar artists; see the artist-grouped evaluation below.

#### Artist-Grouped Evaluation

In the random split, 90.9% of test tracks had an artist that also appeared in training, so a model can partly recognize artists rather than genres. We re-evaluated with 5-fold stratified group splits by each track's first-listed artist, which eliminates overlap in first-listed artists, although collaborating artists may still overlap. XGBoost fell from 0.684 to 0.607 accuracy (macro-F1 0.662 to 0.526), a 7.7-point drop, while Logistic Regression barely moved (0.556 to 0.543; macro-F1 0.458 to 0.433). The larger decline suggests that the more flexible model may benefit more from artist-specific patterns. XGBoost still beats the baseline on unseen artists, by 6.4 percentage points in accuracy and 0.093 in macro-F1, but the margin is about half what the random split suggested.

#### Tuning and Random Forest

We tuned XGBoost with a nested, artist-grouped search over 12 settings. Accuracy improved by only 0.002 (0.609 vs 0.607; macro-F1 0.531 vs 0.526), suggesting that the original configuration was already competitive within the tested hyperparameter range. Random Forest (300 trees) achieved the highest performance on the random split (0.712 accuracy and 0.694 macro-F1) but tied untuned XGBoost on unseen artists in accuracy (0.607, with macro-F1 of 0.510). This approximately 10.5-percentage-point decline suggests that Random Forest may benefit from artist-specific patterns. Median random-split fit times were 0.13 s for Logistic Regression, 3.21 s for XGBoost, and 3.49 s for Random Forest, so the tree models cost about 25 times more than the baseline for a gain of about 6 percentage points in artist-grouped accuracy.

#### K-Means

We ran K-Means on the same 12 standardized features for k = 2 to 12, using genre labels only for scoring. Agreement with genre is weak: at k = 8 the adjusted Rand index [5] is 0.152 and NMI is about 0.24, and silhouette stays low (about 0.12 to 0.20) across all k. The exceptions are a few clean clusters: one is 91% Classical and another is 55% Metal. Most genres overlap in audio-feature space, which matches the confusion between Pop, Rock, and Electronic in the supervised results.

#### Model Comparison

On the random split, Random Forest achieved the highest accuracy (0.712) and macro-F1 (0.694), followed by XGBoost and Logistic Regression. On unseen artists the ranking changes: XGBoost and Random Forest tie on accuracy (0.607), both about 6 points above the baseline, but XGBoost leads on macro-F1 (0.526 vs. 0.510), and tuning improves XGBoost accuracy to 0.609 and macro-F1 to 0.531. Because the artist-grouped evaluation better represents generalization to unfamiliar first-listed artists, XGBoost is the best overall choice among the evaluated models. The untuned XGBoost and Random Forest have similar training costs; tuned XGBoost was not timed. Logistic Regression is the fastest and most stable but the least accurate. K-Means is unsupervised, so it isn't directly comparable, but its weak agreement with the labels (ARI 0.152) suggests genres overlap in this feature space.

### Limitations and Next Steps

Although XGBoost achieved the strongest overall performance on unseen first-listed artists, the results suggest that Spotify’s numerical audio features alone may not be sufficient to distinguish between overlapping genres. Next steps could incorporate additional features derived from lyrics, spectrograms, or audio embeddings. Additionally, a multi-label classification approach could account for songs belonging to multiple genre families rather than excluding them during preprocessing. Future work could also evaluate splits that account for collaborating artists, investigate more balanced genre distributions, and test generalization to additional genre families.

## 5. Gantt Chart

[Download the Gantt Chart](GanttChart-1.xlsx)

---

## 6. Contribution Table

| Name | Final Project Contributions |
|---|---|
| Tucker Albaugh | Report and code implementation |
| Andrew Wu | Report and code implementation |
| Benjamin Carder | Data cleaning and modeling |
| Meeton Kirkuki | Report and data cleaning |

## 7. References

[1] M. Fiqri, F. B. S. Lizen, and M. Ikrom, “Implementation of supervised learning algorithm on Spotify music genre classification,” *Indones. J. Appl. Technol. Innov. Sci.*, vol. 2, no. 1, pp. 7–12, Feb. 2025, doi: 10.57152/ijatis.v2i1.1102.

[2] A. Jerzak, “An accidental benchmark: The history, contingent power, and lasting traces of the GTZAN dataset,” *Digit. Soc.*, vol. 4, no. 2, Art. no. 34, May 2025, doi: 10.1007/s44206-025-00191-w.

[3] H. Bahuleyan, “Music genre classification using machine learning techniques,” Apr. 2018, *arXiv:1804.01149*.

[4] B. L. Sturm, “The GTZAN dataset: Its contents, its faults, their effects on evaluation, and the future use,” *J. New Music Res.*, vol. 43, no. 2, pp. 147–172, 2014.

[5] L. Hubert and P. Arabie, “Comparing partitions,” *J. Classification*, vol. 2, no. 1, pp. 193–218, 1985.
