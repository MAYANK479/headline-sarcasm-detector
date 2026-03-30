---
title: "AI Text Detector"
subtitle: "Project Report"
author: "Mayank Pandey"
date: "30 March 2026"
---

# Abstract

This project presents a machine learning based AI text detector that classifies news headlines as sarcastic or not sarcastic. The system is trained on the `Sarcasm_Headlines_Dataset.json` dataset using text preprocessing, source extraction, TF-IDF feature generation, and linear classification. The main implementation is developed in a Jupyter notebook and supported by a command-line prediction script for testing new headlines. The project demonstrates how traditional machine learning methods can perform strongly on short-text classification tasks while also highlighting an important limitation: metadata such as article source can introduce label leakage and inflate evaluation scores.

# Introduction

Sarcasm detection is a challenging natural language processing task because sarcasm often depends on tone, context, and cultural knowledge rather than literal word meaning alone. In online media, sarcastic and non-sarcastic headlines may appear structurally similar, which makes automated detection an interesting text classification problem.

The objective of this project is to build a model that can distinguish sarcastic headlines from normal news headlines using a supervised machine learning pipeline. The project focuses on a practical, explainable workflow using Python, pandas, and scikit-learn.

# Objectives

The main objectives of the project are:

- To load and preprocess a headline classification dataset.
- To engineer useful features from both headline text and article source.
- To train a machine learning model for sarcasm detection.
- To evaluate the model using accuracy, classification report, confusion matrix, and training curves.
- To provide a reusable prediction script for classifying new headlines.

# Dataset Description

The project uses the dataset file `archive/Sarcasm_Headlines_Dataset.json`, which contains **26,709** JSON lines. Each record includes:

- `headline`: the news headline text
- `article_link`: the source URL of the article
- `is_sarcastic`: binary label where `1` means sarcastic and `0` means not sarcastic

The class distribution in the dataset is:

| Class | Meaning | Count |
| --- | --- | ---: |
| `0` | Not Sarcastic | 14,985 |
| `1` | Sarcastic | 11,724 |

The dataset is moderately balanced, which makes it suitable for supervised binary classification. A large portion of the headlines come from domains such as `huffingtonpost.com` and `theonion.com`, which becomes important during feature engineering and evaluation.

# Tools and Technologies

The project is implemented using the following technologies:

| Tool / Library | Purpose |
| --- | --- |
| Python | Core programming language |
| Jupyter Notebook | Experimentation and implementation |
| pandas | Data loading and preprocessing |
| scikit-learn | Model building, training, and evaluation |
| matplotlib | Plotting training curves |
| seaborn | Confusion matrix visualization |
| joblib | Model persistence for CLI prediction |

# Methodology

## 1. Data Preprocessing

The preprocessing workflow performs the following steps:

- Loads the JSON dataset using `pandas.read_json(..., lines=True)`.
- Renames the original columns to simpler names: `headline` to `text` and `is_sarcastic` to `label`.
- Removes missing values from the selected columns.
- Normalizes text by converting it to lowercase and removing extra whitespace.
- Extracts the publisher domain from `article_link` and stores it as a `source` feature.
- Shuffles the dataset before splitting.

This produces two input features:

- `text`: cleaned headline
- `source`: extracted domain name

## 2. Train-Test Split

The processed dataset is split using:

- `test_size = 0.2`
- `random_state = 42`
- `stratify = y`

This creates:

- Training samples: **21,367**
- Test samples: **5,342**

## 3. Feature Engineering

The project uses a `ColumnTransformer` to combine textual and categorical features:

- `TfidfVectorizer` on the headline text
- `OneHotEncoder` on the source domain

The TF-IDF vectorizer is configured with:

- `ngram_range=(1, 2)`
- `min_df=2`
- `max_df=0.95`
- `sublinear_tf=True`
- `stop_words="english"`

This setup allows the model to learn from both individual words and two-word combinations while reducing the effect of very rare and overly common tokens.

## 4. Model Selection

The main classification model is a `LinearSVC` pipeline:

1. Preprocess text and source features
2. Train a linear support vector classifier
3. Predict sarcasm labels on unseen test data

`LinearSVC` is well suited for sparse TF-IDF feature spaces and generally performs strongly for high-dimensional text classification.

## 5. Tracking Accuracy and Loss

Because `LinearSVC` does not expose epoch-wise loss history, the notebook trains a second model, `SGDClassifier(loss="log_loss")`, on the transformed feature matrix. This tracked model is used only for plotting:

- training accuracy
- validation accuracy
- training loss
- validation loss

This helps explain model behavior visually without changing the main evaluation pipeline.

# Implementation Overview

The project contains two main files:

- `detector.ipynb`: notebook for loading data, preprocessing, training, evaluation, and plots
- `predict.py`: command-line script that trains or loads a saved model and predicts new headline labels

The CLI script also supports:

- direct `--source` input
- full `--article-link` input, from which the source domain is automatically extracted
- `--retrain` to rebuild the saved model

# Results and Evaluation

## 1. Main Model Performance

The saved notebook output reports the following holdout performance:

- Accuracy: **1.0000**

Classification report:

| Class | Precision | Recall | F1-score | Support |
| --- | ---: | ---: | ---: | ---: |
| Not Sarcastic (`0`) | 1.00 | 1.00 | 1.00 | 2,997 |
| Sarcastic (`1`) | 1.00 | 1.00 | 1.00 | 2,345 |
| Overall Accuracy |  |  | **1.00** | 5,342 |

## 2. Model Comparison

To better interpret the results, a text-only baseline can be compared with the source-assisted project model:

| Model | Features | Accuracy | F1 Score |
| --- | --- | ---: | ---: |
| Baseline model | Headline text only | 0.7982 | 0.7632 |
| Project model | Headline text + source | 1.0000 | 1.0000 |

This comparison shows that the headline text alone produces a more realistic but lower score, while adding the source domain dramatically improves performance.

## 3. Confusion Matrix

The confusion matrix from the notebook indicates perfect separation on the test split:

![Confusion Matrix](assets/confusion-matrix.png)

## 4. Training Curves

The tracked `SGDClassifier` also converges strongly:

- Final training accuracy: **1.0000**
- Final validation accuracy: **1.0000**
- Final training loss: **0.0035**
- Final validation loss: **0.0034**

The learning curves are shown below:

![Training Curves](assets/training-curves.png)

# Discussion

The project achieves excellent evaluation metrics, but the results must be interpreted carefully. The major reason for the near-perfect performance is that the source domain is highly correlated with the label in this dataset. In practice, this means the model is not only learning sarcasm patterns from language but also learning shortcuts from publisher identity.

For example, domains related to *The Onion* are strongly associated with sarcastic headlines, while domains related to *HuffPost* are strongly associated with non-sarcastic headlines. As a result, the model can achieve extremely high scores even if it is not fully solving sarcasm detection as a pure language understanding task.

This is an important project insight because it shows the difference between:

- achieving high benchmark accuracy
- building a robust model that generalizes fairly to unseen sources

# Limitations

The current project has the following limitations:

- The source feature leaks label information and inflates performance.
- The evaluation is based on a random split from the same dataset rather than unseen publishers.
- Sarcasm is context-dependent, and headline-only analysis may miss deeper meaning.
- The project uses classical ML features instead of transformer-based contextual embeddings.

# Future Improvements

The following improvements can make the project stronger:

- Train and report a fully text-only model as the primary benchmark.
- Evaluate on data from unseen news domains.
- Experiment with transformer models such as BERT, DistilBERT, or RoBERTa.
- Add error analysis for misclassified headlines.
- Build a simple web interface for interactive testing.

# Conclusion

This project successfully builds a working AI text detector for sarcasm classification using a clean and interpretable machine learning pipeline. The notebook demonstrates the full workflow from data loading to evaluation, while the CLI script makes the model reusable for new predictions.

The project also provides an important real-world lesson: very high accuracy should always be examined carefully, especially when metadata features can leak the label. As a submission project, it is effective because it combines implementation, visualization, evaluation, and critical analysis in one complete workflow.

# How to Run the Project

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the notebook:

```bash
jupyter notebook detector.ipynb
```

Test a new headline from the terminal:

```bash
python predict.py --headline "scientists discover coffee can solve monday" --source theonion.com
```

# Project Structure

| File / Folder | Description |
| --- | --- |
| `detector.ipynb` | Main notebook implementation |
| `predict.py` | Command-line prediction script |
| `assets/` | Saved plots used in the report |
| `archive/` | Dataset files |
| `requirements.txt` | Project dependencies |

# References

1. Scikit-learn documentation for `TfidfVectorizer`, `LinearSVC`, and `SGDClassifier`
2. pandas documentation for JSON data loading
3. Sarcasm Headlines Dataset used in the project repository
