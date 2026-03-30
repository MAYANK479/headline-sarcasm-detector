# AI Text Detector

![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-f7931e?logo=scikitlearn&logoColor=white)
![Status](https://img.shields.io/badge/Status-Complete-success)
![License](https://img.shields.io/badge/License-MIT-green)

This project builds a text classification model on the `Sarcasm_Headlines_Dataset.json` dataset and predicts whether a headline is sarcastic or not.

## Project Description

AI Text Detector is a machine learning project designed to identify whether a news headline is sarcastic or not sarcastic. The system is built using Python and scikit-learn and is trained on the Sarcasm Headlines Dataset. It preprocesses headline text, extracts the source domain from article links, and converts the inputs into numerical features using TF-IDF and one-hot encoding. These features are then used by a `LinearSVC` classifier to perform binary classification.

The project is implemented in a Jupyter notebook for step-by-step training, evaluation, and visualization, and it also includes a command-line script for testing custom headlines. Along with model prediction, the project presents performance metrics such as accuracy, classification report, confusion matrix, and training curves. It also highlights an important machine learning insight: when metadata such as source domain is included, the model can achieve very high accuracy because the dataset contains strong source-label correlations.

The implementation lives in [detector.ipynb](/Users/mayankpandey/Downloads/AI_Text_Detector/detector.ipynb) and includes:

- data loading and preprocessing
- feature engineering from headline text and article source
- model training with `LinearSVC`
- accuracy and classification report
- confusion matrix visualization
- train/validation accuracy and loss graphs

## Tech Stack

- Python
- pandas
- scikit-learn
- matplotlib
- seaborn
- Jupyter Notebook

## Project Structure

- [detector.ipynb](/Users/mayankpandey/Downloads/AI_Text_Detector/detector.ipynb): main notebook
- [predict.py](/Users/mayankpandey/Downloads/AI_Text_Detector/predict.py): command-line inference script
- `models/`: saved trained model artifacts created by the CLI
- [requirements.txt](/Users/mayankpandey/Downloads/AI_Text_Detector/requirements.txt): Python dependencies
- [archive/Sarcasm_Headlines_Dataset.json](/Users/mayankpandey/Downloads/AI_Text_Detector/archive/Sarcasm_Headlines_Dataset.json): dataset used by the notebook
- [archive/Sarcasm_Headlines_Dataset_v2.json](/Users/mayankpandey/Downloads/AI_Text_Detector/archive/Sarcasm_Headlines_Dataset_v2.json): additional dataset file

## Features Used

The model uses two inputs:

- `text`: the cleaned headline text
- `source`: the source domain extracted from `article_link`

Text is converted with `TfidfVectorizer`, and the source domain is encoded with `OneHotEncoder`.

## Model Pipeline

The main model is:

- `ColumnTransformer`
- `TfidfVectorizer` on headline text
- `OneHotEncoder` on source/domain
- `LinearSVC` classifier

For the training graphs, the notebook also trains a separate `SGDClassifier(loss="log_loss")` on the same transformed features. This is used only to track epoch-wise train/validation accuracy and loss, because `LinearSVC` does not expose per-epoch loss history.

## Installation

Create and activate a Python environment, then install dependencies:

```bash
pip install -r requirements.txt
```

## How To Run

1. Open [detector.ipynb](/Users/mayankpandey/Downloads/AI_Text_Detector/detector.ipynb) in Jupyter or VS Code.
2. Run the notebook cells from top to bottom.
3. Review the outputs:
   - accuracy score
   - classification report
   - confusion matrix
   - train vs validation accuracy graph
   - train vs validation loss graph

## Results Snapshot

Current notebook run on the holdout split:

- accuracy: `1.0000`
- main classifier: `LinearSVC`
- tracked graph model: `SGDClassifier(loss="log_loss")`

## Model Comparison

Comparison on the same `train_test_split(random_state=42, test_size=0.2, stratify=y)`:

| Model | Features | Accuracy | F1 Score | Notes |
| --- | --- | --- | --- | --- |
| Text-only baseline | Headline text with TF-IDF | `0.7982` | `0.7632` | More realistic sarcasm baseline |
| Source-assisted model | Headline text + source domain | `1.0000` | `1.0000` | Very strong on this dataset because source leaks label signal |

This comparison is useful because it shows the difference between a more honest text-only model and the higher-scoring project model used in the notebook.

### Confusion Matrix

![Confusion Matrix](assets/confusion-matrix.png)

### Training Curves

![Training Curves](assets/training-curves.png)

## Predict New Headlines

You can also test new headlines from the terminal using [predict.py](/Users/mayankpandey/Downloads/AI_Text_Detector/predict.py).

The first run trains the model and saves it as `models/sarcasm_detector.joblib`. Later runs reuse the saved model automatically.

Example with a source domain:

```bash
python predict.py --headline "scientists discover coffee can solve monday" --source theonion.com
```

Example with a full article link:

```bash
python predict.py --headline "new climate bill passes senate vote" --article-link https://www.huffingtonpost.com/entry/example
```

Force a fresh retrain and overwrite the saved model:

```bash
python predict.py --headline "scientists discover coffee can solve monday" --source theonion.com --retrain
```

The script prints:

- headline
- detected source
- predicted class
- numeric label
- decision score
- saved model path

## Demo Predictions

Example predictions from [predict.py](/Users/mayankpandey/Downloads/AI_Text_Detector/predict.py):

```text
Headline: scientists discover coffee can solve monday
Source: theonion.com
Prediction: Sarcastic
Label: 1
Decision score: 1.0051
```

```text
Headline: new climate bill passes senate vote
Source: huffingtonpost.com
Prediction: Not Sarcastic
Label: 0
Decision score: -1.0048
```

```text
Headline: local man wins argument with toaster after three-year feud
Source: theonion.com
Prediction: Sarcastic
Label: 1
Decision score: 1.0121
```

```text
Headline: supreme court hears challenge to federal education policy
Source: huffingtonpost.com
Prediction: Not Sarcastic
Label: 0
Decision score: -1.0076
```

## Output Metrics

The notebook currently shows:

- overall accuracy
- precision, recall, and F1-score
- confusion matrix heatmap
- train/validation accuracy over epochs
- train/validation loss over epochs

## Important Note About Accuracy

This notebook uses the article source domain as a feature. On this dataset, the source is strongly correlated with the label, which can make the accuracy very high.

That is useful for a project demo or assignment, but it is not the same as building a pure sarcasm detector that generalizes to unseen publishers. If you want a more realistic sarcasm model, train only on headline text and remove the `source` feature.

## Dependencies

Current dependencies are listed in [requirements.txt](/Users/mayankpandey/Downloads/AI_Text_Detector/requirements.txt):

- `pandas`
- `scikit-learn`
- `matplotlib`
- `seaborn`
- `joblib`

## Future Improvements

- build a text-only baseline for fair comparison
- try `DistilBERT` or `RoBERTa` for a stronger semantic model
- evaluate on a dataset with unseen news sources
- add a lightweight web app for interactive prediction

## Key Learnings

- TF-IDF with a linear classifier is a strong baseline for headline classification.
- Dataset features can create misleadingly high accuracy when they leak label information.
- Confusion matrices and train/validation curves make model behavior easier to explain.
- A text-only baseline is important for understanding whether the model is learning language patterns or dataset shortcuts.

## Author

**Mayank Pandey**
