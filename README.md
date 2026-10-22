# Brainovision_intern_AIML
# Twitter Sentiment Analysis: Pre-Trained vs Fine-Tuned DistilRoBERTa

A comparison of a pre-trained emotion-classification transformer against a version fine-tuned for binary sentiment, evaluated on a 6,000-tweet test set. The notebook computes accuracy and macro F1 for both models and visualizes the differences.

## Overview

| | Pre-Trained Model | Fine-Tuned Model |
|---|---|---|
| **Base** | `j-hartmann/emotion-english-distilroberta-base` | Same architecture, fine-tuned (`results/checkpoint-49716`) |
| **Output** | 7 emotion classes mapped to sentiment | Binary: negative / positive |
| **Labels predicted** | Negative (-1), Neutral (0), Positive (1) | Negative (-1), Positive (1) |

### How the pre-trained model is mapped to sentiment

The pre-trained model outputs probabilities for 7 emotions. These are collapsed into a sentiment score:

- **Positive:** joy + surprise
- **Negative:** anger + disgust + fear + sadness
- **Score** = positive - negative
  - `> 0.1` → Positive (1)
  - `< -0.1` → Negative (-1)
  - otherwise → Neutral (0)

### How the fine-tuned model is mapped

The fine-tuned model is a binary classifier: class `0` → Negative (-1), class `1` → Positive (1).

## Results

Evaluated on `Twitter_Data_6k.csv` (3 classes: -1, 0, 1):

| Model | Accuracy | Macro F1 |
|---|---|---|
| Pre-Trained | 0.4340 | 0.3922 |
| Fine-Tuned | 0.4405 | 0.3504 |

**Takeaways**

- The fine-tuned model has slightly higher accuracy (+0.65 points).
- Its macro F1 is lower because it was trained as a binary classifier and can never predict the Neutral class, while the test set contains neutral tweets.
- The pre-trained model can express neutrality through its score threshold, which helps macro F1.
- Fine-tuning on three-class labels (including neutral) is the obvious next step.

## Visualizations

The notebook generates:

1. Accuracy comparison bar chart (pre-trained vs fine-tuned)
2. Distribution of predicted sentiment labels per model
3. Confusion matrices for both models (heatmaps)
4. Accuracy and macro F1 side-by-side comparison

## Tech Stack

- **Language:** Python 3.12
- **Deep learning:** PyTorch
- **NLP / models:** Hugging Face Transformers (`AutoTokenizer`, `AutoModelForSequenceClassification`), DistilRoBERTa
- **Metrics:** scikit-learn (`accuracy_score`, `f1_score`, `confusion_matrix`)
- **Data handling:** pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Environment:** Jupyter Notebook (Anaconda); runs on CUDA GPU if available, otherwise CPU

## Project Structure

```
.
├── evaluation_and_visualization.ipynb   # Evaluation + plots
├── results/
│   └── checkpoint-49716/                # Fine-tuned model checkpoint
├── Twitter_Data_6k.csv                  # Test dataset (clean_text, category)
└── README.md
```

## Dataset

`Twitter_Data_6k.csv` contains:

- `clean_text`: preprocessed tweet text
- `category`: sentiment label (`-1` negative, `0` neutral, `1` positive)

## Getting Started

### 1. Install dependencies

```bash
pip install torch transformers pandas scikit-learn matplotlib seaborn numpy jupyter
```

### 2. Prepare files

- Place the fine-tuned checkpoint at `results/checkpoint-49716`.
- Update the dataset path in the notebook to point to your `Twitter_Data_6k.csv`.

### 3. Run

```bash
jupyter notebook evaluation_and_visualization.ipynb
```

Run all cells to reproduce the metrics and charts. Texts are tokenized with `max_length=128` and processed in batches of 32.

## Future Improvements

- Fine-tune with all three classes (negative, neutral, positive)
- Tune the neutral threshold (currently ±0.1) for the pre-trained mapping
- Report per-class precision/recall and class balance
- Add training script and hyperparameters to the repository

## Acknowledgements

- [j-hartmann/emotion-english-distilroberta-base](https://huggingface.co/j-hartmann/emotion-english-distilroberta-base) on Hugging Face
- Hugging Face Transformers and PyTorch communities
