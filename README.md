# HateXplain 3-Class Hate Speech Classification

## Task
Classify English social media posts into three classes:
- `hatespeech` (0)
- `normal` (1)
- `offensive` (2)

Dataset: [HateXplain](https://github.com/punyajoy/HateXplain)

## Data
- Raw data loaded with a custom Hugging Face dataset script.
- Cleaned dataset stored in Google Drive:
  `/content/drive/MyDrive/NLP_Project/hatexplain_clean`
- Split sizes:
  - train: 15380
  - validation: 1921
  - test: 1924

## Cleaning Summary
- Removed 4 fatal samples (short/empty/malformed structure).
- Duplicate text groups in train: 16; aggregated label conflict groups: 4.
- Duplicate/conflicting groups were kept because they are often caused by `<user>` masking collisions.
- Added fields: `final_label`, `final_label_str`, `all_agree`, `n_agree`, `text`, `flat_targets`.

## EDA Highlights
- Class imbalance ratio: about 1.4:1.
- Annotator agreement: about 51%.
  - normal agreement: ~65%
  - hatespeech agreement: ~50%
  - offensive agreement: ~32%
- Main confusion pairs:
  - normal <-> offensive
  - hatespeech <-> offensive
- WordPiece length:
  - P95 = 58
  - P99 = 66
  - max = 179
- Chosen `max_length = 80`.

## Model
- Backbone: `distilbert-base-uncased`
- Max length: 80
- Batch size: 16
- Learning rate: 2e-5
- Epochs: 4
- Optimizer: AdamW with linear warmup
- Metric: macro F1

## Results

### Baseline (DistilBERT + CrossEntropy)
- Validation macro F1: 0.6725
- Test accuracy: 0.6892
- Test macro F1: 0.6767

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| hatespeech | 0.7320 | 0.7862 | 0.7581 |
| normal | 0.7484 | 0.7417 | 0.7450 |
| offensive | 0.5460 | 0.5091 | 0.5269 |

### Class-Weighted CrossEntropy
- Test accuracy: 0.6788
- Test macro F1: 0.6710

Conclusion: class weighting did not improve overall macro F1. The main bottleneck is the ambiguous `offensive` class, not simple class imbalance.

## Figures
- `results/eda_figures/label_distribution.png`
- `results/eda_figures/post_length_distribution.png`
- `results/eda_figures/tfidf_svd.png`
- `results/training_curves_baseline.png`
- `results/confusion_matrix_baseline.png`

## How to Reproduce
1. Open notebooks in Google Colab.
2. Mount Google Drive.
3. Install `requirements.txt`.
4. Run `01_eda_cleaning.ipynb`.
5. Run `02_baseline_distilbert.ipynb`.
6. Run `03_class_weight_experiment.ipynb`.

## Notes
- Do not upload dataset or model weights to GitHub.
- Model checkpoints are stored in Google Drive under:
  `/content/drive/MyDrive/NLP_Project/`
