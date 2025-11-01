# Model Files Setup

This repository does not include the large model files due to GitHub's file size limitations. You need to download or generate these files to run the application.

## Required Files

The following files are required but not included in the repository:

1. **`sentiment_model.keras`** (~153 MB) - The trained sentiment analysis model
2. **`tokenizer.joblib`** (~10 MB) - The text tokenizer used for preprocessing
3. **`training.1600000.processed.noemoticon.csv`** (~228 MB) - Training dataset (optional, only needed for retraining)

## Option 1: Train Your Own Model

Run the training script to generate the model files:

```bash
python train.py
```

This will:
- Load and preprocess the Sentiment140 dataset
- Train the BiLSTM model with attention
- Save `sentiment_model.keras` and `tokenizer.joblib`

**Note:** Make sure you have the training dataset file in the project root.

## Option 2: Download Pre-trained Model

If you have access to the pre-trained model files:
1. Download `sentiment_model.keras` and place it in the project root
2. Download `tokenizer.joblib` and place it in the project root

## Option 3: Use Git LFS (Large File Storage)

If you want to store these files in Git:

```bash
# Install Git LFS
git lfs install

# Track large files
git lfs track "*.keras"
git lfs track "*.joblib"
git lfs track "*.csv"

# Add and commit
git add .gitattributes
git add sentiment_model.keras tokenizer.joblib
git commit -m "Add model files with Git LFS"
```

## File Placement

Once you have the files, place them in the project root directory:

```
.
├── app.py
├── sentiment_model.keras    ← Place here
├── tokenizer.joblib         ← Place here
├── training.1600000.processed.noemoticon.csv  ← Optional
└── ...
```

## Verify Setup

After placing the files, verify they exist:

```bash
ls -lh sentiment_model.keras tokenizer.joblib
```

Then run the app:

```bash
python app.py
```

