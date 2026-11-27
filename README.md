# Seq2Seq Abstractive Text Summarization with LSTM

An assignment implementation of a Sequence-to-Sequence (Seq2Seq) encoder-decoder neural network using **TensorFlow/Keras** LSTM layers for abstractive news headline generation.

## Project Structure

```text
seq2seq/
├── data/
│   └── news_summary.csv          # Kaggle News Summary dataset (4,514 rows, latin-1)
├── seq2seq_summarization.ipynb   # Executed Jupyter notebook with outputs & plots
├── requirements.txt              # Python package dependencies
├── .gitignore
└── README.md
```

## Dataset & Split

- **Source:** Kaggle *News Summary* (`data/news_summary.csv`, `encoding="latin-1"`), using `text` as input articles and `headlines` as target summaries.
- **Subset:** 200 pairs sampled with `random_state=42`, split into **160 train / 20 validation / 20 test**.

## Model Overview

1. **Preprocessing:** Lowercasing, punctuation/special-character cleanup, `<start>` / `<end>` target tagging, train-only `Tokenizer` (`num_words=2000` source / `800` target), and sequence padding (`MAX_SRC_LEN=70`, `MAX_TGT_LEN=18`).
2. **Encoder-Decoder Architecture:**
   - **Encoder:** `Embedding(128, mask_zero=True)` → `LSTM(256, return_state=True, dropout=0.2)`
   - **Decoder:** `Embedding(128, mask_zero=True)` → `LSTM(256, return_sequences=True, return_state=True, dropout=0.2)` initialized with encoder states → `Dense(softmax)`
   - Trained with **teacher forcing**, `Adam(lr=0.003)`, `sparse_categorical_crossentropy`, and `EarlyStopping`.
3. **Inference:** Separate `encoder_model` and `decoder_model` with greedy token-by-token decoding (`decode_sequence`).

## Observed Results (20 Held-Out Test Articles)

| Metric | Mean F1 | Max F1 |
| :--- | :---: | :---: |
| **ROUGE-1** | 0.0384 | 0.1667 |
| **ROUGE-2** | 0.0000 | 0.0000 |
| **ROUGE-L** | 0.0384 | 0.1667 |

As discussed in the notebook's Discussion section, training a vanilla LSTM Seq2Seq without attention on 160 samples demonstrates rapid training-loss convergence alongside generalization limits (fixed context-vector bottleneck, OOV words, and headline memorization), motivating attention mechanisms, beam search, larger datasets, and pretrained Transformers.

## How to Run

### 1. Create a virtual environment and install dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Launch Jupyter and open the notebook
```bash
jupyter notebook seq2seq_summarization.ipynb
```

Or execute it headlessly from the command line:
```bash
jupyter nbconvert --to notebook --execute --inplace seq2seq_summarization.ipynb
```
