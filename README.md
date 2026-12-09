# Urdu Fake News Detection with Naive Bayes

Classifies **Urdu news articles as real or fake** using Naive Bayes, implemented from scratch (no scikit-learn). Two variants are compared:

- **Multinomial Naive Bayes:** word counts
- **Boolean (binarized) Naive Bayes:** word presence/absence per document

Each variant is evaluated **with and without stop-word removal**.

## Pipeline

1. Tokenisation with a blank spaCy Urdu pipeline (`spacy.blank("ur")`)
2. Cleaning: Urdu and English punctuation removed, optional stop-word filtering (`stopwords-ur.txt`)
3. Vocabulary building across both classes
4. Class priors *P(real)* and *P(fake)*
5. Conditional word probabilities with Laplace (add-one) smoothing
6. Prediction by log-probability and evaluation with accuracy, a confusion matrix, precision, recall and F1

## Data layout

The dataset is not included. Email **ahsan.farooqui@ieee.org** to request it. Expected structure:

```
data/
├── stopwords-ur.txt
├── Train/
│   ├── Real/   *.txt
│   └── Fake/   *.txt
└── Test/
    ├── Real/   *.txt
    └── Fake/   *.txt
```

## Running

```bash
pip install -r requirements.txt
jupyter notebook Final.ipynb      # or: python Final.py
```

`Final.py` is a script export of the notebook. Change the arguments of `run_all(includeStopWords=..., isBoolean=...)` to try each variant.
