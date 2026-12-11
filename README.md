# Fake Information Detection by Gaining Knowledge of the Usage of Machine Learning

Published research paper by **M. Srikanth Yadav, P. Maneesh and Y. Rajmohan**.

- Journal: International Journal of Innovative Science and Research Technology (IJISRT)
- Volume 7, Issue 5, May 2022
- ISSN: 2456-2165
- Paper ID: IJISRT22MAY1076
- Institution: Vignan's Foundation for Science, Technology and Research
- Guide: Mr. M. Srikanth Yadav, Department of Information Technology

## Summary
This work explores Natural Language Processing and machine-learning methods to detect fake information / fake news from text. Models studied include Naive Bayes, Logistic Regression, Support Vector Machine (SVM), feedforward neural networks and LSTM, with text preprocessing and feature extraction such as TF-IDF and word representations.

## Skills shown
Python, NLP, text classification, machine learning, Naive Bayes, Logistic Regression, SVM, LSTM, feature engineering, model evaluation.

## Author
Maneesh Polavarapu — MS in Computer Science, University of Bridgeport. Interested in AI/ML, Data Science, trustworthy AI and data engineering.

## Project implementation
This repository contains a recreated portfolio implementation of the paper's approach, as the original undergraduate project code is no longer available.

- `src/fake_news_detector.py` — text cleaning, TF-IDF features, Naive Bayes / Logistic Regression / SVM / Random Forest models, evaluation and prediction
- `src/train.py` — train and compare models on the sample dataset
- `data/sample_news.csv` — small synthetic sample dataset for demonstration (label 0 = real, 1 = fake)
- `tests/test_detector.py` — unit tests

### Run
```bash
pip install -r requirements.txt
python src/train.py
pytest
```

Note: sample data is synthetic and for demonstration only; real fake-news detection needs a large labelled dataset and careful evaluation.
