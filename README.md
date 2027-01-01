# Tweet Sentiment Lab

Train a binary sentiment classifier on labeled English tweets and score a new batch from the command line. The [Python script](src/classify.py) uses scikit-learn to combine **TF-IDF features** with **logistic regression**. It exports a CSV with each tweet’s ID, predicted label, and estimated probability of positive sentiment.

## Demo predictions

These predictions come from running the classifier on the [sample tweets](examples/test.csv) with the [12 synthetic training examples](examples/train.csv).

| Tweet ID | Text | Prediction | Positive probability |
| --- | --- | --- | ---: |
| 101 | Great support, fast service | Positive (1) | 57.46% |
| 102 | Awful experience | Negative (0) | 45.16% |

Both scores are close to the 50% decision threshold. The demo shows how to interpret the output. Measuring accuracy requires a separate labeled test set.

## Quick start

Run the commands for your platform from the repository root with Python 3.12 installed.

**Windows · PowerShell**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe src/classify.py
```

**macOS · Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python src/classify.py
```

The script creates `outputs/predictions.csv` and preserves the input order. The output begins with this header and one row per tweet.

```csv
tweet_id,sentiment,positive_probability
101,1,0.574622
102,0,0.451603
```

## Classify your own tweets

Prepare two UTF-8 CSV files **without headers**. Each tweet needs nonempty text. Enclose text containing commas in double quotes.

| Argument | Default path | Required columns, in order |
| --- | --- | --- |
| `--train` | `examples/train.csv` | `tweet_id`, `sentiment`, `tweet` |
| `--test` | `examples/test.csv` | `tweet_id`, `tweet` |
| `--output` | `outputs/predictions.csv` | The script writes this file. Choose a path separate from both inputs. |

Training data must include both labels, **0** for negative and **1** for positive. For example, the first two rows of `data/train.csv` might look like this.

```csv
42,1,"Quick delivery, thanks!"
43,0,"My order arrived late"
```

A corresponding row in `data/test.csv` contains only an ID and text.

```csv
44,"Delivery was quick, but the box was damaged"
```

With the virtual environment activated, run

```bash
python src/classify.py --train data/train.csv --test data/test.csv --output outputs/results.csv
```

## How the model works

1. **Extract features.** The vectorizer learns a vocabulary of individual words and adjacent word pairs from the training tweets. This gives phrases such as “not helpful” a feature of their own.
2. **Fit the classifier.** Logistic regression learns how each feature contributes to the prediction. The script retrains on every run and keeps the model in memory.
3. **Assign labels.** A positive probability strictly above 0.5 produces label `1`. All other scores produce `0`. The script applies the threshold before rounding the exported probability to six decimal places.

The classifier always chooses one of two labels, even for neutral or mixed opinions. To evaluate it on your domain, hold out labeled tweets before training. Remove their labels from the prediction input, then join predictions to the saved labels by unique tweet ID. Report macro F1 and a confusion matrix to see how often the model misses each class.

## Research archive

The [research report](docs/report.pdf) and [plotting notebook](docs/Plots.ipynb) document earlier experiments. Their results apply only to those experiments.

The [archived scripts](archive/code/) include lexicon-based, classical machine learning, neural network, and ensemble approaches. The [sentiment lexicons](archive/dataset/) are included. Reproducing the experiments requires additional dependencies, updates to legacy APIs and file paths, and external data or model files. The original training corpus, pretrained embeddings, and model weights are absent.

The [requirements file](requirements.txt) covers the command-line classifier only.
