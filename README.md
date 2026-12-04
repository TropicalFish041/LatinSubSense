# LatinSubSense

## Overview

A small NLP project exploring whether [Latin BERT](https://huggingface.co/latincy/latin-bert) captures grammatical and semantic information in subword representations. It compares static and contextualized embeddings through cosine similarity and lemma-disjoint linear probing.

The experiments focus on case syncretism, agreement and word order, and the polysemy of *re-*.

## Installation

```bash
python -m pip install -r requirements.txt
```

## Downloading Treebanks

Download [UD Latin PROIEL](https://github.com/UniversalDependencies/UD_Latin-PROIEL):

```bash
git clone https://github.com/UniversalDependencies/UD_Latin-PROIEL.git data
```

## Running the Script

Compare embeddings under changes in agreement and word order:

```bash
python probe.py pairs
```

Extract noun and prefix candidates from the treebank and run the case probe:

```bash
python probe.py mine data/la_proiel-ud-train.conllu data/la_proiel-ud-dev.conllu data/la_proiel-ud-test.conllu
python probe.py probe contexts.csv --task case
```

For the prefix experiment, copy `contexts.csv` to `annotated.csv`:

```bash
cp contexts.csv annotated.csv
```

For rows where `task` is `prefix`, fill in the `label` column based on the sentence context:

- `BACK`: return or backward movement.
- `REVERSAL`: undoing or reversing an action.

Leave unclear or unrelated cases blank. Each label needs at least three distinct lemmas for three-fold cross-validation. Keep all other columns unchanged and save the file as CSV UTF-8.

Run the prefix probe after annotation:

```bash
python probe.py probe annotated.csv --task prefix
```

Use `--batch-size 8` if memory is limited. Running `python probe.py` without arguments defaults to `pairs`.

See [RESULT.md](RESULT.md) for experimental data, results and limitations.
