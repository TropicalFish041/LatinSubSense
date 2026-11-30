# LatinSubSense

A small NLP project exploring how context changes subword representations in Latin. I'm particularly interested in whether language models capture grammatical structure beyond surface patterns.

## Experiments

- **Case syncretism:** nominative vs. accusative endings.
- **Polysemy:** different meanings of the prefix *re-*.
- **Compositionality:** sensitivity to agreement and word order.

Uses [Latin BERT](https://huggingface.co/latincy/latin-bert) to compare static and contextualized embeddings through cosine similarity and linear probing.

## Usage

```bash
pip install -r requirements.txt
python probe.py
```

For corpus analysis, download [UD Latin PROIEL](https://github.com/UniversalDependencies/UD_Latin-PROIEL).

```bash
python probe.py mine la_proiel-ud-train.conllu
python probe.py probe contexts.csv --task case
```

## Limitations

Tokenizer boundaries do not always match morpheme boundaries. For example, Latin BERT treats *corpora* as a single token, so its ending cannot be analysed separately. Prefix senses require manual annotation.
