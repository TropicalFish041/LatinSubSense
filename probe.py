"""Compare static and contextual Latin BERT embeddings."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

MODEL = 'latincy/latin-bert'
REVISION = 'v1.2.1'
FIELDS = ['task', 'source', 'sentence', 'lemma', 'form', 'start', 'end',
          'target_start', 'target_end', 'label']


def sentences(path):
    """Read one CoNLL-U sentence at a time, ignoring non-word IDs."""
    words = []
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                if words:
                    yield words
                words = []
            elif not line.startswith('#'):
                cols = line.rstrip('\n').split('\t')
                if len(cols) == 10 and cols[0].isdigit():
                    words.append(cols)
    if words:
        yield words


def mine(paths, output):
    """Find neuter plural -a and candidate re-occurrences."""
    counts, seen = Counter(), set()
    with open(output, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for path in paths:
            for i, words in enumerate(sentences(path), 1):
                text = ' '.join(w[1] for w in words)
                counts.update(sentences=1, words=len(words))
                start = 0
                used = set()
                for w in words:
                    form, lemma, pos = w[1:4]
                    end = start + len(form)
                    features = dict(x.split('=', 1) for x in w[5].split('|') if '=' in x)
                    case = features.get('Case')
                    candidate = None
                    if (pos == 'NOUN' and features.get('Gender') == 'Neut'
                            and features.get('Number') == 'Plur' and case in ('Nom', 'Acc')
                            and form.lower().endswith('a') and not form.lower().endswith('ia')):
                        candidate = ('case', end - 1, end, case)
                    elif pos == 'VERB' and form.lower().startswith('re') and len(form) > 2:
                        candidate = ('prefix', start, start + 2, '')
                    if candidate:
                        task, a, b, label = candidate
                        if task not in used and (task, text) not in seen:
                            values = [task, f'{Path(path).name}:{i}', text, lemma.lower(),
                                      form, start, end, a, b, label]
                            writer.writerow(dict(zip(FIELDS, values)))
                            counts[task] += 1
                            used.add(task)
                            seen.add((task, text))
                    start = end + 1
    print(dict(counts))


def read_rows(path, task):
    allowed = {'case': {'Nom', 'Acc'}, 'prefix': {'BACK', 'REVERSAL'}}
    with open(path, encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            raise ValueError('Invalid CSV header. Keep the original columns.')

        for row in reader:
            kind = row['task']
            label = row['label']
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f'Malformed CSV row {reader.line_num}.')
            if kind not in allowed:
                raise ValueError(f'Invalid task {kind!r} on row {reader.line_num}. '
                                 'Put BACK or REVERSAL in the label column.')
            if label and label not in allowed[kind]:
                raise ValueError(f'Invalid label {label!r} on row {reader.line_num}.')
            if kind != task or not label:
                continue
            for key in ('start', 'end', 'target_start', 'target_end'):
                row[key] = int(row[key])

            s, e, a, b = (row[k] for k in ('start', 'end', 'target_start', 'target_end'))
            expected = 'a' if task == 'case' else 're'

            if not (0 <= s <= a < b <= e <= len(row['sentence']) and row['sentence'][s:e] == row['form']
                    and row['sentence'][a:b].lower() == expected):
                raise ValueError(f'Invalid span on row {reader.line_num}: {row}')
            yield row


def exact_piece(offsets, start, end):
    """Return a token index only when one token exactly covers the span."""
    hits = [i for i, (a, b) in enumerate(offsets) if a < b and a < end and b > start]
    if len(hits) == 1 and tuple(offsets[hits[0]]) == (start, end):
        return hits[0]
    return None


def word_pieces(offsets, start, end):
    """Require complete, contiguous coverage without crossing word boundaries."""
    hits = [i for i, (a, b) in enumerate(offsets) if a < b and a < end and b > start]
    cursor = start
    for i in hits:
        a, b = offsets[i]
        if a != cursor:
            return []
        cursor = b
    return hits if cursor == end else []


def extract(rows, batch_size=16, inspect=False):
    """Yield word-level vectors and, when possible, an exact morpheme token."""
    import torch
    from transformers import BertModel, PreTrainedTokenizerFast

    tokenizer: PreTrainedTokenizerFast = PreTrainedTokenizerFast.from_pretrained(
        MODEL, revision=REVISION)
    if not tokenizer.is_fast:
        raise RuntimeError('A fast tokenizer is required for character offsets.')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model: BertModel = BertModel.from_pretrained(MODEL, revision=REVISION)
    model.to(device)
    model.eval()
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start + batch_size]
        inputs = tokenizer([r['sentence'] for r in chunk], padding=True,
                           truncation=True, max_length=512, return_offsets_mapping=True,
                           return_tensors='pt')
        offsets = inputs.pop('offset_mapping').tolist()
        inputs = inputs.to(device)
        ids = inputs['input_ids'].tolist()
        with torch.inference_mode():
            static = model.get_input_embeddings()(inputs['input_ids']).cpu().numpy()
            context = model(**inputs).last_hidden_state.cpu().numpy()
        for j, row in enumerate(chunk):
            if inspect:
                print(row['sentence'], tokenizer.convert_ids_to_tokens(ids[j]))
            word = word_pieces(offsets[j], row['start'], row['end'])
            if not word or any(ids[j][i] in tokenizer.all_special_ids for i in word):
                print(f"Skipped: {row['form']} ({row.get('lemma', '')})")
                print('Tokens:', tokenizer.convert_ids_to_tokens(ids[j]))
                print('Offsets:', offsets[j])
                yield row, None, None
                continue
            whole = (static[j, word].mean(0), context[j, word].mean(0))
            p = exact_piece(offsets[j], row['target_start'], row['target_end'])
            exact = (ids[j][p], static[j, p].copy(), context[j, p].copy()) if p in word else None
            yield row, whole, exact


def evaluate(items, name):
    """Compare representations with the same held-out-lemma folds."""
    import numpy as np
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.model_selection import StratifiedGroupKFold

    y = np.array([r['label'] for r, _ in items])
    groups = np.array([r['lemma'] for r, _ in items])
    labels = set(y)
    print(f'\n{name}: {len(y)} examples; {dict(Counter(y))}')
    for label in sorted(labels):
        lemmas = sorted(set(groups[y == label]))
        print(f'{label}: {len(lemmas)} lemmas — {lemmas}')

    if len(labels) != 2 or min(len(set(groups[y == c])) for c in labels) < 3:
        print('Not enough distinct lemmas per label.')
        return
    X = [np.stack([v[k] for _, v in items]) for k in range(2)]
    folds = list(StratifiedGroupKFold(3, shuffle=True, random_state=42).split(X[0], y, groups))
    if any(set(y[tr]) != labels or set(y[te]) != labels for tr, te in folds):
        print('Not enough balanced lemma-disjoint folds.')
        return
    for label, vectors, clf in [('majority', X[0], DummyClassifier(strategy='most_frequent')),
                                ('static', X[0], LogisticRegression(max_iter=1000)),
                                ('contextual', X[1], LogisticRegression(max_iter=1000))]:
        scores = [f1_score(y[te], clf.fit(vectors[tr], y[tr]).predict(vectors[te]),
                           average='macro') for tr, te in folds]
        print(f'{label}: macro-F1 = '
              f'{np.mean(scores):.3f} +/- {np.std(scores):.3f}')


def probe(path, task, batch_size):
    try:
        rows = list(read_rows(path, task))
    except FileNotFoundError:
        raise SystemExit(f'{path} not found. Run mine first or check the CSV path.')
    except UnicodeDecodeError:
        raise SystemExit(f'{path} is not valid UTF-8. Rebuild from contexts.csv '
                         'and save as CSV UTF-8.')
    except ValueError as e:
        raise SystemExit(f'Invalid CSV: {e}')
    if not rows:
        print(f'No labelled {task} examples. ''For prefix, fill the label column.')
        return

    whole, exact = [], defaultdict(list)
    coverage = Counter()
    for row, word, piece in extract(rows, batch_size):
        coverage[row['label'], 'total'] += 1
        if word is not None:
            whole.append((row, word))
            coverage[row['label'], 'word'] += 1
        if piece is not None:
            token_id, *vectors = piece
            exact[token_id].append((row, vectors))
            coverage[row['label'], 'exact'] += 1
    print('Alignment coverage:', dict(coverage))
    for label in sorted({r['label'] for r in rows}):
        total = coverage[label, 'total']
        aligned = coverage[label, 'exact']
        print(
            f'{label}: {aligned}/{total} '
            f'({aligned / total:.1%}) exact alignment'
        )
    evaluate(whole, 'Whole-word pooling (not isolated morphemes)')
    for token_id, items in sorted(exact.items()):
        evaluate(items, f'Exact morpheme: token ID {token_id}')


def pairs(batch_size):
    """Compare agreement and order changes on the same Latin word."""
    import numpy as np
    texts = ['corpora animal tangunt', 'corpora animal tangit', 'animal corpora tangunt']
    rows = []
    for text in texts:
        s = text.index('corpora')
        e = s + len('corpora')
        rows.append(dict(sentence=text, form='corpora', start=s, end=e,
                         target_start=e - 1, target_end=e))
    items = list(extract(rows, batch_size, inspect=True))
    for name, vectors in [('whole word', [x[1] for x in items]),
                          ('exact -a', [x[2][1:] if x[2] else None for x in items])]:
        if any(v is None for v in vectors) or (name == 'exact -a' and len({x[2][0] for x in items}) != 1):
            print(f'{name}: no comparable alignment')
            continue
        for k, kind in enumerate(('static', 'contextual')):
            a, b, c = [v[k] for v in vectors]

            def cosine(x, y):
                denom = np.linalg.norm(x) * np.linalg.norm(y)
                return float(np.dot(x, y) / denom) if denom else float('nan')

            print(f'{name}, {kind}: agreement={cosine(a, b):.4f}, order={cosine(a, c):.4f}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command')

    m = sub.add_parser('mine')
    m.add_argument('files', nargs='+', type=Path)
    m.add_argument('--output', default='contexts.csv')

    p = sub.add_parser('probe')
    p.add_argument('csv')
    p.add_argument('--task', choices=['case', 'prefix'], default='case')

    for command in (p, sub.add_parser('pairs')):
        command.add_argument('--batch-size', type=int, default=16)

    parser.set_defaults(command='pairs', batch_size=16)
    args = parser.parse_args(argv)

    if args.batch_size <= 0:
        parser.error('--batch-size must be positive')

    if args.command == 'mine':
        mine(args.files, args.output)
    elif args.command == 'probe':
        probe(args.csv, args.task, args.batch_size)
    else:
        pairs(args.batch_size)


if __name__ == '__main__':
    main()
