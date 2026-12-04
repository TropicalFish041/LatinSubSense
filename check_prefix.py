
import csv
from collections import defaultdict, Counter

from transformers import PreTrainedTokenizerFast
from probe import MODEL, REVISION, word_pieces

tokenizer = PreTrainedTokenizerFast.from_pretrained(
    MODEL, revision=REVISION
)

groups = defaultdict(list)
stats = Counter()

with open('contexts.csv', encoding='utf-8-sig') as f:
    for row in csv.DictReader(f):
        if row['task'] != 'prefix':
            continue

        stats['total'] += 1
        s, e = int(row['start']), int(row['end'])
        b = int(row['target_end'])

        inputs = tokenizer(
            row['sentence'],
            return_offsets_mapping=True,
            truncation=True,
            max_length=512
        )

        offsets = inputs['offset_mapping']
        ids = inputs['input_ids']
        word = word_pieces(offsets, s, e)

        if not word or any(
            ids[i] in tokenizer.all_special_ids for i in word
        ):
            stats['invalid_word'] += 1
            continue

        p = word[0]
        a, z = offsets[p]

        # Contains re-, but does not cover the entire word.
        if a == s and b <= z < e:
            groups[ids[p]].append(row)
            stats['eligible'] += 1

print('Coverage:', dict(stats))

ranked = sorted(
    groups.items(),
    key=lambda item: len({r['lemma'] for r in item[1]}),
    reverse=True
)

for token_id, rows in ranked[:20]:
    lemmas = sorted({r['lemma'] for r in rows})
    token = tokenizer.convert_ids_to_tokens(token_id)

    print(f'\n{token!r}, ID {token_id}')
    print(f'{len(rows)} examples; {len(lemmas)} lemmas')
    print(', '.join(lemmas))

    for row in rows[:3]:
        print(f"  {row['form']}: {row['sentence']}")
