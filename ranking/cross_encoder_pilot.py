"""Day-4 pilot for joint query/title encoding within a fixed top-20 cascade."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

from ranking.idcg_poisson import group_data
from ranking.improvements import as_of, load, np, pl, prepare, sizes
from ranking.ranking_followups import catboost_scores
from ranking.semantic_rank import MODEL
from ranking.text_gaps import build_train

def shortlist(frame, k=20):
    groups, starts, _, _, ideal = group_data(frame)
    group = np.repeat(np.arange(len(groups)), groups)
    position = np.arange(len(frame)) - np.repeat(starts, groups)
    pctr = np.nan_to_num(frame['pctr'].to_numpy(), nan=-np.inf)
    order = np.lexsort((-pctr, group))
    top = np.zeros(len(frame), dtype=bool)
    top[order[position < k]] = True
    outside_score = np.empty(len(frame))
    outside_score[order] = -position
    return top, outside_score, np.repeat(ideal > 0, groups)

def encode_pairs(raw, tokenizer, model):
    pairs = raw.select('query', 'title').fill_null('')
    dictionary = pairs.unique().sort(pl.col('query').str.len_chars() + pl.col('title').str.len_chars(),
                                     'query','title').with_row_index('text_id')
    inverse = pairs.join(dictionary, on=['query','title'], how='left', maintain_order='left')['text_id'].to_numpy()
    print(f'Encoding {len(dictionary):,} joint query/title pairs', flush=True)
    vectors = np.empty((len(dictionary), model.config.hidden_size), dtype=np.float16)
    with torch.inference_mode():
        for start in range(0, len(dictionary), 384):
            end = min(start + 384, len(dictionary))
            batch = tokenizer(dictionary['query'][start:end].to_list(), dictionary['title'][start:end].to_list(),
                              truncation=True, max_length=32, padding=True, return_tensors='pt')
            out = model(**batch).last_hidden_state[:, 0]
            vectors[start:end] = torch.nn.functional.normalize(out, dim=1).numpy()
            if start % 38400 == 0:
                print(f'{end:,}/{len(dictionary):,}', flush=True)
    return vectors[inverse].astype(np.float32)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(5)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModel.from_pretrained(MODEL, local_files_only=True).eval()
    raw = load(args.data / 'train.csv.gz')
    frame = prepare(raw)
    past, train = build_train(frame, 4)
    valid = as_of(frame.filter(pl.col('day') == 4), past)
    train_top, _, active_rows = shortlist(train)
    valid_top, fallback, _ = shortlist(valid)
    train = train.filter(pl.Series(train_top & active_rows))
    test = valid.filter(pl.Series(valid_top))
    parts = pl.concat([train.select('search_id','item_id'),test.select('search_id','item_id')])
    text = parts.join(raw.select('search_id','item_id','query','title'), on=['search_id','item_id'],
                      how='left', validate='1:1', maintain_order='left')
    del raw, frame, past
    vectors = encode_pairs(text, tokenizer, model)
    del model, text
    # Fixed truncated decomposition learned only on training pairs.
    from sklearn.decomposition import PCA
    pca = PCA(n_components=24, random_state=42, svd_solver='randomized').fit(vectors[:len(train):3])
    emb = pl.DataFrame(pca.transform(vectors), schema=[f'joint_cls_{i}' for i in range(24)])
    del vectors
    _, starts, labels, dcg, ideal = group_data(valid)
    active = ideal > 0
    contact = np.maximum.reduceat(labels, starts) == 3
    normalizer = np.where(active, ideal, 1)
    predictions = {'pctr': fallback}
    for name in ('shortlist_tabular', 'shortlist_joint'):
        features, candidates = train, test
        if name == 'shortlist_joint':
            features = train.hstack(emb[:len(train)])
            candidates = test.hstack(emb[len(train):])
        scores = fallback.copy()
        scores[valid_top] = 100 + catboost_scores(features, candidates)[160]
        predictions[name] = scores
    oracle = fallback.copy()
    oracle[valid_top] = 100 + labels[valid_top]
    predictions['top20_oracle'] = oracle
    result = {}
    for name, scores in predictions.items():
        values = dcg(scores) / normalizer
        result[name] = dict(ndcg=float(values[active].mean()), contact_ndcg=float(values[contact].mean()))
    with args.output.open('x') as out:
        print(json.dumps(result), file=out)
    print(result, flush=True)

if __name__ == '__main__':
    main()
