"""Measure Russian sentence embeddings as two extra CatBoost ranking features."""
import argparse
import json
from pathlib import Path

from ranking.catboost_rank import rank_predictions
from ranking.idcg_poisson import group_data, predict as poisson_predictions
from ranking.improvements import as_of, load, np, pl, prepare, title_corpus
from ranking.pctr_blend import KEYS, SPLITS
from ranking.pctr_transforms import variants
from ranking.text_gaps import build_train

MODEL = 'cointegrated/rubert-tiny2'

def embeddings(text, device):
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(6)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModel.from_pretrained(MODEL, local_files_only=True).eval().to(device)
    vectors = np.empty((len(text), model.config.hidden_size), dtype=np.float16)
    batch_size = 512
    print(f'Encoding {len(text):,} unique texts on {device}', flush=True)
    with torch.inference_mode():
        for start in range(0, len(text), batch_size):
            end = min(start + batch_size, len(text))
            batch = tokenizer(text[start:end].to_list(), padding=True, truncation=True,
                              max_length=32, return_tensors='pt').to(device)
            states = model(**batch).last_hidden_state[:, 0]
            vectors[start:end] = torch.nn.functional.normalize(states, dim=1).cpu().numpy()
            if start % (batch_size * 100) == 0:
                print(f'Encoded {end:,}/{len(text):,}', flush=True)
    return vectors

def semantic_features(raw, cache, device):
    if cache.exists():
        features = pl.read_parquet(cache)
        if not features.select(KEYS).equals(raw.select(KEYS)):
            raise ValueError(f'Semantic cache keys differ: {cache}')
        if 'literal' in features.columns:
            features = add_semantic_rank(features.drop('semantic_cosine', 'semantic_rank')
                                         .rename({'literal': 'semantic_cosine'}))
            write_cache(features, cache)
        return features.drop(KEYS)
    query = raw['query'].fill_null('').str.strip_chars()
    title = raw['title'].fill_null('').str.strip_chars()
    dictionary = (
        pl.concat([query, title.rename('query')]).unique().to_frame()
        .sort(pl.col('query').str.len_chars(), 'query').with_row_index('text_id')
    )
    first = query.to_frame().join(dictionary, on='query', how='left', maintain_order='left')
    second = title.rename('query').to_frame().join(dictionary, on='query', how='left', maintain_order='left')
    qid, tid = first['text_id'].to_numpy(), second['text_id'].to_numpy()
    vectors = embeddings(dictionary['query'], device)
    values = np.empty(len(raw), dtype=np.float32)
    for start in range(0, len(raw), 16384):
        part = slice(start, start + 16384)
        values[part] = np.einsum('ij,ij->i', vectors[qid[part]].astype(np.float32),
                                  vectors[tid[part]].astype(np.float32))
    features = raw.select(KEYS).with_columns(pl.Series('semantic_cosine', values))
    features = add_semantic_rank(features.with_columns(
        pl.when((query == '') | (title == '')).then(None).otherwise(pl.col('semantic_cosine'))
        .alias('semantic_cosine')
    ))
    write_cache(features, cache)
    return features.drop(KEYS)

def add_semantic_rank(features):
    return features.with_columns(
        (pl.col('semantic_cosine').rank('average', descending=True).over('search_id')
         / pl.len().over('search_id')).cast(pl.Float32).alias('semantic_rank')
    )

def write_cache(features, cache):
    temporary = cache.with_suffix('.partial')
    features.write_parquet(temporary)
    temporary.replace(cache)

def evaluate(valid, scores):
    groups, starts, target, dcg, ideal = group_data(valid)
    active = ideal > 0
    contact = np.maximum.reduceat(target, starts) == 3
    coverage = np.add.reduceat(valid['query_coverage'].to_numpy(), starts) / groups
    weak = active & (coverage <= .25)
    metrics = {}
    base = dcg(scores['v08']) / np.where(active, ideal, 1)
    rng = np.random.default_rng(42)
    bootstrap = rng.integers(active.sum(), size=(1000, active.sum()), dtype=np.int32)
    for name, score in scores.items():
        ndcg = dcg(score) / np.where(active, ideal, 1)
        comparison = 'v08' if name.endswith('blend') else 'v07'
        reference = base if comparison == 'v08' else dcg(scores['v07']) / np.where(active, ideal, 1)
        metrics[name] = {
            'ndcg': float(ndcg[active].mean()), 'weak_overlap': float(ndcg[weak].mean()),
            'contact_ndcg': float(ndcg[contact].mean()),
            'delta_ci95': np.quantile((ndcg[active] - reference[active])[bootstrap].mean(axis=1),
                                     [.025, .975]).tolist(),
        }
    return dict(metrics=metrics, weak_count=int(weak.sum()), active_count=int(active.sum()))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['mps', 'cpu'], default='cpu')
    parser.add_argument('--test-base', type=Path)
    args = parser.parse_args()
    raw = load(args.data / 'train.csv.gz')
    corpus = title_corpus(raw)
    semantic = semantic_features(raw, args.output / 'train-semantic.parquet', args.device)
    frame = prepare(raw, corpus).hstack(semantic)
    del raw, semantic
    if args.test_base:
        past, train = build_train(frame, int(frame['day'].max()) + 1)
        raw_test = load(args.data / 'test.csv.gz')
        test_semantic = semantic_features(raw_test, args.output / 'test-semantic.parquet', args.device)
        test = as_of(prepare(raw_test, corpus).hstack(test_semantic), past)
        base = pl.read_csv(args.test_base).with_row_index('original_order').sort(KEYS)
        if not base.select(KEYS).equals(test.select(KEYS)):
            raise ValueError('Test candidate keys differ')
        score = .75 * rank_predictions(train, test) + .25 * base['score'].to_numpy()
        if not np.isfinite(score).all():
            raise ValueError('Non-finite test score')
        with (args.output / 'submission-semantic.csv').open('xb') as out:
            base.with_columns(pl.Series('score', score)).sort('original_order').select(
                KEYS + ['score']
            ).write_csv(out)
        return
    with (args.output / 'metrics.jsonl').open('x') as out:
        for day, gap in SPLITS:
            past, train = build_train(frame, day - gap)
            valid = as_of(frame.filter(pl.col('day') == day), past)
            cached = pl.read_parquet(args.previous / f'validation-day-{day}-gap-{gap}.parquet')
            if not valid.select(KEYS).equals(cached.select(KEYS)):
                raise ValueError('Validation candidate keys differ')
            old_train, old_valid = [f.drop('semantic_cosine', 'semantic_rank') for f in (train, valid)]
            old_rank = rank_predictions(old_train, old_valid)
            new_rank = rank_predictions(train, valid)
            poisson = poisson_predictions(old_train, old_valid)
            v06 = dict(variants(cached))['sqrt-0.1'] + .54 * (poisson['idcg'] - poisson['all'])
            row = dict(day=day, gap=gap, **evaluate(valid, {
                'v07': old_rank, 'semantic': new_rank,
                'v08': .75 * old_rank + .25 * v06, 'semantic_blend': .75 * new_rank + .25 * v06,
            }))
            print(json.dumps(row), file=out, flush=True)
            print(json.dumps(row), flush=True)

if __name__ == '__main__':
    main()
