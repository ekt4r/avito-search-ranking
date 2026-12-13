"""Matched frozen-vs-last-layer fine-tuning with local ruBERT-tiny2 (#31)."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer, BertModel

from ranking.baseline import arrays, load
from ranking.finalist_blend import (
    CONTROLS, EXPERIMENTS, LABELS, evaluate, read_controls, require_alignment,
    summarize, write_packed_predictions,
)
from ranking.improvements import as_of, prepare, title_corpus
from ranking.pctr_blend import KEYS, SPLITS
from ranking.ranking_followups import score_metrics
from ranking.text_gaps import build_train

MODEL = os.environ.get('RUBERT_MODEL', 'cointegrated/rubert-tiny2')
CANDIDATE_A = '31a_frozen'
CANDIDATE_B = '31b_unfreeze_last'
MAX_LEN = 32
GROUPS_PER_STEP = 8
EPOCHS = 1
CHECKPOINT_EVERY = 250
POSITION_MATCH = '27-position-match'
EXPERIMENT_26 = '26-lexical-recency-blend'
COMPANION = 'v06'


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, value):
        for stream in self.streams:
            stream.write(value)
            stream.flush()
        return len(value)

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return any(getattr(stream, 'isatty', lambda: False)() for stream in self.streams)

    @property
    def encoding(self):
        return getattr(self.streams[0], 'encoding', 'utf-8')

    def fileno(self):
        return self.streams[0].fileno()


def transform_tabular(train, valid, row_ids_train, row_ids_valid, fit_indices):
    tx, names = arrays(train.drop('__raw_row'))
    vx, valid_names = arrays(valid.drop('__raw_row'))
    if names != valid_names:
        raise ValueError('Tabular train/valid features differ')
    cat_idx = [i for i, name in enumerate(names) if name in ('category', 'location_id')]
    tx[:, cat_idx] = 0
    vx[:, cat_idx] = 0
    local_train = map_raw_ids_to_frame_rows(train, row_ids_train)
    local_valid = map_raw_ids_to_frame_rows(valid, row_ids_valid)
    train_short = tx[local_train]
    valid_short = vx[local_valid]
    sample = train_short[np.asarray(fit_indices, dtype=np.int64)][::17]
    median = np.nan_to_num(np.nanmedian(sample, axis=0), nan=0.0)
    lo, hi = np.nanpercentile(sample, [5, 95], axis=0)
    scale = np.nan_to_num(hi - lo, nan=1.0).clip(1e-5)

    def full(values):
        missing = ~np.isfinite(values)
        normalized = np.where(missing, 0, (values - median) / scale).clip(-8, 8)
        return np.concatenate([normalized, missing.astype(np.float32)], axis=1).astype(np.float32)

    return full(train_short), full(valid_short), names


def shortlist(frame):
    rank = frame.select(KEYS + ['pctr', 'target', '__raw_row']).with_columns(
        pl.col('pctr').fill_nan(None).fill_null(float('-inf')).alias('_pctr_order')
    )
    selected = (
        rank.sort(['search_id', '_pctr_order', 'item_id'], descending=[False, True, False])
        .group_by('search_id', maintain_order=True).head(20)
        .sort(['search_id', '_pctr_order', 'item_id'], descending=[False, True, False])
    )
    return selected


def starts_from_sizes(group_sizes):
    return np.r_[0, np.cumsum(group_sizes[:-1])].astype(np.int64)


def map_raw_ids_to_frame_rows(frame, requested):
    source = frame['__raw_row'].to_numpy().astype(np.int64)
    order = np.argsort(source)
    positions = np.searchsorted(source[order], requested)
    if (positions >= len(source)).any() or not np.array_equal(source[order][positions], requested):
        raise ValueError('Shortlist raw row IDs do not align with tabular frame')
    return order[positions]


def train_groups(short):
    sizes = np.diff(np.r_[0, np.flatnonzero(short['search_id'].to_numpy()[1:] != short['search_id'].to_numpy()[:-1]) + 1, short.height])
    starts = starts_from_sizes(sizes)
    labels = short['target'].to_numpy().astype(np.float32)
    distributions = [None] * len(sizes)
    active_ids = []
    for i, (start, size) in enumerate(zip(starts, sizes)):
        y = labels[start:start + size]
        total = float(y.sum())
        if total > 0:
            active_ids.append(i)
            distributions[i] = y / total
    return sizes.astype(np.int64), starts, labels, np.asarray(active_ids, dtype=np.int64), distributions


def batch_group_indices(groups, starts, order, left, right):
    chunks = [np.arange(groups[i], dtype=np.int64) + starts[i] for i in order[left:right]]
    flat = np.concatenate(chunks)
    lengths = [len(chunk) for chunk in chunks]
    return flat, lengths


def tokenize_batch(tokenizer, queries, titles, row_ids, device):
    batch = tokenizer(
        [queries[i] or '' for i in row_ids], [titles[i] or '' for i in row_ids],
        padding='longest', truncation='longest_first', max_length=MAX_LEN,
        return_tensors='pt',
    )
    return {key: value.to(device) for key, value in batch.items()}


def make_head(tab_dim):
    torch.manual_seed(42)
    return nn.Sequential(nn.Linear(312 + tab_dim, 64), nn.GELU(), nn.Linear(64, 1))


def set_branch_trainable(encoder, branch):
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    if branch == '31b':
        for parameter in encoder.encoder.layer[2].parameters():
            parameter.requires_grad_(True)
    encoder.eval()  # dropout stays off for both branches


def checkpoint_path(out, day, gap, branch):
    return out / f'checkpoint-{branch}-day{day}-gap{gap}.pt'


def save_checkpoint(path, branch, encoder, head, optimizer, next_batch, order):
    state = {
        'branch': branch, 'head': head.state_dict(), 'optimizer': optimizer.state_dict(),
        'next_batch': int(next_batch), 'order': np.asarray(order, dtype=np.int64),
    }
    if branch == '31b':
        state['layer2'] = encoder.encoder.layer[2].state_dict()
    temp = path.with_suffix('.pt.tmp')
    torch.save(state, temp)
    temp.replace(path)


def load_or_init_branch(branch, out, day, gap, tab_dim, tokenizer, *, device='cpu'):
    encoder = BertModel.from_pretrained(MODEL).to(device)
    head = make_head(tab_dim).to(device)
    set_branch_trainable(encoder, branch)
    if branch == '31a':
        params = [{'params': list(head.parameters()), 'lr': 1e-3}]
    else:
        params = [
            {'params': list(head.parameters()), 'lr': 1e-3},
            {'params': list(encoder.encoder.layer[2].parameters()), 'lr': 2e-5},
        ]
    optimizer = torch.optim.AdamW(params, betas=(.9, .999), eps=1e-8, weight_decay=.01)
    path = checkpoint_path(out, day, gap, branch)
    resume = None
    if path.exists():
        resume = torch.load(path, map_location=device, weights_only=False)
        if resume['branch'] != branch:
            raise ValueError(f'Checkpoint branch mismatch: {path}')
        head.load_state_dict(resume['head'])
        optimizer.load_state_dict(resume['optimizer'])
        if branch == '31b':
            encoder.encoder.layer[2].load_state_dict(resume['layer2'])
    return encoder, head, optimizer, resume, path


def train_branch(branch, train_short, train_tab, train_sizes, train_starts, active_ids,
                 distributions, queries, titles, tokenizer, out, day, gap, *, device='cpu'):
    encoder, head, optimizer, resume, cp_path = load_or_init_branch(
        branch, out, day, gap, train_tab.shape[1], tokenizer, device=device,
    )
    rng = np.random.default_rng(42)
    order = np.asarray(active_ids, dtype=np.int64).copy()
    rng.shuffle(order)
    if resume is not None:
        if not np.array_equal(order, resume['order']):
            raise ValueError(f'Resumed training order differs: {cp_path}')
        first_batch = int(resume['next_batch'])
    else:
        first_batch = 0
    count_batches = math.ceil(len(order) / GROUPS_PER_STEP)
    trainable = [p for p in list(head.parameters()) + list(encoder.parameters()) if p.requires_grad]
    started = time.perf_counter()
    rows_done = 0
    train_raw_ids = train_short['__raw_row'].to_numpy().astype(np.int64)
    for batch_idx in range(first_batch, count_batches):
        left = batch_idx * GROUPS_PER_STEP
        right = min(left + GROUPS_PER_STEP, len(order))
        row_ix, lengths = batch_group_indices(train_sizes, train_starts, order, left, right)
        token_input = tokenize_batch(tokenizer, queries, titles, train_raw_ids[row_ix], device)
        ids = token_input['input_ids']
        kwargs = {key: value for key, value in token_input.items() if key != 'input_ids'}
        optimizer.zero_grad(set_to_none=True)
        if branch == '31a':
            with torch.no_grad():
                cls = encoder(input_ids=ids, **kwargs).last_hidden_state[:, 0]
        else:
            cls = encoder(input_ids=ids, **kwargs).last_hidden_state[:, 0]
        cls = F.normalize(cls, p=2, dim=-1)
        tab = torch.from_numpy(train_tab[row_ix]).to(device)
        logits = head(torch.cat([cls, tab], dim=1)).squeeze(-1)
        chunks = torch.split(logits, lengths)
        logit_pad = pad_sequence(chunks, batch_first=True, padding_value=-1e9)
        target_chunks = [torch.as_tensor(distributions[g], dtype=torch.float32, device=device)
                         for g in order[left:right]]
        target_pad = pad_sequence(target_chunks, batch_first=True, padding_value=0.)
        mask = torch.arange(logit_pad.shape[1], device=device)[None, :] < torch.as_tensor(lengths, device=device)[:, None]
        log_probs = logit_pad.log_softmax(dim=1)
        log_probs = torch.where(mask, log_probs, torch.zeros_like(log_probs))
        loss = -(target_pad * log_probs).sum(dim=1).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.)
        optimizer.step()
        rows_done += len(row_ix)
        if (batch_idx + 1) % 100 == 0 or batch_idx + 1 == count_batches:
            elapsed = time.perf_counter() - started
            measured = rows_done / max(elapsed, 1e-9)
            remaining = sum(train_sizes[i] for i in order[right:])
            print(f'{branch} day={day} gap={gap} batch={batch_idx+1}/{count_batches} '
                  f'loss={loss.item():.6f} rows_per_sec={measured:.1f} eta_min={remaining/max(measured,1e-9)/60:.1f}', flush=True)
        if (batch_idx + 1) % CHECKPOINT_EVERY == 0 or batch_idx + 1 == count_batches:
            save_checkpoint(cp_path, branch, encoder, head, optimizer, batch_idx + 1, order)
    return encoder, head


@torch.no_grad()
def infer_branch(branch, encoder, head, valid_short, valid_tab, valid_sizes, valid_starts,
                 queries, titles, tokenizer, device='cpu'):
    encoder.eval()
    head.eval()
    logits_out = np.empty(valid_short.height, dtype=np.float32)
    valid_raw_ids = valid_short['__raw_row'].to_numpy().astype(np.int64)
    group_ids = np.arange(len(valid_sizes))
    started = time.perf_counter()
    rows_done = 0
    for left in range(0, len(group_ids), GROUPS_PER_STEP):
        order = group_ids[left:left + GROUPS_PER_STEP]
        row_ix, _ = batch_group_indices(valid_sizes, valid_starts, order, 0, len(order))
        token_input = tokenize_batch(tokenizer, queries, titles, valid_raw_ids[row_ix], device)
        ids = token_input['input_ids']
        kwargs = {key: value for key, value in token_input.items() if key != 'input_ids'}
        cls = F.normalize(encoder(input_ids=ids, **kwargs).last_hidden_state[:, 0], p=2, dim=-1)
        tab = torch.from_numpy(valid_tab[row_ix]).to(device)
        logits = head(torch.cat([cls, tab], dim=1)).squeeze(-1).cpu().numpy()
        logits_out[row_ix] = logits
        rows_done += len(row_ix)
        completed_groups = left + len(order)
        if completed_groups % 100 == 0 or completed_groups == len(group_ids):
            speed = rows_done / max(time.perf_counter() - started, 1e-9)
            remaining = valid_short.height - rows_done
            print(f'{branch} validation inference groups={completed_groups}/{len(group_ids)} '
                  f'rows_per_sec={speed:.1f} eta_min={remaining/max(speed,1e-9)/60:.1f}', flush=True)
    if not np.isfinite(logits_out).all():
        raise ValueError(f'Non-finite {branch} logits')
    return logits_out


def final_scores(valid, valid_short, logits):
    # Default ordering for every row is pCTR descending, then item_id ascending.
    base = valid.select(KEYS + ['pctr', '__raw_row']).with_columns(
        pl.col('pctr').fill_nan(None).fill_null(float('-inf')).alias('_pctr_order')
    ).sort(['search_id', '_pctr_order', 'item_id'], descending=[False, True, False])
    base_ranks = np.empty(base.height, dtype=np.int32)
    base_groups = base['search_id'].to_numpy()
    start = 0
    while start < base.height:
        end = start + 1
        while end < base.height and base_groups[end] == base_groups[start]:
            end += 1
        base_ranks[start:end] = np.arange(end - start)
        start = end
    rank_by_raw = dict(zip(base['__raw_row'].to_list(), base_ranks.tolist()))
    short_search = valid_short['search_id'].to_list()
    short_items = valid_short['item_id'].to_list()
    short_raw = valid_short['__raw_row'].to_list()
    groups, starts = valid_short['search_id'].to_numpy(), 0
    for i in range(valid_short.height):
        if i and groups[i] != groups[i - 1]:
            end = i
            left = starts
            order = np.lexsort((np.asarray(short_items[left:end], dtype=str), -logits[left:end]))
            for rank, ix in enumerate(order):
                rank_by_raw[short_raw[left + ix]] = rank
            starts = end
    if valid_short.height:
        left = starts
        order = np.lexsort((np.asarray(short_items[left:], dtype=str), -logits[left:]))
        for rank, ix in enumerate(order):
            rank_by_raw[short_raw[left + ix]] = rank
    return np.asarray([-rank_by_raw[row] for row in valid['__raw_row'].to_list()], dtype=np.float32)


def top20_diagnostics(valid, valid_short, oracle_scores):
    labels = valid['target'].to_numpy()
    all_action = int((labels > 0).sum())
    all_contact = int((labels == 3).sum())
    short_labels = valid_short['target'].to_numpy()
    short_action = int((short_labels > 0).sum())
    short_contact = int((short_labels == 3).sum())
    scores, _ = score_metrics(valid, oracle_scores, {}, reference='v08')
    return {
        'rows': valid.height, 'shortlist_rows': valid_short.height,
        'action_rows': all_action, 'shortlist_action_rows': short_action,
        'action_recall': short_action / all_action if all_action else None,
        'contact_rows': all_contact, 'shortlist_contact_rows': short_contact,
        'contact_recall': short_contact / all_contact if all_contact else None,
        'oracle_ndcg': scores['oracle']['ndcg'],
        'oracle_contact_ndcg': scores['oracle']['contact_ndcg'],
    }


def prepare_split(raw, frame, day, gap):
    past, train = build_train(frame, day - gap)
    valid = as_of(frame.filter(pl.col('day') == day), past)
    train_short = shortlist(train)
    valid_short = shortlist(valid)
    return past, train, valid, train_short, valid_short


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--previous', type=Path, default=EXPERIMENTS / '03-pctr-blend')
    parser.add_argument('--controls', type=Path, default=EXPERIMENTS / POSITION_MATCH)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.output.resolve() in (args.previous.resolve(), args.controls.resolve()):
        parser.error('Output directory must differ from controls and previous predictions')
    log = (args.output / 'train.log').open('a')
    sys.stdout = Tee(sys.__stdout__, log)
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    print(f'Model={MODEL}; torch={torch.__version__}', flush=True)
    raw = load(args.data / 'train.csv.gz').with_row_index('__raw_row')
    queries, titles = raw['query'].to_list(), raw['title'].to_list()
    corpus = title_corpus(raw)
    frame = prepare(raw, corpus)
    expected_by_split = read_controls({
        '10-15-followups': (*CONTROLS['10-15-followups'], COMPANION),
        '20-23-features': (*CONTROLS['20-23-features'], '23_lexical'),
        EXPERIMENT_26: ('26_blend',),
        POSITION_MATCH: ('27_position_match',),
    })
    all_records, delta_b, paired = [], {}, {'31b_vs_31a': {}}
    metrics_path = args.output / 'metrics.jsonl'
    metrics_path.write_text('')
    for day, gap in SPLITS:
        print(f'Fold day={day} gap={gap}: preparing temporal frames', flush=True)
        past, train, valid, train_short, valid_short = prepare_split(raw, frame, day, gap)
        cached = pl.read_parquet(args.previous / f'validation-day-{day}-gap-{gap}.parquet')
        require_alignment(valid, cached)
        controls = pl.read_parquet(args.controls / f'validation-day-{day}-gap-{gap}.parquet')
        require_alignment(controls, cached)

        train_sizes, train_starts, train_labels, active_ids, distributions = train_groups(train_short)
        if len(active_ids) == 0:
            raise ValueError(f'No active train groups on fold day={day} gap={gap}')
        valid_sizes = np.diff(np.r_[0, np.flatnonzero(valid_short['search_id'].to_numpy()[1:] != valid_short['search_id'].to_numpy()[:-1]) + 1, valid_short.height]).astype(np.int64)
        valid_starts = starts_from_sizes(valid_sizes)
        train_raw_ids = train_short['__raw_row'].to_numpy().astype(np.int64)
        valid_raw_ids = valid_short['__raw_row'].to_numpy().astype(np.int64)
        fit_indices = np.concatenate([
            np.arange(train_starts[i], train_starts[i] + train_sizes[i], dtype=np.int64)
            for i in active_ids
        ])
        train_tab, valid_tab, _ = transform_tabular(
            train, valid, train_raw_ids, valid_raw_ids, fit_indices,
        )
        print(f'Fold counts: train_shortlist_rows={train_short.height}; active_train_groups={len(active_ids)}; '
              f'valid_shortlist_rows={valid_short.height}; valid_groups={len(valid_sizes)}', flush=True)

        scores_by_branch = {}
        for branch, name in (('31a', CANDIDATE_A), ('31b', CANDIDATE_B)):
            prediction_path = args.output / f'pred-{branch}-day{day}-gap{gap}.npy'
            if prediction_path.exists():
                logits = np.load(prediction_path)
                print(f'Reusing completed {branch} logits {prediction_path.name}', flush=True)
            else:
                encoder, head = train_branch(
                    branch, train_short, train_tab, train_sizes, train_starts, active_ids,
                    distributions, queries, titles, tokenizer, args.output, day, gap,
                )
                logits = infer_branch(
                    branch, encoder, head, valid_short, valid_tab, valid_sizes, valid_starts,
                    queries, titles, tokenizer,
                )
                temp_pred = prediction_path.with_suffix('.npy.tmp')
                with temp_pred.open('wb') as stream:
                    np.save(stream, logits)
                temp_pred.replace(prediction_path)
                print(f'Saved logits {prediction_path.name}', flush=True)
                del encoder, head
            scores_by_branch[name] = final_scores(valid, valid_short, logits)
        predictions = controls.with_columns(
            pl.Series(CANDIDATE_A, scores_by_branch[CANDIDATE_A]),
            pl.Series(CANDIDATE_B, scores_by_branch[CANDIDATE_B]),
        )
        expected = expected_by_split[day, gap]
        record, delta = evaluate(predictions, expected, day, gap, candidate=CANDIDATE_B, parents=None)
        rec_a, delta_a = evaluate(predictions, expected, day, gap, candidate=CANDIDATE_A, parents=None)
        record['metrics'][CANDIDATE_A] = rec_a['metrics'][CANDIDATE_A]
        record['top20'] = top20_diagnostics(valid, valid_short, {
            'v08': predictions['v08'].to_numpy(), 'oracle': oracle_scores(valid, valid_short),
        })
        all_records.append(record)
        delta_b[day, gap] = delta
        paired['31b_vs_31a'][day, gap] = delta - delta_a
        cp = args.output / f'validation-day-{day}-gap-{gap}.parquet'
        tmp = cp.with_suffix('.parquet.tmp')
        predictions.write_parquet(tmp)
        tmp.replace(cp)
        with metrics_path.open('a') as metrics_log:
            metrics_log.write(json.dumps(record) + '\n')
            metrics_log.flush()
        print(json.dumps(record), flush=True)
        del past, train, valid, train_short, valid_short, train_tab, valid_tab

    summary = summarize(all_records, delta_b, candidate=CANDIDATE_B)
    summary['criteria'] = {
        'mean_ndcg_above_26': summary['mean_days_2_4'][CANDIDATE_B]['ndcg'] > 0.30154824966988364,
        'contact_ndcg_at_least_20b': summary['mean_days_2_4'][CANDIDATE_B]['contact_ndcg'] >= 0.37211938186230703,
        'gap_ndcg_at_least_20b': summary['gap_day_4'][CANDIDATE_B]['ndcg'] >= 0.2960029358498475,
    }
    summary['accepted'] = all(summary['criteria'].values())
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)
    sys.stdout = sys.__stdout__
    log.close()


def oracle_scores(valid, valid_short):
    # Diagnostic upper bound: oracle-sort only top-20; leave the tail in pCTR order.
    groups, starts = valid_short['search_id'].to_numpy(), np.zeros(valid_short.height, dtype=np.int32)
    labels = valid_short['target'].to_numpy()
    item_ids = valid_short['item_id'].to_list()
    short_rows = valid_short['__raw_row'].to_list()
    begin = 0
    for i in range(1, valid_short.height):
        if groups[i] != groups[i - 1]:
            ends = i
            order = np.lexsort((np.asarray(item_ids[begin:ends], dtype=str), -labels[begin:ends]))
            for rank, j in enumerate(order):
                starts[begin + j] = rank
            begin = ends
    if valid_short.height:
        order = np.lexsort((np.asarray(item_ids[begin:], dtype=str), -labels[begin:]))
        for rank, j in enumerate(order):
            starts[begin + j] = rank
    short_rank = dict(zip(short_rows, starts.tolist()))
    base_order = valid.select(KEYS + ['pctr', '__raw_row']).with_columns(
        pl.col('pctr').fill_nan(None).fill_null(float('-inf')).alias('_pctr_order')
    ).sort(['search_id', '_pctr_order', 'item_id'], descending=[False, True, False])
    all_rank = np.empty(base_order.height, dtype=np.int32)
    ids = base_order['__raw_row'].to_list()
    search = base_order['search_id'].to_numpy()
    start = 0
    for i in range(1, len(ids) + 1):
        if i == len(ids) or search[i] != search[i - 1]:
            all_rank[start:i] = np.arange(i - start)
            start = i
    ranks = dict(zip(ids, all_rank.tolist()))
    for raw_id, rank in short_rank.items():
        ranks[raw_id] = rank
    return np.asarray([-ranks[i] for i in valid['__raw_row'].to_list()], dtype=np.float32)


if __name__ == '__main__':
    main()
