"""Measure one representative CPU batch for the frozen/unfrozen #31 model."""
import os
import time

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer, BertModel

MODEL = os.environ.get('RUBERT_MODEL', 'cointegrated/rubert-tiny2')


def main():
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    encoder = BertModel.from_pretrained(MODEL).cpu()
    encoder.eval()
    queries = ['купить iphone 13'] * 160
    titles = [f'чехол для iphone 13 модель {i}' for i in range(160)]
    token_batch = tokenizer(queries, titles, padding='longest', truncation='longest_first',
                            max_length=32, return_tensors='pt')
    groups = 8
    mask = torch.ones((groups, 20), dtype=torch.bool)
    target = torch.full((groups, 20), 1 / 20, dtype=torch.float32)
    tab = torch.zeros((groups, 20, 32), dtype=torch.float32)
    head = nn.Sequential(nn.Linear(312 + 32, 64), nn.GELU(), nn.Linear(64, 1))
    inputs = {key: value for key, value in token_batch.items()}

    for name in ('frozen', 'unfreeze_last'):
        for parameter in encoder.parameters():
            parameter.requires_grad_(False)
        for parameter in head.parameters():
            parameter.requires_grad_(True)
        params = list(head.parameters())
        if name == 'unfreeze_last':
            for parameter in encoder.encoder.layer[2].parameters():
                parameter.requires_grad_(True)
                params.append(parameter)
        optimizer = torch.optim.AdamW(params, lr=1e-3, weight_decay=.01)
        times = []
        for step in range(3):
            optimizer.zero_grad(set_to_none=True)
            start = time.perf_counter()
            if name == 'frozen':
                with torch.no_grad():
                    cls = encoder(**inputs).last_hidden_state[:, 0]
            else:
                cls = encoder(**inputs).last_hidden_state[:, 0]
            hidden = F.normalize(cls, p=2, dim=-1).reshape(groups, 20, 312)
            features = torch.cat([hidden, tab], dim=-1)
            logits = head(features).squeeze(-1).masked_fill(~mask, -1e9)
            log_probs = logits.log_softmax(dim=1)
            loss = -(target * log_probs).sum(dim=1).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            duration = time.perf_counter() - start
            if step:
                times.append(duration)
            print(f'{name} step={step} rows=160 seconds={duration:.4f}', flush=True)
        mean = sum(times) / len(times)
        print(f'{name} measured_rows_per_second={160 / mean:.2f} step_seconds={mean:.4f}', flush=True)


if __name__ == '__main__':
    main()
