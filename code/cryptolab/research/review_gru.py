"""Small deterministic CPU GRU; fixed five epochs and 50,000 training-endpoint cap."""
from __future__ import annotations

import numpy as np
import pandas as pd

from cryptolab.models.data import BUY_FEATURE_COLUMNS


def sequence_positions(index, times, length=48):
    """Use only exact preceding hourly vectors, including t; reject gaps and warmup."""
    positions = index.get_indexer(pd.DatetimeIndex(times))
    good = positions >= length-1
    # Compare as timedeltas, not raw asi8: stored feature indexes are ms-unit, so asi8 diffs are not ns.
    gap = np.concatenate([[0], np.cumsum(np.diff(index) != pd.Timedelta(hours=1))])
    ends = positions[good]
    good[good] = gap[ends] - gap[ends-length+1] == 0
    return positions, good


def fit_gru(train, val, lookup, seed):
    """Training-only imputation/scaling, balanced BCE; no sequence crosses pairs or time gaps."""
    import torch
    from torch import nn
    from torch.utils.data import Dataset, DataLoader
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    columns = [c for c in BUY_FEATURE_COLUMNS if c != 'pair']
    numeric = train[columns].replace([np.inf, -np.inf], np.nan)
    med = numeric.median().fillna(0)
    mean = numeric.fillna(med).mean()
    scale = numeric.fillna(med).std().replace(0, 1).fillna(1)
    arrays = {p: ((f[columns].replace([np.inf, -np.inf], np.nan).fillna(med)-mean)/scale).to_numpy('float32')
              for p, f in lookup.items()}
    categories = {p: i for i, p in enumerate(sorted(lookup))}
    def endpoints(frame):
        result = []
        for pair, part in frame.reset_index(drop=True).groupby('pair', sort=False):
            pos, valid = sequence_positions(lookup[pair].index, part.ts)
            result.extend((int(i), pair, int(j)) for i, j in zip(part.index[valid], pos[valid]))
        return sorted(result)
    train_points = endpoints(train)
    rng = np.random.default_rng(seed)
    if len(train_points) > 50000:
        train_points = [train_points[i] for i in sorted(rng.choice(len(train_points), 50000, replace=False))]
    if not train_points:
        raise ValueError('no complete training GRU sequences')
    class Sequences(Dataset):
        def __init__(self, points, labels):
            self.points, self.labels = points, labels
        def __len__(self):
            return len(self.points)
        def __getitem__(self, index):
            row, pair, pos = self.points[index]
            return (arrays[pair][pos-47:pos+1], categories[pair], self.labels[row])
    class GRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.recurrent = nn.GRU(len(columns), 16, batch_first=True)
            self.embedding = nn.Embedding(len(categories), 4)
            self.output = nn.Linear(20, 1)
        def forward(self, x, pair):
            _, hidden = self.recurrent(x)
            return self.output(torch.cat([hidden[-1], self.embedding(pair)], 1)).squeeze(1)
    model = GRU()
    labels = (train.buy_label == 'WIN').to_numpy('float32')
    selected = np.array([labels[i] for i, _, _ in train_points])
    if selected.min() == selected.max():
        raise ValueError('GRU training subsample is single-class')
    loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1-selected).sum()/selected.sum()))
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    loader = DataLoader(Sequences(train_points, labels), batch_size=256, shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    for _ in range(5):
        model.train()
        for x, pair, y in loader:
            optimizer.zero_grad()
            loss(model(x, pair), y).backward()
            optimizer.step()
    def predict(frame):
        points = endpoints(frame)
        # Missing sequences must never become fabricated probabilities or trades.
        if len(points) != len(frame):
            raise ValueError('GRU scoring rows lack 48 contiguous hourly vectors; filter before fitting')
        output = np.empty(len(frame), dtype=float)
        model.eval()
        with torch.no_grad():
            batches = DataLoader(Sequences(points, np.zeros(len(frame), dtype='float32')), batch_size=512)
            offset = 0
            for x, pair, _ in batches:
                scores = torch.sigmoid(model(x, pair)).numpy()
                for (row, _, _), score in zip(points[offset:offset+len(scores)], scores):
                    output[row] = score
                offset += len(scores)
        return output
    return predict, {'training_sequences': len(train_points), 'epochs': 5, 'hidden_size': 16,
                     'training_cap': 50000, 'device': 'cpu', 'features': columns + ['pair_embedding']}


def filter_sequences(frame, lookup):
    """Apply the same causal availability rule to train, validation and test rows."""
    keep = []
    for pair, group in frame.groupby('pair', sort=False):
        _, valid = sequence_positions(lookup[pair].index, group.ts)
        keep.extend(group.index[valid])
    return frame.loc[sorted(keep)].copy()
