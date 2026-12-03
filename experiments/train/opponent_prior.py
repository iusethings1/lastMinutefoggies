"""Distill Misty's executed choices from saved causal teacher collections."""
import argparse
import json
from pathlib import Path

import chess
import torch

from experiments.common import digest, save
from experiments.learning import atomic_checkpoint, update_parameters
from rl.storage import training_lock
from search.prior_network import ACTIONS, FORMAT, PriorNetwork, action_id
from starters.shared.boosted_features import RECORD_SIZE, TOKEN_COUNT


def load_collection(directory, partition):
    manifest_path = directory / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    collection = json.loads((directory / 'collection.json').read_text())
    if (manifest['partition'] != partition
            or collection['manifest_sha256'] != digest(manifest_path)
            or len(manifest['roots']) != len(collection['records'])):
        raise ValueError('Teacher collection identity or partition mismatch')
    rows, hashes, skipped = [], {}, 0
    for root, filename in zip(manifest['roots'], collection['records']):
        path = directory / filename
        record = json.loads(path.read_text())
        if record['index'] != root['index']:
            raise ValueError('Teacher root index mismatch')
        hashes[filename] = digest(path)
        # Older collectors omit inputs on opening-book and exhausted runs.
        # Never replace failed targets with uniform or pre-guard policies.
        runs = [r for r in record['runs'] if r['status'] == 'ok']
        skipped += len(record['runs']) - len(runs)
        if not runs:
            continue
        first = runs[0]
        tokens = first['tokens']
        if len(tokens) != TOKEN_COUNT:
            raise ValueError('Teacher has incompatible private history tokens')
        side = bool(tokens[2 + 69])
        if side != (root['ply'] % 2 == 0) or tokens[2 + RECORD_SIZE - 1] != 1:
            raise ValueError('Teacher has incompatible player perspective')
        moves = tuple(chess.Move.from_uci(m) for m in first['actions'])
        ids = [action_id(move, side) for move in moves]
        if not moves or len(set(ids)) != len(ids):
            raise ValueError('Invalid or aliased teacher action set')
        counts = dict.fromkeys(first['actions'], 0.)
        for run in runs:
            if run['tokens'] != tokens or set(run['actions']) != set(counts):
                raise ValueError('Teacher repetitions disagree on private inputs')
            counts[run['chosen']] += 1 / len(runs)
        rows.append(dict(tokens=tokens, ids=ids, target=list(counts.values()),
                         trajectory=root['source']['trajectory']))
    if not rows:
        raise ValueError('No successful executed-choice teacher targets')
    return rows, dict(manifest_sha256=digest(manifest_path), record_hashes=hashes,
                      rows=len(rows), skipped_runs=skipped,
                      misty_commit=manifest['misty_commit'], profile=manifest['profile'])


def tensors(rows):
    tokens = torch.tensor([r['tokens'] for r in rows], dtype=torch.uint8)
    width = max(len(r['ids']) for r in rows)
    ids = torch.zeros(len(rows), width, dtype=torch.long)
    valid = torch.zeros_like(ids, dtype=torch.bool)
    target = torch.zeros_like(ids, dtype=torch.float32)
    for i, row in enumerate(rows):
        count = len(row['ids'])
        ids[i, :count] = torch.tensor(row['ids'])
        valid[i, :count] = True
        target[i, :count] = torch.tensor(row['target'])
    return tokens, ids, valid, target


def objective(model, data, indices, epsilon):
    tokens, ids, valid, target = (part[indices] for part in data)
    logits = model(tokens).gather(1, ids).masked_fill(~valid, -torch.inf)
    probabilities = (1 - epsilon) * logits.softmax(1) + epsilon / valid.sum(1, keepdim=True)
    loss = -(target * probabilities.clamp_min(1e-30).log()).sum(1).mean()
    agreement = target.gather(1, logits.argmax(1, keepdim=True)).mean()
    return loss, agreement


@torch.inference_mode()
def evaluate(model, data, epsilon):
    model.eval()
    losses, agreements = [], []
    for indices in torch.arange(len(data[0])).split(64):
        loss, agreement = objective(model, data, indices, epsilon)
        losses.append(float(loss) * len(indices))
        agreements.append(float(agreement) * len(indices))
    return dict(nll=sum(losses) / len(data[0]),
                agreement=sum(agreements) / len(data[0]),
                uniform_nll=float(data[2].sum(1).float().log().mean()))


def run(args):
    if args.epochs < 1 or args.batch < 1 or args.lr <= 0 or not 0 < args.uniform < 1:
        raise ValueError('Invalid training settings')
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    train_rows, train_identity = load_collection(args.train, 'train')
    val_rows, val_identity = load_collection(args.validation, 'validation')
    if {r['trajectory'] for r in train_rows} & {r['trajectory'] for r in val_rows}:
        raise ValueError('Training and validation trajectories overlap')
    if any(train_identity[k] != val_identity[k] for k in ('misty_commit', 'profile')):
        raise ValueError('Teacher engine identities differ')
    train, validation = tensors(train_rows), tensors(val_rows)
    model = PriorNetwork()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    settings = dict(epochs=args.epochs, batch=args.batch, lr=args.lr,
                    prior_uniform=args.uniform, seed=args.seed)
    trace = [dict(epoch=0, **evaluate(model, validation, args.uniform))]
    best = trace[0]
    checkpoint = args.output / 'prior.pt'
    sources = {name: digest(Path(__file__).resolve().parents[2] / name) for name in (
        'search/prior_network.py', 'search/opponent_prior.py',
        'experiments/train/opponent_prior.py', 'starters/shared/boosted_features.py')}

    def write(epoch):
        atomic_checkpoint(checkpoint, dict(
            format=FORMAT, architecture=model.architecture, state_dict=model.state_dict(),
            epoch=epoch, settings=settings, train=train_identity,
            validation=val_identity, target='final_chosen_frequencies', sources=sources))

    write(0)
    for epoch in range(1, args.epochs + 1):
        model.train()
        for indices in torch.randperm(len(train_rows)).split(args.batch):
            loss, _ = objective(model, train, indices, args.uniform)
            update_parameters(loss, optimizer, model.parameters(), 1., set_to_none=True)
        row = dict(epoch=epoch, **evaluate(model, validation, args.uniform))
        trace.append(row)
        if row['nll'] < best['nll']:
            best = row
            write(epoch)
        print(json.dumps(row), flush=True)
    report = dict(format=FORMAT, settings=settings, train=train_identity,
                  validation=val_identity, parameters=sum(p.numel() for p in model.parameters()),
                  actions=ACTIONS, best=best, trace=trace,
                  checkpoint=str(checkpoint), sha256=digest(checkpoint), sources=sources)
    save(args.output / 'fit.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--validation', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--uniform', type=float, default=.05)
    parser.add_argument('--seed', type=int, default=251119)
    options = parser.parse_args()
    with training_lock(options.output):
        run(options)
