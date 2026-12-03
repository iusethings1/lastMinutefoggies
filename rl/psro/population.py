"""Immutable snapshots plus atomic, portable population/payoff state."""
import hashlib
import json
import re
import shlex
import uuid
from pathlib import Path
import torch
from rl.train import policy_weights
from training.train import save_checkpoint


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def weights_digest(weights):
    h = hashlib.sha256()
    # Value is retained for PPO initialization/diagnostics. Source update metadata
    # does not distinguish identical actors; inference temperature does.
    config = {k:weights[k] for k in ['kind','activation','negative_slope',
              'model_config','inference_temperature'] if k in weights}
    h.update(json.dumps(config, sort_keys=True).encode())
    for key, tensor in sorted(weights['state_dict'].items()):
        t = tensor.detach().cpu().contiguous()
        h.update(key.encode()); h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode()); h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


class Population:
    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        self.path = self.folder/'population.json'
        self.state = json.loads(self.path.read_text())
        if self.state['schema'] != 1:
            raise ValueError('Unsupported PSRO population schema')

    @classmethod
    def create(cls, folder, config):
        folder = Path(folder); path = folder/'population.json'
        if path.exists():
            raise FileExistsError('Population already exists; use add/run/status')
        atomic_json(path, dict(schema=1, population_id=uuid.uuid4().hex, config=config, members=[], pairs={},
                               rounds=[], active_round=None))
        return cls(folder)

    def save(self):
        atomic_json(self.path, self.state)

    def member(self, identity):
        return next(m for m in self.state['members'] if m['id'] == identity)

    def verify(self):
        for member in self.state['members']:
            if member['type'] == 'checkpoint' and sha(self.folder/member['path']) != member['sha256']:
                raise ValueError('Population snapshot changed: '+member['id'])

    def add_policy(self, name, source, best=True):
        if not re.fullmatch(r'[A-Za-z0-9_.-]+', name):
            raise ValueError('Policy names may contain letters, numbers, dot, dash, underscore')
        source = Path(source); before = sha(source)
        saved = torch.load(source, map_location='cpu', weights_only=True)
        if sha(source) != before:
            raise RuntimeError('Source changed while snapshotting; retry')
        selected = saved['best_policy'] if best and saved.get('best_policy') is not None else saved
        weights = policy_weights(selected)
        # A population uses one declared inference temperature consistently in
        # payoff estimation, PPO collection and the fixed benchmark.
        weights['inference_temperature'] = self.state['config']['temperature']
        if selected.get('value_pretrained'):
            weights['value_pretrained'] = True
        if any(not torch.isfinite(t).all().item() for t in weights['state_dict'].values() if t.is_floating_point()):
            raise ValueError('Cannot register nonfinite policy')
        digest = weights_digest(weights)
        found = next((m for m in self.state['members'] if m.get('weights_digest') == digest), None)
        if found:
            if sha(self.folder/found['path']) != found['sha256']:
                raise ValueError('Existing immutable snapshot changed')
            return found, False
        if any(m['name'] == name for m in self.state['members']):
            raise ValueError('Population name already used')
        identity = 'p-'+digest[:20]
        path = self.folder/'policies'/(identity+'.pt'); path.parent.mkdir(exist_ok=True)
        if path.exists():
            existing = torch.load(path, map_location='cpu', weights_only=True)
            if weights_digest(existing) != digest:
                raise ValueError('Snapshot content collision')
        else:
            save_checkpoint(weights, path)
        member = dict(id=identity, name=name, type='checkpoint', path=str(path.relative_to(self.folder)),
                      sha256=sha(path), weights_digest=digest, source=str(source),
                      source_sha256=before, source_selection='best' if best else 'latest',
                      source_update=selected.get('update'), source_epoch=selected.get('epoch'))
        self.state['members'].append(member); self.save()
        return member, True

    def add_command(self, name, command):
        argv = shlex.split(command)
        if not argv or not re.fullmatch(r'[A-Za-z0-9_.-]+', name):
            raise ValueError('Expected a name and nonempty trusted bot command')
        digest = hashlib.sha256(json.dumps(argv).encode()).hexdigest()
        found = next((m for m in self.state['members'] if m['id'] == 'c-'+digest[:20]), None)
        if found:
            return found, False
        if any(m['name'] == name for m in self.state['members']):
            raise ValueError('Population name already used')
        member = dict(id='c-'+digest[:20], name=name, type='command', argv=argv,
                      immutable_descriptor_only=True)
        self.state['members'].append(member); self.save()
        return member, True

    def matrix(self, identities=None):
        import numpy as np
        members = identities or [m['id'] for m in self.state['members']]
        a = np.zeros((len(members), len(members)))
        for i, left in enumerate(members):
            for j in range(i+1, len(members)):
                right = members[j]; key = '|'.join(sorted([left, right]))
                pair = self.state['pairs'].get(key)
                if pair is None or pair['games'] < self.state['config']['games_per_pair']:
                    raise ValueError('Incomplete payoff pair: '+key)
                score = (pair['wins']+.5*pair['draws'])/pair['games']
                utility = 2*score-1
                a[i,j] = utility if pair['left'] == left else -utility
                a[j,i] = -a[i,j]
        return members, a
