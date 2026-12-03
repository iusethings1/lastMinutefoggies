"""PPO updates over recorded native-candidate choices and private history tokens."""

import math
import torch

from rl.misty_model import candidate_tensor
from rl.ppo import PPOConfig, value_quality
from rl.rollout import terminal_reward


def make_batch(games):
    rows, rewards = [], []
    for game in games:
        side = game['side'] == 'white'
        reward = terminal_reward(game['replay']['result'], side, draw_reward=0.)
        rows.extend(game['transitions'])
        rewards.extend([reward] * len(game['transitions']))
    if len(rows) < 2:
        raise ValueError('Rollout batch contains fewer than two intervention decisions')
    native, masks = zip(*(candidate_tensor(row['features']) for row in rows))
    return dict(tokens=torch.tensor([r['tokens'] for r in rows], dtype=torch.uint8),
                native=torch.stack(native), masks=torch.stack(masks),
                actions=torch.tensor([r['action'] for r in rows]),
                old_logp=torch.tensor([r['log_probability'] for r in rows]),
                old_value=torch.tensor([r['value'] for r in rows]),
                returns=torch.tensor(rewards, dtype=torch.float32))


def optimizer_for(model):
    return torch.optim.AdamW([
        dict(params=model.encoder.parameters(), lr=1e-5),
        dict(params=model.policy.parameters(), lr=3e-4),
        dict(params=model.value.parameters(), lr=3e-4),
    ], eps=1e-5, weight_decay=0.)


def evaluate(model, batch, ids):
    distribution, value = model(batch['tokens'][ids], batch['native'][ids], batch['masks'][ids])
    actions = batch['actions'][ids].to(value.device)
    return distribution.log_prob(actions), distribution.entropy(), value


@torch.no_grad()
def predictions(model, batch, minibatch):
    values, logps, entropies = [], [], []
    for start in range(0, len(batch['actions']), minibatch):
        ids = torch.arange(start, min(start + minibatch, len(batch['actions'])))
        logp, entropy, value = evaluate(model, batch, ids)
        logps.append(logp.cpu())
        values.append(value.cpu())
        entropies.append(entropy.cpu())
    return torch.cat(logps), torch.cat(values), torch.cat(entropies)


def update(model, optimizer, games, *, minibatch=32):
    config = PPOConfig(epochs=4, minibatch_size=minibatch, clip_ratio=.2, target_kl=.02,
                       entropy_coefficient=.001, max_grad_norm=.5)
    model.eval()  # All weights learn; BN buffers and dropout retain rollout behavior.
    batch = make_batch(games)
    device = next(model.parameters()).device
    old, values_before, _ = predictions(model, batch, minibatch)
    consistency = float((old - batch['old_logp']).abs().max())
    value_consistency = float((values_before - batch['old_value']).abs().max())
    if consistency > 1e-4 or value_consistency > 1e-4:
        raise ValueError(f'On-policy reconstruction mismatch: logp={consistency}, value={value_consistency}')
    old = batch['old_logp'].to(device)
    returns = batch['returns'].to(device)
    advantages = returns - batch['old_value'].to(device)
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    before = {name: p.detach().cpu().clone() for name, p in model.named_parameters()}
    buffers = {name: p.detach().clone() for name, p in model.named_buffers()}
    stats, stopped = [], False
    for epoch in range(config.epochs):
        order = torch.randperm(len(old))
        for start in range(0, len(order), minibatch):
            ids = order[start:start + minibatch]
            logp, entropy, value = evaluate(model, batch, ids)
            ratio = (logp - old[ids]).exp()
            kl = ((ratio - 1) - (logp - old[ids])).mean()
            if not torch.isfinite(kl):
                raise FloatingPointError('Nonfinite PPO ratio')
            if float(kl.detach()) > 1.5 * config.target_kl:
                stopped = True
                break
            surrogate = torch.minimum(ratio * advantages[ids],
                                      ratio.clamp(1-config.clip_ratio, 1+config.clip_ratio) * advantages[ids])
            policy_loss = -surrogate.mean()
            value_loss = .5 * (value - returns[ids]).square().mean()
            objective = policy_loss + .5 * value_loss - config.entropy_coefficient * entropy.mean()
            if not torch.isfinite(objective):
                raise FloatingPointError('Nonfinite PPO objective')
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm, error_if_nonfinite=True)
            optimizer.step()
            stats.append(dict(samples=len(ids), policy_loss=float(policy_loss.detach()),
                              value_loss=float(value_loss.detach()), entropy=float(entropy.mean().detach()),
                              gradient_norm=float(norm), kl=float(kl.detach())))
        if stopped:
            break
    if not stats:
        raise RuntimeError('PPO made no steps')
    for name, value in model.named_buffers():
        if not torch.equal(value, buffers[name]):
            raise ValueError(f'Inference buffer changed: {name}')
    final_logp, final_values, entropy = predictions(model, batch, minibatch)
    log_ratio = final_logp - batch['old_logp']
    endpoint_kl = float(((log_ratio.exp()-1)-log_ratio).mean())
    if not math.isfinite(endpoint_kl):
        raise FloatingPointError('Nonfinite endpoint KL')
    deltas = {}
    for group in ('encoder', 'policy', 'value'):
        terms = [(p.detach().cpu()-before[name]).square().sum() for name, p in model.named_parameters()
                 if name.startswith(group + '.')]
        deltas[group] = float(torch.stack(terms).sum().sqrt())
    denominator = sum(row['samples'] for row in stats)
    report = {key: sum(row[key]*row['samples'] for row in stats)/denominator
              for key in stats[0] if key != 'samples'}
    report.update(games=len(games), decisions=len(old), optimizer_steps=len(stats),
                  early_stop_kl=stopped, endpoint_kl=endpoint_kl, endpoint_entropy=float(entropy.mean()),
                  logp_reconstruction_max_error=consistency, value_reconstruction_max_error=value_consistency,
                  parameter_update_l2=deltas, value_before=value_quality(batch['old_value'], batch['returns']),
                  value_after=value_quality(final_values, batch['returns']))
    return report
