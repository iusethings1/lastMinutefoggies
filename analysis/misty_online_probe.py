"""Frozen, saved-position diagnostics for analysis.misty_online. No gameplay."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch


def stats(a):
    a = np.asarray(a, dtype=float)
    return dict(mean=float(a.mean()), median=float(np.median(a)), p95=float(np.quantile(a,.95)), maximum=float(a.max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', nargs='?', type=Path, default=Path('out/cluster/misty-rl-20261119'))
    args=parser.parse_args(); root=args.run.resolve(); out=root/'analysis'
    sys.path.insert(0,str(root/'source-snapshot'))
    from rl.misty_model import build, candidate_tensor
    from rl.misty_ppo import make_batch
    from starters.shared.boosted_features import BoostedHistory
    from starters.shared.moves import ObservationTracker
    import chess
    torch.set_num_threads(4)
    if (out/'probes.pt').exists():
        probes=torch.load(out/'probes.pt',weights_only=True)
    else:
        probes={}
        for key in ['eval-0000','eval-0100','eval-0200','eval-0300',
                    'train-0001','train-0100','train-0200','train-0300','train-0354']:
            rows=[]
            for index in range(32 if key.startswith('eval') else 8):
                g=torch.load(root/'rounds'/key/f'{index:04d}.pt',weights_only=True)
                count=4 if key.startswith('eval') else 8
                subset=g['transitions'][::max(1,len(g['transitions'])//count)][:count]
                rows.extend([dict(r,reward=2*(.5 if g['replay']['result']=='1/2-1/2' else
                    float(g['replay']['result']==('1-0' if g['side']=='white' else '0-1')))-1) for r in subset])
            probes[key]=rows
    fixed=probes['eval-0000']
    tokens=torch.tensor([r['tokens'] for r in fixed],dtype=torch.uint8)
    native,masks=zip(*(candidate_tensor(r['features']) for r in fixed))
    native,mask=torch.stack(native),torch.stack(masks)
    model=build(root/'assets/best320.pt').eval()
    report=dict(fixed_probe_decisions=len(fixed), frozen_position_tests={}, gradients={}, reconstruction={}, history_audit={})
    for path in [*sorted(root.glob('eval-policy-*.pt')),root/'latest.pt']:
        state=torch.load(path,weights_only=True)
        saved=state['model'] if path.name=='latest.pt' else state
        model.load_state_dict(saved['model']); model.eval()
        with torch.inference_mode():
            dist,val=model(tokens,native,mask)
            original=dist.probs.clone()
            contexts=[]
            handle=model.encoder.register_forward_hook(lambda m,i,o:contexts.append(o.detach().clone()))
            model(tokens,native,mask);handle.remove()
            context=contexts[0]
            centered=context-context.mean(0)
            singular=torch.linalg.svdvals(centered)
            variance=singular.square(); variance/=variance.sum().clamp_min(1e-20)
            effective_rank=float(torch.exp(-(variance*variance.clamp_min(1e-20).log()).sum()))
            normalized=torch.nn.functional.layer_norm(context,(context.shape[-1],))
            singular_normalized=torch.linalg.svdvals(normalized-normalized.mean(0))
            variance_normalized=singular_normalized.square()
            variance_normalized/=variance_normalized.sum().clamp_min(1e-20)
            normalized_rank=float(torch.exp(-(variance_normalized*variance_normalized.clamp_min(1e-20).log()).sum()))
            permutation=torch.randperm(len(fixed),generator=torch.Generator().manual_seed(19119))
            handle=model.encoder.register_forward_hook(lambda m,i,o:o[permutation])
            shuffled,_=model(tokens,native,mask);handle.remove()
            marker=native.clone(); marker[:,:,7]=0
            no_marker,_=model(tokens,marker,mask)
            report['frozen_position_tests'][str(saved['update'])]=dict(
                intervention_probability=stats((1-original[:,0]).numpy()),entropy=float(dist.entropy().mean()),
                greedy_interventions=int((original.argmax(1)!=0).sum()),
                shuffle_context_total_variation=stats((.5*(shuffled.probs-original).abs().sum(1)).numpy()),
                remove_baseline_marker_total_variation=stats((.5*(no_marker.probs-original).abs().sum(1)).numpy()),
                context_effective_rank=effective_rank,normalized_context_effective_rank=normalized_rank,
                context_std=float(context.std()),value=stats(val.numpy()))
            key=f'eval-{saved["update"]:04d}'
            if key in probes:
                rows=probes[key]; t=torch.tensor([r['tokens'] for r in rows],dtype=torch.uint8)
                n,m=zip(*(candidate_tensor(r['features']) for r in rows))
                d,v=model(t,torch.stack(n),torch.stack(m))
                a=torch.tensor([r['action'] for r in rows])
                report['reconstruction'][key]=dict(decisions=len(rows),
                    max_logp_error=float((d.log_prob(a)-torch.tensor([r['log_probability'] for r in rows])).abs().max()),
                    max_value_error=float((v-torch.tensor([r['value'] for r in rows])).abs().max()))
    for key in ['train-0001','train-0100','train-0200','train-0300','train-0354']:
        rows=probes[key]
        saved=torch.load(root/'rounds'/key/'input-policy.pt',weights_only=True)
        model.load_state_dict(saved['model']); model.eval()
        n,m=zip(*(candidate_tensor(r['features']) for r in rows))
        d,v=model(torch.tensor([r['tokens'] for r in rows],dtype=torch.uint8),torch.stack(n),torch.stack(m))
        returns=torch.tensor([r['reward'] for r in rows]);old_values=torch.tensor([r['value'] for r in rows])
        advantage=returns-old_values
        advantage=(advantage-advantage.mean())/(advantage.std(unbiased=False)+1e-8)
        # At collection weights ratio=1; surrogate has the same first derivative as -logp*A.
        actor=-(d.log_prob(torch.tensor([r['action'] for r in rows]))*advantage).mean()
        critic=.25*(v-returns).square().mean()  # Exact effective coefficient in the training objective.
        entropy=-.001*d.entropy().mean()
        params=[p for p in model.parameters()]
        groups=[name.split('.')[0] for name,p in model.named_parameters()]
        vectors={}
        for name,loss in [('actor',actor),('critic',critic),('entropy',entropy)]:
            grads=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
            vectors[name]={g:torch.cat([(torch.zeros_like(p) if grad is None else grad).flatten()
                                      for grad,p,group in zip(grads,params,groups) if group==g])
                           for g in ['encoder','policy','value']}
        result=dict(decisions=len(rows),alternative_actions=sum(r['action']!=0 for r in rows),
                    norms={name:{g:float(v.norm()) for g,v in vv.items()} for name,vv in vectors.items()})
        a,c=vectors['actor']['encoder'],vectors['critic']['encoder']
        result['encoder_actor_critic_cosine']=float(torch.dot(a,c)/(a.norm()*c.norm()).clamp_min(1e-20))
        result['encoder_critic_to_actor_norm']=float(c.norm()/a.norm().clamp_min(1e-20))
        result['logp_reconstruction_max']=float((d.log_prob(torch.tensor([r['action'] for r in rows]))-torch.tensor([r['log_probability'] for r in rows])).abs().max().detach())
        report['gradients'][key]=result
    history_decisions=0
    for phase,number in [('eval',0),('eval',100),('eval',200),('eval',300),('train',1),('train',354)]:
        for index in [0,1]:
            g=torch.load(root/'rounds'/f'{phase}-{number:04d}'/f'{index:04d}.pt',weights_only=True)
            side=g['side']=='white'; h=BoostedHistory(side); tracker=ObservationTracker(side)
            rows={r['ply']:r for r in g['transitions']}
            for ply,frame in enumerate(g['replay']['frames']):
                if ply and ((ply-1)%2==0)==side:
                    move=chess.Move.from_uci(frame['move']);h.record_move(move);tracker.record_move(move)
                view=frame[g['side']];h.observe(view,ply);tracker.observe(view)
                if ply in rows:
                    assert h.encoded_tokens(tracker.rights)==rows[ply]['tokens'], (phase,number,index,ply)
                    history_decisions+=1
    report['history_audit']=dict(games=12,decisions=history_decisions,exact_private_token_match=True)
    (out/'probes.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    plot(out,report)
    print(json.dumps(report,indent=2))


def plot(out,report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    audit=json.loads((out/'audit.json').read_text())
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),constrained_layout=True)
    xs=[int(x) for x in report['frozen_position_tests']]
    axes[0].semilogy(xs,[100*v['intervention_probability']['mean'] for v in report['frozen_position_tests'].values()],'-o')
    axes[0].set(title='Same 128 saved positions, all checkpoints',ylabel='Mean intervention probability (%)',xlabel='Policy update')
    labels=['100','200','300','354']
    for name in ['actor','critic']:
        axes[1].semilogy([int(x) for x in labels],[report['gradients'][f'train-{int(x):04d}']['norms'][name]['encoder'] for x in labels],'-o',label=name)
    axes[1].set(title='64-decision probes at collection weights',ylabel='Shared encoder gradient L2 norm',xlabel='Training batch');axes[1].legend()
    positions=np.arange(4); width=.35
    for j,(group,label) in enumerate([('accepted_only','No changed moves'),('intervened','Changed ≥1 move')]):
        vals=[audit['evaluations'][str(u)]['groups'][group] for u in [0,100,200,300]]
        bars=axes[2].bar(positions+(j-.5)*width,[100*v['score'] for v in vals],width,label=label)
        for bar,v in zip(bars,vals):axes[2].text(bar.get_x()+bar.get_width()/2,bar.get_height()+1,f'n={v["games"]}',ha='center',fontsize=8)
    axes[2].axhline(50,color='gray',ls='--');axes[2].set(xticks=positions,xticklabels=['0','100','200','300'],ylim=(0,90),title='Outcome groups: observational, not causal',ylabel='Game score (%)',xlabel='Evaluation update');axes[2].legend(fontsize=8)
    for ax in axes:ax.grid(alpha=.2)
    fig.savefig(out/'mechanism.png',dpi=160);plt.close(fig)


if __name__=='__main__':
    main()
