"""One-ply true-board diagnostics on saved evaluations, never candidate rollouts."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import chess
import numpy as np

from analysis.misty_online import load_game, read, summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',nargs='?',type=Path,default=Path('out/cluster/misty-rl-20261119'))
    args=parser.parse_args();root=args.run.resolve();out=root/'analysis'
    sys.path.insert(0,str(root/'source-snapshot'))
    from referee import FowBoard, fow_moves
    from bots.misty.features import FEATURES
    features=[]; counts=Counter(); intervention_rows=[]; times={'controller':[],'native':[]}
    for path in sorted((root/'rounds').glob('eval-*/[0-9][0-9][0-9][0-9].pt')):
        g=load_game(path); board=FowBoard(); rows={r['ply']:r for r in g['transitions']}
        for frame in g['replay']['frames']:
            if frame['ply']:
                board.push(chess.Move.from_uci(frame['move']))
            assert ''.join(board.piece_at(s).symbol() if board.piece_at(s) else '-' for s in chess.SQUARES)==frame['board']
            if frame['ply'] not in rows:continue
            row=rows[frame['ply']];features.extend(row['features']); side=g['side']=='white'
            legal=set(fow_moves(board)); risks=[]
            for uci in row['candidates']:
                move=chess.Move.from_uci(uci)
                if move not in legal:
                    risks.append(None); counts['candidate_true_illegal']+=1;continue
                child=board.copy(stack=False);child.push(move);king=child.king(side)
                risks.append(king is None or child.is_attacked_by(not side,king))
            counts['decisions']+=1; counts['candidates']+=len(risks)
            counts['native_true_fatal']+=risks[0] is True
            counts['selected_true_fatal']+=risks[row['action']] is True
            counts['native_fatal_with_safe_alternative']+=risks[0] is True and False in risks[1:]
            counts['native_safe_with_fatal_alternative']+=risks[0] is False and True in risks[1:]
            counts['root_has_higher_search_value_alternative']+=any(f[2]>1e-8 for f in row['features'][1:])
            if row['action']:
                intervention_rows.append(dict(update=g['identity']['number'],index=g['identity']['index'],ply=row['ply'],
                    native=row['native'],chosen=row['move'],native_fatal=risks[0],chosen_fatal=risks[row['action']],
                    search_value_gap=row['features'][row['action']][2],chosen_sampled_fatal=row['features'][row['action']][5]))
        for prev,frame in zip(g['replay']['frames'],g['replay']['frames'][1:]):
            color=prev['ply']%2;who='controller' if (color==0)==(g['side']=='white') else 'native'
            times[who].append(prev['clocks'][color]+2-frame['clocks'][color])
    array=np.array(features)
    result=dict(scope='All 800 saved evaluation games; true boards used only for post-hoc one-ply diagnostics.',
                counts=dict(counts),features={name:dict(minimum=float(array[:,i].min()),maximum=float(array[:,i].max()),
                                                      mean=float(array[:,i].mean()),nonzero=int(np.count_nonzero(array[:,i])))
                                             for i,name in enumerate(FEATURES)},
                interventions=intervention_rows,move_seconds={k:summary(v) for k,v in times.items()})
    (out/'tactics.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='interventions'},indent=2))


if __name__=='__main__': main()
