"""Package a PPO policy using the existing neural bot and game contract."""
import argparse
from pathlib import Path
import sys
import tempfile
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from starters.shared.bundle import bundle_bot


def inference_weights(checkpoint, latest):
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if not latest and saved.get('best_policy') is not None:
        return saved['best_policy']
    return {k: saved[k] for k in ('kind', 'activation', 'negative_slope', 'model_config', 'state_dict',
                                  'inference_temperature', 'algorithm', 'update') if k in saved}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--alternate-checkpoint', type=Path,
                        help='Average legal move probabilities with this boosted feedforward policy')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--latest',action='store_true',help='Export latest weights instead of the stored best policy')
    args=parser.parse_args(argv)
    weights = inference_weights(args.checkpoint, args.latest)
    with tempfile.TemporaryDirectory() as scratch:
        path=Path(scratch)/'policy.pt'
        torch.save(weights,path)
        alternate_path = None
        if args.alternate_checkpoint is not None:
            alternate = inference_weights(args.alternate_checkpoint, args.latest)
            if any(w['kind'] != 'feedforward' or not w.get('model_config', {}).get('boosted')
                   for w in (weights, alternate)):
                parser.error('Policy blends require two boosted feedforward checkpoints')
            if weights.get('inference_temperature', .9) != alternate.get('inference_temperature', .9):
                parser.error('Policy blends require a common inference temperature')
            alternate_path = Path(scratch) / 'alternate.pt'
            torch.save(alternate, alternate_path)
        return bundle_bot(ROOT/'starters/neural', args.output, path, alternate_checkpoint=alternate_path)


if __name__=='__main__':
    print(main())
