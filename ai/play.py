#!/usr/bin/env python3
"""Play CrashOptimizer with a trained AI and print the move sequence."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import argparse
import torch
import numpy as np
from model import ActorCritic
from env import CrashEnv

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model.pt')


def play(seed: int, deterministic: bool = True, quiet: bool = False) -> list[str]:
    if not os.path.exists(MODEL_PATH):
        sys.exit(f"No model found at {MODEL_PATH}. Run train.py first.")

    ckpt  = torch.load(MODEL_PATH, map_location='cpu', weights_only=True)
    n_obs = ckpt.get('n_obs', CrashEnv.N_OBS_BASE + CrashEnv.DEFAULT_CFG['max_energy'])
    env   = CrashEnv(**ckpt['cfg'])
    model = ActorCritic(n_obs, env.n_actions)
    model.load_state_dict(ckpt['model'])
    model.eval()

    obs, _ = env.reset(seed=seed)
    g = env._game

    W = 68
    if not quiet:
        print(f"\n{'─'*W}")
        print(f"  CRASH OPTIMIZER AI  │  seed={seed}  │  {'deterministic' if deterministic else 'stochastic'}")
        print(f"  score_mean={g.score_mean:.0f}  score_range={g.score_range:.0f}  "
              f"bonus/unit={g.energy_bonus_per_unit}  max_possible={g.max_possible_score}")
        print(f"{'─'*W}")
        print(f"  {'Step':>4}  {'Action':<22}  {'CraterScore':>11}  {'Energy':>6}  {'Pos':>4}")
        print(f"{'─'*W}")

    moves: list[str] = []

    while not g.game_over:
        state  = g.view()
        mask   = env.action_masks()
        action, _ = model.act(obs, mask, deterministic=deterministic)
        name   = env.action_name(action)
        cscore = state['current_crater_score'] if state['current_crater_score'] is not None else 0
        pos    = state['position'] + 1

        if not quiet:
            print(f"  {len(moves)+1:>4}  {name:<22}  {cscore:>11}  {state['energy']:>6}  {pos:>4}")
        moves.append(name)

        obs, _reward, _done, _ = env.step(action)

    energy_bonus = g.energy * g.energy_bonus_per_unit
    crater_score = g.final_score - energy_bonus
    real_score   = min(1.0, g.final_score / g.max_possible_score)

    if not quiet:
        print(f"{'─'*W}")
        print(f"  Crater score  : {crater_score}")
        print(f"  Energy bonus  : {g.energy} × {g.energy_bonus_per_unit} = {energy_bonus}")
        print(f"  Final score   : {g.final_score}  ({real_score*100:.1f}% of max possible {g.max_possible_score})")
        print(f"{'─'*W}\n")
        print(f"Move sequence: {moves}\n")
    return moves, {
        'final_score': g.final_score,
        'real_score': real_score,
        'crater_score': crater_score,
        'energy_bonus': energy_bonus,
        'max_possible_score': g.max_possible_score,
    }


def main():
    import json
    parser = argparse.ArgumentParser(description="AI plays CrashOptimizer for a given seed")
    parser.add_argument('seed', type=int, help='RNG seed for the game')
    parser.add_argument('--stochastic', action='store_true',
                        help='Sample actions instead of taking the argmax')
    parser.add_argument('--json', action='store_true',
                        help='Output results as a single JSON line (suppresses table)')
    args = parser.parse_args()
    _, scores = play(args.seed, deterministic=not args.stochastic, quiet=args.json)
    if args.json:
        print(json.dumps(scores))


if __name__ == '__main__':
    main()
