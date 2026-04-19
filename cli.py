#!/usr/bin/env python3
"""Crash Optimizer — interactive CLI client."""

import sys
from crash_optimizer import CrashOptimizer


# ── ANSI colour helpers ──────────────────────────────────────────────────────

def _c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m"

def bold(t):    return _c("1",    t)
def dim(t):     return _c("2",    t)
def red(t):     return _c("31",   t)
def green(t):   return _c("32",   t)
def yellow(t):  return _c("33",   t)
def cyan(t):    return _c("36",   t)
def white(t):   return _c("97",   t)


# ── Display helpers ──────────────────────────────────────────────────────────

def _score_colour(score: int) -> str:
    if score >= 700:
        return green(str(score))
    if score >= 400:
        return yellow(str(score))
    return red(str(score))


def _energy_bar(energy: int, max_energy: int) -> str:
    filled = "█" * energy
    empty  = "░" * (max_energy - energy)
    return f"[{cyan(filled)}{dim(empty)}] {energy}/{max_energy}"


def _print_header() -> None:
    print()
    print(bold(white("  ╔══════════════════════════════╗")))
    print(bold(white("  ║      CRASH  OPTIMIZER        ║")))
    print(bold(white("  ╚══════════════════════════════╝")))
    print()


def _print_status(game: CrashOptimizer) -> None:
    state = game.view()
    pos   = state["position"]
    score = state["current_crater_score"]
    ahead = state["craters_ahead"]
    behind = state["craters_behind"]

    print("─" * 48)
    if state["at_mountain"]:
        print(bold(red("  ⛰  MOUNTAIN — nowhere left to go!")))
    else:
        print(
            f"  Crater  {bold(str(pos + 1))}/{state['total_craters']}  │  "
            f"Score: {bold(_score_colour(score))}  │  "
            f"Ahead: {ahead}  Behind: {behind}"
        )
    print(f"  Energy  {_energy_bar(state['energy'], state['max_energy'])}")
    print("─" * 48)


def _print_history(game: CrashOptimizer) -> None:
    hist = game.view()["skipped_history"]
    if not hist:
        return
    coloured = "  ".join(
        f"{dim(str(i + 1))}:{_score_colour(s)}"
        for i, s in enumerate(hist)
    )
    print(f"  Past: {coloured}")


def _print_help() -> None:
    print()
    cmds = [
        ("s / skip",        "Skip this crater and move forward"),
        ("l / land",        "Land here (ends game)"),
        ("r N / radar N",   "Peek at next N craters  [costs N energy]"),
        ("b N / back N",    "Fly back N craters & land [costs N energy]"),
        ("h / history",     "Show scores of craters you've passed"),
        ("? / help",        "Show this help"),
        ("q / quit",        "Quit the game"),
    ]
    for cmd, desc in cmds:
        print(f"  {bold(cyan(cmd.ljust(20)))}  {desc}")
    print()


def _print_result(result: dict) -> None:
    print()
    print(bold(white("  ╔══════════════════════════════╗")))
    print(bold(white("  ║        MISSION COMPLETE      ║")))
    print(bold(white("  ╚══════════════════════════════╝")))
    print()
    pos        = result["landed_at"]
    crater     = result["crater_score"]
    bonus      = result["energy_bonus"]
    total      = result["final_score"]
    energy     = result["energy_remaining"]
    bpu        = result["energy_bonus_per_unit"]
    real_pct   = result["real_score"] * 100
    max_score  = result["max_possible_score"]
    print(f"  Landed at crater : {bold(str(pos + 1))}")
    print(f"  Crater score     : {bold(_score_colour(crater))}")
    print(f"  Energy remaining : {energy}  ×  {bpu}  =  {bold(green(str(bonus)))}")
    print(f"  {'─' * 36}")
    print(f"  Final score      : {bold(white(str(total)))}  /  {max_score}")
    print(f"  Real score       : {bold(green(f'{real_pct:.1f}%'))}")
    print()


# ── Main game loop ───────────────────────────────────────────────────────────

def _prompt() -> tuple[str, list[str]]:
    try:
        raw = input(bold(cyan("  > "))).strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return "quit", []
    parts = raw.split()
    if not parts:
        return "", []
    return parts[0], parts[1:]


def run(game: CrashOptimizer) -> None:
    _print_header()
    print("  You are forced to land on Mars. Find the best crater before")
    print("  the mountain blocks your path.")
    print()
    _print_help()

    while not game.game_over:
        _print_status(game)

        state = game.view()
        at_mountain = state["at_mountain"]

        if at_mountain:
            print(yellow("  You must land or fly back. No more skipping."))

        cmd, args = _prompt()

        # ── skip ────────────────────────────────────────────────────────────
        if cmd in ("s", "skip"):
            if at_mountain:
                print(red("  Can't skip — you're at the mountain."))
                continue
            r = game.skip_crater()
            if r["energy_gained"]:
                print(green("  ⚡ Energy gained!"))
            if r["at_mountain"]:
                print(yellow("  ⛰  You've reached the mountain."))
            else:
                print(f"  Moved to crater {r['new_position'] + 1}  "
                      f"(score: {bold(_score_colour(r['new_crater_score']))})")

        # ── land ─────────────────────────────────────────────────────────────
        elif cmd in ("l", "land"):
            _print_result(game.land())

        # ── radar ─────────────────────────────────────────────────────────────
        elif cmd in ("r", "radar"):
            if not args or not args[0].isdigit():
                print(red("  Usage: radar N"))
                continue
            n = int(args[0])
            try:
                r = game.radar(n)
            except ValueError as e:
                print(red(f"  {e}"))
                continue
            print()
            if r["craters_revealed"] == 0:
                print(yellow("  Nothing ahead — the mountain is right there."))
            else:
                print(f"  Radar sweep ({r['craters_revealed']} crater(s)):")
                for pos, sc in r["lookahead"].items():
                    print(f"    Crater {pos + 1} : {bold(_score_colour(sc))}")
                if r["reached_mountain"]:
                    print(yellow(f"    … then the mountain."))
            print(f"  Energy remaining: {r['energy_remaining']}")
            print()

        # ── land backwards ────────────────────────────────────────────────────
        elif cmd in ("b", "back"):
            if not args or not args[0].isdigit():
                print(red("  Usage: back N"))
                continue
            n = int(args[0])
            try:
                _print_result(game.land_backwards(n))
            except ValueError as e:
                print(red(f"  {e}"))

        # ── history ───────────────────────────────────────────────────────────
        elif cmd in ("h", "history"):
            hist = state["skipped_history"]
            if not hist:
                print(dim("  No craters skipped yet."))
            else:
                print()
                for i, sc in enumerate(hist):
                    print(f"    Crater {i + 1} : {_score_colour(sc)}")
                print()

        # ── help ──────────────────────────────────────────────────────────────
        elif cmd in ("?", "help"):
            _print_help()

        # ── quit ──────────────────────────────────────────────────────────────
        elif cmd in ("q", "quit"):
            print(dim("  Abandoned mission."))
            sys.exit(0)

        elif cmd == "":
            pass

        else:
            print(red(f"  Unknown command '{cmd}'. Type ? for help."))


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Crash Optimizer CLI")
    parser.add_argument("--craters",  type=int,   default=50,   help="Number of craters (default 50)")
    parser.add_argument("--mean",     type=float, default=None, help="Score mean (default: derived from seed)")
    parser.add_argument("--range",    type=float, default=None, help="Score spread (default: derived from seed)")
    parser.add_argument("--energy",   type=int,   default=5,    help="Max energy slots (default 5)")
    parser.add_argument("--start-e",  type=int,   default=1,    help="Starting energy (default 1)")
    parser.add_argument("--seed",     type=int,   default=None, help="RNG seed")
    args = parser.parse_args()

    game = CrashOptimizer(
        num_craters=args.craters,
        score_mean=args.mean,
        score_range=args.range,
        max_energy=args.energy,
        starting_energy=args.start_e,
        seed=args.seed,
    )
    run(game)


if __name__ == "__main__":
    main()
