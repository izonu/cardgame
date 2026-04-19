#!/usr/bin/env python3
"""Crash Optimizer — web server."""

import json
import os
import subprocess
import uuid
from flask import Flask, request, jsonify, send_from_directory
from crash_optimizer import CrashOptimizer

try:
    from gamspy_solver import solve_optimal_score
    GAMSPY_AVAILABLE = True
except Exception:
    GAMSPY_AVAILABLE = False

app = Flask(__name__, static_folder="static")
games: dict[str, CrashOptimizer] = {}

_PLAY_SH = os.path.join(os.path.dirname(__file__), "ai", "play.sh")


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/api/new", methods=["POST"])
def new_game():
    d = request.json or {}
    try:
        game = CrashOptimizer(
            num_craters=d.get("num_craters", 50),
            score_mean=d.get("score_mean"),
            score_range=d.get("score_range"),
            max_energy=d.get("max_energy", 5),
            starting_energy=d.get("starting_energy", 1),
            seed=d.get("seed"),
        )
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    gid = str(uuid.uuid4())
    games[gid] = game
    return jsonify({"game_id": gid, "state": game.view(), "seed": game.seed})


@app.route("/api/skip", methods=["POST"])
def skip():
    game, err = _get_game()
    if err:
        return err
    try:
        result = game.skip_crater()
        return jsonify({"result": result, "state": game.view() if not game.game_over else None})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/land", methods=["POST"])
def land():
    game, err = _get_game()
    if err:
        return err
    try:
        result = game.land()
        return jsonify({"result": result, "game_over": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/back", methods=["POST"])
def back():
    game, err = _get_game()
    if err:
        return err
    n = (request.json or {}).get("n", 1)
    try:
        result = game.land_backwards(n)
        return jsonify({"result": result, "game_over": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/ai_scores", methods=["POST"])
def ai_scores():
    game, err = _get_game()
    if err:
        return err
    if not game.game_over:
        return jsonify({"error": "Game is not over yet"}), 400

    result = {}

    # Run AI with the same seed
    try:
        proc = subprocess.run(
            [_PLAY_SH, str(game.seed), "--json"],
            capture_output=True, text=True, timeout=120,
        )
        ai_data = json.loads(proc.stdout.strip())
        result["ai_final_score"] = ai_data["final_score"]
        result["ai_real_score"] = ai_data["real_score"]
    except Exception as e:
        result["ai_error"] = str(e)

    # Run GAMSpy solver
    if GAMSPY_AVAILABLE:
        try:
            gamspy_score = solve_optimal_score(
                craters=game.craters,
                starting_energy=game.starting_energy,
                max_energy=game.max_energy,
                interval=game.energy_gain_interval,
                bonus=game.energy_bonus_per_unit,
            )
            result["gamspy_score"] = gamspy_score
            result["gamspy_real_score"] = min(1.0, gamspy_score / game.max_possible_score)
        except Exception as e:
            result["gamspy_error"] = str(e)
    else:
        result["gamspy_error"] = "gamspy not installed"

    return jsonify(result)


def _get_game():
    gid = (request.json or {}).get("game_id")
    game = games.get(gid)
    if not game:
        return None, (jsonify({"error": "Game not found"}), 404)
    return game, None


if __name__ == "__main__":
    app.run(debug=True, port=5000)
