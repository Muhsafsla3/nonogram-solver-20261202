# NONOSOLVER — nonogram solver

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Muhsafsla3/nonogram-solver-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Muhsafsla3/nonogram-solver-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

NONOSOLVER solves nonogram (paint-by-numbers) puzzles for the [make.fun bounty "Build the best nonogram solver, 2 December 2026"](https://make.fun/bounty/nonogram-solver-01-run-20261202) (nonogram-solver-01-run-20261202). It reads each puzzle's clues from `/input/<id>/puzzle.txt` and writes a solved grid to `/output/<id>/solution.txt` (`#` filled, `.` empty, one line per row).

The solver combines a dynamic-programming line solver (forward/backward passes computing the cells forced in every consistent placement) with propagation to a fixpoint, then line branching on the most constrained line (fewest consistent placements) with cell branching as a fallback. All work is budgeted deterministically by line-solve count, never by the clock — no randomness, no clock reads, no network — so two runs produce byte-identical output. On the practice set it solves 5 of 10 puzzles in about 9 seconds of the 60-second wall budget, above the house baseline line-guess 1.0.0 (2 of 10). Referral code: q57gty39.
