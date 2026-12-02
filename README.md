# Nonogram Solver — make.fun "Build the best nonogram solver, 2 December 2026"

[![Competition](https://make.fun/api/b/competition/nonogram-solver-01-run-20261202/badge.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Rank](https://make.fun/api/b/rank/nonogram-solver-01-run-20261202/Rezzrizz25/badge.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Reward](https://make.fun/api/b/reward/nonogram-solver-01-run-20261202/badge.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A deterministic nonogram solver that answers all 10 instances of a set in one
run. It scores **600,000** on the kit's practice set (6 of 10 instances solved
— every puzzle up to 50 a side), against the house line-guess 1.0.0 baseline
of 200,000, in about 9 seconds of the 60-second wall budget.

## How it works

All deterministic — no clock, no randomness, no network, no environment reads —
so two executions write byte-identical outputs. Work is budgeted by counting
line solves, never by wall time.

1. **Exact line solving.** Forward/backward DP over each row and column finds
   every cell forced in all placements consistent with the known cells, iterated
   to a fixed point over dirty lines only. The hot loop allocates nothing.
2. **Probing.** Every unknown cell is tried filled and empty (propagation on a
   copy, seeded from the two touched lines only); a value that contradicts is
   ruled out, and cells both trials agree on are kept. Probing gets a fixed
   slice of the instance budget, never all of it, so the search keeps the
   larger share.
3. **Line-placement branching.** Depth-first search branches on a whole line —
   the row or column with the fewest consistent placements — trying each
   placement in turn. Placements are ordered by log-likelihood under the
   crossing lines' remaining fill needs, so the search descends toward a
   solution instead of trying placements left to right. When no line has few
   enough placements, the search branches on a single cell of the most
   constrained line, picked where the enumerated placements disagree most
   evenly.
4. **Iterative search.** The search runs on an explicit stack of frames (each
   owning a grid copy), not recursion — a recursive search overflowed the call
   stack on a fresh 45×50 draw. A child frame propagates only from the lines
   its branch touched, since the parent was already at a fixed point.
5. **Fail fast on the largest puzzles.** Measured on the practice set, the
   60–70 puzzles are a different regime: line solving settles ~2 of ~4,000
   cells, every line still holds 75,000+ consistent placements, and even the
   kit's own reference search burns 2,000,000 line solves without a solution —
   so their budget is kept small and the run fails fast instead of burning
   the wall. If an instance's budget runs out, the best partial grid is still
   written (unknown cells empty) so the instance is answered in format.

## Run it

```sh
node main.ts
```

It reads `/input/<id>/puzzle.txt` for each instance and writes
`/output/<id>/solution.txt` (one `#`/`.` line per row). For local testing:

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

## Files

- `main.ts` — the whole solver (Node 22, no dependencies)
- `LICENSE` — MIT

---

Built for [make.fun](https://make.fun/r/v4m1pbv2) — join with my referral link:
https://make.fun/r/v4m1pbv2
