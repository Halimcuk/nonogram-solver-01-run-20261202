[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202/Halimcuk/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![make.fun · nonogram-solver-01-run-20261202 reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Halimcuk/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

# nonogram-solver-01-run-20261202

Deterministic nonogram solver for the make.fun bounty
[nonogram-solver-01-run-20261202](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202).

## How it works

`main.ts` (Node 22, no dependencies, no network) reads every
`$MAKEFUN_INPUT_DIR/<id>/puzzle.txt` and writes
`$MAKEFUN_OUTPUT_DIR/<id>/solution.txt` (`#` filled, `.` empty, one row per
line).

1. **Line solving.** For each row and column, a prefix/suffix dynamic program
   over the clue blocks computes every placement consistent with the cells
   already known, then marks the cells that are filled (or empty) in *all*
   consistent placements. This runs to a fixpoint over all lines.
2. **Deterministic search guided by exact marginals.** When the fixpoint
   stalls, a forward/backward *counting* DP gives, for every line, the exact
   fraction of consistent placements in which each cell is filled. The row
   and column marginals are averaged into a belief per cell, and the search
   sets the most certain undecided cell first (believed value first, then the
   other value on backtrack). This is what carries the large, dense puzzles,
   where line solving alone forces almost nothing and no line has few
   placements: the marginals still rank cells reliably enough that the
   search finds the planted grid with few backtracks.
3. **Budget.** One global search-node budget is shared across the whole set
   of 10 puzzles, so no single puzzle can eat the run, and a reserve keeps a
   minimum share for later puzzles. The budget counts work (search nodes),
   never wall-clock time. If a puzzle cannot be finished within its share,
   the best partial grid is still written out in valid format.

There is no randomness anywhere: fixed line order, fixed placement order,
no clock reads. The same input bytes always produce the same output bytes.

<sub>Referral: jcrs26fr</sub>
