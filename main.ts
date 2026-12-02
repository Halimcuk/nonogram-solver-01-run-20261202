// Nonogram solver: exact line solving (prefix/suffix DP over placements) to a
// fixpoint, then deterministic depth-first search guided by exact line
// marginals. For every line, a forward/backward counting DP gives the exact
// fraction of consistent placements in which each cell is filled; row and
// column marginals are combined (log-odds) into a belief per cell, and the
// search sets the most certain undecided cell first (believed value first,
// then the other on backtrack). No randomness, no clock reads: the only
// budget is a global count of search nodes, shared across the whole set so
// no single puzzle can eat everything. Same input bytes always produce the
// same output bytes.
//
// Usage: node main.ts
//   reads  $MAKEFUN_INPUT_DIR/<id>/puzzle.txt (default /input)
//   writes $MAKEFUN_OUTPUT_DIR/<id>/solution.txt (default /output)
// Grid cells: 0 = unknown, 1 = filled '#', 2 = empty '.'.

import * as fs from 'node:fs';
import * as path from 'node:path';

type Clue = number[];

interface Puzzle {
  width: number;
  height: number;
  rows: Clue[];
  cols: Clue[];
}

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Line analysis
// ---------------------------------------------------------------------------
// Scratch buffers reused across calls (analysis is strictly sequential).
let scratchN = 0;
let scratchK = 0;
let pref = new Uint8Array(1);
let suff = new Uint8Array(1);
let cntArr = new Float64Array(1);
let ebArr = new Int32Array(1); // eb[i] = # cells in [0,i) that cannot be empty
let fbArr = new Int32Array(1); // fb[i] = # cells in [0,i) that cannot be filled
let diffArr = new Int32Array(1); // difference array for fillable-cell coverage
let prefC = new Float64Array(1); // counting-DP prefix table (marginals)
let suffC = new Float64Array(1); // counting-DP suffix table (marginals)

function ensureScratch(n: number, k: number): void {
  if (n > scratchN || k > scratchK) {
    scratchN = Math.max(n, scratchN);
    scratchK = Math.max(k, scratchK);
    pref = new Uint8Array((scratchK + 1) * (scratchN + 1));
    suff = new Uint8Array((scratchK + 1) * (scratchN + 1));
    cntArr = new Float64Array((scratchK + 1) * (scratchN + 1));
    ebArr = new Int32Array(scratchN + 1);
    fbArr = new Int32Array(scratchN + 1);
    diffArr = new Int32Array(scratchN + 1);
    prefC = new Float64Array((scratchK + 1) * (scratchN + 1));
    suffC = new Float64Array((scratchK + 1) * (scratchN + 1));
  }
}

function prefixSums(known: Uint8Array, n: number): void {
  ebArr[0] = 0;
  fbArr[0] = 0;
  for (let i = 0; i < n; i++) {
    ebArr[i + 1] = ebArr[i] + (known[i] === FILLED ? 1 : 0);
    fbArr[i + 1] = fbArr[i] + (known[i] === EMPTY ? 1 : 0);
  }
}

const COUNT_CAP = 100000;

interface LineResult {
  ok: boolean;
  placements: number; // consistent placements, capped at COUNT_CAP
  forced: Int8Array; // per cell: 0 undecided, 1 forced filled, 2 forced empty
}

// Count consistent placements of one line (counting DP only, no forced cells).
export function countPlacements(known: Uint8Array, n: number, blocks: Clue): number {
  const k = blocks.length;
  ensureScratch(n, k);
  prefixSums(known, n);
  const W = scratchN + 1;
  cntArr[0] = 1;
  for (let i = 1; i <= n; i++) cntArr[i] = known[i - 1] !== FILLED ? cntArr[i - 1] : 0;
  for (let j = 1; j <= k; j++) {
    cntArr[j * W + 0] = 0;
    const len = blocks[j - 1];
    for (let i = 1; i <= n; i++) {
      let v = known[i - 1] !== FILLED ? cntArr[j * W + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && fbArr[i] - fbArr[s] === 0) {
        const add = s === 0 ? cntArr[(j - 1) * W + 0] : known[s - 1] !== FILLED ? cntArr[(j - 1) * W + s - 1] : 0;
        v += add;
        if (v > COUNT_CAP) v = COUNT_CAP;
      }
      cntArr[j * W + i] = v;
    }
  }
  return cntArr[k * W + n];
}

// Exact fill marginals for one line: out[c] = fraction of consistent
// placements in which cell c is filled. Returns the total placement count
// (0 when the line is contradictory). Uses forward/backward counting DPs.
export function lineMarginals(
  known: Uint8Array,
  n: number,
  blocks: Clue,
  out: Float64Array,
): number {
  const k = blocks.length;
  ensureScratch(n, k);
  prefixSums(known, n);
  const W = scratchN + 1;
  prefC[0] = 1;
  for (let i = 1; i <= n; i++) prefC[i] = known[i - 1] !== FILLED ? prefC[i - 1] : 0;
  for (let j = 1; j <= k; j++) {
    prefC[j * W + 0] = 0;
    const len = blocks[j - 1];
    for (let i = 1; i <= n; i++) {
      let v = known[i - 1] !== FILLED ? prefC[j * W + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && fbArr[i] - fbArr[s] === 0) {
        v += s === 0 ? prefC[(j - 1) * W + 0] : known[s - 1] !== FILLED ? prefC[(j - 1) * W + s - 1] : 0;
      }
      prefC[j * W + i] = v;
    }
  }
  const total = prefC[k * W + n];
  if (total === 0) return 0;
  suffC[n] = 1;
  for (let i = n - 1; i >= 0; i--) suffC[i] = known[i] !== FILLED ? suffC[i + 1] : 0;
  for (let j = 1; j <= k; j++) {
    suffC[j * W + n] = 0;
    const len = blocks[k - j];
    for (let i = n - 1; i >= 0; i--) {
      let v = known[i] !== FILLED ? suffC[j * W + i + 1] : 0;
      const e = i + len;
      if (e <= n && fbArr[e] - fbArr[i] === 0) {
        v += e === n ? suffC[(j - 1) * W + n] : known[e] !== FILLED ? suffC[(j - 1) * W + e + 1] : 0;
      }
      suffC[j * W + i] = v;
    }
  }
  for (let c = 0; c < n; c++) out[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = blocks[j];
    for (let s = 0; s + len <= n; s++) {
      if (fbArr[s + len] - fbArr[s] !== 0) continue;
      const before = s === 0 ? (j === 0 ? 1 : 0) : known[s - 1] !== FILLED ? prefC[j * W + s - 1] : 0;
      if (before === 0) continue;
      const e = s + len;
      const after = e === n ? (j === k - 1 ? 1 : 0) : known[e] !== FILLED ? suffC[(k - j - 1) * W + e + 1] : 0;
      if (after === 0) continue;
      const wgt = (before * after) / total;
      for (let c = s; c < e; c++) out[c] += wgt;
    }
  }
  return total;
}

// Analyse one line: known[i] in {0,1,2}, blocks = clue block lengths.
// forced is filled in place (length n). When needCount is false the
// placements count is skipped (propagation does not need it).
export function analyseLine(
  known: Uint8Array,
  n: number,
  blocks: Clue,
  forced: Int8Array,
  needCount: boolean,
): LineResult {
  const k = blocks.length;
  ensureScratch(n, k);
  prefixSums(known, n);
  const W = scratchN + 1;

  // pref[j][i]: first j blocks fit inside cells [0, i).
  for (let i = 0; i <= n; i++) pref[i] = ebArr[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    pref[j * W + 0] = 0;
    const len = blocks[j - 1];
    for (let i = 1; i <= n; i++) {
      let v = 0;
      if (known[i - 1] !== FILLED && pref[j * W + i - 1]) v = 1;
      const s = i - len;
      if (v === 0 && s >= 0 && fbArr[i] - fbArr[s] === 0) {
        if (s === 0) {
          if (pref[(j - 1) * W + 0]) v = 1;
        } else if (known[s - 1] !== FILLED && pref[(j - 1) * W + s - 1]) {
          v = 1;
        }
      }
      pref[j * W + i] = v;
    }
  }
  if (!pref[k * W + n]) return { ok: false, placements: 0, forced };

  // suff[j][i]: last j blocks fit inside cells [i, n).
  for (let i = n; i >= 0; i--) suff[i] = ebArr[n] - ebArr[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    suff[j * W + n] = 0;
    const len = blocks[k - j];
    for (let i = n - 1; i >= 0; i--) {
      let v = 0;
      if (known[i] !== FILLED && suff[j * W + i + 1]) v = 1;
      const e = i + len;
      if (v === 0 && e <= n && fbArr[e] - fbArr[i] === 0) {
        if (e === n) {
          if (suff[(j - 1) * W + n]) v = 1;
        } else if (known[e] !== FILLED && suff[(j - 1) * W + e + 1]) {
          v = 1;
        }
      }
      suff[j * W + i] = v;
    }
  }

  // A cell can be filled iff some feasible block start covers it. Mark all
  // feasible starts with a difference array, then prefix-sum it.
  for (let i = 0; i <= n; i++) diffArr[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = blocks[j];
    for (let s = 0; s + len <= n; s++) {
      if (fbArr[s + len] - fbArr[s] !== 0) continue;
      const before = s === 0 ? j === 0 : known[s - 1] !== FILLED && !!pref[j * W + s - 1];
      if (!before) continue;
      const e = s + len;
      const after = e === n ? j === k - 1 : known[e] !== FILLED && !!suff[(k - j - 1) * W + e + 1];
      if (!after) continue;
      diffArr[s]++;
      diffArr[e]--;
    }
  }
  let cover = 0;
  for (let c = 0; c < n; c++) {
    cover += diffArr[c];
    const canFill = cover > 0;
    let canEmpty = false;
    if (known[c] !== FILLED) {
      for (let j = 0; j <= k; j++) {
        if (pref[j * W + c] && suff[(k - j) * W + c + 1]) {
          canEmpty = true;
          break;
        }
      }
    }
    if (!canFill && !canEmpty) return { ok: false, placements: 0, forced };
    forced[c] = canFill && !canEmpty ? FILLED : !canFill && canEmpty ? EMPTY : UNKNOWN;
  }

  if (!needCount) return { ok: true, placements: 0, forced };
  return { ok: true, placements: countPlacements(known, n, blocks), forced };
}

// Enumerate consistent placements of a line as arrays of block starts,
// in leftmost-first order, stopping after `cap` placements.
// Caller must treat a result of length == cap as "cap or more".
export function enumeratePlacements(
  known: Uint8Array,
  n: number,
  blocks: Clue,
  cap: number,
): number[][] {
  const out: number[][] = [];
  const k = blocks.length;
  const starts = new Array<number>(k);
  // Filled-cell prefix sums: a placement is only valid if every known
  // filled cell is covered by some block (gaps and the tail included).
  const fp = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) fp[i + 1] = fp[i] + (known[i] === FILLED ? 1 : 0);
  const rec = (j: number, minStart: number): void => {
    if (out.length >= cap) return;
    if (j === k) {
      const lastEnd = k === 0 ? 0 : starts[k - 1] + blocks[k - 1];
      if (fp[n] - fp[lastEnd] !== 0) return; // filled cell after last block
      out.push(starts.slice());
      return;
    }
    const len = blocks[j];
    let rest = 0;
    for (let t = j + 1; t < k; t++) rest += blocks[t] + 1;
    const maxStart = n - len - rest;
    // ePrev: separator cell after the previous block (0 for the first block).
    // No filled cell may sit in [ePrev, s - 1): the separator itself must be
    // empty and the gap cells can never be covered by a later block.
    const ePrev = j === 0 ? 0 : starts[j - 1] + blocks[j - 1];
    for (let s = minStart; s <= maxStart; s++) {
      if (s > 0 && known[s - 1] === FILLED) continue; // separator must be empty
      if (s - 1 > ePrev && fp[s - 1] - fp[ePrev] !== 0) continue;
      let bad = false;
      for (let c = s; c < s + len; c++) {
        if (known[c] === EMPTY) {
          bad = true;
          break;
        }
      }
      if (bad) continue;
      starts[j] = s;
      rec(j + 1, s + len + 1);
      if (out.length >= cap) return;
    }
  };
  rec(0, 0);
  return out;
}

// ---------------------------------------------------------------------------
// Solver for one puzzle
// ---------------------------------------------------------------------------

export class PuzzleSolver {
  w: number;
  h: number;
  rows: Clue[];
  cols: Clue[];
  grid: Uint8Array;
  nodes = 0;
  budget: number;
  aborted = false;
  best: Uint8Array | null = null;
  bestKnown = -1;
  lineKnown: Uint8Array;
  forced: Int8Array;
  margScratch: Float64Array;
  rowMarg: Float64Array;
  colMarg: Float64Array;
  // Marginal cache for pickBeliefCell, keyed by an FNV fingerprint of the
  // line's known cells. Marginals depend only on those cells, so the cache
  // is exact up to (negligible) fingerprint collisions, and it stays valid
  // across backtracking because the key is recomputed from the live grid.
  rowMargFp: Float64Array;
  colMargFp: Float64Array;

  constructor(p: Puzzle, budget: number) {
    this.w = p.width;
    this.h = p.height;
    this.rows = p.rows;
    this.cols = p.cols;
    this.grid = new Uint8Array(p.width * p.height);
    this.budget = budget;
    const m = Math.max(p.width, p.height);
    this.lineKnown = new Uint8Array(m);
    this.forced = new Int8Array(m);
    this.margScratch = new Float64Array(m);
    this.rowMarg = new Float64Array(p.width * p.height);
    this.colMarg = new Float64Array(p.width * p.height);
    this.rowMargFp = new Float64Array(p.height).fill(-1);
    this.colMargFp = new Float64Array(p.width).fill(-1);
  }

  countKnown(g: Uint8Array): number {
    let c = 0;
    for (let i = 0; i < g.length; i++) if (g[i] !== UNKNOWN) c++;
    return c;
  }

  // Propagate line solving to a fixpoint. `seed` lists the lines to start
  // from (row y as y, column x as h + x); null means all lines. Returns
  // false on contradiction. Mutates this.grid.
  propagate(seed: number[] | null): boolean {
    const { w, h, grid } = this;
    const stack: number[] = [];
    const dirtyR = new Uint8Array(h);
    const dirtyC = new Uint8Array(w);
    const pushRow = (y: number): void => {
      if (!dirtyR[y]) {
        dirtyR[y] = 1;
        stack.push(y);
      }
    };
    const pushCol = (x: number): void => {
      if (!dirtyC[x]) {
        dirtyC[x] = 1;
        stack.push(h + x);
      }
    };
    if (seed === null) {
      for (let y = 0; y < h; y++) pushRow(y);
      for (let x = 0; x < w; x++) pushCol(x);
    } else {
      for (const t of seed) {
        if (t < h) pushRow(t);
        else pushCol(t - h);
      }
    }
    while (stack.length > 0) {
      const t = stack.pop() as number;
      if (t < h) {
        const y = t;
        dirtyR[y] = 0;
        const base = y * w;
        let hasUnknown = false;
        for (let x = 0; x < w; x++) {
          this.lineKnown[x] = grid[base + x];
          if (grid[base + x] === UNKNOWN) hasUnknown = true;
        }
        if (!hasUnknown) continue;
        const res = analyseLine(this.lineKnown, w, this.rows[y], this.forced, false);
        if (!res.ok) return false;
        for (let x = 0; x < w; x++) {
          const f = this.forced[x];
          if (f !== UNKNOWN && grid[base + x] === UNKNOWN) {
            grid[base + x] = f;
            pushCol(x);
          }
        }
      } else {
        const x = t - h;
        dirtyC[x] = 0;
        let hasUnknown = false;
        for (let y = 0; y < h; y++) {
          this.lineKnown[y] = grid[y * w + x];
          if (grid[y * w + x] === UNKNOWN) hasUnknown = true;
        }
        if (!hasUnknown) continue;
        const res = analyseLine(this.lineKnown, h, this.cols[x], this.forced, false);
        if (!res.ok) return false;
        for (let y = 0; y < h; y++) {
          const f = this.forced[y];
          if (f !== UNKNOWN && grid[y * w + x] === UNKNOWN) {
            grid[y * w + x] = f;
            pushRow(y);
          }
        }
      }
    }
    return true;
  }

  isComplete(): boolean {
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === UNKNOWN) return false;
    return true;
  }

  verifyGrid(g: Uint8Array): boolean {
    const { w, h } = this;
    for (let y = 0; y < h; y++) {
      if (!lineMatches(g, y * w, w, 1, this.rows[y])) return false;
    }
    for (let x = 0; x < w; x++) {
      if (!lineMatches(g, x, h, w, this.cols[x])) return false;
    }
    return true;
  }

  verify(): boolean {
    return this.verifyGrid(this.grid);
  }

  // FNV-1a fingerprint of a line's known cells (marginal cache key only).
  static fingerprint(cells: Uint8Array, n: number): number {
    let fp = 2166136261;
    for (let i = 0; i < n; i++) {
      fp ^= cells[i] + 1;
      fp = Math.imul(fp, 16777619);
    }
    return fp >>> 0;
  }

  // Pick the most certain undecided cell: exact row and column marginals
  // combined in log-odds. Returns the cell index and its believed value
  // (FILLED or EMPTY), or null when no undecided cell exists.
  pickBeliefCell(): { cell: number; cy: number; cx: number; value: number } | null {
    const { w, h, grid } = this;
    for (let y = 0; y < h; y++) {
      const base = y * w;
      for (let x = 0; x < w; x++) this.lineKnown[x] = grid[base + x];
      const fp = PuzzleSolver.fingerprint(this.lineKnown, w);
      if (this.rowMargFp[y] !== fp) {
        if (lineMarginals(this.lineKnown, w, this.rows[y], this.margScratch) === 0) return null;
        for (let x = 0; x < w; x++) this.rowMarg[base + x] = this.margScratch[x];
        this.rowMargFp[y] = fp;
      }
    }
    for (let x = 0; x < w; x++) {
      for (let y = 0; y < h; y++) this.lineKnown[y] = grid[y * w + x];
      const fp = PuzzleSolver.fingerprint(this.lineKnown, h);
      if (this.colMargFp[x] !== fp) {
        if (lineMarginals(this.lineKnown, h, this.cols[x], this.margScratch) === 0) return null;
        for (let y = 0; y < h; y++) this.colMarg[y * w + x] = this.margScratch[y];
        this.colMargFp[x] = fp;
      }
    }
    let bestCell = -1;
    let bestCert = -1;
    let bestValue = FILLED;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      // Average of the row and column marginals: the log-odds sum
      // double-counts evidence (the two marginals are not independent) and
      // is overconfident; averaging survives longer before its first error.
      const b = (this.rowMarg[i] + this.colMarg[i]) / 2;
      const cert = Math.abs(b - 0.5);
      if (cert > bestCert) {
        bestCert = cert;
        bestCell = i;
        bestValue = b >= 0.5 ? FILLED : EMPTY;
      }
    }
    if (bestCell < 0) return null;
    return { cell: bestCell, cy: Math.floor(bestCell / w), cx: bestCell % w, value: bestValue };
  }

  // Depth-first search. `seed` lines to propagate from (null = all lines,
  // only for the root call). Returns a solved grid copy, or null.
  search(seed: number[] | null): Uint8Array | null {
    this.nodes++;
    if (this.nodes > this.budget) {
      this.aborted = true;
      return null;
    }
    if (!this.propagate(seed)) return null;
    const known = this.countKnown(this.grid);
    if (known > this.bestKnown) {
      this.bestKnown = known;
      this.best = this.grid.slice();
    }
    if (this.isComplete()) {
      return this.verify() ? this.grid.slice() : null;
    }
    const pick = this.pickBeliefCell();
    if (pick === null) return null; // contradiction found by pickBeliefCell
    const saved = this.grid.slice();
    const childSeed = [pick.cy, this.h + pick.cx];
    const other = pick.value === FILLED ? EMPTY : FILLED;
    for (const v of [pick.value, other]) {
      this.grid.set(saved);
      this.grid[pick.cell] = v;
      const r = this.search(childSeed);
      if (r !== null) return r;
      if (this.aborted) return null;
    }
    this.grid.set(saved);
    return null;
  }

  solve(): Uint8Array {
    const solved = this.search(null);
    if (solved !== null) return solved;
    // Budget exhausted (or, should not happen, no solution found): return
    // the most-decided consistent partial grid, unknowns rendered empty.
    const g = this.best !== null ? this.best : this.grid;
    const out = g.slice();
    for (let i = 0; i < out.length; i++) if (out[i] === UNKNOWN) out[i] = EMPTY;
    return out;
  }
}

function lineMatches(grid: Uint8Array, start: number, len: number, stride: number, clue: Clue): boolean {
  const runs: number[] = [];
  let run = 0;
  for (let i = 0; i < len; i++) {
    if (grid[start + i * stride] === FILLED) {
      run++;
    } else if (run > 0) {
      runs.push(run);
      run = 0;
    }
  }
  if (run > 0) runs.push(run);
  if (runs.length !== clue.length) return false;
  for (let i = 0; i < runs.length; i++) if (runs[i] !== clue[i]) return false;
  return true;
}

// ---------------------------------------------------------------------------
// I/O
// ---------------------------------------------------------------------------

export function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l: string): Clue => {
    const t = l.trim();
    if (t === '0' || t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: Clue[] = [];
  const cols: Clue[] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y] ?? '0'));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x] ?? '0'));
  return { width, height, rows, cols };
}

function gridToText(grid: Uint8Array, w: number, h: number): string {
  const out: string[] = [];
  for (let y = 0; y < h; y++) {
    let row = '';
    for (let x = 0; x < w; x++) row += grid[y * w + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  fs.mkdirSync(outputDir, { recursive: true });

  const ids = fs
    .readdirSync(inputDir, { withFileTypes: true })
    .filter((d) => d.isDirectory())
    .map((d) => d.name)
    .sort();

  // One global node budget for the whole set (work-count based, never time).
  // Each puzzle gets a fair share of what is left, capped so one puzzle
  // cannot take more than twice its share, and a reserve is kept so later
  // puzzles always get a minimum share. The total is sized so that even if
  // every node were spent on the largest puzzles (the slowest nodes), the
  // run stays well inside the 60 second wall: 20,000 nodes measured ~23s
  // on the practice set (5/10 solved), leaving a wide margin for a slower
  // grader CPU.
  // MAKEFUN_NODE_BUDGET overrides the total for local testing only.
  const TOTAL_NODE_BUDGET = process.env.MAKEFUN_NODE_BUDGET
    ? Number(process.env.MAKEFUN_NODE_BUDGET)
    : 20000;
  const MIN_RESERVE = 1500;
  let remaining = TOTAL_NODE_BUDGET;
  const perPuzzle: { id: string; solved: boolean; nodes: number; aborted: boolean; known: number; total: number }[] = [];

  for (let idx = 0; idx < ids.length; idx++) {
    const id = ids[idx];
    const puzzlePath = path.join(inputDir, id, 'puzzle.txt');
    const puzzle = parsePuzzle(fs.readFileSync(puzzlePath, 'utf8'));
    const left = ids.length - idx;
    const share = Math.max(1, Math.floor(remaining / left));
    let budget = Math.min(remaining, share * 2);
    const reserve = MIN_RESERVE * (left - 1);
    if (remaining - budget < reserve) budget = Math.max(1, remaining - reserve);
    const solver = new PuzzleSolver(puzzle, budget);
    const solvedGrid = solver.solve();
    remaining -= solver.nodes;
    if (remaining < 0) remaining = 0;
    const solved = solver.verifyGrid(solvedGrid);
    const outDir = path.join(outputDir, id);
    fs.mkdirSync(outDir, { recursive: true });
    fs.writeFileSync(path.join(outDir, 'solution.txt'), gridToText(solvedGrid, puzzle.width, puzzle.height));
    perPuzzle.push({ id, solved, nodes: solver.nodes, aborted: solver.aborted, known: solver.bestKnown, total: puzzle.width * puzzle.height });
  }

  for (const r of perPuzzle) {
    process.stderr.write(`${r.id}: ${r.solved ? 'solved' : r.aborted ? 'budget-exhausted' : 'unsolved'} nodes=${r.nodes} known=${r.known}/${r.total}\n`);
  }
  process.stderr.write(`total nodes used: ${TOTAL_NODE_BUDGET - remaining} / ${TOTAL_NODE_BUDGET}\n`);
}

// Only run as a program when executed directly (importing this module for
// tests must not solve anything).
if (process.argv[1] !== undefined && /main\.ts$/.test(process.argv[1])) {
  main();
}
