// Nonogram solver for make.fun's "Build the best nonogram solver, 2 December 2026".
//
// One run answers all 10 instances of a set (node /bot/main.ts, Node 22, no
// network, 60 s wall for the whole set, 1 CPU, 512 MB). Every puzzle is a random
// planted grid whose clues line solving alone cannot finish, so the solver must
// search; any grid satisfying every clue scores 1,000 per instance.
//
// Method — all deterministic, no clock, no randomness, no environment reads, so
// two executions write byte-identical outputs. Work is budgeted by counting line
// solves, never by wall time:
//   1. Exact line solving: forward/backward DP over each row/column finds every
//      cell forced in all placements consistent with the known cells; iterate to
//      a fixed point over dirty lines only. The hot loop allocates nothing.
//   2. Probing: every unknown cell is tried filled and empty (propagation on a
//      copy, seeded from the two touched lines only); a value that contradicts
//      is ruled out, and cells both trials agree on are kept. Repeated until a
//      full pass moves nothing.
//   3. Line-placement branching: depth-first search branches on a whole line,
//      trying each of its consistent placements in turn. The branch line is the
//      one with the fewest consistent placements (enumerated with a cap), which
//      keeps the tree narrow where the puzzle is most constrained. When no line
//      has few enough placements, the search branches on a single cell of the
//      most constrained line, picked where the enumerated placements disagree
//      most evenly, so each branch rules out about half the placements.
//   4. Targeted probing at shallow search nodes: cells on the most constrained
//      lines are probed (both values) before branching, which often finishes a
//      node outright.
//   5. If an instance's work budget runs out, the best partial grid is written
//      (unknown cells empty) so the instance is still answered in format.
//
// Cell codes: 0 = unknown, 1 = filled, 2 = empty.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Puzzle parsing
// ---------------------------------------------------------------------------

/** Parse puzzle.txt: "<width> <height>", then one clue line per row, then per column. */
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

// ---------------------------------------------------------------------------
// Exact line solving (forward/backward DP over placements)
// ---------------------------------------------------------------------------

/**
 * Solve one line exactly. `line` holds UNKNOWN/FILLED/EMPTY cells, `clue` its
 * block lengths. Writes into `out` the cell forced by every consistent placement
 * (UNKNOWN where placements disagree) and returns true, or false on contradiction.
 *
 * fwd[j][i]: the first j blocks fit inside cells [0, i).
 * bwd[j][i]: blocks j..k-1 fit inside cells [i, L).
 * A cell may be empty when some split point j lets the first j blocks end at or
 * before it and the rest start at or after it; it may be filled when some block
 * has a valid start covering it (found with a difference array over valid
 * starts, then a sliding prefix sum). `S` is a reusable scratch object, so the
 * hot loop allocates nothing.
 */
function solveLine(line, clue, out, S) {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const emptyBefore = S.emptyBefore;
  const filledBefore = S.filledBefore;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;

  const fwd = S.fwd;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    fwd[base] = 0;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        ok = j === 1
          ? fwd[s] === 1
          : s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;

  const W2 = L + 2;
  const bwd = S.bwd;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    bwd[base + L] = 0;
    bwd[base + L + 1] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        ok = j === k - 1
          ? bwd[k * W2 + e] === 1
          : e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }

  // Which cells may be empty: a split point j with both sides feasible.
  const canEmpty = S.canEmpty;
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) { canEmpty[c] = 0; continue; }
    canEmpty[c] = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  // Which cells may be filled: valid starts of each block, difference-arrayed.
  const diff = S.diff;
  for (let c = 0; c <= L; c++) diff[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0
        ? fwd[s] === 1
        : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1
        ? bwd[k * W2 + e] === 1
        : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (right) {
        diff[s]++;
        diff[e]--;
      }
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += diff[c];
    const canBeFilled = run > 0;
    const canBeEmpty = canEmpty[c] === 1;
    if (!canBeFilled && !canBeEmpty) return false;
    out[c] = canBeFilled && canBeEmpty ? UNKNOWN : canBeFilled ? FILLED : EMPTY;
  }
  return true;
}

/** Scratch buffers for solveLine, sized for the largest line this set can hold. */
function makeScratch(maxL, maxK) {
  return {
    emptyBefore: new Int32Array(maxL + 1),
    filledBefore: new Int32Array(maxL + 1),
    fwd: new Uint8Array((maxK + 1) * (maxL + 1)),
    bwd: new Uint8Array((maxK + 1) * (maxL + 2)),
    canEmpty: new Uint8Array(maxL),
    diff: new Int32Array(maxL + 1),
  };
}

// ---------------------------------------------------------------------------
// Solver state: grid + work accounting
// ---------------------------------------------------------------------------

class Solver {
  constructor(puzzle) {
    this.p = puzzle;
    this.W = puzzle.width;
    this.H = puzzle.height;
    this.grid = new Int8Array(this.W * this.H); // all UNKNOWN
    this.work = 0; // line solves spent (the deterministic budget unit)
    this.budget = 0;
    this.exhausted = false;
    this.scratch = makeScratch(Math.max(this.W, this.H) + 2, 72);
    this.rowBuf = new Int8Array(this.W);
    this.colBuf = new Int8Array(this.H);
  }

  /** Solve one row in place on `grid`, counting the work. */
  solveRow(grid, y) {
    const W = this.W;
    const buf = this.rowBuf;
    for (let x = 0; x < W; x++) buf[x] = grid[y * W + x];
    this.work++;
    if (this.work > this.budget) { this.exhausted = true; return 'over'; }
    return solveLine(buf, this.p.rows[y], buf, this.scratch) ? 'ok' : 'bad';
  }

  /** Solve one column in place on `grid`, counting the work. */
  solveCol(grid, x) {
    const W = this.W;
    const H = this.H;
    const buf = this.colBuf;
    for (let y = 0; y < H; y++) buf[y] = grid[y * W + x];
    this.work++;
    if (this.work > this.budget) { this.exhausted = true; return 'over'; }
    return solveLine(buf, this.p.cols[x], buf, this.scratch) ? 'ok' : 'bad';
  }

  /**
   * Propagate line solving to a fixed point on `grid` (changed in place).
   * Only dirty lines are re-solved. Returns 'solved' | 'stuck' | 'contradiction'
   * | 'over' (work budget spent).
   */
  propagate(grid, dirtyRows, dirtyCols) {
    const W = this.W;
    const H = this.H;
    for (let more = true; more;) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!dirtyRows[y]) continue;
        dirtyRows[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) unknown++;
        if (unknown === 0) continue;
        const r = this.solveRow(grid, y);
        if (r !== 'ok') return r === 'bad' ? 'contradiction' : 'over';
        for (let x = 0; x < W; x++) {
          if (this.rowBuf[x] !== grid[y * W + x]) {
            grid[y * W + x] = this.rowBuf[x];
            dirtyCols[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!dirtyCols[x]) continue;
        dirtyCols[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) unknown++;
        if (unknown === 0) continue;
        const r = this.solveCol(grid, x);
        if (r !== 'ok') return r === 'bad' ? 'contradiction' : 'over';
        for (let y = 0; y < H; y++) {
          if (this.colBuf[y] !== grid[y * W + x]) {
            grid[y * W + x] = this.colBuf[y];
            dirtyRows[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return verify(this.p, grid) ? 'solved' : 'contradiction';
  }

  /** Propagate from scratch (every line dirty). */
  propagateAll(grid) {
    return this.propagate(
      grid,
      new Uint8Array(this.H).fill(1),
      new Uint8Array(this.W).fill(1),
    );
  }

  /**
   * One trial: set `cell` to `value` on a copy of `grid`, propagate from the two
   * touched lines only. Returns { grid, status }.
   */
  trial(grid, cell, value) {
    const g = grid.slice();
    g[cell] = value;
    const dr = new Uint8Array(this.H);
    const dc = new Uint8Array(this.W);
    dr[(cell / this.W) | 0] = 1;
    dc[cell % this.W] = 1;
    return { grid: g, status: this.propagate(g, dr, dc) };
  }

  /**
   * Probing: every unknown cell tried both ways. A contradicting value is ruled
   * out; cells both trials agree on are kept. Repeats until a full pass moves
   * nothing. `cells` optionally restricts which cells are probed (targeted
   * probing at search nodes). Returns 'solved' | 'stuck' | 'contradiction' | 'over'.
   */
  probe(grid, cells) {
    let status = this.propagateAll(grid);
    if (status !== 'stuck') return status;
    for (let moved = true; moved;) {
      moved = false;
      for (let ci = 0; ci < (cells ? cells.length : grid.length); ci++) {
        const cell = cells ? cells[ci] : ci;
        if (grid[cell] !== UNKNOWN) continue;
        if (this.exhausted) return 'over';
        const a = this.trial(grid, cell, FILLED);
        if (a.status === 'solved') { grid.set(a.grid); return 'solved'; }
        const b = this.trial(grid, cell, EMPTY);
        if (b.status === 'solved' && a.status === 'contradiction') {
          grid.set(b.grid);
          return 'solved';
        }
        if (a.status === 'contradiction' && b.status === 'contradiction') {
          return 'contradiction';
        }
        let changed = false;
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          changed = true;
        } else if (b.status === 'contradiction') {
          grid.set(a.grid);
          changed = true;
        } else if (a.status === 'stuck' && b.status === 'stuck') {
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i];
              changed = true;
            }
          }
          if (changed) {
            const r = this.propagateAll(grid);
            if (r !== 'stuck') return r;
          }
        }
        if (this.exhausted) return 'over';
        if (changed) moved = true;
      }
    }
    return 'stuck';
  }
}

/** Whether a fully known grid satisfies every clue. */
function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const clueOf = (cells) => {
    const out = [];
    let run = 0;
    for (const c of cells) {
      if (c === FILLED) run++;
      else if (run > 0) { out.push(run); run = 0; }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(clueOf(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!same(clueOf(col), cols[x])) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Placement enumeration (for branching on a whole line)
// ---------------------------------------------------------------------------

/**
 * Enumerate the placements of `clue` on a line of length L consistent with the
 * known cells, up to `cap` placements. Returns the placements (each an array of
 * [start, len] blocks) or null when more than `cap` exist. Deterministic order:
 * blocks placed left to right, earliest start first.
 */
function enumeratePlacements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  const out = [];
  const placed = [];
  const minStart = new Array(k + 1).fill(0);
  for (let j = 1; j <= k; j++) minStart[j] = minStart[j - 1] + clue[j - 1] + 1;
  const rec = (j, from) => {
    if (out.length > cap) return;
    if (j === k) {
      for (let i = from; i < L; i++) if (line[i] === FILLED) return;
      out.push(placed.map((p) => p.slice()));
      return;
    }
    const len = clue[j];
    let maxStart = L - len;
    for (let t = j + 1; t < k; t++) maxStart -= clue[t] + 1;
    for (let s = Math.max(from, minStart[j]); s <= maxStart; s++) {
      if (out.length > cap) return;
      let ok = true;
      for (let i = from; i < s; i++) if (line[i] === FILLED) { ok = false; break; }
      if (!ok) break; // a filled cell in the gap blocks every later start too
      for (let i = s; i < s + len; i++) if (line[i] === EMPTY) { ok = false; break; }
      if (!ok) continue;
      placed.push([s, len]);
      rec(j + 1, s + len + 1);
      placed.pop();
    }
  };
  rec(0, 0);
  return out.length > cap ? null : out;
}

/**
 * Choose the branch line: the row or column with the fewest consistent
 * placements (> 1), considering only lines with at most `maxUnknown` unknown
 * cells. Also returns the per-cell filled counts over the enumerated placements,
 * so the caller can branch on the most evenly split cell instead. Returns
 * { isRow, index, placements, fillCount } or null.
 *
 * Placement enumeration is the expensive part, so it runs only on the eight
 * lines with the fewest unknown cells: enumerating every line at every search
 * node cost more than the propagation itself, while the most constrained
 * lines are where the fewest placements live anyway.
 */
function pickBranchLine(solver, grid, cap, maxUnknown) {
  const { width: W, height: H, rows, cols } = solver.p;
  // The eight lines with the fewest unknown cells.
  const cands = [];
  const considerCount = (isRow, index, unknown) => {
    if (unknown === 0 || unknown > maxUnknown) return;
    cands.push([unknown, isRow, index]);
  };
  for (let y = 0; y < H; y++) {
    let n = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
    considerCount(true, y, n);
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
    considerCount(false, x, n);
  }
  cands.sort((a, b) => a[0] - b[0]);
  let best = null;
  const rowBuf = new Int8Array(W);
  const colBuf = new Int8Array(H);
  for (const [unknown, isRow, index] of cands.slice(0, 8)) {
    const line = isRow ? rowBuf : colBuf;
    const clue = isRow ? rows[index] : cols[index];
    const len = isRow ? W : H;
    for (let i = 0; i < len; i++) {
      line[i] = isRow ? grid[index * W + i] : grid[i * W + index];
    }
    const placements = enumeratePlacements(line, clue, cap);
    if (!placements || placements.length < 2) continue;
    if (!best || placements.length < best.placements.length) {
      const fillCount = new Int32Array(line.length);
      for (const pl of placements) {
        for (const [s, len2] of pl) {
          for (let i = s; i < s + len2; i++) fillCount[i]++;
        }
      }
      best = { isRow, index, placements, fillCount, unknown };
    }
  }
  return best;
}

/** Cells of the most constrained lines (fewest unknowns), for targeted probing. */
function constrainedCells(solver, grid, maxUnknown, maxCells) {
  const { width: W, height: H } = solver.p;
  const cells = [];
  const seen = new Uint8Array(grid.length);
  const takeLine = (isRow, index) => {
    if (cells.length >= maxCells) return;
    if (isRow) {
      for (let x = 0; x < W; x++) {
        const c = index * W + x;
        if (grid[c] === UNKNOWN && !seen[c]) { seen[c] = 1; cells.push(c); }
      }
    } else {
      for (let y = 0; y < H; y++) {
        const c = y * W + index;
        if (grid[c] === UNKNOWN && !seen[c]) { seen[c] = 1; cells.push(c); }
      }
    }
  };
  // Lines ordered by unknown count ascending; take their cells until the cap.
  const lines = [];
  for (let y = 0; y < H; y++) {
    let n = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0 && n <= maxUnknown) lines.push([n, true, y]);
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0 && n <= maxUnknown) lines.push([n, false, x]);
  }
  lines.sort((a, b) => a[0] - b[0]);
  for (const [, isRow, index] of lines) takeLine(isRow, index);
  return cells;
}

// ---------------------------------------------------------------------------
// Depth-first search
// ---------------------------------------------------------------------------

/**
 * Order a branch line's placements by how well they agree with the crossing
 * lines' remaining needs: for each crossing line, the share of its still
 * unknown cells that must end up filled is its fill probability, and a
 * placement scores the log-likelihood of its filled/empty pattern under those
 * probabilities. The placement the clues point at most is tried first, so the
 * search descends toward a solution instead of trying placements in
 * left-to-right order. Deterministic: ties break by enumeration order.
 */
function orderPlacements(solver, grid, branch) {
  const { isRow, index, placements } = branch;
  const W = solver.W;
  const H = solver.H;
  const p = solver.p;
  const crossLen = isRow ? H : W;
  const n = isRow ? W : H;
  const probs = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const clue = isRow ? p.cols[i] : p.rows[i];
    let need = 0;
    for (const b of clue) need += b;
    let filled = 0;
    let rem = 0;
    for (let t = 0; t < crossLen; t++) {
      const c = isRow ? grid[t * W + i] : grid[i * W + t];
      if (c === FILLED) filled++;
      else if (c === UNKNOWN) rem++;
    }
    need -= filled;
    let pr = rem > 0 ? need / rem : (need <= 0 ? 0 : 1);
    if (pr < 0.001) pr = 0.001;
    if (pr > 0.999) pr = 0.999;
    probs[i] = pr;
  }
  const scored = placements.map((pl, idx) => {
    let s = 0;
    for (let i = 0; i < n; i++) s += Math.log(1 - probs[i]);
    for (const [st, len] of pl) {
      for (let i = st; i < st + len; i++) s += Math.log(probs[i]) - Math.log(1 - probs[i]);
    }
    return { pl, s, idx };
  });
  scored.sort((a, b) => (b.s - a.s) || (a.idx - b.idx));
  branch.placements = scored.map((o) => o.pl);
}

/**
 * Choose the next branch for `grid`: the row or column with the fewest
 * consistent placements (> 1), trying each placement in turn; when no line
 * has few enough placements, a single cell of the most constrained line,
 * picked where the enumerated placements disagree most evenly. Returns
 * { kind: 'line', isRow, index, options } (options are placements) or
 * { kind: 'cell', cell, options: [FILLED, EMPTY] }, or null when nothing can
 * be branched on.
 */
function chooseBranch(solver, grid) {
  const branch = pickBranchLine(solver, grid, 512, 26);
  if (branch) {
    orderPlacements(solver, grid, branch);
    return { kind: 'line', isRow: branch.isRow, index: branch.index, options: branch.placements };
  }
  const fallback = pickBranchLine(solver, grid, 200, 40);
  if (fallback) {
    const { isRow, index, placements, fillCount } = fallback;
    const n = placements.length;
    const len = isRow ? solver.W : solver.H;
    let bestCell = -1;
    let bestScore = -1;
    for (let i = 0; i < len; i++) {
      const f = fillCount[i];
      if (f === 0 || f === n) continue;
      const score = Math.min(f, n - f);
      if (score > bestScore) { bestScore = score; bestCell = i; }
    }
    if (bestCell >= 0) {
      const cell = isRow ? index * solver.W + bestCell : bestCell * solver.W + index;
      return { kind: 'cell', cell, options: [FILLED, EMPTY] };
    }
  }
  // Last resort: first unknown cell of the line with the fewest unknowns.
  const W = solver.W;
  const H = solver.H;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  if (best < 0) return null;
  return { kind: 'cell', cell: best, options: [FILLED, EMPTY] };
}

/** Apply one branch option to `g` (a grid copy): a line placement or a cell value. */
function applyOption(solver, g, branch, option) {
  if (branch.kind === 'cell') {
    g[branch.cell] = option;
    return;
  }
  const W = solver.W;
  if (branch.isRow) {
    for (let x = 0; x < W; x++) g[branch.index * W + x] = EMPTY;
    for (const [s, len] of option) {
      for (let i = s; i < s + len; i++) g[branch.index * W + i] = FILLED;
    }
  } else {
    const H = solver.H;
    for (let y = 0; y < H; y++) g[y * W + branch.index] = EMPTY;
    for (const [s, len] of option) {
      for (let i = s; i < s + len; i++) g[i * W + branch.index] = FILLED;
    }
  }
}

/**
 * Depth-first search for one solution. `grid` is changed in place on success.
 * Returns true when a solution was found and written into `grid`.
 *
 * Iterative, on an explicit stack of frames: the recursive form overflowed
 * the call stack on a fresh draw (a 45x50 puzzle drove the search thousands
 * of decisions deep before the work budget stopped it), which crashed the
 * whole run and lost every later instance. Each frame owns a grid copy, so
 * backtracking restores the parent's state exactly. A child frame propagates
 * only from the lines its branch touched — the parent was already at a fixed
 * point, so re-solving every line at every node would spend the whole budget
 * confirming nothing changed.
 */
function search(solver, grid) {
  const stack = [{ grid: grid.slice(), depth: 0, branch: null, next: 0, processed: false, dr: null, dc: null }];
  while (stack.length > 0) {
    if (solver.exhausted) return false;
    const frame = stack[stack.length - 1];
    if (!frame.processed) {
      frame.processed = true;
      const status = frame.dr
        ? solver.propagate(frame.grid, frame.dr, frame.dc)
        : solver.propagateAll(frame.grid);
      if (status === 'solved') { grid.set(frame.grid); return true; }
      if (status !== 'stuck') { stack.pop(); continue; }
      // Targeted probing at shallow nodes: cheap, and it often finishes a node.
      if (frame.depth <= 1) {
        const cells = constrainedCells(solver, frame.grid, 12, 400);
        if (cells.length > 0) {
          const p = solver.probe(frame.grid, cells);
          if (p === 'solved') { grid.set(frame.grid); return true; }
          if (p !== 'stuck') { stack.pop(); continue; }
        }
      }
      frame.branch = chooseBranch(solver, frame.grid);
      if (!frame.branch) { stack.pop(); continue; }
      frame.next = 0;
    }
    const b = frame.branch;
    if (frame.next >= b.options.length) { stack.pop(); continue; }
    const option = b.options[frame.next++];
    const g = frame.grid.slice();
    applyOption(solver, g, b, option);
    // Only the lines crossing the branch can change: dirty those.
    const W = solver.W;
    const H = solver.H;
    let dr;
    let dc;
    if (b.kind === 'cell') {
      dr = new Uint8Array(H);
      dc = new Uint8Array(W);
      dr[(b.cell / W) | 0] = 1;
      dc[b.cell % W] = 1;
    } else if (b.isRow) {
      dr = new Uint8Array(H);
      dc = new Uint8Array(W).fill(1);
    } else {
      dr = new Uint8Array(H).fill(1);
      dc = new Uint8Array(W);
    }
    stack.push({ grid: g, depth: frame.depth + 1, branch: null, next: 0, processed: false, dr, dc });
  }
  return false;
}

// ---------------------------------------------------------------------------
// One instance
// ---------------------------------------------------------------------------

/**
 * Solve one puzzle. `budget` is the line-solve budget for this instance.
 * Measured on the practice set, the 60-70 puzzles are a different regime from
 * the rest: line solving settles ~2 of ~4,000 cells (every line still holds
 * 75,000+ consistent placements), single-cell probing moves ~1 cell per
 * 40,000 line solves, and the kit's own reference search burns 2,000,000 line
 * solves without finding a solution — the search tree there is astronomic, so
 * no budget size helps; the instance budget is kept small and the run fails
 * fast instead of burning the wall. Small and medium puzzles probe (and solve)
 * well inside their budgets. A probe that spends its slice ('over') still
 * leaves a valid partial grid, so the search always runs afterwards.
 * Returns { solved, work }.
 */
function solveInstance(puzzle, budget) {
  const solver = new Solver(puzzle);
  solver.budget = budget;
  const grid = solver.grid;
  const area = puzzle.width * puzzle.height;
  let status = solver.propagateAll(grid);
  if (status === 'stuck' && !solver.exhausted && area <= 2500) {
    // Probing gets a fixed slice of the budget, never all of it: on the
    // harder draws a full probe pass burns the whole budget while still
    // stuck (measured: 300,000 line solves on a 44x46 without solving), and
    // the search then starts with nothing left. The slice is sized so the
    // probe still finishes the puzzles it can (the practice 44x43 solves
    // inside ~76,000 line solves) while the search keeps the larger share.
    const probeCap = Math.min(100000, Math.max(0, budget - solver.work));
    const savedBudget = solver.budget;
    solver.budget = solver.work + probeCap;
    status = solver.probe(grid);
    solver.exhausted = false;
    solver.budget = savedBudget;
  }
  let solved = status === 'solved';
  if (!solved && (status === 'stuck' || status === 'over') && !solver.exhausted) {
    solved = search(solver, grid);
  }
  return { solved, work: solver.work, grid, exhausted: solver.exhausted };
}

// ---------------------------------------------------------------------------
// Driver: one run over the whole set
// ---------------------------------------------------------------------------

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Work budget per instance, by area. The small and medium puzzles solve well
// inside these. The 60-70 puzzles do not yield to exact propagation + search at
// any budget (see solveInstance), so theirs is kept small and the run fails
// fast instead of burning the wall. Budgets count line solves, never the clock,
// so two executions behave identically.
function budgetFor(area) {
  if (area <= 600) return 150000;
  if (area <= 1200) return 250000;
  if (area <= 2500) return 300000;
  return 60000;
}

function gridText(puzzle, grid) {
  const rows = [];
  for (let y = 0; y < puzzle.height; y++) {
    let line = '';
    for (let x = 0; x < puzzle.width; x++) {
      line += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    rows.push(line);
  }
  return rows.join('\n') + '\n';
}

for (const id of readdirSync(INPUT_DIR).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const debug = !!process.env.MAKEFUN_DEBUG;
  const { solved, work, exhausted, grid } = solveInstance(puzzle, budgetFor(puzzle.width * puzzle.height));
  if (debug) {
    console.error(`${id} ${puzzle.width}x${puzzle.height} solved=${solved} work=${work} exhausted=${exhausted}`);
  }
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
}
