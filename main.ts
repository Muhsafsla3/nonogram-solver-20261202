// Nonogram solver — line solving (DP) + probing + depth-first search.
// Pure, deterministic: no clock, no randomness, no network, stdlib only.
// Budget is counted in line solves, never in wall time, so two runs agree.
//
// Usage (local): MAKEFUN_INPUT_DIR=<dir> MAKEFUN_OUTPUT_DIR=<dir> node main.ts
// Grader: node /bot/main.ts reads /input/<id>/puzzle.txt, writes /output/<id>/solution.txt.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budget per puzzle, counted in line solves. A line solve on a <=70 cell
// line costs a few thousand elementary ops; ~70k line solves is ~3 s on this
// machine, so even if several puzzles fail, the whole set stays well inside
// the 60 s wall (target <= ~20 s). Puzzles that can be solved need far less.
const WORK_PER_PUZZLE = 120000;
// A single probing trial may spend at most this many line solves; a trial
// that hits it is inconclusive (its partial grid is not used).
const TRIAL_CAP = 400;
// Max probing passes per probe() call; a pass that forces nothing ends it.
const PROBE_MAX_PASSES = 8;
// A line is branched on only when it has at most this many placements
// consistent with its known cells; more than that, another line is tried.
const BRANCH_CAP = 64;
// How many of the most-constrained lines to try enumerating placements for.
const BRANCH_TRY_LINES = 8;

type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };
type Status = 'solved' | 'stuck' | 'contradiction' | 'over';

function parsePuzzle(text: string): Puzzle {
  const lines = text.replace(/\r/g, '').split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string | undefined): number[] => {
    const t = (l ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  const cols: number[][] = [];
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

// ---------------------------------------------------------------------------
// One line solved exactly by forward/backward DP over block placements.
// `line`: cells (UNKNOWN/FILLED/EMPTY). `out` receives the forced cells.
// Returns false when no placement of the blocks fits the known cells.
class LineSolver {
  private preF: Int32Array;
  private preE: Int32Array;
  private fwd: Uint8Array;
  private bwd: Uint8Array;
  private canE: Uint8Array;
  private mark: Int32Array;

  constructor(maxLen: number, maxBlocks: number) {
    this.preF = new Int32Array(maxLen + 1);
    this.preE = new Int32Array(maxLen + 1);
    this.fwd = new Uint8Array((maxBlocks + 1) * (maxLen + 1));
    this.bwd = new Uint8Array((maxBlocks + 1) * (maxLen + 1));
    this.canE = new Uint8Array(maxLen);
    this.mark = new Int32Array(maxLen + 1);
  }

  solve(line: Int8Array, clue: number[], out: Int8Array): boolean {
    const L = line.length;
    const k = clue.length;
    const preF = this.preF;
    const preE = this.preE;
    // fwd[*][0] (j>=1) and bwd[*][L] (j<k) are never written below but are
    // read, so the tables start zeroed; stale values from a previous line
    // of a different length would otherwise leak in. Only the region this
    // call indexes (rows 0..k, stride L+1) needs clearing.
    const W = L + 1;
    this.fwd.fill(0, 0, (k + 1) * W);
    this.bwd.fill(0, 0, (k + 1) * W);
    for (let i = 0; i < L; i++) {
      preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
      preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
    }
    const hasE = (a: number, b: number): boolean => preE[b] - preE[a] > 0;
    const fwd = this.fwd;
    const bwd = this.bwd;
    // fwd[j][i]: first j blocks fit inside cells [0, i).
    for (let i = 0; i <= L; i++) fwd[i] = preF[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W;
      const prev = (j - 1) * W;
      for (let i = 1; i <= L; i++) {
        let ok = 0;
        if (fwd[base + i - 1] === 1 && line[i - 1] !== FILLED) ok = 1;
        const s = i - len;
        if (ok === 0 && s >= 0 && !hasE(s, i)) {
          if (j === 1) ok = fwd[s] === 1 ? 1 : 0;
          else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1) ok = 1;
        }
        fwd[base + i] = ok;
      }
    }
    if (fwd[k * W + L] !== 1) return false;
    // bwd[j][i]: blocks j..k-1 fit inside cells [i, L).
    for (let i = 0; i <= L; i++) bwd[k * W + i] = preF[L] - preF[i] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W;
      const nxt = (j + 1) * W;
      for (let i = L - 1; i >= 0; i--) {
        let ok = 0;
        if (line[i] !== FILLED && bwd[base + i + 1] === 1) ok = 1;
        const e = i + len;
        if (ok === 0 && e <= L && !hasE(i, e)) {
          if (j === k - 1) ok = bwd[k * W + e] === 1 ? 1 : 0;
          else if (e < L && line[e] !== FILLED && bwd[nxt + e + 1] === 1) ok = 1;
        }
        bwd[base + i] = ok;
      }
    }
    // A cell may stay empty when some split of the blocks leaves it out.
    const canE = this.canE;
    for (let c = 0; c < L; c++) {
      canE[c] = 0;
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W + c] === 1 && bwd[j * W + c + 1] === 1) {
          canE[c] = 1;
          break;
        }
      }
    }
    // A cell may be filled when some block placement covers it.
    const mark = this.mark;
    for (let i = 0; i <= L; i++) mark[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= L; s++) {
        if (hasE(s, s + len)) continue;
        const left =
          j === 0
            ? fwd[s] === 1
            : s >= 1 && line[s - 1] !== FILLED && fwd[j * W + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right =
          j === k - 1
            ? bwd[k * W + e] === 1
            : e < L && line[e] !== FILLED && bwd[(j + 1) * W + e + 1] === 1;
        if (!right) continue;
        mark[s]++;
        mark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += mark[c];
      const f = run > 0;
      const e = canE[c] === 1;
      if (line[c] === FILLED) {
        if (!f) return false;
        out[c] = FILLED;
      } else if (line[c] === EMPTY) {
        if (!e) return false;
        out[c] = EMPTY;
      } else {
        if (!f && !e) return false;
        out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
      }
    }
    return true;
  }
}

// ---------------------------------------------------------------------------
// Whole-grid solver: propagation, probing, DFS. One instance per puzzle;
// `work` counts line solves and is capped by WORK_PER_PUZZLE.
class Solver {
  private p: Puzzle;
  private W: number;
  private H: number;
  private ls: LineSolver;
  private rowBuf: Int8Array;
  private rowOut: Int8Array;
  private colBuf: Int8Array;
  private colOut: Int8Array;
  // Reused scratch for probing trials (avoids an allocation per trial).
  private trialDr: Uint8Array;
  private trialDc: Uint8Array;
  private work = 0;
  private over = false;
  // Current work cap for lineOK: the puzzle budget normally, a trial cap
  // inside a probing trial. Trials save/restore this (and `over`).
  private cap = WORK_PER_PUZZLE;

  constructor(p: Puzzle) {
    this.p = p;
    this.W = p.width;
    this.H = p.height;
    let maxBlocks = 0;
    for (const c of p.rows) maxBlocks = Math.max(maxBlocks, c.length);
    for (const c of p.cols) maxBlocks = Math.max(maxBlocks, c.length);
    this.ls = new LineSolver(Math.max(p.width, p.height), maxBlocks);
    this.rowBuf = new Int8Array(p.width);
    this.rowOut = new Int8Array(p.width);
    this.colBuf = new Int8Array(p.height);
    this.colOut = new Int8Array(p.height);
    this.trialDr = new Uint8Array(p.height);
    this.trialDc = new Uint8Array(p.width);
  }

  private lineOK(line: Int8Array, clue: number[], out: Int8Array): boolean {
    if (this.over) return false;
    this.work++;
    if (this.work > this.cap) {
      this.over = true;
      return false;
    }
    return this.ls.solve(line, clue, out);
  }

  // Propagate to a fixed point, starting from the dirty lines given.
  // Mutates grid. 'solved' only when no UNKNOWN cell remains and every line fits.
  propagate(grid: Int8Array, rowDirty: Uint8Array, colDirty: Uint8Array): Status {
    const { width: W, height: H, rows, cols } = this.p;
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (rowDirty[y] !== 1) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          this.rowBuf[x] = grid[y * W + x]!;
          if (this.rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (!this.lineOK(this.rowBuf, rows[y]!, this.rowOut)) {
          return this.over ? 'over' : 'contradiction';
        }
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[y * W + x] = this.rowOut[x]!;
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (colDirty[x] !== 1) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          this.colBuf[y] = grid[y * W + x]!;
          if (this.colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (!this.lineOK(this.colBuf, cols[x]!, this.colOut)) {
          return this.over ? 'over' : 'contradiction';
        }
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y]!;
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    const v = this.verifyFull(grid);
    if (v === 'over') return 'over';
    return v ? 'solved' : 'contradiction';
  }

  // Every line re-solved once on a full grid: a line that became complete via
  // the crossing lines was never checked as a whole during propagation.
  // Returns true/false, or 'over' when the work budget ran out mid-check.
  private verifyFull(grid: Int8Array): boolean | 'over' {
    const { width: W, height: H, rows, cols } = this.p;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) this.rowBuf[x] = grid[y * W + x]!;
      if (!this.lineOK(this.rowBuf, rows[y]!, this.rowOut)) return this.over ? 'over' : false;
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) this.colBuf[y] = grid[y * W + x]!;
      if (!this.lineOK(this.colBuf, cols[x]!, this.colOut)) return this.over ? 'over' : false;
    }
    return true;
  }

  private allDirty(): [Uint8Array, Uint8Array] {
    return [new Uint8Array(this.H).fill(1), new Uint8Array(this.W).fill(1)];
  }

  // One probing trial: set `cell` to `value` on a copy of `grid` and
  // propagate with a small work cap. 'over' means the trial hit its cap and
  // is inconclusive; the other statuses are conclusive. Propagation only
  // ever sets forced cells, so a cell set to the same value in both trials
  // of one cell is forced in the current grid.
  private trial(grid: Int8Array, cell: number, value: number): { status: Status; grid: Int8Array } {
    const g = grid.slice();
    g[cell] = value;
    const { width: W } = this.p;
    const dr = this.trialDr;
    const dc = this.trialDc;
    dr.fill(0);
    dc.fill(0);
    dr[((cell / W) | 0)] = 1;
    dc[cell % W] = 1;
    const savedCap = this.cap;
    const savedOver = this.over;
    this.cap = Math.min(this.work + TRIAL_CAP, WORK_PER_PUZZLE);
    this.over = false;
    const st = this.propagate(g, dr, dc);
    this.cap = savedCap;
    this.over = savedOver;
    return { status: st, grid: g };
  }

  // Probing on a grid already propagated to a fixed point ('stuck').
  // For each unknown cell, in row-major order, both values are tried: a
  // value that contradicts is ruled out (the other trial's forced cells are
  // kept); when both trials only stall, the cells they agree on are set.
  // Passes repeat until one forces nothing. A pass that forces almost
  // nothing, or grinds while the grid stays >90% unknown, ends probing
  // early, so the budget is not spent on trials that move nothing. Returns
  // 'solved' / 'contradiction' / 'stuck' / 'over' (global budget exhausted).
  probe(grid: Int8Array): Status {
    const countUnknown = (): number => {
      let n = 0;
      for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
      return n;
    };
    for (let pass = 0; pass < PROBE_MAX_PASSES; pass++) {
      const before = countUnknown();
      let moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.work >= WORK_PER_PUZZLE) return 'over';
        const a = this.trial(grid, cell, FILLED);
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        const b = this.trial(grid, cell, EMPTY);
        if (b.status === 'solved') {
          grid.set(b.grid);
          return 'solved';
        }
        if (this.work >= WORK_PER_PUZZLE) return 'over';
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        if (a.status === 'contradiction') {
          // FILLED is impossible: keep the EMPTY trial's forced cells.
          if (b.status === 'stuck') grid.set(b.grid);
          else grid[cell] = EMPTY;
          const [dr, dc] = this.allDirty();
          const st = this.propagate(grid, dr, dc);
          if (st !== 'stuck') return st;
          moved = true;
          continue;
        }
        if (b.status === 'contradiction') {
          if (a.status === 'stuck') grid.set(a.grid);
          else grid[cell] = FILLED;
          const [dr, dc] = this.allDirty();
          const st = this.propagate(grid, dr, dc);
          if (st !== 'stuck') return st;
          moved = true;
          continue;
        }
        if (a.status === 'stuck' && b.status === 'stuck') {
          let forcedAny = false;
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i];
              forcedAny = true;
            }
          }
          if (forcedAny) {
            moved = true;
            const [dr, dc] = this.allDirty();
            const st = this.propagate(grid, dr, dc);
            if (st !== 'stuck') return st;
          }
        }
      }
      if (!moved) return 'stuck';
      // A pass is unproductive when it forces almost nothing, or when it
      // grinds (<200 cells) while the grid is still >90% unknown (the big
      // tier: each pass forces a handful of ~4000 cells and never cascades).
      // Solvable puzzles cascade: the first pass alone forces hundreds.
      const forced = before - countUnknown();
      const unk = countUnknown();
      if (process.env.MAKEFUN_DEBUG) {
        console.error(`  probe pass ${pass}: forced=${forced} unknowns=${unk}/${grid.length} work=${this.work}`);
      }
      if (forced < 32) return 'stuck';
    }
    return 'stuck';
  }

  // The line's placements consistent with its known cells, up to `cap`
  // of them (counting one past the cap to tell "more than cap"). Placements
  // come out in lexicographic order of block starts, so search is
  // deterministic. Each placement is the full line: FILLED on blocks, EMPTY
  // elsewhere.
  private placements(line: Int8Array, clue: number[], cap: number): { count: number; list: Int8Array[] } {
    const L = line.length;
    const k = clue.length;
    // All EMPTY first; blocks are set FILLED as they are placed, so a
    // recorded placement is the full line (FILLED on blocks, EMPTY elsewhere).
    const pat = new Int8Array(L).fill(EMPTY);
    const list: Int8Array[] = [];
    let count = 0;
    // minSpace[j]: cells blocks j..k-1 need at minimum (blocks + separators).
    const minSpace = new Int32Array(k + 1);
    for (let j = k - 1; j >= 0; j--) minSpace[j] = minSpace[j + 1] + clue[j]! + (j + 1 < k ? 1 : 0);
    const place = (j: number, pos: number): void => {
      if (count > cap) return;
      if (j === k) {
        // No blocks left: the tail (from the last block's end) must hold no
        // FILLED cell.
        const t0 = k > 0 ? pos - 1 : 0;
        for (let i = t0; i < L; i++) if (line[i] === FILLED) return;
        count++;
        if (count <= cap) list.push(pat.slice());
        return;
      }
      const len = clue[j]!;
      const last = L - minSpace[j + 1] - len;
      for (let s = pos; s <= last; s++) {
        if (count > cap) return;
        // The gap [pos, s) stays empty, so it must hold no FILLED cell; a
        // FILLED cell there rules out every later start as well.
        let bad = false;
        for (let i = pos; i < s; i++) {
          if (line[i] === FILLED) {
            bad = true;
            break;
          }
        }
        if (bad) break;
        // Block cells must not be known EMPTY.
        for (let i = s; i < s + len; i++) {
          if (line[i] === EMPTY) {
            bad = true;
            break;
          }
        }
        if (bad) continue;
        // The separator after this block (when another follows) must not be FILLED.
        if (j + 1 < k && line[s + len] === FILLED) continue;
        for (let i = s; i < s + len; i++) pat[i] = FILLED;
        place(j + 1, s + len + 1);
        for (let i = s; i < s + len; i++) pat[i] = EMPTY;
      }
    };
    place(0, 0);
    return { count, list };
  }

  // The line to branch on: among the most-constrained lines (fewest unknown
  // cells), the one with the fewest consistent placements, when that number
  // is above 1 and within BRANCH_CAP. Null when no line qualifies, and the
  // caller falls back to branching on a single cell.
  private branchLine(grid: Int8Array): { isRow: boolean; index: number; list: Int8Array[] } | null {
    const { width: W, height: H, rows, cols } = this.p;
    const cands: { unknown: number; isRow: boolean; index: number }[] = [];
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0) cands.push({ unknown: n, isRow: true, index: y });
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0) cands.push({ unknown: n, isRow: false, index: x });
    }
    // Rows before columns on ties, then the lower index: fully deterministic.
    cands.sort((a, b) => a.unknown - b.unknown || (a.isRow === b.isRow ? 0 : a.isRow ? -1 : 1) || a.index - b.index);
    let best: { isRow: boolean; index: number; list: Int8Array[] } | null = null;
    let bestCount = Infinity;
    const lineBuf = new Int8Array(Math.max(W, H));
    for (let t = 0; t < Math.min(BRANCH_TRY_LINES, cands.length); t++) {
      const c = cands[t]!;
      let L: number;
      let clue: number[];
      if (c.isRow) {
        L = W;
        clue = rows[c.index]!;
        for (let x = 0; x < W; x++) lineBuf[x] = grid[c.index * W + x]!;
      } else {
        L = H;
        clue = cols[c.index]!;
        for (let y = 0; y < H; y++) lineBuf[y] = grid[y * W + c.index]!;
      }
      const sub = lineBuf.subarray(0, L);
      const r = this.placements(sub, clue, BRANCH_CAP);
      if (r.count > 1 && r.count <= BRANCH_CAP && r.count < bestCount) {
        bestCount = r.count;
        best = { isRow: c.isRow, index: c.index, list: r.list };
        if (bestCount === 2) break;
      }
    }
    return best;
  }

  // Branch cell: the first unknown cell of the row/column with the fewest
  // unknown cells (rows scanned first, ties keep the earliest).
  private branchCell(grid: Int8Array): number {
    const { width: W, height: H } = this.p;
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    return best;
  }

  // Depth-first search. `grid` carries the branch's row/col as dirty.
  // Probing runs only at the root (solve()): deeper nodes use plain
  // propagation + branching, because a probe pass that forces nothing costs
  // ~40k line solves on the big tier and the budget is better spent on the
  // search itself.
  private dfs(grid: Int8Array, dr: Uint8Array, dc: Uint8Array): boolean {
    const st = this.propagate(grid, dr, dc);
    if (st === 'solved') return true;
    if (st !== 'stuck' || this.over) return false;
    const br = this.branchLine(grid);
    if (br !== null) {
      for (const pat of br.list) {
        const g = grid.slice();
        if (br.isRow) {
          for (let x = 0; x < this.W; x++) g[br.index * this.W + x] = pat[x]!;
        } else {
          for (let y = 0; y < this.H; y++) g[y * this.W + br.index] = pat[y]!;
        }
        // The placed line is fully known now; its crossing lines are dirty.
        const dr2 = new Uint8Array(this.H);
        const dc2 = new Uint8Array(this.W);
        if (br.isRow) dc2.fill(1);
        else dr2.fill(1);
        if (this.dfs(g, dr2, dc2)) {
          grid.set(g);
          return true;
        }
        if (this.over) return false;
      }
      return false;
    }
    // No line branches within the cap: branch on a single cell instead.
    const cell = this.branchCell(grid);
    if (cell < 0) return false;
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      const dr2 = new Uint8Array(this.H);
      const dc2 = new Uint8Array(this.W);
      dr2[((cell / this.W) | 0)] = 1;
      dc2[cell % this.W] = 1;
      if (this.dfs(g, dr2, dc2)) {
        grid.set(g);
        return true;
      }
      if (this.over) return false;
    }
    return false;
  }

  // Solve one puzzle. Always returns the best grid reached (fully solved when
  // `solved` is true); on budget exhaustion the grid still holds every cell
  // propagation forced, and the caller writes it with unknowns left empty.
  solve(): { grid: Int8Array; solved: boolean } {
    const grid = new Int8Array(this.W * this.H);
    const [dr, dc] = this.allDirty();
    let st = this.propagate(grid, dr, dc);
    if (st === 'solved') return { grid, solved: true };
    if (st === 'contradiction' || st === 'over') return { grid, solved: false };
    st = this.probe(grid);
    if (st === 'solved') return { grid, solved: true };
    if (st === 'contradiction' || st === 'over') return { grid, solved: false };
    // Depth-first search only when probing left the grid mostly determined:
    // a grid still >50% unknown after probing is blind guessing (the big
    // tier leaves ~99% unknown) and the search would burn the budget for
    // nothing. Solvable puzzles leave only a few % unknown after probing.
    let unknown = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknown++;
    if (unknown * 2 > grid.length) return { grid, solved: false };
    if (!this.over) {
      const [dr2, dc2] = this.allDirty();
      if (this.dfs(grid, dr2, dc2)) return { grid, solved: true };
    }
    return { grid, solved: false };
  }

  get workUsed(): number {
    return this.work;
  }
}

// ---------------------------------------------------------------------------
function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir).sort();
  for (const id of ids) {
    let puzzle: Puzzle;
    try {
      puzzle = parsePuzzle(readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8'));
    } catch {
      continue;
    }
    // Deterministic fallback: the best grid reached, with any cell still
    // unknown written empty. A solved grid is written when the budget
    // allows; either way the file below is always in the checker's format.
    let grid: Int8Array = new Int8Array(puzzle.width * puzzle.height);
    try {
      const t0 = Date.now();
      const solver = new Solver(puzzle);
      const r = solver.solve();
      grid = r.grid;
      if (process.env.MAKEFUN_DEBUG) {
        console.error(`${id}: solved=${r.solved} work=${solver.workUsed} time=${Date.now() - t0}ms`);
      }
    } catch {
      grid = new Int8Array(puzzle.width * puzzle.height);
    }
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), gridText(puzzle, grid));
  }
}

main();
