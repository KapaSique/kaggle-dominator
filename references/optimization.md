# Optimization competitions — deterministic score, no hidden labels

Santa-style puzzles, routing/packing/scheduling, circuit or program compilation: you submit
a solution, a deterministic function scores it. Several habits that are correct on ML
leaderboards INVERT here. Read this before the first line of solver code.

## Contents
- [First: confirm the regime](#first-confirm-the-regime)
- [What inverts](#what-inverts)
- [The workflow](#the-workflow)
- [Where the method depth is](#where-the-method-depth-is)
- [Traps](#traps)

---

## First: confirm the regime

Answer from the evaluation page and rules, not from the competition's genre:

1. **Is the scored object the whole submission, or is there a hidden instance set / private
   split?** If the public score is computed on everything you submit, public LB = final LB
   and there is no shake-up. If any part is hidden, you are back in ML-leaderboard rules for
   that part.
2. **Is the official scorer published** (metric notebook or code)? If yes, port it and prove
   equality (below). If not, every local number is a hypothesis.
3. **Daily limit and team rules.** `front_card.py` shows the limit (Santa 2026: 100/day) and
   the merger deadline.

## What inverts

| ML-leaderboard habit | In a deterministic optimization competition |
|---|---|
| Public LB is noisy; trust CV | Public LB IS the metric. A strict improvement is real, full stop |
| Submissions are scarce experiments | With a large daily limit, submitting every strict improvement is a free checkpoint, and it wins tie-breaks (earlier submission ranks first on a plateau) |
| Never merge components across runs | Per-component best-of merging across runs is safe when the score decomposes and nothing is hidden |
| Shake-up risk shapes the final pick | No shake-up: the final pick is simply your best valid solution |

The per-component merge inversion is measured: on NeuroGolf (hidden private evaluation), a
cross-dump merge of 44 cheaper per-task graphs verified at 7150 locally but scored **7119.59
vs 7129.07** on the leaderboard — merging pieces across bases collapsed where an unseen
split existed. Confirm question 1 above before merging anything.

## The workflow

1. **Exact local scorer first.** Port the official metric. Score the best public solution
   locally and require equality with its leaderboard score to the last displayed digit. This
   is the optimization analogue of a behavioural fixture: until it passes, no local number
   counts.
2. **Adopt the public frontier, then submit it early.** A plateau of teams on one score is a
   shared public solution (`front_card.py` flags it: Santa 2026 bronze sat inside 152 teams
   tied at 125,251). Reproduce it, verify it with your scorer, and submit it. Then any
   strict improvement passes the whole plateau.
3. **Decompose the score.** List per-instance or per-component contributions of the current
   best. Estimate each part's headroom (lower bound, long solver run, or best known on that
   part). Rank parts by headroom per unit of compute. Gold-vs-silver is a sum over parts:
   check the total headroom can reach the gold cutoff before funding a gold campaign.
4. **Run the strongest mature solver before writing your own** (doctrine principle 2:
   LKH/Concorde/OR-tools/MIP), then spend custom code only on what it structurally cannot do
   (path-dependent constraints, problem-specific moves).
5. **Make compute parallel and resumable on Kaggle kernels.** Each CPU kernel starts from the
   current best (a small dataset version), works on a shard of parts with a time budget,
   writes improved parts plus a manifest with scores and hashes. A merge step keeps the
   per-part best, re-scores the whole solution with the exact scorer, and only then
   promotes it to `BEST_KNOWN`. Saturate the concurrent-CPU cap (5 observed).
6. **Submit every verified strict improvement** within the daily limit. Never submit an
   unverified or worse solution: the leaderboard keeps your best, but a worse file still
   costs a slot and teaches nothing.
7. **Watch the public frontier daily.** A new public notebook below the plateau moves the
   medal lines overnight. Re-run step 2 on it and carry your part-level improvements onto it
   if they are compatible.

## Where the method depth is

`gm-methods.md` has 35 mined optimization methods, most from past Santa winners. Search it,
do not read it:

```bash
python3 scripts/gm_search.py "lkh tsp" --domain optimization
python3 scripts/gm_search.py "merge tours" --domain optimization
python3 scripts/gm_search.py "simulated annealing incremental" --domain optimization
python3 scripts/gm_search.py "relaxed constraint repair" --kind doctrine
```

Proven structures in that section include: LKH/Concorde as the backbone and where it breaks
(path-dependent constraints), GA-EAX for very large instances, Iterative Partial
Transcription to merge independently optimized solutions (needs real structural overlap),
beam/greedy construction as the cheap default for sequential problems, and a relaxed-core
solve plus cheap repair pass when a hard constraint is "almost satisfied".

## Traps

- **An invalid solution scores as a failure, not as a worse score.** Validate every
  constraint with the official checker before submitting; keep the last valid best on disk.
- **Float/rounding mismatch between your scorer and Kaggle's** makes "improvements" that do
  not exist. The equality check in step 1 catches it; re-run it after any scorer change.
- **Over-engineering after the plateau** is the account's most frequent loss (6 of 8 audited
  fronts). When a solver run stops improving, change the method class or the part being
  worked on; do not add layers to the same search.
- **Team merges** combine best solutions legally only before the merger deadline and within
  the team-size limit. Read the rules; never share solutions across teams.
