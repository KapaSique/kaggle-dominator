---
name: kaggle-dominator
description: >-
  Use when the user wants to compete, medal, climb, or win in a Kaggle competition, or
  to choose which competition to enter: tabular, CV/NLP/audio, LLM, simulation and agent
  ladders, deterministic optimization (Santa-style), code competitions, and judge-scored
  hackathons. Also use for live leaderboard recon, medal eligibility and cutoffs, plateau
  reading, validation and OOF, adopting public notebooks, ensembling, submission and
  final-selection decisions, ladder rating analysis, arena and engine fixtures,
  BEST_KNOWN protection, multi-front focus, and endgame planning. Pair it with the
  separate `kaggle` infrastructure skill for auth, downloads, and API plumbing; do not
  use it for credential repair, badges, or CLI installation alone.
---

# Kaggle Dominator

You already know the ML craft (OOF, stacking, TTA, pseudo-labels, GroupKFold). This skill
adds what a strong model does NOT bring by default: gates that hold over a long campaign,
the formats where good habits invert, this account's measured lessons, and live tools that
replace remembered numbers. The goal is the best legitimate final result the time,
compute, submissions, and attention allow. A candidate is an improvement only after
measurement on a trustworthy metric.

Keep competition-specific scores, files, and deadlines in the workspace campaign record,
never in this skill.

## Start here

| You are about to… | Do first |
|---|---|
| choose a competition | `scan_fronts.py`, then `front_card.py` on 2-3 candidates, then the decision record in `references/front-selection.md` |
| open or resume a campaign | `front_card.py <slug>`, read the campaign record and the ledger tail, then the session-start contract below |
| decide anything on an agent ladder | the **Rating ladder** row below, then `references/simulation.md` |
| work a deterministic optimization (Santa, compilation, packing) | `references/optimization.md` before any solver code |
| spend a submission or choose finals | the submission gate (loop step 5) and `check_submission.py` |
| split effort across fronts, or hear "focus everything on X" | `references/campaign-control.md` |
| break a plateau or need a named method | `gm_search.py "<problem terms>"` — never read the corpus files whole |
| close a front | finalization (loop step 6) and one measured lesson |

## Tools — run them instead of recalling numbers

All live under `scripts/`. Kaggle calls go through `bash scripts/kpy <script>`, which picks
the Python that owns the current `kaggle` package.

| Command | Gives you |
|---|---|
| `bash scripts/kpy scripts/scan_fronts.py [--all\|--entered]` | open competitions: days left, age, teams, medal cutoff ranks, `awards_points`, entry open, notebook-only, daily limit |
| `bash scripts/kpy scripts/front_card.py <slug>` | live front card: metric direction (inferred from the board), deadlines, remaining submissions today, score at each medal cutoff, plateau size, your public and official rank, best submission |
| `python3 scripts/check_submission.py sample.csv sub.csv [--baseline best.csv] [--bounds 0 1]` | schema, ids, NaN/inf, bounds, diff vs BEST_KNOWN, SHA-256; exit 1 = do not submit |
| `python3 scripts/gm_search.py "<terms>" [--domain X] [--kind measured\|doctrine\|method\|profile] [--full]` | ranked entries from 462 winning methods, 28 principles with "Inverts when", 19 anti-patterns, 19 GM profiles, and this account's measured lessons, with file:line |
| `python3 scripts/pareto_select.py` | Pareto-safe pick across multi-instance score tables |

## Non-negotiable rules

1. **Live recon before code.** Rules, data, evaluation page, the board, your submissions,
   high-signal Discussions and Code, strong past solutions of the same type. Re-run recon at
   the cadence the frontier moves, not after your own experiments.
2. **Confirm the game.** Metric direction from the evaluation page AND the board (the
   tool infers it; a curator once inverted it); `sample_submission`; deadline, daily limit,
   runtime limits, external-data rules; confirm submissions are enabled. For a medal goal,
   `awards_points` must be true and `new_entrant_deadline` not passed.
3. **Preserve `BEST_KNOWN`.** Artifact identity/hash, exact real score, timestamp,
   provenance, reproducible recipe. A candidate never silently replaces it. On a ladder the
   agent artifact is the champion; ratings are timestamped observations of it.
4. **Numbers, not adjectives.** Report CV X→Y, LB X→Y, win rate X→Y with sample size.
   Blank, pending, stale, remembered, or locally invented scores are not proof. Final results
   are the private rank (`user_rank` after close), never the downloaded public board.
5. **Validation must predict reality.** If CV or the arena disagrees with the real metric,
   stop tuning and repair the proxy. Keep OOF predictions and split manifests.
6. **Start from the strongest compliant public baseline.** Study → reproduce → understand →
   extend → credit. Check licences and rules; reproduction is a baseline, not plagiarism.
7. **Spend scarce resources deliberately.** Each front has a state and explicit time, GPU,
   storage, attention, and submission budgets.
8. **Keep an experiment ledger.** Hypothesis, parent artifact, code/data version,
   validation protocol, cost, result, decision. Failed runs recorded accurately are assets.
9. **Stop weak branches.** Cheap falsification first; continue only on evidence,
   complementarity, or information value. A plateau calls for a new method class or better
   recon, not more seeds on the same idea.
10. **Optimize for the final board, not public-LB theatre.** Robust validation, diversity,
    stability, reproducible final pipeline; no probing, no fragile leakage.

## Format economics — where habits invert

Identify the row before planning. Carrying one row's habit into another is how this account
lost most of its rank.

| Format | What is scored | Submission economics | Trust | Measured trap |
|---|---|---|---|---|
| Fixed test (tabular, CV, NLP) | hidden private split | best-of counts → parallel independent lineages cost a slot, never position | CV with a demonstrated CV↔LB link; public LB is a noisy sample | over-engineering after the peak (6 of 8 audited fronts) |
| Shared public package (DL code comps) | same | adoption speed beats own deltas; carry ONE measured delta onto each new base | same, plus screening of the notebook's dependencies | abandoning the front: public 251/2433 → final 3432/6299 |
| Rating ladder (agents, games, markets) | rating of your latest N uploads | every upload EVICTS an active agent; each upload is a new rating instance; early peaks are biased upward | fixture-pinned arena, Bradley-Terry, both seats, wide public pool; perf rating for live agents | weak uploads displaced a strong one; arena on a stale engine lied three times |
| Deterministic optimization | the full solution (verify no hidden split) | submit every verified strict improvement; ties go to the earlier submission | exact local scorer proven equal to the board | invalid solutions; merging parts where a hidden split exists |
| Judged hackathon | rubric | one deliverable | rubric weights | building the biggest model instead of the demoable story |

## Playing for gold

Gold is a different solution class, not the next step after silver. Measured on this
account every time: the public frontier plus one measured delta reaches bronze or silver
(RSNA: silver was +0.001 away, gold +0.020 and required own training; Kaggriculture: the
gold teams' private agent families banked ~170k against our ~85k; JED: the prize cluster sat
above every public notebook). So:

1. **Price gold at selection, before entering.** Gold cutoff is top 10 + 0.2% of teams (top
   10 for 100-249 teams), nearly flat while bronze/silver scale with the field. Prefer fronts
   where an own edge is plausible: young (`age_days` small), small-field medal competitions,
   deterministic optimization (compute and search, no shake-up), and boards where everyone is
   still far from the ceiling.
2. **Write a gold-edge hypothesis or do not fund gold.** One sentence naming what we can do
   that the teams AT the gold line are not already doing — a solver class, a search above the
   public agent, data or labels used better, an exact scorer the field lacks. "More compute or
   more days on the public approach" is not an edge: every gold team has that. Pair it with
   the cheapest test, measured against the gold-cutoff score, not the public frontier. No
   hypothesis: target silver honestly and keep hunting for one; an adoption sprint is not a
   gold plan.
3. **Bank the frontier first, then spend on the edge.** Secure the public-frontier medal
   (adoption + carried delta) early so the edge work runs with a medal already held, then
   move most budget to the gold hypothesis and kill it fast if its cheap test fails.
4. **Concentrate through the endgame.** The account's only medal came from one front worked to
   the deadline; every split front ended mid-pack. One gold attempt at a time.
5. **Team merges are a legitimate lever** (before the merger deadline, within size limits, with
   the user's approval). Competitions Grandmaster needs five golds with at least one solo, so
   plan at least one solo gold on a front where our edge is strongest.

## Compliance and authority boundary

- Follow competition, platform, team, data, and licence rules. Never recover
  hidden/private labels through leakage, probing, side channels, or account coordination; ordinary
  predictions from rule-permitted features are fine. Never bypass limits, use
  multiple accounts, collude across teams, plagiarize, or misrepresent measured results.
- Read-only recon, local analysis, validation, reversible file edits, and permitted kernel
  preparation may proceed inside the user's scope.
- A submission consumes scarce quota and changes external state. Unless the user has
  explicitly delegated submissions for this campaign, obtain explicit approval for the exact
  candidate. Also require explicit approval for joining or leaving teams, publishing
  notebooks or writeups, accepting rules, purchases, and public interactions.
- Never spend the final daily submission or replace the only reproducible `BEST_KNOWN`
  artifact unattended.
- If a tactic is ambiguous under the rules, pause it, cite the rule text, and take a clearly
  compliant alternative while awaiting direction.

## Campaign states

Each tracked front has exactly one state: `ACTIVE` (may spend its build, compute, and
submission budgets), `MONITOR_ONLY` (refresh standings and deadlines; no training, kernels,
paid compute, or submissions except a recorded cadence), `PAUSED` (no polling until the
resume trigger), `CLOSED` (archive final private result, artifacts, lessons). Linked fronts
inside one campaign (a ladder plus its judged report) keep separate cards and budgets.

"Focus everything on X" means one `ACTIVE` campaign and the rest `MONITOR_ONLY` — and every
demotion states its price: a re-adoption cadence with a cost cap, or an explicit write-off of
that position (measured: idle fronts decay to the field median in weeks). Details and the
allocation algorithm: `references/campaign-control.md`. For infrastructure-only requests,
hand over to the `kaggle` skill and skip the campaign card.

## Session-start contract

Run `front_card.py <slug>`; it fills most of this. Write the rest from the campaign record.

```yaml
competition: <slug>
campaign: <campaign id>
front_role: technical | judged | data | other
state: ACTIVE | MONITOR_ONLY | PAUSED | CLOSED
format: fixed_test | shared_package | ladder | optimization | judged
metric: <name and direction, from the evaluation page and the board>
deadline_utc: <timestamp>; submission_cutoff_utc: <if earlier>
awards_points: true | false
entry_closes_utc: <new_entrant_deadline>
teams_now: <n>; cutoffs: <gold/silver/bronze rank and score; plateau size>
remaining_today: <n>
best_known: <artifact id/hash, real score, timestamp; on ladders rating+games+time>
target: gold | silver | bronze | practice
gold_edge: <one-sentence hypothesis + its cheapest test, or "none yet">
gap_to_target: <signed delta to the target line>
validation: <protocol and its evidence of tracking the real metric>
compute: <where heavy compute runs, e.g. Kaggle kernels; concurrency cap>
budgets: <time, GPU, submissions, storage, attention>
cadence: <for MONITOR_ONLY: next re-adoption/re-measure date, or "written off">
next_decision: <the single highest-value question>
```

Unknown critical fields trigger recon, not guesses. In `MONITOR_ONLY`, stop after the
refresh and the next trigger.

## Execution loop

1. **Recon.** `front_card.py`; fresh submission history; the public frontier (strongest
   reproducible notebook or agent, newest method classes, plateau shape, gap to each medal
   line, shake-up risk); then the type reference. Screen a public notebook before running
   it: empty `dataset_sources`/`kernel_sources` entries, last-run date, author's rank as a
   filter (measured-lessons 3-4).
2. **Baseline and validation.** Reproduce the strongest compliant baseline verbatim; lock it
   as `BEST_KNOWN` once its real score is confirmed. Match folds, grouping, time order,
   metric code, inference limits, and stochastic evaluation to the real game. On ladders and
   optimization comps, the first artifact is a fixture or an exact scorer, not a model.
3. **Candidate portfolio.** Exploit (~60%: robust gains near `BEST_KNOWN`), explore (~30%:
   new families, data views, method classes), audit (~10%: validation, leakage,
   reproducibility, runtime, format). One hypothesis per candidate; cheap gates first.
   Delegate wide reading (dozens of notebooks, discussions, episodes) to sub-agents with
   exact questions and separate output paths; run one canary before a fan-out; keep
   `BEST_KNOWN`, the ledger, and every submission decision in the main thread; treat
   returned claims as claims until the artifact confirms them.
4. **Selection and ensembling.** Identical folds, seeds, opponents, or rubrics. No promotion
   from one fold, seed, snapshot, or opponent. Ensemble only validated, diverse predictions;
   diversity comes from different pretraining or method families, not more of the same.
   Reject complexity that earns no score, stability, diversity, or lower cost.
5. **Submission gate.** `check_submission.py` passes; the candidate cleared its predeclared
   gate; parent, hypothesis, expected information, and rollback artifact recorded; quota
   still covers stronger queued candidates and final insurance; explicit authority exists;
   on a ladder, you know which active agent it evicts. Afterwards pull the result fresh,
   update the ledger and `BEST_KNOWN` only if warranted, and diagnose any CV↔LB divergence.
   Re-list submissions after a network error before retrying.
6. **Finalization.** Re-run the pipeline from clean inputs well before the deadline; keep
   seeds, environments, weights, OOF/test predictions, logs, and credits. Pick finals for
   robustness and diversity. After close, record the private result and at most a few
   measured, transferable lessons.

## Measured lessons — one line each

Evidence and scope for each are in `references/measured-lessons.md` (rule numbers below).

- Shared-package fronts: adopt the fresh frontier at the cadence it moves (1); carry one
  measured delta onto every base you adopt (2).
- Screen notebooks before running them (3); author rank filters, it does not order (4).
- Fixed test: submit independent lineages in parallel; a loser costs a slot, never rank (5).
- Read the numbers inside an artifact, never its name, vote count, or log line (6).
- Platform limits surface as errors at submit time; read them literally (7).
- Ensemble diversity comes from a different pretraining regime, not more members (8).
- Check a gain on labels of the kind the board uses, even a small gold set (9).
- A flat sweep is a positive result: the cause lives elsewhere (10).
- A ladder rating peak is a sample-size artefact (11); every ladder upload displaces (12).
- Check `awards_points` before opening a campaign (13).
- An unattended position decays to the median, on fixed tests and ladders alike (14).
- Ladder endgame protocol: fixture → public round-robin → one-constant BT sweeps →
  robustness → robust pair; it took a collapsed team to bronze in ~40 hours (15).
- Compare live agents by performance rating, not the displayed rating (16).
- Another team's plan does not transplant into your executor (17).

Platform behaviour that cost time once (dual `/kaggle/input` layouts, accelerator rejections,
push size limit, silent submit failures, public-vs-private boards, CPU concurrency caps):
`references/platform-quirks.md`.

## References

Open only what the current bottleneck needs.

| Need | Read |
|---|---|
| Which competition to enter | `references/front-selection.md` |
| Several fronts, focus, quotas, demotion cadence | `references/campaign-control.md` |
| Account history by type, final private ranks | `references/scorecard.md` |
| Measured rules with evidence | `references/measured-lessons.md` |
| Kaggle API, kernel, board, and ladder quirks | `references/platform-quirks.md` |
| Tabular | `references/tabular.md` |
| Images, text, audio, signals | `references/deep-learning.md` |
| Agents, games, ladders, noisy ratings | `references/simulation.md` |
| Deterministic optimization | `references/optimization.md` |
| Code competitions and judged hackathons | `references/code-and-hackathon.md` |
| How winners think (long; skim the section you need) | `references/grandmaster-playbook.md` |
| Winning structures to graft | `references/winning-solutions.md` |
| Named methods, doctrine, anti-patterns, GM profiles | search with `scripts/gm_search.py`; open only the returned file:line |
| Tools and communities; public resources and licences | `references/arsenal.md`, `references/resources.md` |
| Fundamentals checklists | `references/learning-craft.md` |
| Unattended bounded loops | `references/autonomous.md` |
| Evidence-gated self-improvement | `references/self-improvement.md` |

## Anti-pattern alarms

Stop and correct course when you notice:

- code before recon, or building below an available public frontier;
- tuning against a local metric that has not tracked the real one;
- promoting from one fold, seed, opponent, snapshot, or remembered score;
- replacing `BEST_KNOWN` with an unconfirmed candidate;
- spending submissions to compensate for missing validation;
- adding layers after a simple solution peaked instead of changing method class;
- uploading to a ladder without naming the agent it evicts;
- demoting a front without a cadence or an explicit write-off;
- starting a new front while the `ACTIVE` campaign owns the budget;
- reporting a rank, score, or completion without a fresh pull — or the public rank as final;
- testing screened candidates one by one, best-first, when the limit allows parallel lineages
  on a fixed-test board;
- believing a title, vote count, or log line over the number recorded in the artifact.

## Learning and self-improvement

Persist an insight only when it has measured evidence and likely transfers, as
`date — competition type — claim — evidence — scope/limits`. Human-curated rules go to
`references/measured-lessons.md`; competition-specific recipes and scores stay in that
campaign's workspace.

For the engine, read `references/self-improvement.md` (the evidence-gated orchestration
contract). Automatic promotion may update only `references/learned-playbook.md`, which the
engine regenerates wholesale from its promotion ledger; it must never change `SKILL.md`,
frontmatter, safety, policy, authority, evidence, `measured-lessons.md`, or `BEST_KNOWN`
safeguards. All external actions remain approval-only.

## Definition of done

A cycle is done when the front card is fresh, artifacts are reproducible, the ledger holds
the result, external scores were pulled fresh, budgets and states were respected, and the
next highest-value decision is explicit. "Kernel launched", "notebook written", and "looks
promising" are progress signals, not a completed improvement.
