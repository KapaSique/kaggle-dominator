# Kaggle platform quirks — measured, not documented

Facts about Kaggle's API, kernels, leaderboards and ladders that cost real time before they
were understood. None of them are in the official docs in this form. Each is a class of
failure that will recur in a new competition with different numbers. Re-verify values; trust
the class.

## Contents
- [CLI and API access](#cli-and-api-access)
- [Leaderboards and ranks](#leaderboards-and-ranks)
- [Submissions](#submissions)
- [Kernels (notebooks) and datasets](#kernels-notebooks-and-datasets)
- [Ladders and episodes](#ladders-and-episodes)

---

## CLI and API access

- **Use `scripts/kpy`.** A stray system `python3` can carry an older `kaggle` package that
  lacks newer calls (`competition_get_submission_limits` arrived after 2.2.0). `kpy` prefers
  the interpreter behind the `kaggle` CLI, which is the one you upgrade.
- **`uv tool install kaggle` can miss `six`.** Symptom: `ModuleNotFoundError: No module named
  'six'` right after an upgrade. Fix: `uv tool install kaggle==<ver> --with six --force`.
- **OAuth credentials expire; the SDK refreshes, raw HTTP does not.** With
  `~/.kaggle/credentials.json` (OAuth), the CLI/SDK refresh tokens themselves; a hand-made
  `Authorization: Bearer` request returns 401 once the access token is stale. Prefer the SDK.
  Some code paths still need `KAGGLE_USERNAME` exported.
- **The website is a single-page app.** `curl`, `grep` and web-fetch tools return a shell
  without the data. Read competitions through the API (`scripts/front_card.py`).
- **`competitions_list()` returns a response object.** Iterate `.competitions`, not the
  response. There is no get-by-slug; search by slug and match `ref` exactly.
- **Useful calls since 2.2.x:** `competition_get_submission_limits` (remaining today),
  `competition_list_topics` (discussions), `competition_list_episodes`,
  `competition_episode_replay`, `competition_episode_agent_logs`, `competition_team_submissions`.
- **Public endpoints that work without auth** (ladders): `POST
  https://www.kaggle.com/api/i/competitions.EpisodeService/ListEpisodes {"submissionId": N}`
  and `competitions.SubmissionService/ListTeamPublicSubmissions {"teamId": N}` (any team's
  active submissions and scores).

## Leaderboards and ranks

- **The downloadable leaderboard is the PUBLIC board, even after close.** The final private
  rank is `user_rank` on the competition object. This account reported a Playground result as
  "top 3.41%" for months: that was public 103/3022; the final private rank was **250/3022**.
  `front_card.py` prints both and labels them.
- **The CSV contains `Rank = 0` rows** (unranked or removed teams) out of order. Drop them
  before computing cutoffs or inferring metric direction.
- **Scores are rounded as displayed** (often 3 decimals), so a visible tie can span ~100 real
  ranks. Inside such a cluster a sub-display-precision gain is correctly sized.
- **Ties are broken by submission time (earlier wins).** On RSNA Knee, a 0.936 submitted
  four hours after that frontier appeared landed at #251, near the bottom of 181 teams tied
  on 0.936 (ranks 73-253) — and the bronze cutoff (#243) sat inside the tie. On a plateau,
  the first team to post any strict improvement passes the whole plateau.
- **Medal cutoffs scale with the final team count**, which keeps growing until the deadline
  (Kaggriculture: 5,436 → 10,148 teams). Recompute cutoffs from the live count every session.

## Submissions

- **`competitions submit` can fail with ConnectionReset without registering — or after
  registering.** Always re-list submissions before retrying. On a ladder a blind retry can
  register twice and evict your other active agent.
- **Scoring can stall on Kaggle's side.** Two ladder uploads showed no status and no episodes
  for ~85 minutes while other teams were being scored; both then completed normally. Before
  resubmitting in a panic, run the agent in self-play on a Kaggle CPU kernel: if it is
  healthy, wait.
- **Accelerator restrictions are per competition and enforced at submit time**, not run
  time: `Your Notebook cannot use TPU in this competition`, `... cannot use P100 GPUs`. These
  pre-flight rejections cost no slot. A mysterious `CUDA error: no kernel image is available`
  was simply a P100.
- **Notebook-only competitions read a fixed output name** (`submission.csv` unless stated
  otherwise). One parameter value per kernel version when you bracket a constant; a kernel
  cannot submit two files.
- **Some simulation competitions close submissions before the listed deadline** and then run
  a final rating phase over existing submissions (Kaggriculture: submissions closed
  2026-09-30, final Bradley-Terry over episodes 1-15 Oct among each team's last two
  submissions). Read the timeline; plan the final pair for the submission cutoff, not the
  listed end date.

## Kernels (notebooks) and datasets

- **Two `/kaggle/input` layouts for identical metadata.** Namespaced
  (`/kaggle/input/competitions/<slug>/`, `/kaggle/input/datasets/<owner>/<slug>/`) or flat
  (`/kaggle/input/<slug>/`). Three runs of one kernel got the flat layout and died on a
  hard-coded namespaced path; probes with byte-identical sources got the namespaced one. A
  scored artifact with a hard-coded path is NOT reproducible. Resolve paths as "literal path
  first, else search `/kaggle/input`".
- **The kernel-push size limit (~1 MB) counts non-executing markdown.** A 1,013,322-byte
  notebook was refused (403); dropping 27 markdown cells brought it to 898,117 bytes with the
  code unchanged. Re-minifying JSON made it worse.
- **A failed `kernels push` can poison the slug.** Use a fresh, incrementing slug per attempt.
- **File listings misreport sizes** (871 bytes listed for an 89 MB weights file). Verify by
  downloading.
- **Empty strings in a public notebook's `dataset_sources` / `kernel_sources`** are private
  dependencies you cannot mount: the notebook is reproducible only by its author.
- **Concurrent CPU sessions are capped** (5 observed); a 6th kernel landed on a GPU machine.
  Shard work so that 5 parallel CPU kernels saturate the quota.
- **Large dataset versions upload slowly** (80-100 MB took >10 minutes). Ship a base once and
  generate variants inside the kernel from a small overrides file, verified by SHA.
- **Embedding config into generated Python:** `json.dumps` writes `true`/`null`, which are
  `NameError`s in Python source. Use `repr()` for Python literals.

## Ladders and episodes

- **Each upload is its own rating instance.** Two uploads with the same SHA-256 sat at 2182.2
  and 1210.1 simultaneously. Resubmitting an unchanged agent does not "restore" a past peak; it
  starts a new noisy estimate and evicts something.
- **Only the latest N submissions of a team play** (commonly 2). A new upload replaces the
  oldest active one. Re-read standings after submitting to confirm which artifacts are live.
- **Early ratings are biased upward at the peak** (1062.2 → 769.4 → 674.1 on one unchanged
  artifact). Record `(rating, games_played, timestamp)` as one unit.
- **A newer upload's games are not its predecessor's.** When mining a top team's episodes,
  match episodes to the submission that carries the displayed score; their newest games are
  often from a weaker second agent.
- **The `kaggle-environments` version string can pass while `import` resolves an older copy**
  earlier on `sys.path`. Only a behavioural fixture (replay a recorded episode, assert the same
  outcome to the coin) proves the arena engine matches Kaggle's.
