# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

DLATK is an end-to-end social media text analysis toolkit. The single entry point is `dlatkInterface.py`; nearly all functionality is exposed as CLI flags. Primary backend is MySQL; SQLite is also supported (pass a `.csv` path as `-t` to auto-import and use SQLite).

## Design Principles

- **Read the tutorials before running dlatk.** They are at https://dlatk.github.io/dlatk/tutorials.html (source:
  `doc/source/tutorials/*.rst`, start with `tut_dla`, `tut_pred`, `tut_adv_fe`, `tut_feat_tables`, `tut_dla_rot`)
  and show the intended order of steps and which tables each step expects. Easy-to-miss prerequisites:
  `--add_lex_table` and `--group_freq_thresh` read the 1gram "word table" whose name dlatk builds from `-d/-t/-g`
  (`feat$1gram$<t>$<g>`, override with `--word_table`), so extract 1grams first; extract topic features with the
  `_cp` lexicon and use `_freq_t50ll` only for `--topic_tagcloud --topic_lexicon`. Some flag names and output in
  the tutorials are older than the code; where they disagree, `dlatkInterface.py -h` and the code win.
- **Keep raw data on the server.** Never send messages, outcomes, feature tables or query results that contain them
  to anything outside this server: no web or API requests, uploads, pastes, issues/PRs, published pages, or
  external model endpoints. Don't commit data files. Downloading models and packages is fine. Share only
  aggregate results (e.g. correlations, accuracies), and only when the user asks.
- **Preserve the existing organization.** dlatk is mature and used by dozens of researchers who know the code.
  Prefer small, local edits in the surrounding style. Propose sweeping changes (moving modules, splitting files,
  renaming flags or classes, changing data structures), explain them thoroughly and wait for approval before
  applying any of them.
- **Multi-level analysis is a core feature.** Features are extracted per message and aggregated up to any group
  (`-g`: message, user, county, user-week, ...) via `group_norm` and `--group_freq_thresh`. Make this more visible
  in help and docs; don't simplify toward a document-only model.
- **Data I/O is built for MyISAM bulk speed** (disable/enable keys, batched multi-row inserts, streaming cursors).
  Don't replace it with per-row, ORM-style or transaction-oriented patterns.
- **Prefer native/primitive code** (dicts, lists, generators, numpy/scipy). Use pandas only to convert DataFrames
  into dlatk's own structures.
- **Commands should work on both MySQL and SQLite/CSV** (`-e sqlite`, or a `.csv` path as `-t`).
- **Logistic regression's fixed C = 0.01 is deliberate:** across many studies it was always within error of the
  best C. Don't tune it or caveat results because of it.
- **Feature counts:** dlatk runs at roughly 10 to 100,000 words per group, and rules for p_occ or feature counts
  must hold across that range. A feature's per-group reliability depends on words per group (expected count =
  rate × words); the number of groups sets how much noise DLA tolerates. For DLA keep features ≲ 3× groups at
  small N and rarely above ~50k n-grams (`--set_p_occ auto`). Prediction can use more, erring toward bias over
  variance (`--set_p_occ auto_prediction`).
- **Ask before pushing to public.**

## Setup

```sh
python setup.py install
# Load tutorial data into MySQL:
mysql -e 'CREATE DATABASE dla_tutorial'
cat dlatk/data/dla_tutorial.sql | mysql dla_tutorial
mysql -e 'CREATE DATABASE dlatk_lexica'
cat dlatk/data/dlatk_lexica.sql | mysql dlatk_lexica
```

MySQL credentials are read from `~/.my.cnf`. To import CSV files into MySQL use `csv2mySQLv2.py` from the separate
[usefulScripts](https://github.com/dlatk/usefulScripts) repo (clone it next to or inside dlatk; it is not part of
this repo), or the in-repo `dlatk/tools/importmethods.py --csv_to_mysql` (see its `-h`):

```sh
python3 usefulScripts/csv2mySQLv2.py FILE DATABASE TABLENAME '(col_def)' IGNORE_LINES
# Example:
python3 usefulScripts/csv2mySQLv2.py dlatk/data/msgs100u.csv dla_tutorial msgs \
  '(message_id INT, user_id INT, created_date VARCHAR(64), message TEXT)' 1
```

## Running Tests

Tests live in `tests/` as shell scripts that run the repo's own `dlatkInterface.py`. The suite needs only the
tutorial data (`dla_tutorial`, `dlatk_lexica`) and builds everything else itself on a scratch sample
(`dla_tutorial.msgs_unittest`: 150 users x 30 messages), so `msgs` is never modified:

```sh
bash tests/unit_tests.sh          # core tests (n-grams, topics, DLA, ridge, lr), ~8 min on CPU; ends with PASS/FAIL/SKIP
bash tests/unit_tests.sh -x       # core and extended tests, ~15 min on CPU
bash tests/unit_tests.sh -k       # keep scratch tables, then rerun with -s to skip n-gram extraction (-x -s: ~8 min)
```

`unit_tests.sh` is built from helper scripts that can be run individually (`-h` for usage; lists are one
quoted, space-separated argument), e.g.:

```sh
bash tests/add_ngrams.sh -d dla_tutorial -t msgs -c user_id -n '1 2' --set_p_occ 0.05
bash tests/correlate.sh -d dla_tutorial -t msgs -c user_id -f 'feat$1gram$msgs$user_id' --outcome_table blog_outcomes --outcomes 'age gender' --output_name /tmp/corr_out
bash tests/regression.sh -d dla_tutorial -t msgs -c user_id -f 'feat$1gram$msgs$user_id' --outcome_table blog_outcomes --outcomes age --output_name /tmp/reg_out
```

See `tests/README.md` and the bottom of `dev_instructions.txt` for details. dlatk can exit 0 after an error,
so tests check for the tables/files each step should produce rather than relying on exit codes.

**Watch dlatk's progress while it runs.** dlatk prints frequent status lines (e.g. `[45%] Inserted ... rows
covering 68 user_ids`); follow them instead of waiting for the end, so stalls and errors are caught early:

- Run long commands in the background with output going to a log, and set `PYTHONUNBUFFERED=1` (or use
  `python3 -u`), or the lines sit in Python's buffer until exit. `tests/common.sh` already sets it. `python3 -I`
  ignores `PYTHONUNBUFFERED`, so with `-I` use `-u` too (`python3 -I -u script.py`).
- `unit_tests.sh` prints only stage names (`=== ngrams`); each step's dlatk output goes to
  `$OUT/<step>.log` (`$OUT` is the "Output folder" printed at the top, e.g. `/tmp/dlatk_unit_tests.XXXX`).
  Follow the newest step log, not just the top-level output.
- Report to the user as stages finish, and right away on any `Traceback`/`Error`. dlatk can exit 0 after an
  error, so a quiet log isn't proof of success.

## Typical DLA Pipeline

**Step 0 — Prepare a personal copy of the message table** (replace `xxx` with your initials):

```sql
CREATE TABLE msgs_xxx LIKE msgs;
INSERT INTO msgs_xxx SELECT * FROM msgs;
```

**Step 1 — Feature extraction:**

```sh
# 1-3 grams
python3 dlatkInterface.py -d dla_tutorial -t msgs_xxx -g user_id \
  --add_ngrams -n 1 2 3 --combine_feat_tables 1to3gram
# Filter rare features (used by <5% of groups or groups with <500 words)
python3 dlatkInterface.py -d dla_tutorial -t msgs_xxx -g user_id \
  -f 'feat$1to3gram$msgs_xxx$user_id' \
  --feat_occ_filter --set_p_occ 0.05 --group_freq_thresh 500
# Weighted lexicon (Facebook topics)
python3 dlatkInterface.py -d dla_tutorial -t msgs_xxx -g user_id \
  --add_lex_table -l met_a30_2000_cp --weighted_lexicon
```

**Step 2 — DLA / correlation:**

```sh
python3 dlatkInterface.py -d dla_tutorial -t msgs_xxx -g user_id \
  -f 'feat$1to3gram$msgs_xxx$user_id$0_05' \
  --outcome_table blog_outcomes --group_freq_thresh 500 \
  --outcomes age gender --output_name /tmp/dla_out \
  --correlate --rmatrix --csv --sort --tagcloud --make_wordclouds
```

**Step 3 — Prediction:**

```sh
# Regression (continuous)
python3 dlatkInterface.py -d dla_tutorial -t msgs_xxx -c user_id \
  -f 'feat$cat_met_a30_2000_cp_w$msgs_xxx$user_id$1gra' \
  --outcome_table blog_outcomes --group_freq_thresh 500 \
  --outcomes age --output_name /tmp/pred_out \
  --nfold_test_regression --model ridgecv --folds 10

# Classification (binary)
python3 dlatkInterface.py -d dla_tutorial -t msgs_xxx -c user_id \
  -f 'feat$cat_met_a30_2000_cp_w$msgs_xxx$user_id$1gra' \
  --outcome_table blog_outcomes --group_freq_thresh 500 \
  --outcomes gender --output_name /tmp/class_out \
  --nfold_test_classifiers --model lr --folds 10
```

## Learning LDA Topics (suggested settings)

Learn topics from message-level 1grams kept if used in at least 3 messages, using Mallet, alpha 2, 700 iterations.
A whole-number `--set_p_occ` is a group count, so the table is `$3`. Find Mallet on the machine you're on and pass
it as `--mallet_path` (MALLET below); `/data/mallet/Mallet/bin/mallet` is a common location but not guaranteed
(dlatk's default is `/opt/mallet/bin/mallet`).

- **Number of topics** depends on the project and data (50 below is a starting point): topics tend to get more
  coherent as you add more, but duplicate topics start appearing.
- **Stopwords:** LDA handles the head of the Zipf distribution poorly. dlatk removes the `--num_stopwords` most
  common words (default 50; try 75 or 100) rather than a fixed list, because fixed lists, which other
  implementations use, miss other head-of-distribution words that throw LDA off. Sometimes it's best to remove
  function words plus the top ~30 most common words: `--num_stopwords 30 --extra_lda_stopwords FUNCTION_WORDS_FILE`
  (one word per line).

```sh
python3 dlatkInterface.py -d DB -t MSGS -g message_id --group_freq_thresh 5 --add_ngrams -n 1 --feat_occ_filter --set_p_occ 3
python3 dlatkInterface.py -d DB -t MSGS -g message_id --group_freq_thresh 5 -f 'feat$1gram$MSGS$message_id$3' \
  --estimate_lda_topics --mallet_path MALLET --lda_lexicon_name NAME_50 \
  --num_topics 50 --lda_alpha 2 --num_stopwords 50 --lda_iterations 700 --save_lda_files /tmp/lda_files
# review every topic before using them
python3 dlatkInterface.py -d DB -t MSGS -g message_id --make_all_topic_wordclouds \
  --topic_lexicon NAME_50_freq_t50ll --output_name OUTDIR/NAME_50
# apply at the user level (or -g message_id with the $3 table above); extract with _cp, cloud with _freq_t50ll
python3 dlatkInterface.py -d DB -t MSGS -g user_id --group_freq_thresh 5 --add_ngrams -n 1 --feat_occ_filter \
  --set_p_occ 2 --add_lex_table -l NAME_50_cp --weighted_lexicon
python3 dlatkInterface.py -d DB -t MSGS -g user_id --group_freq_thresh 50 -f 'feat$cat_NAME_50_cp_w$MSGS$user_id$1gra' \
  --outcome_table OUTCOMES --outcomes OUT1 OUT2 --correlate --rmatrix --csv \
  --make_topic_wordclouds --topic_lexicon NAME_50_freq_t50ll --output_name OUTDIR/NAME_50_correlates
```

## Feature Table Naming

`feat$<type>$<msg_table>$<group_col>[$<options>]`

Keep message table names short: the name is repeated in every derived feature table, and MySQL limits table names
to 64 characters. Balance this against a short `_NOTE` suffix on revised copies of a message table (e.g.
`msgs_en` for an English-only copy) so each revision stays identifiable.

| Suffix | Meaning |
|---|---|
| `16to16` | relative frequency (default) |
| `16to1` | boolean |
| `16to8` | Anscombe transform |
| `16to4` | sqrt transform |
| `0_05` | occurrence filter (5% threshold) |
| `46` | occurrence filter by group count (`--set_p_occ 46`, or the count chosen by `--set_p_occ auto`) |
| `pmi3_0` | PMI threshold 3.0 |

Examples:
- `feat$1gram$msgs$user_id` — raw 1-grams grouped by user_id
- `feat$1to3gram$msgs$user_id$0_05` — 1–3 grams, 5% occurrence filter
- `feat$cat_met_a30_2000_cp_w$msgs$user_id$1gra` — weighted Facebook topic features

Feature table columns: `group_norm` is the real value used in analyses, normalized or pooled to the group (relative
frequency, lexicon score, embedding dimension, similarity). `value` is meant to be the count that goes with it (e.g.
how many times the n-gram or the lexicon's words occur in the group). A new feature type should fill `value` with a
meaningful count, not a copy or a rounding of `group_norm`.

When building and later applying a pickled model, the `-f` feature table list must be in the **exact same order**.

## Key Flags

| Flag | Meaning |
|---|---|
| `-d` | database |
| `-t` | message table (or `.csv` path for SQLite auto-import) |
| `-c` / `-g` | group/correlation field |
| `-f` | feature table(s) |
| `-e` | engine: `mysql` (default) or `sqlite` |
| `--group_freq_thresh` | min words per group: 500 typical for users (`-g user_id`), 50 for user-day / day-level groups |
| `--outcome_table` | table with outcome variables |
| `--outcomes` | outcome columns to analyze |
| `--weighted_lexicon` | use weighted (vs. unweighted) lexicon scoring |
| `--feature_selection magic_sauce` | recommended feature selection pipeline |
| `--save_model` / `--load_models` | pickle model to/from `--picklefile` |

## SQLite / CSV Quick Start (no MySQL needed)

Passing a `.csv` path as `-t` triggers auto-import into SQLite under `~/sqlite_data/`:

```sh
python3 dlatkInterface.py -e sqlite \
  -t dlatk/data/msgs100u.csv -c user_id \
  --add_ngrams -n 1
```

## Architecture

`dlatkInterface.py` is laid out in run order: `buildInitParser()`/`buildParser()` define every flag (grouped as in
`-h`), `adjustArgs()` fills in and adjusts them, and `main()` calls one `run<Section>(args, s)` per group of actions
(`runFeatureExtraction`, `runRefinement`, `runCorrelation`, `runPrediction`, ...) in a fixed order, so one command
can chain actions. `s` is a `RunState`: the workers (`fg = FG()`, created by the first action that needs one and
reused) and results passed between actions (e.g. `whitelist`). A new action goes in the `run...` function for its
`-h` group; a new flag goes in that group in `buildParser()`.

`DLAWorker` (`dlatk/dlaWorker.py`) is the base class; it owns the `DataEngine` and `QueryBuilder`. All workers inherit from it. The database layer (`dlatk/database/dataEngine.py`) abstracts MySQL vs. SQLite. Constants and defaults are in `dlatk/dlaConstants.py`.

Key workers: `FeatureExtractor`, `FeatureGetter`, `FeatureRefiner`, `OutcomeAnalyzer`, `RegressionPredictor`, `ClassifyPredictor`, `TopicExtractor`, `MessageTransformer`, `SemanticsExtractor`.

## Commit Conventions

- Branch per feature: `git checkout -b branch_name`
- Prefix commit messages: `FIXED BUG: ...` or `ADDED FEATURE: ...`
- Document any new `--` CLI flags in `doc/`
