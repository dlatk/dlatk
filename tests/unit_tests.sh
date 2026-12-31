#!/usr/bin/env bash
# Unit tests for dlatkInterface.py, covering the "Suggested Unit Tests" in
# dev_instructions.txt (following the DLA / prediction tutorials); with -x, also the extended tests.
#
# Uses only data distributed with dlatk (dla_tutorial.sql, dlatk_lexica.sql) and runs the
# repo's own dlatkInterface.py on a scratch sample of the message table, so `msgs` is untouched.
#
# Usage: bash tests/unit_tests.sh [-d DB] [-t SOURCE_MSG_TABLE] [-o OUTPUT_DIR]
#                                 [-n NUM_USERS] [-m MAX_MSGS] [-p P_OCC] [-c] [-x] [-k] [-s]
#   -n  number of users sampled (fixed seed) into the scratch table (default 150)
#   -m  maximum messages kept per user, 0 for no cap (default 30)
#   -p  occurrence filter threshold for the 1-2gram table used in DLA/prediction (default 0.2)
#   -x  also run the extended tests (by default only the core tests run)
#   -c  core tests only (the default; kept so older commands still work)
#   -k  keep the scratch message table and its feature tables afterwards
#   -s  skip sampling and 1-2gram extraction: start at the occurrence filter, reusing the
#       scratch table and 1to2gram table kept by an earlier run with -k
#
# Requires: dla_tutorial (msgs, blog_outcomes) and dlatk_lexica (met_a30_2000_*).
# Extended tests also use Java (wordclouds), langid (language filter), and
# transformers / sentence-transformers (downloads distilroberta-base and all-MiniLM-L6-v2 on first run); the language
# filter, sentence-transformer and archetype tests are reported as skipped when their dependencies are missing.

DB=dla_tutorial
SRC_TABLE=msgs
OUT=$(mktemp -d -t dlatk_unit_tests.XXXX)
KEEP=0
NUM_USERS=150
MAX_MSGS=30
P_OCC=0.2
SKIP_EXTRACT=0
EXTENDED=0
while getopts "hd:t:o:n:m:p:cxks" opt; do
    case $opt in
        h) sed -n '2,22p' "$0"; exit 2 ;;
        d) DB=$OPTARG ;;
        t) SRC_TABLE=$OPTARG ;;
        o) OUT=$OPTARG ;;
        n) NUM_USERS=$OPTARG ;;
        m) MAX_MSGS=$OPTARG ;;
        p) P_OCC=$OPTARG ;;
        c) EXTENDED=0 ;;
        x) EXTENDED=1 ;;
        k) KEEP=1 ;;
        s) SKIP_EXTRACT=1 ;;
        *) exit 2 ;;
    esac
done

TESTS="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$TESTS")"
PYTHON_BIN="${PYTHON_BIN:-python3}"
T=${SRC_TABLE}_unittest
G=user_id
GFT=500
# Each step runs one of the helper scripts in tests/ (they run the repo's own dlatkInterface.py)
COMMON=(-d $DB -c $G --group_freq_thresh $GFT)
OT=blog_outcomes
TOPIC_CP=met_a30_2000_cp
TOPIC_FREQ=met_a30_2000_freq_t50ll
NGRAM_FEAT="feat\$1to2gram\$${T}\$${G}"
NGRAM_FEAT_OCC="${NGRAM_FEAT}\$${P_OCC//./_}"
WORD_FEAT="feat\$1gram\$${T}\$${G}"
NGRAM_FEAT_PMI="${NGRAM_FEAT}\$pmi3_0"
TOPIC_FEAT="feat\$cat_${TOPIC_CP}_w\$${T}\$${G}\$1gra"
SMALL_TOPIC_LEX=${T}_topics
EMB_MODEL=distilroberta-base
EMB_T=${T}_emb
NOC_T=${T}_noc
DEDUP_T=${T}_dd
DUP_ID_OFFSET=1000000000
EMB_FEAT="feat\$distilroberta\$${EMB_T}\$${G}"
ST_MODEL=sentence-transformers/all-MiniLM-L6-v2
ARCH_T=${T}_arch
ARCH_EMB="feat\$minilm\$${ARCH_T}\$construct"
ARCH_STMT_EMB="feat\$minilm\$${ARCH_T}\$message_id"

# Only one run at a time may use $DB.$T: every run drops and rebuilds the same scratch tables (see drop_scratch).
# The lock is released when this script exits; it guards only the test scratch tables, not dlatk.
LOCK="/tmp/dlatk_unit_tests.$DB.$T.lock"
[ -e "$LOCK" ] || { : > "$LOCK" && chmod a+r "$LOCK"; }
exec 9<"$LOCK"
flock -n 9 || { echo "Another unit_tests.sh run is using $DB.$T (lock $LOCK); wait for it to finish."; exit 1; }

mkdir -p "$OUT"
PASSED=(); FAILED=(); SKIPPED=()

# Each test ends as PASS, FAIL (with a reason) or SKIP (with a reason)
pass() {
    PASSED+=("$1")
    echo "    PASS"
}

fail() {
    FAILED+=("$1: $2")
    echo "    FAIL: $2"
}

skip() {
    SKIPPED+=("$1: $2")
    echo "    SKIP: $2"
}

# run NAME CMD...: runs a command (a helper script), logging to $OUT/NAME.log
run() {
    local name=$1; shift
    echo "=== $name"
    (cd "$ROOT" && "$@") > "$OUT/$name.log" 2>&1
    LAST_RC=$?
    return $LAST_RC
}

# check NAME CONDITION_DESC TEST...: passes if TEST succeeds; otherwise fails with
# CONDITION_DESC, what TEST reported missing, and dlatk's exit code if non-zero
check() {
    local name=$1 desc=$2; shift 2
    local detail
    if detail=$("$@" 2>&1); then
        pass "$name"
    else
        detail=$(echo "$detail" | sed 's/^ *//' | paste -sd ';' -)
        [ "${LAST_RC:-0}" -ne 0 ] && detail="${detail:+$detail; }dlatk exited $LAST_RC"
        fail "$name" "$desc${detail:+ ($detail)}; see $OUT/$name.log"
    fi
    LAST_RC=0
}

table_exists() {
    [ -n "$(mysql -Ne "SHOW TABLES FROM $DB LIKE '$1'" 2>/dev/null)" ]
}

table_nonempty() {
    table_exists "$1" && [ "$(mysql -Ne "SELECT COUNT(*) FROM $DB.\`$1\`")" -gt 0 ]
}

num_feats() {
    mysql -Ne "SELECT COUNT(DISTINCT feat) FROM $DB.\`$1\`" 2>/dev/null
}

# auto_occ_ok LOG: the --set_p_occ auto table named by the threshold in LOG exists and fits the cap
auto_occ_ok() {
    local k cap n
    k=$(grep -o 'threshold [0-9]* groups' "$1" | grep -o '[0-9]*')
    cap=$(grep -o 'at most [0-9]* features' "$1" | grep -o '[0-9]*')
    [ -n "$k" ] && [ -n "$cap" ] || { echo "    no auto threshold in log"; return 1; }
    table_nonempty "${NGRAM_FEAT}\$${k}" || { echo "    missing: ${NGRAM_FEAT}\$${k}"; return 1; }
    n=$(num_feats "${NGRAM_FEAT}\$${k}")
    [ "$n" -le "$cap" ] || { echo "    $n features is over the cap of $cap"; return 1; }
}

# smooth_dense TABLE 'SUFFIX...': each smoothed copy TABLE$SUFFIX has groups x features rows and no NULL group_norm
smooth_dense() {
    local sfx t rows groups feats nulls
    for sfx in $2; do
        t="$1\$$sfx"
        table_nonempty "$t" || { echo "    missing: $t"; return 1; }
        read -r rows groups feats nulls <<< "$(mysql -Ne "SELECT COUNT(*), COUNT(DISTINCT group_id), COUNT(DISTINCT feat), SUM(group_norm IS NULL) FROM $DB.\`$t\`")"
        [ "$rows" -eq $((groups * feats)) ] && [ "$nulls" -eq 0 ] \
            || { echo "    $t: $rows rows for $groups groups x $feats features, $nulls NULL"; return 1; }
    done
}

# smooth_zero_gap TABLE SUFFIX: the zero-gap copy TABLE$SUFFIX has exactly the source's rows of groups that used
# each feature (value > 0, groups kept by group_freq_thresh), all with a smoothed group_norm above 0
smooth_zero_gap() {
    local t="$1\$$2" rows bad src
    table_nonempty "$t" || { echo "    missing: $t"; return 1; }
    read -r rows bad <<< "$(mysql -Ne "SELECT COUNT(*), SUM(group_norm IS NULL OR group_norm <= 0 OR value <= 0) FROM $DB.\`$t\`")"
    src=$(mysql -Ne "SELECT COUNT(*) FROM $DB.\`$1\` f WHERE f.value > 0 AND f.group_id IN (SELECT DISTINCT group_id FROM $DB.\`$t\`)")
    [ "$bad" -eq 0 ] && [ "$rows" -eq "$src" ] || { echo "    $t: $rows rows ($src expected), $bad not positive"; return 1; }
}

# reliable_subset TABLE LOG: TABLE$rel... (named in LOG) keeps some, not all, of TABLE's features, the features
# extracted from the split-half message tables added up to the table's, and those message tables were dropped
reliable_subset() {
    local t n src left
    ! grep -q "Unsure how" "$2" || { echo "    $(grep -o "Unsure how.*" "$2" | head -1 | cut -c1-200)"; return 1; }
    t=$(grep -o "new table [^ ]*\$rel[0-9_]*" "$2" | head -1 | cut -d' ' -f3)
    [ -n "$t" ] && table_nonempty "$t" || { echo "    no reliability-filtered table"; return 1; }
    n=$(num_feats "$t"); src=$(num_feats "$1")
    [ "$n" -gt 0 ] && [ "$n" -lt "$src" ] || { echo "    $t: $n of $src features"; return 1; }
    left=$(mysql -Ne "SHOW TABLES FROM $DB LIKE '%${T}\\_sh%'" | wc -l)
    [ "$left" -eq 0 ] || { echo "    $left split-half tables left behind"; return 1; }
}

# reliability_table TABLE LOG: relf$...$sh<k> or $nb (TABLE with relf in place of feat, and how the reliabilities were
# calculated; named in LOG) has reliabilities across groups (value) from -1 to 1, the same in each row of a feature, and
# per-group ones (group_norm) from 0 to 1; its features with value >= 0.3 are those --feat_reliability_filter kept (the
# TABLE$rel0_3 named in LOG)
reliability_table() {
    local r rows bad varying kept filtered
    r=$(grep -o "Writing relf\$[^ ]*" "$2" | head -1 | cut -d' ' -f2)
    filtered=$(grep -o "new table [^ ]*\$rel0_3" "$2" | head -1 | cut -d' ' -f3)
    [ "$r" = "relf\$${1#feat\$}\$nb" ] || [[ "$r" == "relf\$${1#feat\$}\$sh"[1-6] ]] || { echo "    no relf\$${1#feat\$}\$sh<k> or \$nb table named in the log ($r)"; return 1; }
    table_nonempty "$r" || { echo "    missing: $r"; return 1; }
    read -r rows bad <<< "$(mysql -Ne "SELECT COUNT(*), SUM(value < -1 OR value > 1 OR group_norm < 0 OR group_norm > 1 OR group_norm IS NULL) FROM $DB.\`$r\`")"
    varying=$(mysql -Ne "SELECT COUNT(*) FROM (SELECT feat FROM $DB.\`$r\` GROUP BY feat HAVING MAX(value) - MIN(value) > 1e-9) v")
    kept=$(mysql -Ne "SELECT COUNT(DISTINCT feat) FROM $DB.\`$r\` WHERE value >= 0.3")
    [ "$bad" -eq 0 ] && [ "$varying" -eq 0 ] && [ -n "$filtered" ] && [ "$kept" -eq "$(num_feats "$filtered")" ] \
        || { echo "    $r: $rows rows, $bad out of range, $varying features with differing values, $kept with value >= 0.3 vs $(num_feats "$filtered") filtered"; return 1; }
}

# totals_sql MSG_TABLE GROUP_FIELD 'N...': SQL for rows (group_id, n, total) of each group's total n-grams of each size,
# from the --add_ngrams meta tables
totals_sql() {
    local n sql="" sep=""
    for n in $3; do
        sql+="$sep SELECT group_id, $n AS n, value AS total FROM $DB.\`feat\$meta_${n}gram\$$1\$$2\` WHERE feat = '_total${n}grams'"
        sep=" UNION ALL"
    done
    echo "$sql"
}

# kept_sql WORD_TABLE GFT: SQL for the groups with at least GFT words, as --group_freq_thresh counts them
kept_sql() {
    echo "SELECT group_id FROM $DB.\`$1\` GROUP BY group_id HAVING SUM(value) >= $2"
}

# smooth_transforms TABLE: TABLE's negative binomial copies agree: zgnb is nb where the group used the feature, zgnbS
# its square root, and exp(nbL) (the exponentiated expected log rate) is at most nb (Jensen's inequality)
smooth_transforms() {
    local b="$DB.\`$1\$nb\`" n zg zgs l
    read -r n zg <<< "$(mysql -Ne "SELECT COUNT(*), SUM(ABS(z.group_norm - b.group_norm) > 1e-9 * b.group_norm)
        FROM $DB.\`$1\$zgnb\` z JOIN $b b USING (group_id, feat)")"
    [ "$n" -eq "$(mysql -Ne "SELECT COUNT(*) FROM $DB.\`$1\$zgnb\`")" ] && [ "$zg" -eq 0 ] || { echo "    zgnb: $zg of $n rows differ from nb"; return 1; }
    read -r n zgs <<< "$(mysql -Ne "SELECT COUNT(*), SUM(ABS(z.group_norm * z.group_norm - b.group_norm) > 1e-9 * b.group_norm)
        FROM $DB.\`$1\$zgnbS\` z JOIN $b b USING (group_id, feat)")"
    [ "$n" -gt 0 ] && [ "$zgs" -eq 0 ] || { echo "    zgnbS: $zgs of $n squared rows differ from nb"; return 1; }
    read -r n l <<< "$(mysql -Ne "SELECT COUNT(*), SUM(EXP(l.group_norm) > b.group_norm * (1 + 1e-9))
        FROM $DB.\`$1\$nbL\` l JOIN $b b USING (group_id, feat)")"
    [ "$n" -eq "$(mysql -Ne "SELECT COUNT(*) FROM $b")" ] && [ "$l" -eq 0 ] || { echo "    nbL: $l of $n rows with exp(log rate) above nb's rate"; return 1; }
}

# relf_values TABLE LOG WORD_TABLE GFT MSG_TABLE GROUP_FIELD 'N...': the relf$ table named in LOG has a row for each of
# TABLE's rows in groups with at least GFT words; the features with value >= 0.3 are exactly those of TABLE$rel0_3 (if
# LOG names one); group_norm is 0 where value <= 0, and elsewhere is value projected to the group's total n-grams
# (value / (value + (1 - value) * H / N)) with the same H for every row (each n), the harmonic mean in LOG
relf_values() {
    local r filtered rows expected missing extra nonpos h hs n bad
    r=$(grep -o "Writing relf\$[^ ]*" "$2" | head -1 | cut -d' ' -f2)
    table_nonempty "$r" || { echo "    missing: $r"; return 1; }
    rows=$(mysql -Ne "SELECT COUNT(*) FROM $DB.\`$r\`")
    expected=$(mysql -Ne "SELECT COUNT(*) FROM $DB.\`$1\` WHERE group_id IN ($(kept_sql "$3" $4))")
    [ "$rows" -eq "$expected" ] || { echo "    $r: $rows rows ($expected rows of $1 in groups with at least $4 words)"; return 1; }
    filtered=$(grep -o "new table [^ ]*\$rel0_3" "$2" | head -1 | cut -d' ' -f3)
    if [ -n "$filtered" ]; then
        read -r missing extra <<< "$(mysql -Ne "SELECT
            (SELECT COUNT(DISTINCT feat) FROM $DB.\`$r\` WHERE value >= 0.3 AND feat NOT IN (SELECT feat FROM $DB.\`$filtered\`)),
            (SELECT COUNT(DISTINCT feat) FROM $DB.\`$filtered\` WHERE feat NOT IN (SELECT feat FROM $DB.\`$r\` WHERE value >= 0.3))")"
        [ "$missing" -eq 0 ] && [ "$extra" -eq 0 ] \
            || { echo "    $r: $missing features with value >= 0.3 not in $filtered, $extra there below 0.3"; return 1; }
    fi
    nonpos=$(mysql -Ne "SELECT COUNT(*) FROM $DB.\`$r\` WHERE value <= 0 AND group_norm <> 0")
    [ "$nonpos" -eq 0 ] || { echo "    $r: $nonpos rows with value <= 0 but group_norm above 0"; return 1; }
    hs=($(grep -o "harmonic mean n-grams per group: [0-9, ]*" "$2" | head -1 | cut -d: -f2 | tr -d ','))
    [ ${#hs[@]} -gt 0 ] || { echo "    no harmonic mean in $2"; return 1; }
    local i=0
    for n in $7; do
        h=${hs[$i]}; i=$((i + 1))
        read -r rows bad <<< "$(mysql -Ne "SELECT COUNT(*), SUM(ABS(m.total * s.value * (1 - s.group_norm) / (s.group_norm * (1 - s.value)) - $h) > 0.5 + 1e-6 * $h)
            FROM $DB.\`$r\` s JOIN ($(totals_sql $5 $6 "$n")) m ON m.group_id = s.group_id
            WHERE s.value > 0 AND s.value < 1 AND s.group_norm > 0 AND 1 + (s.feat LIKE '% %') = $n")"
        [ "$rows" -gt 0 ] && [ "$bad" -eq 0 ] \
            || { echo "    $r: $bad of $rows ${n}-gram rows not projected from the harmonic mean $h"; return 1; }
    done
}

files_exist() {
    for f in "$@"; do [ -s "$f" ] || { echo "    missing: $f"; return 1; }; done
}

dir_nonempty() {
    [ -n "$(ls -A "$1" 2>/dev/null)" ] || { echo "    missing or empty: $1"; return 1; }
}

# cap_messages TABLE MAX: keeps each group's earliest MAX messages (by message_id).
# Uses a self-join rather than window functions so it works on MySQL 5.x as well as 8.x / MariaDB.
cap_messages() {
    mysql "$DB" -e "DROP TABLE IF EXISTS ${1}_keep;
        CREATE TABLE ${1}_keep (message_id BIGINT PRIMARY KEY)
            SELECT a.message_id FROM $1 a JOIN $1 b ON a.$G = b.$G AND b.message_id <= a.message_id
            GROUP BY a.message_id HAVING COUNT(*) <= $2;
        DELETE FROM $1 WHERE message_id NOT IN (SELECT message_id FROM ${1}_keep);
        DROP TABLE ${1}_keep;"
}

# Drops the scratch table, tables derived from it (msgs_unittest_en, _dedup, ...) and their feature tables
drop_scratch() {
    mysql -Ne "SHOW TABLES FROM $DB" | grep -E "^${T}(_[a-z0-9]+)*\$|\\\$${T}(_[a-z0-9]+)*\\\$" | while read -r tbl; do
        mysql -e "DROP TABLE IF EXISTS $DB.\`$tbl\`"
    done
}

echo "Output folder: $OUT"
echo "Scratch message table: $DB.$T"

##################
## CORE TESTS

if [ "$SKIP_EXTRACT" -eq 1 ]; then
    # Reuse the scratch table and 1to2gram table; drop only what later steps rebuild
    table_nonempty "$T" && table_nonempty "$NGRAM_FEAT" \
        || { echo "-s needs $DB.$T and $NGRAM_FEAT from an earlier run with -k"; exit 1; }
    for tbl in "$NGRAM_FEAT_OCC" "$NGRAM_FEAT_PMI" "$TOPIC_FEAT"; do
        mysql -e "DROP TABLE IF EXISTS $DB.\`$tbl\`"
    done
    echo "Skipping extraction; reusing $DB.$T and $NGRAM_FEAT"
else
    # Fresh scratch table with a fixed random sample of users
    # (and drop tables left by earlier runs)
    drop_scratch
    mysql -e "CREATE TABLE $DB.$T LIKE $DB.$SRC_TABLE;
        INSERT INTO $DB.$T SELECT m.* FROM $DB.$SRC_TABLE m
        JOIN (SELECT DISTINCT $G FROM $DB.$SRC_TABLE ORDER BY RAND(42) LIMIT $NUM_USERS) u USING ($G)" \
        || { echo "Could not create scratch table $DB.$T"; exit 1; }

    if [ "$MAX_MSGS" -gt 0 ]; then
        cap_messages "$T" "$MAX_MSGS" || { echo "Could not cap messages per user in $DB.$T"; exit 1; }
    fi
    echo "Scratch table: $(mysql -Ne "SELECT CONCAT(COUNT(*), ' messages, ', COUNT(DISTINCT $G), ' users') FROM $DB.$T")"

    # N-gram extraction (1-2 grams) and combined feature table
    run ngrams bash "$TESTS/add_ngrams.sh" "${COMMON[@]}" -t $T -n "1 2" --combine_feat_tables 1to2gram
    check ngrams "1to2gram feature table populated" table_nonempty "$NGRAM_FEAT"
fi

# Occurrence filter: keep features used by at least P_OCC of groups
run ngrams_occ bash "$TESTS/add_ngrams.sh" "${COMMON[@]}" -t $T -n "1 2" --combine_feat_tables 1to2gram \
    --no_extract --set_p_occ $P_OCC
check ngrams_occ "p_occ-filtered feature table populated" table_nonempty "$NGRAM_FEAT_OCC"

# Topic extraction (weighted lexicon of Facebook topics)
run topics bash "$TESTS/add_lex_table.sh" "${COMMON[@]}" -t $T -l $TOPIC_CP
check topics "weighted topic feature table populated" table_nonempty "$TOPIC_FEAT"

# Word DLA: rmatrix, csv, tagclouds; age + occupation (categories to binary)
run dla_ngrams bash "$TESTS/correlate.sh" "${COMMON[@]}" -t $T -f "$NGRAM_FEAT_OCC" \
    --outcome_table $OT --outcomes "age occu" --categories_to_binary occu \
    --output_name "$OUT/dla_ngrams"
check dla_ngrams "rmatrix html/csv and tagcloud output written" \
    files_exist "$OUT/dla_ngrams.html" "$OUT/dla_ngrams.csv" "$OUT/dla_ngrams_tagcloud.txt"

# Topic DLA with topic tagclouds
run dla_topics bash "$TESTS/correlate.sh" "${COMMON[@]}" -t $T -f "$TOPIC_FEAT" \
    --outcome_table $OT --outcomes "age occu" --categories_to_binary occu \
    --topic_lexicon $TOPIC_FREQ --output_name "$OUT/dla_topics"
check dla_topics "rmatrix csv and topic tagcloud output written" \
    files_exist "$OUT/dla_topics.csv" "$OUT/dla_topics_topic_tagcloud.txt"

# Ridge regression, 10-fold cross-validation
run regression bash "$TESTS/regression.sh" "${COMMON[@]}" -t $T -f "$TOPIC_FEAT $NGRAM_FEAT_OCC" \
    --outcome_table $OT --outcomes age --output_name "$OUT/regression"
check regression "regression csv written" files_exist "$OUT/regression.accuracy_data.csv"

# Logistic regression classification, 10-fold, on an occupation indicator.
# (--categories_to_binary occu makes classes too rare for 10 folds on a small sample;
# the DLA steps above cover categories_to_binary.)
run classification bash "$TESTS/classification.sh" "${COMMON[@]}" -t $T -f "$TOPIC_FEAT $NGRAM_FEAT_OCC" \
    --outcome_table $OT --outcomes is_student --output_name "$OUT/classification"
check classification "classification csv written" files_exist "$OUT/classification.accuracy_data.csv"

##################
## EXTENDED TESTS

if [ "$EXTENDED" -eq 1 ]; then

    # PMI collocation filter
    run ngrams_pmi bash "$TESTS/add_ngrams.sh" "${COMMON[@]}" -t $T -n "1 2" --combine_feat_tables 1to2gram \
        --no_extract --set_pmi_threshold 3
    check ngrams_pmi "pmi-filtered feature table populated" table_nonempty "$NGRAM_FEAT_PMI"

    # Automatic occurrence thresholds (table named by the chosen group count)
    for mode in auto auto_prediction; do
        run ngrams_occ_$mode bash "$TESTS/add_ngrams.sh" "${COMMON[@]}" -t $T -n "1 2" --combine_feat_tables 1to2gram \
            --no_extract --set_p_occ $mode
        check ngrams_occ_$mode "--set_p_occ $mode table populated within its feature cap" auto_occ_ok "$OUT/ngrams_occ_$mode.log"
    done

    # Smoothed n-gram tables (--smooth_feats): the estimators on simulated counts, then two methods on the
    # filtered 1-2gram table, which must be dense (a row for every feature in every group)
    run smoothing_math "$PYTHON_BIN" "$TESTS/check_smoothing.py"
    check smoothing_math "smoothing estimators match simulated values" grep -q '^smoothing math ok' "$OUT/smoothing_math.log"
    run smooth_feats bash "$TESTS/smooth_feats.sh" "${COMMON[@]}" -t $T -f "$NGRAM_FEAT_OCC" --methods "nb pln" --smooth_log
    check smooth_feats "dense smoothed tables written" smooth_dense "$NGRAM_FEAT_OCC" "nbL plnL"
    run smooth_feats_zero_gap bash "$TESTS/smooth_feats.sh" "${COMMON[@]}" -t $T -f "$NGRAM_FEAT_OCC" --methods nb --smooth_sqrt --smooth_zero_gap
    check smooth_feats_zero_gap "zero-gap sqrt table keeps only groups that used each feature" smooth_zero_gap "$NGRAM_FEAT_OCC" zgnbS

    # Reliability filter (--feat_reliability_filter): split-half math on simulated halves, then the filtered table
    run reliability_math "$PYTHON_BIN" "$TESTS/check_reliability.py"
    check reliability_math "Spearman-Brown split-half reliability matches simulated values" grep -q '^reliability math ok' "$OUT/reliability_math.log"
    run feat_reliability_filter bash "$TESTS/feat_reliability_filter.sh" "${COMMON[@]}" -t $T -f "$NGRAM_FEAT_OCC" --table
    check feat_reliability_filter "reliable features kept, counted as in the table" reliable_subset "$NGRAM_FEAT_OCC" "$OUT/feat_reliability_filter.log"
    check create_reliability_table "relf\$ table of across-group and per-group reliabilities, consistent with the filter" \
        reliability_table "$NGRAM_FEAT_OCC" "$OUT/feat_reliability_filter.log"
    # a weighted lexicon (topic) table: the topics are extracted from each half's 1grams as --add_lex_table does
    run feat_reliability_filter_topics bash "$TESTS/feat_reliability_filter.sh" "${COMMON[@]}" -t $T -f "$TOPIC_FEAT" --table
    check feat_reliability_filter_topics "reliable topics kept, extracted from split-halves like the table" \
        reliable_subset "$TOPIC_FEAT" "$OUT/feat_reliability_filter_topics.log"
    check create_reliability_table_topics "relf\$ table of topic reliabilities, consistent with the filter" \
        reliability_table "$TOPIC_FEAT" "$OUT/feat_reliability_filter_topics.log"
    # one message per group (-c message_id): reliability from the negative binomial model, with a warning
    MSG_COMMON=(-d $DB -c message_id --group_freq_thresh 5)
    run feat_reliability_filter_nb eval 'bash "$TESTS/add_ngrams.sh" "${MSG_COMMON[@]}" -t $T -n 1 --set_p_occ 20 &&
        bash "$TESTS/feat_reliability_filter.sh" "${MSG_COMMON[@]}" -t $T -f "feat\$1gram\$${T}\$message_id\$20" --table'
    check feat_reliability_filter_nb "message-level reliable features kept, from the negative binomial model" \
        eval 'reliable_subset "feat\$1gram\$${T}\$message_id\$20" "$OUT/feat_reliability_filter_nb.log" &&
              grep -q "parametrically calculated using a Negative Binomial model" "$OUT/feat_reliability_filter_nb.log"'
    check create_reliability_table_nb "message-level relf\$ table, consistent with the filter" \
        reliability_table "feat\$1gram\$${T}\$message_id\$20" "$OUT/feat_reliability_filter_nb.log"

    # DLA on the smoothed tables suggested for DLA (nb, nbL, zgnb, logodds): the nb copies agree with each other
    # (zgnb = nb where used, zgnbS^2 = nb, exp(nbL) <= nb), and DLA of age on each finds significant features
    # whose correlations agree with the raw table's (check_dla_agreement.py prints how many for each)
    run smooth_dla eval 'bash "$TESTS/smooth_feats.sh" "${COMMON[@]}" -t $T -f "$NGRAM_FEAT_OCC" --methods "nb logodds" &&
        bash "$TESTS/smooth_feats.sh" "${COMMON[@]}" -t $T -f "$NGRAM_FEAT_OCC" --methods nb --smooth_zero_gap &&
        for sfx in nb nbL zgnb lo; do
            bash "$TESTS/correlate.sh" "${COMMON[@]}" -t $T -f "$NGRAM_FEAT_OCC\$$sfx" --outcome_table $OT --outcomes age \
                --output_name "$OUT/dla_smooth_$sfx" &&
            "$PYTHON_BIN" "$TESTS/check_dla_agreement.py" "$OUT/dla_ngrams.csv" "$OUT/dla_smooth_$sfx.csv" age || exit 1
        done'
    check smooth_dla "nb copies agree; DLA of age on nb, nbL, zgnb and lo agrees with the raw table's" \
        eval 'smooth_transforms "$NGRAM_FEAT_OCC" && [ "$(grep -c "^dla agreement ok" "$OUT/smooth_dla.log")" -eq 4 ]'
    # DLA of a binary outcome with --logistic_reg and --IDP (uncorrected p): check_dla_binary.py refits the logistic
    # regressions (with an intercept) and recomputes the informative Dirichlet prior z-scores from counts
    run dla_binary eval 'for m in logistic_reg IDP; do
            bash "$TESTS/correlate.sh" "${COMMON[@]}" -t $T -f "$NGRAM_FEAT_OCC" --outcome_table $OT --outcomes gender \
                --dla_flags "--$m --no_correction" --output_name "$OUT/dla_binary_$m" || exit 1
        done &&
        "$PYTHON_BIN" "$TESTS/check_dla_binary.py" $DB "$NGRAM_FEAT_OCC" "$WORD_FEAT" $GFT $OT $G gender \
            "$OUT/dla_binary_logistic_reg.csv" "$OUT/dla_binary_IDP.csv"'
    check dla_binary "--logistic_reg and --IDP statistics match recomputed ones" grep -q '^dla binary ok' "$OUT/dla_binary.log"
    # relf$ values: a row for each row of the table in groups over group_freq_thresh, exactly the filter's
    # features at 0.3, and each group's reliability projected from the logged harmonic mean n-grams per group
    echo "=== reliability_table_values"
    check reliability_table_values "relf\$ rows, filtered features and per-group reliabilities (n-grams, topics, messages)" \
        eval 'relf_values "$NGRAM_FEAT_OCC" "$OUT/feat_reliability_filter.log" "$WORD_FEAT" $GFT $T $G "1 2" &&
              relf_values "$TOPIC_FEAT" "$OUT/feat_reliability_filter_topics.log" "$WORD_FEAT" $GFT $T $G 1 &&
              relf_values "feat\$1gram\$${T}\$message_id\$20" "$OUT/feat_reliability_filter_nb.log" \
                  "feat\$1gram\$${T}\$message_id" 5 $T message_id 1'

    # Word DLA with a control variable, rendered as wordcloud images
    # (age has significant features in this sample; gender and is_student do not)
    run dla_controls_wordclouds bash "$TESTS/correlate.sh" "${COMMON[@]}" -t $T -f "$NGRAM_FEAT_OCC" \
        --outcome_table $OT --outcomes age --controls gender --make_wordclouds \
        --output_name "$OUT/dla_controls"
    check dla_controls_wordclouds "tagcloud and wordcloud images written" \
        eval 'files_exist "$OUT/dla_controls_tagcloud.txt" && dir_nonempty "$OUT/dla_controls_tagcloud_wordclouds"'

    # Wordclouds for every topic in a lexicon (a 10-topic slice of the Facebook topics, to keep it short)
    mysql "$DB" -e "DROP TABLE IF EXISTS $SMALL_TOPIC_LEX;
        CREATE TABLE $SMALL_TOPIC_LEX LIKE dlatk_lexica.$TOPIC_FREQ;
        INSERT INTO $SMALL_TOPIC_LEX SELECT * FROM dlatk_lexica.$TOPIC_FREQ
            WHERE category IN ('0','1','2','3','4','5','6','7','8','9');"
    run topic_wordclouds bash "$TESTS/make_all_topic_wordclouds.sh" "${COMMON[@]}" -t $T \
        --lexicondb $DB --topic_lexicon $SMALL_TOPIC_LEX --output "$OUT/topic_wordclouds"
    check topic_wordclouds "topic wordcloud images written" dir_nonempty "$OUT/topic_wordclouds_alltopics"

    # Prediction with the recommended feature selection pipeline
    run regression_magic_sauce bash "$TESTS/regression.sh" "${COMMON[@]}" -t $T -f "$TOPIC_FEAT $NGRAM_FEAT_OCC" \
        --outcome_table $OT --outcomes age --feature_selection magic_sauce \
        --output_name "$OUT/regression_magic_sauce"
    check regression_magic_sauce "regression csv written" \
        files_exist "$OUT/regression_magic_sauce.accuracy_data.csv"

    run classification_magic_sauce bash "$TESTS/classification.sh" "${COMMON[@]}" -t $T -f "$TOPIC_FEAT $NGRAM_FEAT_OCC" \
        --outcome_table $OT --outcomes is_student --feature_selection magic_sauce \
        --output_name "$OUT/classification_magic_sauce"
    check classification_magic_sauce "classification csv written" \
        files_exist "$OUT/classification_magic_sauce.accuracy_data.csv"

    # Message cleaning: each creates a new message table derived from the scratch table
    if "$PYTHON_BIN" -c "import langid" 2>/dev/null; then
        run language_filter bash "$TESTS/clean_messages.sh" "${COMMON[@]}" -t $T --language_filter en
        check language_filter "${T}_en populated" table_nonempty "${T}_en"
    else
        echo "=== language_filter"
        skip language_filter "python module langid not installed"
    fi

    # Deduplication on 10 users x 5 messages plus one planted exact duplicate per user
    # (copy of a non-empty, non-retweet message, with message_id + DUP_ID_OFFSET):
    # passes only if exactly one message of every planted pair is kept
    mysql "$DB" -e "DROP TABLE IF EXISTS $DEDUP_T, ${DEDUP_T}_dups; CREATE TABLE $DEDUP_T LIKE $T;
        INSERT INTO $DEDUP_T SELECT m.* FROM $T m
        JOIN (SELECT DISTINCT $G FROM $T ORDER BY $G LIMIT 10) u USING ($G)" && cap_messages $DEDUP_T 5 \
    && mysql "$DB" -e "CREATE TABLE ${DEDUP_T}_dups SELECT * FROM $DEDUP_T WHERE message_id IN (
            SELECT MIN(message_id) FROM $DEDUP_T
            WHERE LENGTH(TRIM(message)) > 30 AND message NOT LIKE 'RT %' GROUP BY $G);
        UPDATE ${DEDUP_T}_dups SET message_id = message_id + $DUP_ID_OFFSET;
        INSERT INTO $DEDUP_T SELECT * FROM ${DEDUP_T}_dups;"
    NUM_DUPS=$(mysql -Ne "SELECT COUNT(*) FROM $DB.${DEDUP_T}_dups" 2>/dev/null)
    run deduplicate bash "$TESTS/clean_messages.sh" "${COMMON[@]}" -t $DEDUP_T --deduplicate
    check deduplicate "exactly one of each of the $NUM_DUPS planted duplicate pairs kept in ${DEDUP_T}_dedup" \
        eval '[ "${NUM_DUPS:-0}" -gt 0 ] && [ "$(mysql -Ne "SELECT COUNT(*) FROM $DB.${DEDUP_T}_dups p
            WHERE (SELECT COUNT(*) FROM $DB.${DEDUP_T}_dedup d
                   WHERE d.message_id IN (p.message_id, p.message_id - $DUP_ID_OFFSET)) = 1")" = "$NUM_DUPS" ]'

    run spam_filter bash "$TESTS/clean_messages.sh" "${COMMON[@]}" -t $T --spam_filter
    check spam_filter "${T}_nospam populated" table_nonempty "${T}_nospam"

    # Transformer embeddings (one layer, mean per message then per user) on a 20-user,
    # 5-message slice of the scratch table so it stays quick on CPU
    mysql "$DB" -e "DROP TABLE IF EXISTS $EMB_T; CREATE TABLE $EMB_T LIKE $T;
        INSERT INTO $EMB_T SELECT m.* FROM $T m
        JOIN (SELECT DISTINCT $G FROM $T ORDER BY $G LIMIT 20) u USING ($G)" && cap_messages $EMB_T 5
    # check_embeddings.py recomputes 8 users' embeddings from the model
    run transformer_emb eval 'bash "$TESTS/add_embeddings.sh" "${COMMON[@]}" -t $EMB_T \
            --emb_model $EMB_MODEL --emb_layers 5 --emb_table_name distilroberta &&
        "$PYTHON_BIN" "$TESTS/check_embeddings.py" $DB $EMB_T $G "$EMB_FEAT" $EMB_MODEL 5'
    check transformer_emb "768-dimension embedding feature table populated, matching recomputed embeddings" \
        eval '[ "$(num_feats "$EMB_FEAT")" = 768 ] && grep -q "^embeddings ok" "$OUT/transformer_emb.log"'
    # --emb_no_context (every token by itself) on 2 of those users, 2 messages each
    mysql "$DB" -e "DROP TABLE IF EXISTS $NOC_T; CREATE TABLE $NOC_T LIKE $EMB_T;
        INSERT INTO $NOC_T SELECT m.* FROM $EMB_T m
        JOIN (SELECT DISTINCT $G FROM $EMB_T ORDER BY $G LIMIT 2) u USING ($G)" && cap_messages $NOC_T 2
    run transformer_emb_no_context eval 'bash "$TESTS/add_embeddings.sh" "${COMMON[@]}" -t $NOC_T --no_context \
            --emb_model $EMB_MODEL --emb_layers 5 --emb_table_name distilroberta &&
        "$PYTHON_BIN" "$TESTS/check_embeddings.py" $DB $NOC_T $G "feat\$distilroberta\$${NOC_T}\$${G}" $EMB_MODEL 5 --no_context'
    check transformer_emb_no_context "embeddings match recomputed embeddings of single tokens" \
        grep -q "^embeddings ok" "$OUT/transformer_emb_no_context.log"
    # --emb_max_tokens (messages split into windows) on the same slice; the checker line must report split messages
    run transformer_emb_max_tokens eval 'bash "$TESTS/add_embeddings.sh" "${COMMON[@]}" -t $NOC_T --max_tokens 48 \
            --emb_model $EMB_MODEL --emb_layers 5 --emb_table_name distilroberta48 &&
        "$PYTHON_BIN" "$TESTS/check_embeddings.py" $DB $NOC_T $G "feat\$distilroberta48\$${NOC_T}\$${G}" $EMB_MODEL 5 --max_tokens 48'
    check transformer_emb_max_tokens "messages are split at 48 tokens, matching recomputed embeddings" \
        eval 'grep -q "^embeddings ok" "$OUT/transformer_emb_max_tokens.log" && grep -q "[1-9][0-9]* of them split" "$OUT/transformer_emb_max_tokens.log"'

    # Archetype similarities (--feat_archetype_similarity) with sentence-transformer embeddings: archetypes are the
    # mean embedding of a few prototype statements per construct (two from Varadarajan et al. 2024, two that should
    # relate to the blog authors' ages). Checked by recomputing every cosine (tests/check_archetypes.py) for: the
    # statements themselves (each nearest its own construct; similarity 1 to it with max pooling), the 20-user
    # slice's messages and users, and users with --archetype_centering.
    if "$PYTHON_BIN" -c "import sentence_transformers" > /dev/null 2>&1; then
        mysql "$DB" -e "DROP TABLE IF EXISTS $ARCH_T;
            CREATE TABLE $ARCH_T (message_id INT PRIMARY KEY, construct VARCHAR(32), message TEXT);
            INSERT INTO $ARCH_T VALUES
            (1, 'burden', 'The world would be a better place without me.'), (2, 'burden', 'I add nothing to the world.'),
            (3, 'burden', 'Things would be better if I was not here.'),
            (4, 'belong', 'I am alone.'), (5, 'belong', 'I do not fit in anywhere.'), (6, 'belong', 'Everyone hates me.'),
            (7, 'student', 'I have so much homework due this week.'), (8, 'student', 'Class was so boring today.'),
            (9, 'student', 'I need to study for my exams.'),
            (10, 'family', 'My kids kept me up all night.'), (11, 'family', 'We finally paid off the mortgage.'),
            (12, 'family', 'I had a long meeting at the office.')"
        # archetypes (per construct and per statement) and the 20-user slice (per message and per user)
        run archetype_emb bash -c "bash '$TESTS/add_embeddings.sh' ${COMMON[*]} -t $ARCH_T -c construct --sent \
                --emb_model $ST_MODEL --emb_table_name minilm \
            && bash '$TESTS/add_embeddings.sh' ${COMMON[*]} -t $ARCH_T -c message_id --sent \
                --emb_model $ST_MODEL --emb_table_name minilm \
            && bash '$TESTS/add_embeddings.sh' ${COMMON[*]} -t $EMB_T -c message_id --sent \
                --emb_model $ST_MODEL --emb_table_name minilm \
            && bash '$TESTS/add_embeddings.sh' ${COMMON[*]} -t $EMB_T -c user_id --sent \
                --emb_model $ST_MODEL --emb_table_name minilm \
            && '$PYTHON_BIN' '$TESTS/check_embeddings.py' $DB $EMB_T user_id 'feat\$minilm\$${EMB_T}\$user_id' $ST_MODEL -1 --sent"
        check archetype_emb "sentence-transformer tables for 4 archetypes, 12 statements and the 20-user slice, matching recomputed embeddings" eval \
            '[ "$(mysql -Ne "SELECT COUNT(DISTINCT group_id) FROM $DB.\`$ARCH_EMB\`")" = 4 ] && table_nonempty "$ARCH_STMT_EMB" \
            && table_nonempty "feat\$minilm\$${EMB_T}\$message_id" && table_nonempty "feat\$minilm\$${EMB_T}\$user_id" \
            && grep -q "^embeddings ok" "$OUT/archetype_emb.log"'
        # archetype_case NAME TABLE GROUP 'CHECK_OPTIONS' ['HELPER_OPTIONS']: runs the similarity, then checks it
        # against the embeddings
        archetype_case() {
            local name=$1 tbl=$2 grp=$3 copts=$4 hopts=$5 arc=arc
            [[ "$copts" == *"--pooling max"* ]] && arc=arcmax
            run $name bash "$TESTS/archetype_similarity.sh" -d $DB -t $tbl -c $grp -f "feat\$minilm\$${tbl}\$${grp}" \
                --archetypes "$ARCH_EMB" $hopts
            check $name "similarities match the recomputed cosines" eval \
                '"$PYTHON_BIN" "$TESTS/check_archetypes.py" $DB $tbl $grp "feat\$minilm\$${tbl}\$${grp}" "$ARCH_EMB" \
                    "feat\$${arc}_minil_cons\$${tbl}\$${grp}" $copts >> "$OUT/$name.log" 2>&1 \
                && tail -1 "$OUT/$name.log" | grep -q "archetype similarities ok"'
        }
        archetype_case archetype_self_mean $ARCH_T message_id "--self_match"
        archetype_case archetype_self_max $ARCH_T message_id "--self_match --pooling max" "--pooling max"
        archetype_case archetype_messages $EMB_T message_id ""
        archetype_case archetype_users $EMB_T user_id ""
        archetype_case archetype_users_centered $EMB_T user_id "--centering" "--centering"
    else
        for t in archetype_emb archetype_self_mean archetype_self_max archetype_messages archetype_users archetype_users_centered; do
            echo "=== $t"; skip $t "sentence_transformers not installed"
        done
    fi

    # Sentence-transformer embeddings (self-contained; builds and drops its own tables).
    # Attempted on any Python version: it works on 3.8 here, and a FAIL says more than a SKIP.
    echo "=== sentence_transformer"
    ST_LOG="$OUT/sentence_transformer.log"
    if ST_IGNORE_PY_VERSION=1 bash "$TESTS/sentence_transformer.sh" > "$ST_LOG" 2>&1; then
        if grep -q "^SKIP" "$ST_LOG"; then
            skip sentence_transformer "$(grep -m1 '^SKIP' "$ST_LOG" | sed 's/^SKIP: *//')"
        else
            pass sentence_transformer
        fi
    else
        fail sentence_transformer "$(grep -m1 '^FAIL' "$ST_LOG" | sed 's/^FAIL: *//')${ST_LOG:+; see $ST_LOG}"
    fi
fi

[ "$KEEP" -eq 1 ] || drop_scratch

echo
echo "Passed (${#PASSED[@]}): ${PASSED[*]}"
echo "Failed (${#FAILED[@]}):"
for f in "${FAILED[@]}"; do echo "  - $f"; done
echo "Skipped (${#SKIPPED[@]}):"
for s in "${SKIPPED[@]}"; do echo "  - $s"; done
echo "Logs and outputs: $OUT"
[ ${#FAILED[@]} -eq 0 ]
