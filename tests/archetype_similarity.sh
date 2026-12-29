#!/usr/bin/env bash
# Archetype similarities (--feat_archetype_similarity): cosine similarity of each group of the -f embedding table to
# each archetype (an archetype table extracted with the same model, grouped by construct).
# Writes feat$arc_<emb[:5]>_<construct_field[:4]>$<TABLE>$<GROUP_FIELD> (arcmax_ with --pooling max).
source "$(dirname "$0")/common.sh"
USAGE="-d <DB> -t <TABLE> -c <GROUP_FIELD> -f <EMB_TABLE> --archetypes <ARCHETYPE_EMB_TABLE> [-e <ENGINE>] [--pooling mean|max] [--centering]"

while [ $# -gt 0 ]; do
    case $1 in
        --archetypes) ARCH=$2; shift 2 ;;
        --pooling) POOLING=$2; shift 2 ;;
        --centering) CENTERING=1; shift ;;
        *) parse_common "$@" || usage_exit; shift $SHIFT ;;
    esac
done
require DATABASE TABLE GROUP_FIELD FEAT_TABLES ARCH

dlatk -e $ENGINE -d $DATABASE -t $TABLE -c $GROUP_FIELD -f $FEAT_TABLES --feat_archetype_similarity "$ARCH" \
    ${POOLING:+--archetype_pooling $POOLING} ${CENTERING:+--archetype_centering}
