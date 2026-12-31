#!/usr/bin/env bash
# Transformer embedding features (--add_emb_feat, or --add_sent_emb_feat with --sent): message embeddings averaged per group.
# Writes feat$<EMB_TABLE_NAME>$<TABLE>$<GROUP_FIELD> when --emb_table_name is given.
source "$(dirname "$0")/common.sh"
USAGE="-d <DB> -t <TABLE> -c <GROUP_FIELD> [-e <ENGINE>] [--emb_model <MODEL> (default distilroberta-base)] [--emb_layers '<LAYERS>'] [--emb_table_name <NAME>] [--max_tokens <N>] [--no_context] [--sent]"

EMB_MODEL=distilroberta-base
while [ $# -gt 0 ]; do
    case $1 in
        --emb_model) EMB_MODEL=$2; shift 2 ;;
        --emb_layers) EMB_LAYERS=$2; shift 2 ;;
        --emb_table_name) EMB_NAME=$2; shift 2 ;;
        --max_tokens) MAX_TOKENS=$2; shift 2 ;;
        --no_context) NO_CONTEXT=1; shift ;;
        --sent) SENT=1; shift ;;
        *) parse_common "$@" || usage_exit; shift $SHIFT ;;
    esac
done
require DATABASE TABLE GROUP_FIELD

dlatk -e $ENGINE -d $DATABASE -t $TABLE -c $GROUP_FIELD $([ -n "$SENT" ] && echo --add_sent_emb_feat || echo --add_emb_feat) --emb_model $EMB_MODEL \
    ${EMB_LAYERS:+--emb_layers $EMB_LAYERS} ${EMB_NAME:+--emb_table_name $EMB_NAME} ${NO_CONTEXT:+--emb_no_context} ${MAX_TOKENS:+--emb_max_tokens $MAX_TOKENS}
