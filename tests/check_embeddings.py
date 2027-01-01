"""Checks an --add_emb_feat or --add_sent_emb_feat table (one layer, default aggregations) against the model itself (MySQL, via ~/.my.cnf).

Recomputes the embeddings of the first --n groups, one model input at a time: each whole message is one input, or
overlapping windows (FeatureExtractor.messageWindows) if it is too long. Then the mean over a message's words (first
averaging the vectors of a word in two windows) and special tokens ([CLS], </s>, ...), and over messages. --no_context
(for --emb_no_context) runs every token by itself instead, and leaves special tokens out of the mean. --sent (for
--add_sent_emb_feat; LAYER is ignored) averages the sentence-transformer's own embeddings of the windows, weighted by the
tokens each adds. --max_tokens is dlatk's --emb_max_tokens. The tokenizers library builds the inputs, so this doesn't rely on dlatk's own input ids or positions.
Prints PASS/FAIL lines and 'embeddings ok' when every check passes.

Usage: python3 check_embeddings.py DB MSG_TABLE GROUP_FIELD EMB_TABLE MODEL LAYER [--n 8] [--no_context | --sent] [--max_tokens 2048] [--message_field message]
"""
import argparse, os, sys
import numpy as np
import MySQLdb
import nltk
import torch
from transformers import AutoModel, AutoTokenizer
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from dlatk import textCleaner as tc
from dlatk.featureExtractor import FeatureExtractor

ap = argparse.ArgumentParser()
for a in ('db', 'msg_table', 'group_field', 'emb_table', 'model'):
    ap.add_argument(a)
ap.add_argument('layer', type=int)
ap.add_argument('--n', type=int, default=8)
ap.add_argument('--no_context', action='store_true')
ap.add_argument('--sent', action='store_true')
ap.add_argument('--max_tokens', type=int, default=2048)
ap.add_argument('--message_field', default='message')
args = ap.parse_args()

cur = MySQLdb.connect(db=args.db, read_default_file=os.path.expanduser('~/.my.cnf'), charset='utf8mb4').cursor()
tokenizer = AutoTokenizer.from_pretrained(args.model)
if args.sent:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(args.model, device='cpu').eval()
else:
    model = AutoModel.from_pretrained(args.model, output_hidden_states=True).eval()
backend = tokenizer.backend_tokenizer
backend.no_truncation() #some tokenizer files (e.g. all-MiniLM-L6-v2) set a length to cut and pad to
backend.no_padding()

config = (model[0].auto_model if args.sent else model).config
positions = getattr(config, 'max_position_embeddings', None) or -1 #RoBERTa-style models can't use the first two
if config.model_type in ('roberta', 'xlm-roberta', 'mpnet', 'camembert'): positions -= 2
maxToks = min([args.max_tokens, tokenizer.model_max_length] + ([positions] if positions > 0 else [])) - tokenizer.num_special_tokens_to_add()

def messageInputs(message):
    """the message's tokens (an Encoding without special tokens) and its windows"""
    sents = nltk.sent_tokenize(tc.removeNonUTF8(tc.treatNewlines(message.strip())))
    enc = backend.encode(' '.join(sents), add_special_tokens=False)
    if args.no_context:
        return enc, [(i, i+1) for i in range(len(enc.ids))]
    ends = np.cumsum([len(s) + 1 for s in sents]) #characters
    lengths = np.bincount(np.searchsorted(ends, [b - 1 for _, b in enc.offsets], side='right'), minlength=1) if enc.ids else []
    return enc, FeatureExtractor.messageWindows([int(n) for n in lengths if n], maxToks)

def messageVector(enc, windows):
    words, special, pooled, weights, prevEnd = [[] for _ in enc.ids], [], [], [], 0
    for start, end in windows:
        assert 0 < end - start <= maxToks and start <= prevEnd < end
        single = backend.post_process(enc) #to see which positions are special
        isSpecial = np.array(single.special_tokens_mask) == 1
        before = int(np.argmin(isSpecial))
        ids = single.ids[:before] + enc.ids[start:end] + single.ids[before+len(enc.ids):]
        inputs = {'input_ids': torch.tensor([ids]), 'attention_mask': torch.ones(1, len(ids), dtype=torch.long)}
        with torch.no_grad():
            if args.sent:
                pooled.append(model(inputs)['sentence_embedding'][0].numpy())
                weights.append(end - prevEnd)
            else:
                if 'token_type_ids' in tokenizer.model_input_names:
                    types = single.type_ids
                    inputs['token_type_ids'] = torch.tensor([types[:before] + enc.type_ids[start:end] + types[before+len(enc.ids):]])
                hidden = model(**inputs).hidden_states[args.layer][0].numpy()
                for k in range(end - start):
                    words[start+k].append(hidden[before+k])
                special.extend(list(hidden[:before]) + list(hidden[before+end-start:]))
        prevEnd = end
    assert prevEnd == len(enc.ids)
    if args.sent:
        vec = np.average(pooled, axis=0, weights=weights)
        return vec/np.linalg.norm(vec) if any(type(m).__name__ == 'Normalize' for m in model) else vec
    return np.mean([np.mean(w, axis=0) for w in words] + ([] if args.no_context else special), axis=0)

cur.execute('SELECT DISTINCT group_id FROM `%s` ORDER BY group_id LIMIT %d' % (args.emb_table, args.n))
groups = [g for g, in cur.fetchall()]
errs, numMsgs, numInputs, split = [], 0, 0, 0
for g in groups:
    cur.execute('SELECT `%s` FROM `%s` WHERE `%s` = %%s' % (args.message_field, args.msg_table, args.group_field), (g,))
    msgs = [(e, w) for e, w in (messageInputs(m) for m, in cur.fetchall() if m is not None) if w]
    numMsgs += len(msgs)
    numInputs += sum(len(w) for _, w in msgs)
    split += sum(len(w) > 1 for _, w in msgs)
    expected = np.mean([messageVector(e, w) for e, w in msgs], axis=0)
    cur.execute('SELECT feat, group_norm FROM `%s` WHERE group_id = %%s' % args.emb_table, (g,))
    out = {int(f[:-2]): float(v) for f, v in cur.fetchall()} #feat is the dimension + 'me' (mean over messages)
    errs.append(max(abs(out.get(k, np.inf) - v) for k, v in enumerate(expected)))
good = bool(errs) and max(errs) < 1e-4
print('%s embeddings match the ones recomputed for %d groups (%d messages, %d of them split, %d inputs; max difference %.2g)'
      % ('PASS' if good else 'FAIL', len(groups), numMsgs, split, numInputs, max(errs, default=np.inf)))
print('embeddings ok' if good else 'embedding check FAILED')
