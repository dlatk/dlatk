"""Checks an --add_emb_feat table (one layer, default aggregations) against the model itself (MySQL, via ~/.my.cnf).

Recomputes the embeddings of the first --n groups, one model input at a time: messages split into sentences, each
sentence run in a pair with the next one, each word's vector averaged over the two inputs its sentence is in, then the
mean over a sentence's words and the special tokens around it ([CLS], </s>, ...), over sentences, and over messages.
--no_context (for --emb_no_context) runs every token by itself instead, and leaves special tokens out of the mean. The tokenizers library builds the inputs and
says which positions are words, so this doesn't rely on dlatk's own input ids or positions.
Prints PASS/FAIL lines and 'embeddings ok' when every check passes.

Usage: python3 check_embeddings.py DB MSG_TABLE GROUP_FIELD EMB_TABLE MODEL LAYER [--n 8] [--no_context] [--message_field message]
"""
import argparse, os, sys
import numpy as np
import MySQLdb
import nltk
import torch
from transformers import AutoModel, AutoTokenizer
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from dlatk import textCleaner as tc

ap = argparse.ArgumentParser()
for a in ('db', 'msg_table', 'group_field', 'emb_table', 'model'):
    ap.add_argument(a)
ap.add_argument('layer', type=int)
ap.add_argument('--n', type=int, default=8)
ap.add_argument('--no_context', action='store_true')
ap.add_argument('--message_field', default='message')
args = ap.parse_args()

cur = MySQLdb.connect(db=args.db, read_default_file=os.path.expanduser('~/.my.cnf'), charset='utf8mb4').cursor()
tokenizer = AutoTokenizer.from_pretrained(args.model)
model = AutoModel.from_pretrained(args.model, output_hidden_states=True).eval()
maxToks = tokenizer.max_len_sentences_pair//2
backend = tokenizer.backend_tokenizer
backend.no_truncation() #some tokenizer files (e.g. all-MiniLM-L6-v2) set a length to cut and pad to
backend.no_padding()

def segments(message):
    """the message's sentences as tokenizers Encodings, overlong ones split"""
    segs = []
    for sent in nltk.sent_tokenize(tc.removeNonUTF8(tc.treatNewlines(message.strip()))):
        enc = backend.encode(sent, add_special_tokens=False)
        enc.truncate(1 if args.no_context else maxToks)
        segs.extend(e for e in [enc] + enc.overflowing if len(e.ids))
    return segs

def run(first, second=None):
    """the layer's vectors for one model input: (first segment and the special tokens around it, which are words, second's words)"""
    enc = backend.post_process(first, second)
    inputs = {'input_ids': torch.tensor([enc.ids])}
    if 'token_type_ids' in tokenizer.model_input_names:
        inputs['token_type_ids'] = torch.tensor([enc.type_ids])
    with torch.no_grad():
        hidden = model(**inputs).hidden_states[args.layer][0].numpy()
    words = np.flatnonzero(np.array(enc.special_tokens_mask) == 0)
    assert len(words) == len(first.ids) + (len(second.ids) if second else 0)
    end = words[len(first.ids)] if second else len(enc.ids)
    return hidden[:end].copy(), words[:len(first.ids)], hidden[words[len(first.ids):]]

def messageVector(segs):
    sents, prev = [], None
    for i in range(len(segs)):
        vecs, words, second = run(segs[i], segs[i+1] if i+1 < len(segs) and not args.no_context else None)
        if prev is not None and len(prev):
            vecs[words] = (vecs[words] + prev)/2
        sents.append((vecs[words] if args.no_context else vecs).mean(axis=0))
        prev = second
    return np.mean(sents, axis=0)

cur.execute('SELECT DISTINCT group_id FROM `%s` ORDER BY group_id LIMIT %d' % (args.emb_table, args.n))
groups = [g for g, in cur.fetchall()]
errs, numInputs = [], 0
for g in groups:
    cur.execute('SELECT `%s` FROM `%s` WHERE `%s` = %%s' % (args.message_field, args.msg_table, args.group_field), (g,))
    msgs = [s for s in (segments(m) for m, in cur.fetchall() if m is not None) if s]
    numInputs += sum(len(s) for s in msgs)
    expected = np.mean([messageVector(s) for s in msgs], axis=0)
    cur.execute('SELECT feat, group_norm FROM `%s` WHERE group_id = %%s' % args.emb_table, (g,))
    out = {int(f[:-2]): float(v) for f, v in cur.fetchall()} #feat is the dimension + 'me' (mean over messages)
    errs.append(max(abs(out.get(k, np.inf) - v) for k, v in enumerate(expected)))
good = bool(errs) and max(errs) < 1e-4
print('%s embeddings match the ones recomputed for %d groups (%d inputs; max difference %.2g)'
      % ('PASS' if good else 'FAIL', len(groups), numInputs, max(errs, default=np.inf)))
print('embeddings ok' if good else 'embedding check FAILED')
