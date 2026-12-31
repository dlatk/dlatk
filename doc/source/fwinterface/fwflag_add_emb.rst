.. _fwflag_emb_model:
============
--emb_model
============
Switch
======

--add_emb_feat

Description
===========

Adds a Huggingface Transformer feature table.

Argument and Default Value
==========================

Details
=======

Each whole message is one input to the model. A message longer than :doc:`fwflag_emb_max_tokens` (2,048 tokens by default) or the model's own limit, whichever is smaller, is split into windows of whole sentences, each starting at the sentence boundary that makes it overlap the previous window by closest to 64 tokens; only a sentence too long for a window is cut. A word in two windows gets the average of its two vectors. A message's embedding is the average over its words and the special tokens the model adds (e.g. BERT's [CLS] and [SEP]), and messages are then averaged to groups.

``--add_sent_emb_feat`` is for contrastively trained models (sentence-transformers, named after SentenceBERT). Despite the name it embeds whole messages, not sentences: it uses the model's own pooling and splits long messages in the same way, averaging the windows' embeddings weighted by the number of tokens each adds.

With ``--emb_no_context``, every word (token) is run by itself, like a static embedding, and all of a message's words are averaged, without the special tokens. This is for comparing with the contextual embeddings of the same model.

Other Switches
==============

Required Switches:

* :doc:`fwflag_d`, :doc:`fwflag_t` , :doc:`fwflag_c`

Optional Switches:

* :doc:`fwflag_emb_layers`
* :doc:`fwflag_emb_msg_aggregation`
* :doc:`fwflag_emb_layer_aggregation` 
* :doc:`fwflag_emb_max_tokens`

Example Commands
================

Creates a default BERT feature table.

.. code-block:: bash

	dlatkInterface.py -d dla_tutorial -t msgs -c user_id --add_emb_feat --emb_model bert-base-uncased
