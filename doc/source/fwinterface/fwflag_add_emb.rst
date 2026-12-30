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

Each sentence is run in a pair with the next one, and its words' vectors are averaged over the two inputs it is in. The vectors of the special tokens the model puts around a sentence (e.g. BERT's [CLS] and [SEP]) are included in the sentence's average. Sentences are then averaged to messages and messages to groups.

With ``--emb_no_context``, every word (token) is run by itself, like a static embedding, and all of a message's words are averaged, without the special tokens. This is for comparing with the contextual embeddings of the same model.

Other Switches
==============

Required Switches:

* :doc:`fwflag_d`, :doc:`fwflag_t` , :doc:`fwflag_c`

Optional Switches:

* :doc:`fwflag_emb_layers`
* :doc:`fwflag_emb_msg_aggregation`
* :doc:`fwflag_emb_layer_aggregation` 

Example Commands
================

Creates a default BERT feature table.

.. code-block:: bash

	dlatkInterface.py -d dla_tutorial -t msgs -c user_id --add_emb_feat --emb_model bert-base-uncased
