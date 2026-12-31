.. _fwflag_emb_max_tokens:
================
--emb_max_tokens
================
Switch
======

--emb_max_tokens N

Description
===========

Sets the longest input, in tokens, given to the model by ``--add_emb_feat`` and ``--add_sent_emb_feat``.

Argument and Default Value
==========================

Default: 2048

Details
=======

N counts the special tokens the model adds. If the model's own limit is smaller (e.g. 512 for BERT and RoBERTa), that is used instead; dlatk prints the length it uses. Longer messages are split into overlapping windows (see :doc:`fwflag_add_emb`), so no text is dropped.

A larger N gives the words of long messages more context, but takes longer. When comparing models, give them all the same N, so they see the same amount of context. With ``--emb_no_context`` N has no effect, as every token is run by itself.

The maximum used to be 512 for ``--add_emb_feat``. dlatk prints a warning at the first message this changes; ``--emb_max_tokens 512`` goes back to the old maximum.

Memory use depends little on N: batches have at most ``--batch_size`` inputs (default 32), and fewer when the inputs are longer than 512 tokens (e.g. 8 of 2,048 tokens). An input longer than ``--batch_size`` times 512 tokens is run by itself.

Other Switches
==============

Required Switches:

* :doc:`fwflag_d`, :doc:`fwflag_t` , :doc:`fwflag_c`
* :doc:`fwflag_add_emb`

Optional Switches:

* :doc:`fwflag_emb_model`
* :doc:`fwflag_emb_layers`

Example Commands
================

Embeds messages with up to 4,096 tokens at once; longer ones are split.

.. code-block:: bash

	dlatkInterface.py -d dla_tutorial -t msgs -c user_id --add_emb_feat --emb_model answerdotai/ModernBERT-base --emb_class auto --emb_max_tokens 4096
