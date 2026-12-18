.. _fwflag_archetype_pooling:
====================
--archetype_pooling
====================
Switch
======

--archetype_pooling {mean,max}

Description
===========

With :doc:`fwflag_feat_archetype_similarity`, how each archetype's prototype statements are pooled into one
similarity score.

Argument and Default Value
==========================

``mean`` (default): similarity to the mean of the statement embeddings, which is the archetype table itself
(embeddings extracted with ``-c <construct_field>``). This is the approach of Varadarajan et al. (2024).

``max``: similarity to the closest single statement. Useful when an archetype's statements describe distinct
facets, so text matching any one of them counts as evidence.

Details
=======

``max`` reads statement-level archetype embeddings from ``feat$<emb>$<archetype_msgs>$message_id`` (same
database as the archetype table; the message id field follows ``--messageid_field``), so also extract the
archetype message table with ``-c message_id``. Statements are mapped to archetypes through the archetype
message table's construct column (the group field in the archetype table name). The output table is named
``feat$arcmax_...`` instead of ``feat$arc_...`` so both can coexist.

Averaging the per-statement similarities is not offered: for normalized (sentence-transformer) embeddings it
ranks groups the same as ``mean``.

Other Switches
==============

Required Switches:

* :doc:`fwflag_feat_archetype_similarity`

Example Commands
================

.. code-block:: bash

	dlatkInterface.py -d dla_tutorial -t arch_msgs -c message_id \
	  --add_sent_emb_feat --emb_model sentence-transformers/all-MiniLM-L6-v2
	dlatkInterface.py -d dla_tutorial -t msgs -c message_id \
	  -f 'feat$<emb>$msgs$message_id' \
	  --feat_archetype_similarity 'feat$<emb>$arch_msgs$construct' --archetype_pooling max
