.. _fwflag_feat_archetype_similarity:
===========================
--feat_archetype_similarity
===========================
Switch
======

--feat_archetype_similarity ARCHETYPE_FEAT_TABLE (alias: --archtype_similarity)

Description
===========

Creates a feature table of cosine similarities between each group of the ``-f`` embedding table and each
archetype: the average embedding of a few prototypical statements of a construct (Varadarajan et al., 2024,
"Archetypes and Entropy: Theory-Driven Extraction of Evidence for Suicide Risk", CLPsych).

Argument and Default Value
==========================

The archetype feature table, ``feat$<emb>$<archetype_msgs>$<construct_field>``. Prefix it with ``DB.``
(e.g. ``my_archetypes.feat$...``) when it is in a different database than ``-d``.

Details
=======

Put the archetype statements in a message table with a column naming each statement's construct, and
extract embeddings grouped by that column, so each construct's statements are averaged into one vector.
Extract the ``-f`` table with the **same model and layers** (the two tables must have identical feature
names). Sentence-transformer embeddings (``--add_sent_emb_feat``, see :doc:`../tutorials/tut_bert`) work
best, since they are trained for cosine similarity.

Similarities can be computed at any level (``-c message_id``, ``user_id``, ...). With ``-c user_id`` each
user's mean embedding is compared to each archetype.

Output table: ``feat$arc_<emb[:5]>_<construct_field[:4]>$<msgs>$<group>``, one feature per archetype with
the similarity in ``group_norm`` and the number of messages in the group (how many message embeddings
the group's vector pools; 1 at the message level) in ``value``. The names are truncated to stay under
MySQL's 64-character table name limit.

Each archetype's statements are pooled by :doc:`fwflag_archetype_pooling` (``mean`` by default).

Other Switches
==============

Required Switches:

* :doc:`fwflag_d`, :doc:`fwflag_c`, :doc:`fwflag_t`, :doc:`fwflag_f`

Optional Switches:

* :doc:`fwflag_archetype_centering`
* :doc:`fwflag_archetype_pooling`

Example Commands
================

.. code-block:: bash

	# archetype statements: arch_msgs(message_id, construct, message)
	dlatkInterface.py -d dla_tutorial -t arch_msgs -c construct \
	  --add_sent_emb_feat --emb_model sentence-transformers/all-MiniLM-L6-v2
	# messages, embedded with the same model
	dlatkInterface.py -d dla_tutorial -t msgs -c message_id \
	  --add_sent_emb_feat --emb_model sentence-transformers/all-MiniLM-L6-v2
	# similarity of every message to every archetype
	dlatkInterface.py -d dla_tutorial -t msgs -c message_id \
	  -f 'feat$<emb>$msgs$message_id' \
	  --feat_archetype_similarity 'feat$<emb>$arch_msgs$construct'
