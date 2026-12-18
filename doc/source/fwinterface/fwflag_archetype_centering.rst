.. _fwflag_archetype_centering:
======================
--archetype_centering
======================
Switch
======

--archetype_centering

Description
===========

With :doc:`fwflag_feat_archetype_similarity`, subtract the mean of the ``-f`` vectors from both the ``-f``
vectors and the archetype vectors before computing cosine similarity.

Argument and Default Value
==========================

Off by default: raw cosine similarity, as in Varadarajan et al. (2024) and as sentence-transformer
embeddings are trained for.

Details
=======

Centering removes the direction all texts share, which can help with embeddings whose vectors all point
roughly the same way (e.g. raw transformer layers from ``--add_emb_feat``).

Other Switches
==============

Required Switches:

* :doc:`fwflag_feat_archetype_similarity`
