"""Real-footage corpus data model.

The CLIP-backed index lives in ``vicp.core.corpus.search`` and is imported
explicitly by callers: importing this package must stay cheap (no torch).
"""

from vicp.core.corpus.models import Corpus, CorpusClip

__all__ = ["Corpus", "CorpusClip"]
