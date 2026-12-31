"""Loading real documents into the index.

The bundled corpus in ``corpus.py`` exists so the tests and the offline demo run with no
network. Everything in this package is for real records: PubMed through NCBI's API, or a
file the operator supplies.
"""

from .pubmed import PubMedClient, PubMedError, parse_articles

__all__ = ["PubMedClient", "PubMedError", "parse_articles"]
