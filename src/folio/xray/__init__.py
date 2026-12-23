"""Authoritative entity lookup, disambiguation, and micro-batch API."""

from folio.xray.batches import commit_batch, fetch_batch
from folio.xray.disambiguate import (
    cluster_and_flag_conflicts,
    disambiguate_book_entities,
    export_entities_yaml,
    extract_surname_key,
    import_entities_yaml,
)
from folio.xray.notability import is_common_knowledge_entity
from folio.xray.wikidata import (
    WikidataCache,
    WikidataClient,
    WikidataEntry,
    enrich_book_entities,
    format_lifespan,
)

__all__ = [
    "WikidataCache",
    "WikidataClient",
    "WikidataEntry",
    "cluster_and_flag_conflicts",
    "commit_batch",
    "disambiguate_book_entities",
    "enrich_book_entities",
    "export_entities_yaml",
    "extract_surname_key",
    "fetch_batch",
    "format_lifespan",
    "import_entities_yaml",
    "is_common_knowledge_entity",
]
