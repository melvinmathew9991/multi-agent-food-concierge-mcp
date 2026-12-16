"""The services one MCP server runs on, built from settings or handed in by tests."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from food_concierge.config import Settings
from food_concierge.errors import ConfigError
from food_concierge.models.embeddings import get_embedder
from food_concierge.models.structured import get_structured_model
from food_concierge.services.allergens import AllergenService
from food_concierge.services.catalog import CatalogService
from food_concierge.services.constraints import ConstraintService
from food_concierge.services.nutrition import NutritionService
from food_concierge.services.query_extraction import Extraction, QueryExtractor
from food_concierge.services.relevance import WEAK_SCORES, MenuWords
from food_concierge.services.retrieval import PRODUCTION, RetrievalConfig, Retriever
from food_concierge.services.search import Searcher, SearchService
from food_concierge.services.vision import VisionService, build_vision_service
from food_concierge.storage.catalog_db import CATALOG_DB, CatalogStore
from food_concierge.storage.indexes import INDEX_DIR, load_indexes

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Services:
    store: CatalogStore
    catalog: CatalogService
    allergens: AllergenService
    nutrition: NutritionService
    constraints: ConstraintService
    search: SearchService
    vision: VisionService | None  # None when no provider has a vision model: photos are then refused
    settings: Settings
    reader: QueryExtractor | None = None  # None without a structured-output model: read_request reads by rules only

    @classmethod
    def over(
        cls,
        store: CatalogStore,
        searcher: Searcher,
        settings: Settings,
        *,
        retrieval: RetrievalConfig | None = None,
        vision: VisionService | None = None,
        weak_score: float | None = None,
        reader: QueryExtractor | None = None,
    ) -> Services:
        catalog = CatalogService(store)
        return cls(
            store=store,
            catalog=catalog,
            allergens=AllergenService(store),
            nutrition=NutritionService(store),
            constraints=ConstraintService(store),
            # The stack's k is replaced per request.
            search=SearchService(
                catalog,
                searcher,
                retrieval or PRODUCTION,
                settings,
                MenuWords(store.doc_texts().values()),
                weak_score,
            ),
            vision=vision,
            settings=settings,
            reader=reader,
        )


def build_services(settings: Settings) -> Services:
    """The built catalog and indexes under ``processed_dir``, the configured embedder, and vision if configured.

    Raises ``NotReadyError`` when the catalog or indexes haven't been built (``python -m food_concierge.flows build``).
    """
    store = CatalogStore(settings.processed_dir / CATALOG_DB)
    embedder = get_embedder(settings)
    retriever = Retriever(store, load_indexes(store, embedder, settings.processed_dir / INDEX_DIR), embedder)
    try:
        vision = build_vision_service(settings)
    except ConfigError:
        logger.warning("no vision model configured; describe_image will ask for words instead")
        vision = None
    try:
        reader: QueryExtractor | None = QueryExtractor(get_structured_model(Extraction, "router", settings))
    except ConfigError:
        logger.warning("no structured-output model configured; read_request will read by rules only")
        reader = None
    weak_score = WEAK_SCORES.get(embedder.fingerprint.model)
    return Services.over(store, retriever, settings, vision=vision, weak_score=weak_score, reader=reader)
