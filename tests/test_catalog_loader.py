"""
tests/test_catalog_loader.py — Unit tests for catalog loading and preprocessing.
"""

import pytest
from pydantic import ValidationError

from catalog.loader import load_raw_catalog
from catalog.preprocessor import preprocess_catalog
from catalog.schema import CatalogItem


def test_load_returns_list(raw_catalog: list[dict]) -> None:
    """load_raw_catalog should return a non-empty list of dicts."""
    assert isinstance(raw_catalog, list)
    assert len(raw_catalog) > 0
    assert isinstance(raw_catalog[0], dict)


def test_load_count_matches_expected(raw_catalog: list[dict]) -> None:
    """The provided SHL catalog contains exactly 377 items."""
    assert len(raw_catalog) == 377


def test_preprocessor_returns_catalog_items(catalog_items: list[CatalogItem]) -> None:
    """preprocess_catalog should yield valid CatalogItem instances."""
    assert isinstance(catalog_items, list)
    assert len(catalog_items) > 0
    for item in catalog_items:
        assert isinstance(item, CatalogItem)
        assert item.name.strip() != ""
        assert item.url.strip() != ""


def test_preprocessor_excludes_packaged_solutions(raw_catalog: list[dict], catalog_items: list[CatalogItem]) -> None:
    """Packaged solutions should be removed from the effective catalog."""
    assert len(catalog_items) < len(raw_catalog)
    urls = {item.url for item in catalog_items}
    assert "https://www.shl.com/products/product-catalog/view/customer-service-phone-solution/" not in urls
    assert "https://www.shl.com/products/product-catalog/view/entry-level-sales-solution/" not in urls


def test_url_format_valid(catalog_items: list[CatalogItem]) -> None:
    """All generated URLs must point to the SHL domain."""
    for item in catalog_items:
        assert item.url.startswith("https://www.shl.com/")


def test_test_type_codes_mapped(catalog_items: list[CatalogItem]) -> None:
    """Test type codes should be mapped to single letters from the allowed set."""
    allowed_codes = {"A", "B", "C", "D", "E", "K", "P", "S"}
    for item in catalog_items:
        # Some items might genuinely not map to any code if they have no categories
        if item.test_type_codes:
            for code in item.test_type_codes:
                assert code in allowed_codes


def test_embed_text_non_empty(catalog_items: list[CatalogItem]) -> None:
    """Embed text must be populated and contain the item name."""
    for item in catalog_items:
        assert isinstance(item.embed_text, str)
        assert len(item.embed_text) > 0
        assert item.name in item.embed_text


def test_duration_parsing() -> None:
    """Test the internal _parse_duration logic via preprocess_catalog."""
    raw = [
        {
            "id": "1",
            "name": "T1",
            "url": "https://www.shl.com/1",
            "duration": "Approximate Completion Time in minutes = 30",
        },
        {
            "id": "2",
            "name": "T2",
            "url": "https://www.shl.com/2",
            "duration": "15 minutes",
        },
        {
            "id": "3",
            "name": "T3",
            "url": "https://www.shl.com/3",
            "duration": "Untimed",
        },
    ]
    items = preprocess_catalog(raw)
    assert items[0].duration_minutes == 30
    assert items[1].duration_minutes == 15
    assert items[2].duration_minutes is None


def test_no_none_urls() -> None:
    """A missing or None URL should fail validation, so it shouldn't appear in the output."""
    raw = [
        {"id": "1", "name": "Valid", "url": "https://www.shl.com/ok"},
        {"id": "2", "name": "No URL", "url": None},
        {"id": "3", "name": "Empty URL", "url": ""},
        {"id": "4", "name": "Bad Domain", "url": "http://example.com"},
    ]
    items = preprocess_catalog(raw)
    assert len(items) == 1
    assert items[0].name == "Valid"
