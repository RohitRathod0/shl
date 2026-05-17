"""
tests/test_hard_filter.py — Unit tests for deterministic filtering logic.
"""

from catalog.schema import CatalogItem
from retrieval.hard_filter import FilterCriteria, apply_filters


def test_job_level_filter_entry_level(catalog_items: list[CatalogItem]) -> None:
    criteria = FilterCriteria(job_levels=["Entry-Level"])
    results = apply_filters(catalog_items, criteria)
    
    assert len(results) > 0
    for item in results:
        # Check case-insensitive match
        levels_lower = [lvl.lower() for lvl in item.job_levels]
        assert "entry-level" in levels_lower


def test_language_filter_spanish(catalog_items: list[CatalogItem]) -> None:
    criteria = FilterCriteria(required_languages=["Spanish"])
    results = apply_filters(catalog_items, criteria)
    
    assert len(results) > 0
    for item in results:
        langs_lower = " ".join([lang.lower() for lang in item.languages])
        assert "spanish" in langs_lower


def test_type_code_filter_personality(catalog_items: list[CatalogItem]) -> None:
    criteria = FilterCriteria(test_type_codes=["P"])
    results = apply_filters(catalog_items, criteria)
    
    assert len(results) > 0
    for item in results:
        assert "P" in item.test_type_codes


def test_duration_filter(catalog_items: list[CatalogItem]) -> None:
    criteria = FilterCriteria(max_duration_minutes=15)
    results = apply_filters(catalog_items, criteria)
    
    assert len(results) > 0
    for item in results:
        # Items with None duration are allowed to pass
        if item.duration_minutes is not None:
            assert item.duration_minutes <= 15


def test_empty_criteria_returns_all(catalog_items: list[CatalogItem]) -> None:
    criteria = FilterCriteria()
    results = apply_filters(catalog_items, criteria)
    assert len(results) == len(catalog_items)


def test_impossible_filter_fallback(catalog_items: list[CatalogItem]) -> None:
    # A criteria that no item will match
    criteria = FilterCriteria(
        job_levels=["NoSuchLevel"],
        required_languages=["Klingon"],
    )
    # Should fall back to full list, not empty
    results = apply_filters(catalog_items, criteria)
    assert len(results) == len(catalog_items)


def test_combined_filters(catalog_items: list[CatalogItem]) -> None:
    criteria = FilterCriteria(
        job_levels=["Graduate"],
        test_type_codes=["A"],
    )
    results = apply_filters(catalog_items, criteria)
    
    for item in results:
        levels_lower = [lvl.lower() for lvl in item.job_levels]
        assert "graduate" in levels_lower
        assert "A" in item.test_type_codes
