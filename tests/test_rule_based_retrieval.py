"""Unit tests for the non-hardcoded senior-role retrieval supplement."""

from catalog.preprocessor import _build_embed_text
from catalog.schema import CatalogItem
from agent.nodes.retrieve import _senior_context_score, _supplement_senior_context


def _item(
    *,
    entity_id: str,
    name: str,
    description: str,
    test_type_keys: list[str],
    test_type_codes: list[str],
    job_levels: list[str],
) -> CatalogItem:
    return CatalogItem(
        entity_id=entity_id,
        name=name,
        url=f"https://www.shl.com/products/product-catalog/view/{entity_id}/",
        description=description,
        test_type_keys=test_type_keys,
        test_type_codes=test_type_codes,
        job_levels=job_levels,
        languages=[],
        duration_minutes=None,
        duration_raw="",
        remote_testing=False,
        adaptive_irt=False,
        embed_text="",
    )


def test_build_embed_text_adds_generic_category_keywords() -> None:
    text = _build_embed_text(
        "Leadership Questionnaire",
        "Assesses work style.",
        ["Personality & Behavior", "Competencies"],
        ["Executive"],
    ).lower()

    assert "assessment focus:" in text
    assert "personality" in text
    assert "competency" in text
    assert "leadership potential" in text


def test_senior_supplement_uses_metadata_not_exact_names() -> None:
    semantic_match = _item(
        entity_id="numeric-screen",
        name="Numerical Screen",
        description="Numerical reasoning for graduate intake.",
        test_type_keys=["Ability & Aptitude"],
        test_type_codes=["A"],
        job_levels=["Graduate"],
    )
    leadership_questionnaire = _item(
        entity_id="leadership-questionnaire",
        name="Leadership Questionnaire",
        description="Questionnaire for leadership potential and workplace behaviour.",
        test_type_keys=["Personality & Behavior"],
        test_type_codes=["P"],
        job_levels=["Director", "Executive", "Manager"],
    )
    competency_profile = _item(
        entity_id="competency-profile",
        name="Competency Profile",
        description="Maps behaviour to a competency benchmark for selection.",
        test_type_keys=["Competencies", "Personality & Behavior"],
        test_type_codes=["C", "P"],
        job_levels=["Executive", "Director"],
    )

    reranked = _supplement_senior_context(
        [semantic_match],
        [semantic_match, leadership_questionnaire, competency_profile],
        limit=3,
    )

    top_names = [item.name for item in reranked[:2]]
    assert "Leadership Questionnaire" in top_names
    assert "Competency Profile" in top_names
    assert _senior_context_score(leadership_questionnaire) > _senior_context_score(semantic_match)
