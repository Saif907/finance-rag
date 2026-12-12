import pytest

from app.core.config import Settings


def test_settings_normalizes_blank_strings_to_none() -> None:
    cfg = Settings(
        _env_file=None,
        NEO4J_URI="   ",
        NEO4J_USERNAME="",
        NEO4J_PASSWORD=None,
        QDRANT_URL="",
    )
    assert cfg.NEO4J_URI is None
    assert cfg.NEO4J_USERNAME is None
    assert cfg.QDRANT_URL is None
    assert cfg.neo4j_is_configured is False

    with pytest.raises(ValueError, match="NEO4J_URI"):
        cfg.get_neo4j_credentials()


def test_settings_returns_valid_neo4j_credentials() -> None:
    cfg = Settings(
        _env_file=None,
        NEO4J_URI="neo4j+s://example.databases.neo4j.io",
        NEO4J_USERNAME="neo4j",
        NEO4J_PASSWORD="secret",
        NEO4J_DATABASE="neo4j",
    )
    assert cfg.neo4j_is_configured is True
    assert cfg.get_neo4j_credentials() == (
        "neo4j+s://example.databases.neo4j.io",
        "neo4j",
        "secret",
        "neo4j",
    )