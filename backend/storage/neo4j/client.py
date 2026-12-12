from __future__ import annotations

from neo4j import Driver, GraphDatabase

from app.core.config import settings


def create_neo4j_driver(
    uri: str | None = None,
    username: str | None = None,
    password: str | None = None,
) -> Driver:
    """Create a Neo4j Driver from explicit args or validated settings."""
    if uri and username and password:
        return GraphDatabase.driver(uri, auth=(username, password))

    cfg_uri, cfg_user, cfg_pw, _db = settings.get_neo4j_credentials()
    return GraphDatabase.driver(
        uri or cfg_uri,
        auth=(username or cfg_user, password or cfg_pw),
    )


def verify_neo4j_connectivity(driver: Driver) -> None:
    """Verify AuraDB/Neo4j Bolt connectivity early."""
    driver.verify_connectivity()