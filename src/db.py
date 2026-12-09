from __future__ import annotations

from typing import TYPE_CHECKING, Any

from neo4j import READ_ACCESS, GraphDatabase, Query

if TYPE_CHECKING:
    from src.config import Settings


class GraphDB:
    def __init__(self, uri: str, user: str, password: str):
        self._driver = GraphDatabase.driver(uri, auth=(user, password))

    @classmethod
    def from_settings(cls, s: Settings) -> GraphDB:
        return cls(s.neo4j_uri, s.neo4j_user, s.neo4j_password)

    def run(self, query: str, **params: Any) -> list[dict]:
        with self._driver.session() as session:
            return [r.data() for r in session.run(query, **params)]

    def run_read(
        self, query: str, timeout_s: float = 10.0, **params: Any
    ) -> list[dict]:
        with self._driver.session(default_access_mode=READ_ACCESS) as session:
            result = session.run(Query(query, timeout=timeout_s), **params)
            return [r.data() for r in result]

    def close(self) -> None:
        self._driver.close()
