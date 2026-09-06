"""
Neo4j Connection Lifecycle and Health Check Manager.

Manages connection pooling, credentials loading via environment variables,
graceful failure handling, and health inspection without exposing secrets.
"""

from __future__ import annotations

import logging
import os
import re
import time
from typing import Any

from neo4j import GraphDatabase, Driver, Session
from neo4j.exceptions import Neo4jError, ServiceUnavailable, AuthError

logger = logging.getLogger(__name__)


class Neo4jConnection:
    """Manages the Neo4j database driver and connection lifecycle."""

    def __init__(
        self,
        uri: str | None = None,
        username: str | None = None,
        password: str | None = None,
        database: str | None = None,
    ) -> None:
        self.uri = uri or os.getenv("NEO4J_URI", "bolt://localhost:7687")
        self.username = username or os.getenv("NEO4J_USERNAME", "neo4j")
        self.password = password or os.getenv("NEO4J_PASSWORD", "password")
        self.database = database or os.getenv("NEO4J_DATABASE", "neo4j")
        self._driver: Driver | None = None
        self._last_check_time: float = 0.0
        self._last_connect_status: bool = False

    @property
    def masked_uri(self) -> str:
        """Return URI with any credentials or sensitive parameters masked."""
        # Replace password in URI if present
        return re.sub(r"://([^:]+):([^@]+)@", r"://\1:****@", self.uri)

    def get_driver(self) -> Driver:
        """Get or initialize the Neo4j driver instance."""
        if self._driver is None:
            try:
                self._driver = GraphDatabase.driver(
                    self.uri,
                    auth=(self.username, self.password),
                    connection_timeout=1.0,
                    max_connection_lifetime=300,
                )
            except Exception as e:
                logger.warning(f"Failed to initialize Neo4j driver: {e}")
                raise
        return self._driver

    def is_connected(self) -> bool:
        """Quickly check if the Neo4j database is reachable (with failure caching)."""
        now = time.time()
        # If checked within last 5 seconds, return cached status
        if now - self._last_check_time < 5.0:
            return self._last_connect_status

        self._last_check_time = now
        try:
            driver = self.get_driver()
            driver.verify_connectivity()
            self._last_connect_status = True
            return True
        except Exception:
            self._last_connect_status = False
            return False

    def health_check(self) -> dict[str, Any]:
        """
        Perform a comprehensive health check.

        Verifies:
        - Connection availability
        - Authentication validity
        - Database accessibility
        - Basic query execution capability
        - Current node and relationship counts
        """
        result: dict[str, Any] = {
            "connected": False,
            "database": self.database,
            "uri": self.masked_uri,
            "node_count": 0,
            "relationship_count": 0,
            "error": None,
        }

        try:
            driver = self.get_driver()
            driver.verify_connectivity()

            with driver.session(database=self.database) as session:
                # Count nodes
                node_res = session.run("MATCH (n) RETURN count(n) AS c").single()
                node_count = node_res["c"] if node_res else 0

                # Count relationships
                rel_res = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()
                rel_count = rel_res["c"] if rel_res else 0

                result["connected"] = True
                result["node_count"] = node_count
                result["relationship_count"] = rel_count

        except (ServiceUnavailable, ConnectionRefusedError, OSError) as e:
            result["error"] = f"Neo4j service unavailable at {self.masked_uri}: {e}"
            logger.info(f"Neo4j offline: {result['error']}")
        except AuthError as e:
            result["error"] = f"Neo4j authentication failure for user '{self.username}': {e}"
            logger.warning(result["error"])
        except Neo4jError as e:
            result["error"] = f"Neo4j database error: {e}"
            logger.warning(result["error"])
        except Exception as e:
            result["error"] = f"Unexpected error connecting to Neo4j: {e}"
            logger.warning(result["error"])

        return result

    def execute_query(self, query: str, parameters: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """Execute a read/write Cypher query and return records as dictionaries."""
        driver = self.get_driver()
        with driver.session(database=self.database) as session:
            result = session.run(query, parameters or {})
            return [record.data() for record in result]

    def close(self) -> None:
        """Close driver connections."""
        if self._driver is not None:
            try:
                self._driver.close()
            except Exception as e:
                logger.debug(f"Error closing Neo4j driver: {e}")
            finally:
                self._driver = None

    def __enter__(self) -> Neo4jConnection:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
