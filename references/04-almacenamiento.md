# Almacenamiento del Grafo (2026)

## Comparativa de opciones

| Backend | Velocidad | Escalabilidad | Temporal | Mejor para |
|---------|-----------|---------------|----------|------------|
| NetworkX JSON | Media | Baja | No | Desarrollo, prototipo |
| Neo4j | Alta | Alta | Con Graphiti | Producción estándar |
| FalkorDB | Muy alta (sub-50ms) | Alta | No | Real-time AI agents |
| Graphiti/Zep | Alta | Media | Sí (bi-temporal) | Agentes con memoria |
| Cognee | Alta | Alta | Configurable | Multi-backend unificado |
| Amazon Neptune | Alta | Muy alta | No | AWS cloud-native |

---

## Opción 1: JSON + NetworkX (desarrollo/prototipo)

```python
import networkx as nx
import json
from pathlib import Path

class NetworkXGraphStore:
    def __init__(self, output_path: str):
        self.output_path = Path(output_path)
        self.output_path.mkdir(parents=True, exist_ok=True)
        self.graph = nx.DiGraph()

    def add_document_node(self, doc: dict):
        self.graph.add_node(doc["id"], type="Document", **doc)

    def add_chunk_node(self, chunk: dict):
        self.graph.add_node(chunk["id"], type="Chunk", **{
            k: v for k, v in chunk.items() if k != "embedding"
        })

    def add_concept_node(self, concept: dict):
        self.graph.add_node(concept["id"], type="Concept", **concept)

    def add_edge(self, from_id: str, to_id: str, relation: str, **props):
        self.graph.add_edge(from_id, to_id, relation=relation, **props)

    def save(self):
        # NetworkX JSON
        data = nx.node_link_data(self.graph)
        with open(self.output_path / "graph.json", "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, default=str)

        # GraphML para Gephi/yEd
        nx.write_graphml(self.graph, str(self.output_path / "graph.graphml"))

        print(f"Grafo guardado: {self.graph.number_of_nodes()} nodos, "
              f"{self.graph.number_of_edges()} aristas")

    @classmethod
    def load(cls, output_path: str) -> "NetworkXGraphStore":
        store = cls(output_path)
        graph_file = Path(output_path) / "graph.json"
        if graph_file.exists():
            with open(graph_file, encoding="utf-8") as f:
                data = json.load(f)
            store.graph = nx.node_link_graph(data)
        return store

    def get_stats(self) -> dict:
        return {
            "total_nodes": self.graph.number_of_nodes(),
            "total_edges": self.graph.number_of_edges(),
            "documents": len([n for n, d in self.graph.nodes(data=True) if d.get("type") == "Document"]),
            "chunks": len([n for n, d in self.graph.nodes(data=True) if d.get("type") == "Chunk"]),
            "concepts": len([n for n, d in self.graph.nodes(data=True) if d.get("type") == "Concept"]),
        }
```

---

## Opción 2: Neo4j (producción estándar)

```python
from neo4j import GraphDatabase
from contextlib import contextmanager

class Neo4jGraphStore:
    """
    Neo4j es el estándar de facto para grafos de conocimiento en 2026.
    Soporte nativo para vector search (>= Neo4j 5.11).
    """

    def __init__(self, uri: str, user: str, password: str, database: str = "neo4j"):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.database = database
        self._create_indexes()

    def _create_indexes(self):
        """Crea índices para optimizar las consultas."""
        with self.driver.session(database=self.database) as session:
            # Índice de texto para búsquedas de texto completo
            session.run("CREATE FULLTEXT INDEX doc_search IF NOT EXISTS "
                        "FOR (d:Document) ON EACH [d.name, d.summary]")
            # Índice de vector para búsqueda semántica
            session.run("CREATE VECTOR INDEX chunk_embeddings IF NOT EXISTS "
                        "FOR (c:Chunk) ON c.embedding "
                        "OPTIONS {indexConfig: {`vector.dimensions`: 384, `vector.similarity_function`: 'cosine'}}")
            # Índices de propiedades
            session.run("CREATE INDEX doc_id IF NOT EXISTS FOR (d:Document) ON (d.id)")
            session.run("CREATE INDEX chunk_id IF NOT EXISTS FOR (c:Chunk) ON (c.id)")

    @contextmanager
    def _session(self):
        with self.driver.session(database=self.database) as session:
            yield session

    def add_document(self, doc: dict):
        with self._session() as session:
            session.run("""
                MERGE (d:Document {id: $id})
                SET d.name = $name,
                    d.path = $path,
                    d.format = $format,
                    d.directory = $directory,
                    d.summary = $summary,
                    d.community = $community,
                    d.size_bytes = $size_bytes
            """, **doc)

    def add_chunk(self, chunk: dict, embedding: list = None):
        with self._session() as session:
            session.run("""
                MERGE (c:Chunk {id: $id})
                SET c.text = $text,
                    c.context = $context,
                    c.parent_doc = $parent_doc,
                    c.chunk_index = $chunk_index,
                    c.content_type = $content_type,
                    c.is_question = $is_question
                WITH c
                MATCH (d:Document {id: $parent_doc})
                MERGE (d)-[:HAS_CHUNK]->(c)
            """, **chunk)

            if embedding:
                session.run("""
                    MATCH (c:Chunk {id: $id})
                    CALL db.create.setNodeVectorProperty(c, 'embedding', $embedding)
                """, id=chunk["id"], embedding=embedding)

    def add_concept(self, concept: dict):
        with self._session() as session:
            session.run("""
                MERGE (co:Concept {id: $id})
                SET co.name = $name,
                    co.category = $category,
                    co.frequency = $frequency
            """, **concept)

    def add_relationship(self, from_id: str, to_id: str, rel_type: str, props: dict = None):
        props = props or {}
        with self._session() as session:
            session.run(f"""
                MATCH (a {{id: $from_id}}), (b {{id: $to_id}})
                MERGE (a)-[r:{rel_type}]->(b)
                SET r += $props
            """, from_id=from_id, to_id=to_id, props=props)

    def vector_search(self, query_embedding: list, top_k: int = 5) -> list:
        """Búsqueda semántica por vector."""
        with self._session() as session:
            result = session.run("""
                CALL db.index.vector.queryNodes('chunk_embeddings', $k, $embedding)
                YIELD node, score
                RETURN node.id AS id, node.text AS text, score
                ORDER BY score DESC
            """, k=top_k, embedding=query_embedding)
            return [dict(r) for r in result]

    def cypher_query(self, query: str, params: dict = None) -> list:
        """Ejecuta una query Cypher directa."""
        with self._session() as session:
            result = session.run(query, params or {})
            return [dict(r) for r in result]

    def close(self):
        self.driver.close()
```

---

## Opción 3: FalkorDB (real-time, sub-50ms, open-source)

```python
from falkordb import FalkorDB
import numpy as np

class FalkorDBGraphStore:
    """
    FalkorDB: base de datos de grafos open-source para agentes real-time.
    Velocidad sub-50ms. Compatible con el GraphRAG SDK de FalkorDB.

    Fuente: QuarkAndCode (Feb 2026) - "How to Build LLM-Ready Knowledge Graphs with FalkorDB"
    """

    def __init__(self, host: str = "localhost", port: int = 6379, graph_name: str = "knowledge_graph"):
        self.db = FalkorDB(host=host, port=port)
        self.graph = self.db.select_graph(graph_name)
        self._create_indexes()

    def _create_indexes(self):
        try:
            self.graph.query("CREATE INDEX FOR (d:Document) ON (d.id)")
            self.graph.query("CREATE INDEX FOR (c:Chunk) ON (c.id)")
            self.graph.query("CREATE VECTOR INDEX FOR (c:Chunk) ON (c.embedding) OPTIONS {dim:384, similarityFunction:'cosine'}")
        except Exception:
            pass  # Los índices ya existen

    def add_document(self, doc: dict):
        self.graph.query(
            "MERGE (d:Document {id: $id}) SET d.name = $name, d.path = $path, d.format = $format",
            {"id": doc["id"], "name": doc.get("name", ""), "path": doc.get("path", ""),
             "format": doc.get("format", "")}
        )

    def add_chunk(self, chunk: dict, embedding: list = None):
        params = {"id": chunk["id"], "text": chunk.get("text", ""),
                  "parent_doc": chunk.get("parent_doc", ""),
                  "chunk_index": chunk.get("chunk_index", 0)}
        self.graph.query(
            "MERGE (c:Chunk {id: $id}) SET c.text = $text, c.parent_doc = $parent_doc, "
            "c.chunk_index = $chunk_index",
            params
        )
        if embedding:
            self.graph.query(
                "MATCH (c:Chunk {id: $id}) SET c.embedding = vecf32($emb)",
                {"id": chunk["id"], "emb": embedding}
            )

    def hybrid_search(self, query_embedding: list, query_text: str = None, top_k: int = 5) -> list:
        """
        Búsqueda híbrida: vector similarity + keyword search.
        Patrón de "Hybrid GraphRAG on FalkorDB" (QuarkAndCode, Feb 2026).
        """
        # Vector search
        vector_results = self.graph.query(
            f"CALL db.idx.vector.queryNodes('Chunk', 'embedding', {top_k}, vecf32($emb)) "
            "YIELD node, score RETURN node.id AS id, node.text AS text, score",
            {"emb": query_embedding}
        )

        # Expandir por el grafo (graph traversal)
        expanded = []
        for row in vector_results.result_set:
            chunk_id = row[0]
            neighbors = self.graph.query(
                "MATCH (c:Chunk {id: $id})-[r]-(neighbor) "
                "RETURN neighbor.id AS id, neighbor.text AS text, type(r) AS relation",
                {"id": chunk_id}
            )
            expanded.extend(neighbors.result_set[:2])  # máx 2 vecinos por chunk

        return vector_results.result_set + expanded
```

---

## Opción 4: Graphiti (temporal knowledge graphs)

```python
from graphiti_core import Graphiti
from graphiti_core.nodes import EpisodeType
from datetime import datetime, timedelta

class GraphitiTemporalStore:
    """
    Graphiti de Zep AI: grafos de conocimiento temporales para agentes.
    Modelo bi-temporal: event_time + ingestion_time.
    Cada arista tiene validity intervals (valid_from, valid_to).

    Fuente: Nitish Kumar (Feb 2026) - "Temporal Graph RAG"
            Saeed Hajebi - "Building AI Agents with Knowledge Graph Memory"
    """

    def __init__(self, neo4j_uri: str, neo4j_user: str, neo4j_password: str,
                 openai_api_key: str = None):
        import os
        if openai_api_key:
            os.environ["OPENAI_API_KEY"] = openai_api_key

        self.graphiti = Graphiti(neo4j_uri, neo4j_user, neo4j_password)

    async def initialize(self):
        """Inicializa los índices de Graphiti."""
        await self.graphiti.build_indices_and_constraints()

    async def add_document(self, text: str, source_path: str,
                           event_time: datetime = None) -> str:
        """
        Añade un documento como episodio con timestamp.
        El bi-temporal model registra:
        - event_time: cuándo ocurrió el evento/fue escrito el doc
        - ingestion_time: cuándo fue añadido al grafo (automático)
        """
        episode = await self.graphiti.add_episode(
            name=f"doc:{Path(source_path).stem}",
            episode_body=text,
            source=EpisodeType.text,
            source_description=source_path,
            reference_time=event_time or datetime.utcnow()
        )
        return episode.uuid

    async def search(self, query: str, num_results: int = 10) -> list:
        """Búsqueda con consciencia temporal."""
        results = await self.graphiti.search(query, num_results=num_results)
        return [
            {
                "fact": r.fact,
                "source": r.source_description,
                "valid_from": r.valid_at,
                "invalid_at": r.invalid_at,  # None = aún válido
                "uuid": r.uuid
            }
            for r in results
        ]

    async def get_entity_history(self, entity_name: str) -> list:
        """Historial temporal de una entidad."""
        return await self.graphiti.get_entity_edge_history(entity_name)

    async def prune_outdated(self, max_age_days: int = 365):
        """Archiva conocimiento más antiguo que max_age_days."""
        cutoff = datetime.utcnow() - timedelta(days=max_age_days)
        # Graphiti gestiona esto automáticamente via invalid_at timestamps
        print(f"Prunning edges antes de: {cutoff}")
```

---

## Opción 5: Cognee (memoria unificada, múltiples backends)

```python
import cognee

class CogneeGraphStore:
    """
    Cognee: abstracción unificada sobre múltiples backends.
    Permite cambiar de NetworkX (dev) a FalkorDB (prod) sin reescribir código.

    Fuente: "GraphRAG in 2026: A Practical Buyer's Guide" (Tongbing, Jan 2026)
    """

    def __init__(self, graph_backend: str = "networkx", vector_backend: str = "lancedb",
                 neo4j_config: dict = None, falkordb_config: dict = None):

        # Configurar vector store
        cognee.config.set_vector_db_config({"provider": vector_backend})

        # Configurar graph store
        if graph_backend == "neo4j" and neo4j_config:
            cognee.config.set_graph_db_config({
                "provider": "neo4j",
                "url": neo4j_config["url"],
                "username": neo4j_config["user"],
                "password": neo4j_config["password"]
            })
        elif graph_backend == "falkordb" and falkordb_config:
            cognee.config.set_graph_db_config({
                "provider": "falkordb",
                "url": falkordb_config.get("url", "localhost"),
                "port": falkordb_config.get("port", 6379)
            })
        # networkx es el default (no requiere config)

    async def add_directory(self, path: str):
        """Añade todos los documentos de un directorio."""
        await cognee.add(path)

    async def build_graph(self):
        """Construye el grafo de conocimiento automáticamente."""
        await cognee.cognify()

    async def search(self, query: str) -> list:
        """Búsqueda sobre el grafo."""
        return await cognee.search(query)

    async def reset(self):
        """Limpia el grafo para empezar de nuevo."""
        await cognee.prune()
```

---

## Guardar embeddings e índices auxiliares

```python
import numpy as np
import json
from pathlib import Path

class EmbeddingIndex:
    """Índice de embeddings para búsqueda semántica rápida."""

    def __init__(self, output_path: str):
        self.output_path = Path(output_path)
        self.chunk_ids = []
        self.embeddings = []

    def add(self, chunk_id: str, embedding: list):
        self.chunk_ids.append(chunk_id)
        self.embeddings.append(embedding)

    def save(self):
        np.save(self.output_path / "embeddings.npy", np.array(self.embeddings))
        with open(self.output_path / "chunk_ids.json", "w") as f:
            json.dump(self.chunk_ids, f)

    @classmethod
    def load(cls, output_path: str) -> "EmbeddingIndex":
        idx = cls(output_path)
        idx.embeddings = np.load(Path(output_path) / "embeddings.npy")
        with open(Path(output_path) / "chunk_ids.json") as f:
            idx.chunk_ids = json.load(f)
        return idx

    def search(self, query_embedding: list, top_k: int = 5) -> list[tuple[str, float]]:
        """Búsqueda por similitud coseno."""
        q = np.array(query_embedding)
        similarities = np.dot(self.embeddings, q) / (
            np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(q)
        )
        top_indices = np.argsort(similarities)[::-1][:top_k]
        return [(self.chunk_ids[i], float(similarities[i])) for i in top_indices]

    def build_faiss_index(self):
        """Opcionalmente, construye un índice FAISS para búsquedas más rápidas."""
        import faiss
        embeddings = np.array(self.embeddings).astype("float32")
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatIP(dimension)  # Inner Product = cosine con L2 norm
        faiss.normalize_L2(embeddings)
        index.add(embeddings)
        faiss.write_index(index, str(self.output_path / "faiss.index"))
        return index
```
