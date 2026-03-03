# Consultas y Agentes IA (2026)

## 1. LightRAG: Dual-Level Retrieval (recomendado 2026)

LightRAG reduce tokens en ~99% vs GraphRAG manteniendo precisión comparable.

```python
from lightrag import LightRAG, QueryParam
from lightrag.llm import anthropic_complete, anthropic_embedding

# Inicializar con Claude
rag = LightRAG(
    working_dir="./knowledge_graph_lightrag",
    llm_model_func=anthropic_complete,
    llm_model_name="claude-sonnet-4-6",
    embedding_func=anthropic_embedding
)

# Los 4 modos de consulta:

# LOCAL: entidades específicas y sus vecinos directos
# Mejor para: preguntas concretas sobre entidades, atributos, definiciones
result = rag.query("¿Qué versión de la API usa el módulo de autenticación?",
                    param=QueryParam(mode="local"))

# GLOBAL: comunidades temáticas del corpus completo
# Mejor para: preguntas de síntesis, tendencias, comparaciones globales
result = rag.query("¿Cuáles son los patrones arquitectónicos más usados en el proyecto?",
                    param=QueryParam(mode="global"))

# HYBRID: combina local + global (recomendado en general)
# Mejor para: la mayoría de preguntas en producción
result = rag.query("¿Cómo se gestiona la seguridad en los microservicios?",
                    param=QueryParam(mode="hybrid"))

# NAIVE: RAG tradicional sin grafo (baseline comparativo)
result = rag.query("Busca documentos sobre JWT",
                    param=QueryParam(mode="naive"))
```

---

## 2. GraphRAG Clásico (Microsoft): Community Detection

```python
import networkx as nx
import anthropic
from typing import Generator

class GraphRAGQuerier:
    """
    Patrón Microsoft GraphRAG:
    - Map: respuesta parcial de cada comunidad
    - Reduce: síntesis final de todas las respuestas parciales
    """

    def __init__(self, graph: nx.DiGraph, communities: dict, community_summaries: dict,
                 chunks_index: dict):
        self.graph = graph
        self.communities = communities  # {node_id: community_id}
        self.community_summaries = community_summaries  # {community_id: summary_text}
        self.chunks_index = chunks_index  # {chunk_id: chunk_data}
        self.client = anthropic.Anthropic()

    def global_query(self, question: str) -> str:
        """Preguntas que requieren síntesis de todo el corpus."""
        # Map: respuesta parcial de cada comunidad
        partial_answers = []
        for community_id, summary_data in self.community_summaries.items():
            prompt = f"""Basándote SOLO en este resumen de comunidad, responde parcialmente:

Pregunta: {question}

Resumen de comunidad ({community_id}):
{summary_data['summary']}

Si esta comunidad no tiene información relevante, responde "No relevante".
Si tiene información, extrae los puntos clave."""

            response = self.client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=300,
                messages=[{"role": "user", "content": prompt}]
            )
            answer = response.content[0].text
            if "No relevante" not in answer:
                partial_answers.append(f"[Comunidad {community_id}]: {answer}")

        # Reduce: síntesis final
        if not partial_answers:
            return "No encontré información relevante en el corpus."

        reduce_prompt = f"""Sintetiza estas respuestas parciales en una respuesta coherente y completa.

Pregunta original: {question}

Respuestas parciales:
{chr(10).join(partial_answers)}

Genera una respuesta final que:
1. Integre la información de todas las fuentes
2. Elimine redundancias
3. Sea clara y completa"""

        response = self.client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=800,
            messages=[{"role": "user", "content": reduce_prompt}]
        )
        return response.content[0].text

    def local_query(self, question: str, query_embedding: list, top_k: int = 5) -> str:
        """Preguntas específicas con expansión por el grafo."""
        # 1. Encontrar chunks similares por vector
        from references.almacenamiento import EmbeddingIndex
        # (usar el índice de embeddings disponible)
        similar_chunks = self._vector_search(query_embedding, top_k)

        # 2. Expandir por el grafo (vecinos)
        expanded = self._expand_via_graph(similar_chunks, hops=2)

        # 3. Construir contexto
        context_texts = [
            self.chunks_index[cid]["text"]
            for cid in expanded
            if cid in self.chunks_index
        ]

        prompt = f"""Responde la pregunta basándote en estos fragmentos de documentos:

Pregunta: {question}

Fragmentos relevantes:
{chr(10).join(f'[{i+1}] {t[:500]}' for i, t in enumerate(context_texts[:8]))}"""

        response = self.client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=600,
            messages=[{"role": "user", "content": prompt}]
        )
        return response.content[0].text

    def _expand_via_graph(self, chunk_ids: list, hops: int = 2) -> set:
        """Navega el grafo para obtener contexto adicional."""
        expanded = set(chunk_ids)
        for chunk_id in chunk_ids:
            if chunk_id in self.graph:
                neighbors = nx.ego_graph(self.graph, chunk_id, radius=hops)
                expanded.update(neighbors.nodes())
        return expanded
```

---

## 3. Multi-Document QA: Knowledge Graph Prompting

```python
class CrossDocumentQuerier:
    """
    Patrón de Anthony Alcaraz (2025): KG Prompting para multi-doc QA.
    Serializa el subgrafo relevante como contexto estructurado.
    """

    def __init__(self, graph: nx.DiGraph, chunks_index: dict):
        self.graph = graph
        self.chunks_index = chunks_index
        self.client = anthropic.Anthropic()

    def extract_question_entities(self, question: str) -> list[str]:
        """Extrae entidades de la pregunta para buscar en el grafo."""
        response = self.client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=200,
            messages=[{"role": "user", "content":
                f"Extrae los conceptos y entidades clave de esta pregunta (máx 5, separados por coma):\n{question}"}]
        )
        entities = [e.strip() for e in response.content[0].text.split(",")]
        return entities

    def extract_relevant_subgraph(self, question: str, max_hops: int = 3) -> dict:
        """Extrae el subgrafo relevante para responder la pregunta."""
        entities = self.extract_question_entities(question)

        # Buscar nodos que coincidan con las entidades
        relevant_nodes = set()
        for entity in entities:
            for node, data in self.graph.nodes(data=True):
                node_text = str(data.get("name", "")) + " " + str(data.get("text", ""))
                if entity.lower() in node_text.lower():
                    relevant_nodes.add(node)

        # Expandir por el grafo
        all_nodes = set()
        for node in relevant_nodes:
            if node in self.graph:
                subgraph = nx.ego_graph(self.graph, node, radius=max_hops)
                all_nodes.update(subgraph.nodes())

        # Serializar el subgrafo
        nodes = []
        edges = []
        for node in all_nodes:
            data = self.graph.nodes[node]
            nodes.append({"id": node, "type": data.get("type"), "text": data.get("text", "")[:200]})
        for u, v, data in self.graph.edges(data=True):
            if u in all_nodes and v in all_nodes:
                edges.append({"from": u, "to": v, "relation": data.get("relation", "RELATED")})

        return {"nodes": nodes, "edges": edges, "query_entities": entities}

    def answer_with_graph(self, question: str) -> str:
        """Responde usando el subgrafo como contexto."""
        subgraph = self.extract_relevant_subgraph(question)

        graph_context = f"""Grafo de conocimiento relevante:
Nodos: {len(subgraph['nodes'])} elementos
{chr(10).join(f"- [{n['type']}] {n['id']}: {n['text']}" for n in subgraph['nodes'][:20])}

Relaciones:
{chr(10).join(f"- {e['from']} --[{e['relation']}]--> {e['to']}" for e in subgraph['edges'][:30])}"""

        response = self.client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=800,
            messages=[{"role": "user", "content":
                f"{graph_context}\n\nBasándote en este grafo de conocimiento, responde:\n{question}"}]
        )
        return response.content[0].text
```

---

## 4. Servidor MCP para Claude (2026)

```python
# mcp_knowledge_graph_server.py
# Implementación MCP para exponer el grafo a Claude Code / Claude Desktop
# Fuente: Thomas Rehmer (Jan 2026) - "Claude + Neo4j with MCP"

from mcp.server import FastMCP
import asyncio

app = FastMCP("knowledge-graph")

# Estado global del servidor
_graph_querier = None
_rag = None

def initialize(graph_path: str = None, lightrag_path: str = None):
    global _graph_querier, _rag
    if graph_path:
        from references.almacenamiento import NetworkXGraphStore
        store = NetworkXGraphStore.load(graph_path)
        _graph_querier = CrossDocumentQuerier(store.graph, {})
    if lightrag_path:
        from lightrag import LightRAG
        _rag = LightRAG(working_dir=lightrag_path)

@app.tool()
async def search_knowledge_graph(query: str, mode: str = "hybrid") -> str:
    """
    Busca en el grafo de conocimiento.

    Args:
        query: Pregunta o búsqueda en lenguaje natural
        mode: "local" (entidades específicas), "global" (temas del corpus),
              "hybrid" (recomendado), "naive" (RAG básico sin grafo)
    """
    if _rag:
        from lightrag import QueryParam
        return _rag.query(query, param=QueryParam(mode=mode))
    elif _graph_querier:
        return _graph_querier.answer_with_graph(query)
    return "Grafo de conocimiento no inicializado."

@app.tool()
async def find_related_documents(concept: str, max_results: int = 10) -> str:
    """
    Encuentra documentos relacionados con un concepto o entidad.

    Args:
        concept: Nombre del concepto o entidad
        max_results: Número máximo de documentos a devolver
    """
    if _graph_querier:
        # Buscar en el grafo
        results = []
        for node, data in _graph_querier.graph.nodes(data=True):
            if concept.lower() in str(data.get("name", "")).lower():
                # Obtener documentos vecinos
                neighbors = list(_graph_querier.graph.neighbors(node))
                docs = [n for n in neighbors
                        if _graph_querier.graph.nodes[n].get("type") == "Document"]
                results.extend(docs)

        unique_docs = list(set(results))[:max_results]
        doc_info = []
        for doc_id in unique_docs:
            data = _graph_querier.graph.nodes.get(doc_id, {})
            doc_info.append(f"- {data.get('name', doc_id)}: {data.get('summary', 'Sin resumen')}")

        return f"Documentos relacionados con '{concept}':\n" + "\n".join(doc_info)
    return "Grafo no inicializado."

@app.tool()
async def find_qa_pairs(question: str, max_results: int = 5) -> str:
    """
    Encuentra respuestas en el corpus para una pregunta.

    Args:
        question: La pregunta a responder
        max_results: Máximo número de respuestas candidatas
    """
    if _graph_querier:
        return _graph_querier.answer_with_graph(question)
    return "Grafo no inicializado."

@app.tool()
async def get_graph_stats() -> str:
    """Devuelve estadísticas del grafo de conocimiento."""
    if _graph_querier:
        G = _graph_querier.graph
        import json
        stats = {
            "nodes": G.number_of_nodes(),
            "edges": G.number_of_edges(),
            "documents": len([n for n, d in G.nodes(data=True) if d.get("type") == "Document"]),
            "chunks": len([n for n, d in G.nodes(data=True) if d.get("type") == "Chunk"]),
            "concepts": len([n for n, d in G.nodes(data=True) if d.get("type") == "Concept"]),
            "relationship_types": list(set(d.get("relation") for _, _, d in G.edges(data=True)))
        }
        return json.dumps(stats, indent=2)
    return "{}"

@app.tool()
async def cypher_query(cypher: str) -> str:
    """
    Ejecuta una query Cypher en Neo4j (Claude traduce NL → Cypher).
    Solo disponible si el backend es Neo4j.

    Ejemplo: MATCH (d:Document)-[:RELATED_TO]->(d2:Document) RETURN d.name, d2.name LIMIT 10
    """
    try:
        from neo4j import GraphDatabase
        import os
        driver = GraphDatabase.driver(
            os.getenv("NEO4J_URI", "bolt://localhost:7687"),
            auth=(os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", "password"))
        )
        with driver.session() as session:
            result = session.run(cypher)
            return str([dict(r) for r in result])
    except Exception as e:
        return f"Error: {e}"

if __name__ == "__main__":
    import sys
    graph_path = sys.argv[1] if len(sys.argv) > 1 else "./knowledge_graph"
    initialize(graph_path=graph_path)
    app.run()
```

### Configurar en Claude Code / Claude Desktop

```json
{
  "mcpServers": {
    "knowledge-graph": {
      "command": "python",
      "args": ["/ruta/al/mcp_knowledge_graph_server.py", "/ruta/al/grafo"],
      "env": {
        "NEO4J_URI": "bolt://localhost:7687",
        "NEO4J_USER": "neo4j",
        "NEO4J_PASSWORD": "password"
      }
    }
  }
}
```

---

## 5. Grafos Auto-Evolutivos (self-evolving)

```python
class SelfEvolvingKnowledgeGraph:
    """
    Patrón de Modern Data 101 (2026):
    Los agentes enriquecen y actualizan el grafo automáticamente.
    """

    def __init__(self, store, extractor, qa_detector):
        self.store = store
        self.extractor = extractor
        self.qa_detector = qa_detector

    async def ingest_new_document(self, file_path: str, metadata: dict):
        """Añade un nuevo documento y actualiza relaciones existentes."""
        from references.procesamiento import DocumentProcessor
        processor = DocumentProcessor(chunk_strategy="contextual")
        processed = processor.process(file_path, metadata)

        # Extraer entidades
        for chunk in processed["chunks"]:
            extracted = self.extractor.extract(chunk)

            # Merge de entidades (no duplicar)
            for entity in extracted.get("entities", []):
                entity_id = f"concept_{entity['name'].lower().replace(' ', '_')}"
                existing = self.store.graph.nodes.get(entity_id)
                if existing:
                    # Actualizar frecuencia
                    self.store.graph.nodes[entity_id]["frequency"] = \
                        existing.get("frequency", 0) + 1
                else:
                    self.store.add_concept({"id": entity_id, "name": entity["name"],
                                             "category": entity.get("type", "general"),
                                             "frequency": 1})

        # Detectar nuevos pares Q&A
        question_chunks = [c for c in processed["chunks"]
                            if any(c["text"].strip().endswith("?")
                                   or "¿" in c["text"]
                                   for _ in [1])]
        all_chunks = list(self.store.graph.nodes(data=True))  # pool de respuestas

        # Guardar
        self.store.save()
        return {"chunks_added": len(processed["chunks"]), "doc": file_path}
```

---

## 6. Grafos como Protocolo de Comunicación Entre Agentes

```python
class AgenticGraphProtocol:
    """
    Patrón de Vishal Mysore (Feb 2026):
    Los agentes intercambian subgrafos en lugar de texto plano.
    El subgrafo codifica: contexto, suposiciones, riesgos, intención.
    """

    def create_agent_message(self,
                              agent_id: str,
                              context_chunks: list[dict],
                              assumptions: list[str],
                              risks: list[str],
                              intent: str) -> dict:
        """Construye un mensaje estructurado como subgrafo."""
        return {
            "type": "agent_message_graph",
            "from_agent": agent_id,
            "timestamp": datetime.utcnow().isoformat(),
            "context_nodes": [
                {"id": c["id"], "text": c["text"][:300], "source": c.get("parent_doc")}
                for c in context_chunks
            ],
            "assumptions": [
                {"claim": a, "confidence": 0.85, "type": "assumption"}
                for a in assumptions
            ],
            "risks": [
                {"description": r, "severity": "medium", "type": "risk"}
                for r in risks
            ],
            "intent": {
                "next_action": intent,
                "rationale": f"Basado en {len(context_chunks)} fragmentos relevantes"
            }
        }

    def serialize_for_llm(self, message: dict) -> str:
        """Serializa el mensaje del grafo para un LLM."""
        return f"""=== Mensaje del Agente {message['from_agent']} ===
Contexto ({len(message['context_nodes'])} fragmentos):
{chr(10).join(f"- {n['text']}" for n in message['context_nodes'][:3])}

Suposiciones:
{chr(10).join(f"- {a['claim']}" for a in message['assumptions'])}

Riesgos identificados:
{chr(10).join(f"- {r['description']}" for r in message['risks'])}

Intención: {message['intent']['next_action']}
Razonamiento: {message['intent']['rationale']}"""
```
