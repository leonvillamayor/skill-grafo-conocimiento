# Extracción del Grafo con LLM (2026)

## Sistema Multi-Agente para construcción del grafo

Basado en el patrón de Shilpa Thota (Neo4j, 2025) y Fanghua Yu (Jan 2026):

```
UserIntentAgent → SchemaProposalAgent → NERAgent + FactExtractionAgent → GraphRAGAgent
```

### Agente 1: UserIntentAgent

```python
import anthropic

class UserIntentAgent:
    """Entiende el objetivo del usuario y qué tipo de grafo construir."""

    def __init__(self):
        self.client = anthropic.Anthropic()

    def analyze_intent(self, user_goal: str, sample_docs: list[str]) -> dict:
        prompt = f"""Analiza el objetivo del usuario y los documentos de muestra para
determinar qué tipo de grafo de conocimiento construir.

Objetivo: {user_goal}

Muestras de documentos:
{chr(10).join(f"- {doc[:200]}..." for doc in sample_docs[:3])}

Determina:
1. El dominio principal (técnico, legal, médico, educativo, etc.)
2. Las entidades más importantes a capturar
3. El tipo de relaciones más valiosas
4. Si necesita grafos temporales o estáticos

Responde en JSON:
{{
    "domain": str,
    "primary_entities": [str],
    "primary_relationships": [str],
    "temporal_needed": bool,
    "qa_pairs_needed": bool,
    "cross_document_queries": [str]  // preguntas ejemplo que debería responder el grafo
}}"""

        response = self.client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=500,
            messages=[{"role": "user", "content": prompt}]
        )
        import json
        return json.loads(response.content[0].text)
```

### Agente 2: SchemaProposalAgent

```python
class SchemaProposalAgent:
    """Propone el esquema del grafo basándose en el objetivo e intent."""

    def __init__(self):
        self.client = anthropic.Anthropic()

    def propose_schema(self, intent: dict, sample_chunks: list[str]) -> dict:
        prompt = f"""Eres un experto en diseño de grafos de conocimiento.
Diseña el esquema óptimo basado en:

Dominio: {intent['domain']}
Entidades objetivo: {intent['primary_entities']}
Relaciones objetivo: {intent['primary_relationships']}

Muestras de contenido:
{chr(10).join(f"- {chunk[:300]}" for chunk in sample_chunks[:5])}

Propón un esquema mínimo y extensible:
{{
    "node_types": [
        {{"name": str, "description": str, "properties": [str], "examples": [str]}}
    ],
    "relationship_types": [
        {{"name": str, "from_type": str, "to_type": str,
          "description": str, "properties": [str]}}
    ],
    "reasoning": str,
    "index_recommendations": [str]
}}"""

        response = self.client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=800,
            messages=[{"role": "user", "content": prompt}]
        )
        import json
        return json.loads(response.content[0].text)
```

### Agente 3: NER + FactExtractionAgent (combinado)

```python
class EntityRelationshipExtractor:
    """
    Combina NER (Named Entity Recognition) y extracción de hechos.
    Usa el esquema propuesto por SchemaProposalAgent.
    """

    EXTRACTION_PROMPT = """Analiza este fragmento de documento y extrae información estructurada.

Esquema del grafo:
Tipos de nodos: {node_types}
Tipos de relaciones: {relationship_types}

Fragmento:
{chunk_text}

Contexto del fragmento: {chunk_context}
Archivo: {file_path}

Extrae en JSON:
{{
  "entities": [
    {{
      "name": str,           // nombre canónico de la entidad
      "type": str,           // tipo según el esquema
      "description": str,    // descripción breve
      "aliases": [str],      // nombres alternativos encontrados
      "properties": {{}}     // propiedades adicionales
    }}
  ],
  "relations": [
    {{
      "subject": str,        // nombre de la entidad origen
      "predicate": str,      // tipo de relación según el esquema
      "object": str,         // nombre de la entidad destino
      "confidence": float,   // 0.0 a 1.0
      "evidence": str        // fragmento de texto que soporta la relación
    }}
  ],
  "content_type": "question|answer|definition|procedure|example|reference|fact",
  "key_concepts": [str],
  "is_question": bool,
  "questions_found": [str],   // preguntas explícitas en el texto
  "atomic_facts": [str],      // hechos individuales y verificables
  "mentions_documents": [str] // referencias a otros documentos
}}"""

    def __init__(self, schema: dict):
        self.schema = schema
        self.client = anthropic.Anthropic()

    def extract(self, chunk: dict) -> dict:
        node_types = [n["name"] for n in self.schema.get("node_types", [])]
        rel_types = [r["name"] for r in self.schema.get("relationship_types", [])]

        prompt = self.EXTRACTION_PROMPT.format(
            node_types=", ".join(node_types),
            relationship_types=", ".join(rel_types),
            chunk_text=chunk["text"],
            chunk_context=chunk.get("context", ""),
            file_path=chunk.get("parent_doc", "")
        )

        response = self.client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=1000,
            messages=[{"role": "user", "content": prompt}]
        )

        import json
        try:
            return json.loads(response.content[0].text)
        except json.JSONDecodeError:
            return {"entities": [], "relations": [], "content_type": "fact",
                    "key_concepts": [], "is_question": False, "questions_found": [],
                    "atomic_facts": [], "mentions_documents": []}
```

---

## LangChain LLMGraphTransformer (alternativa a custom agents)

```python
from langchain_anthropic import ChatAnthropic
from langchain_community.graphs.graph_document import GraphDocument
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_core.documents import Document

class LangChainGraphExtractor:
    """
    LLMGraphTransformer de LangChain (Tomaz Bratanic, 2024-2026).
    Usa structured output y function calling para extracción robusta.
    """

    def __init__(self,
                 allowed_nodes: list[str] = None,
                 allowed_relationships: list[str] = None):
        llm = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

        self.transformer = LLMGraphTransformer(
            llm=llm,
            allowed_nodes=allowed_nodes or [],          # [] = todos los tipos
            allowed_relationships=allowed_relationships or [],  # [] = todas las relaciones
            node_properties=True,                       # extraer propiedades de nodos
            relationship_properties=True                # extraer propiedades de relaciones
        )

    def extract_from_documents(self, documents: list[Document]) -> list[GraphDocument]:
        return self.transformer.convert_to_graph_documents(documents)

    def extract_from_chunks(self, chunks: list[dict]) -> list[GraphDocument]:
        docs = [
            Document(
                page_content=chunk["text"],
                metadata={"source": chunk.get("parent_doc", ""), "chunk_id": chunk.get("id", "")}
            )
            for chunk in chunks
        ]
        return self.extract_from_documents(docs)
```

---

## Detección de pares Pregunta-Respuesta cross-document

```python
class QAPairDetector:
    """
    Detecta preguntas en un documento y busca respuestas en otros.
    Patrón de Knowledge Graph Prompting (Anthony Alcaraz, 2025).
    """

    def __init__(self, embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(embedding_model)
        self.client = anthropic.Anthropic()

    def extract_questions(self, chunk_text: str) -> list[str]:
        """Extrae preguntas explícitas e implícitas de un chunk."""
        prompt = f"""Identifica TODAS las preguntas en este texto, tanto:
1. Preguntas explícitas (con signo de interrogación)
2. Preguntas implícitas (el texto plantea un problema sin resolverlo)

Texto: {chunk_text}

Devuelve solo las preguntas, una por línea. Si no hay preguntas, devuelve vacío."""

        response = self.client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=300,
            messages=[{"role": "user", "content": prompt}]
        )
        text = response.content[0].text.strip()
        return [q.strip() for q in text.split("\n") if q.strip()] if text else []

    def find_answer_chunks(self,
                            question: str,
                            candidate_chunks: list[dict],
                            top_k: int = 3,
                            threshold: float = 0.7) -> list[tuple[dict, float]]:
        """Encuentra los chunks que mejor responden a una pregunta."""
        import numpy as np

        q_embedding = self.model.encode(question)
        results = []

        for chunk in candidate_chunks:
            c_embedding = self.model.encode(chunk["text"])
            similarity = float(np.dot(q_embedding, c_embedding) /
                               (np.linalg.norm(q_embedding) * np.linalg.norm(c_embedding)))

            if similarity >= threshold:
                results.append((chunk, similarity))

        return sorted(results, key=lambda x: x[1], reverse=True)[:top_k]

    def build_qa_edges(self,
                        question_chunks: list[dict],
                        answer_pool: list[dict]) -> list[dict]:
        """Construye las aristas ANSWERS para el grafo."""
        edges = []
        for q_chunk in question_chunks:
            questions = self.extract_questions(q_chunk["text"])
            for question in questions:
                answers = self.find_answer_chunks(question, answer_pool)
                for answer_chunk, confidence in answers:
                    edges.append({
                        "from": q_chunk["id"],
                        "to": answer_chunk["id"],
                        "relation": "ANSWERS",
                        "question": question,
                        "confidence": confidence
                    })
        return edges
```

---

## Detección de comunidades (GraphRAG)

```python
def detect_communities(graph, algorithm: str = "leiden") -> dict:
    """
    Detecta comunidades temáticas en el grafo (patrón Microsoft GraphRAG).
    El algoritmo Leiden es el estándar de facto en 2026.
    """
    import networkx as nx

    if algorithm == "leiden":
        try:
            import leidenalg
            import igraph as ig
            # Convertir NetworkX → iGraph
            igraph = ig.Graph.from_networkx(graph)
            partition = leidenalg.find_partition(igraph, leidenalg.ModularityVertexPartition)
            return {node: partition.membership[i]
                    for i, node in enumerate(graph.nodes())}
        except ImportError:
            pass

    # Fallback: Louvain (community)
    try:
        from community import best_partition
        return best_partition(graph.to_undirected())
    except ImportError:
        pass

    # Fallback básico: componentes conexas
    communities = {}
    for i, component in enumerate(nx.connected_components(graph.to_undirected())):
        for node in component:
            communities[node] = i
    return communities

def generate_community_summaries(communities: dict, graph, chunks_index: dict) -> dict:
    """Genera resúmenes de cada comunidad para GraphRAG global queries."""
    client = anthropic.Anthropic()
    summaries = {}

    # Agrupar nodos por comunidad
    community_nodes = {}
    for node, community_id in communities.items():
        community_nodes.setdefault(community_id, []).append(node)

    for community_id, nodes in community_nodes.items():
        # Recopilar texto de los chunks de la comunidad
        texts = []
        for node in nodes[:10]:  # limitar a 10 nodos por comunidad
            if node in chunks_index:
                texts.append(chunks_index[node].get("text", "")[:500])

        if not texts:
            continue

        prompt = f"""Resumir esta comunidad temática de documentos en 2-3 párrafos.
Identifica el tema central, conceptos clave y relaciones importantes.

Fragmentos de la comunidad:
{chr(10).join(f'- {t}' for t in texts)}"""

        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=400,
            messages=[{"role": "user", "content": prompt}]
        )
        summaries[community_id] = {
            "summary": response.content[0].text,
            "node_count": len(nodes),
            "nodes": nodes[:20]
        }

    return summaries
```
