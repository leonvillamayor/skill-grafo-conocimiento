#!/usr/bin/env python3
"""
Consultas sobre el grafo de conocimiento construido.

Uso:
    python query_graph.py --graph ./knowledge_graph --query "¿Cómo configurar autenticación?"
    python query_graph.py --graph ./knowledge_graph --concept "autenticación"
    python query_graph.py --graph ./knowledge_graph --stats
"""

import json
import argparse
import re
import sys
from pathlib import Path

try:
    import networkx as nx
except ImportError:
    print("pip install networkx")
    sys.exit(1)


class GraphQuerier:
    def __init__(self, graph_dir: str):
        self.graph_dir = graph_dir
        graph_path = f"{graph_dir}/graph.json"

        with open(graph_path, encoding="utf-8") as f:
            data = json.load(f)
        self.G = nx.node_link_graph(data, directed=True)
        print(f"Grafo cargado: {self.G.number_of_nodes()} nodos, "
              f"{self.G.number_of_edges()} aristas")

    def search(self, query: str, top_k: int = 5) -> list:
        """Busca chunks relevantes usando keyword matching."""
        keywords = set(re.findall(r'\b[a-záéíóúñA-ZÁÉÍÓÚÑ]{4,}\b',
                                   query.lower()))
        if not keywords:
            return []

        results = []
        for node_id, data in self.G.nodes(data=True):
            if data.get("type") != "Chunk":
                continue
            text = data.get("text", "").lower()
            text_keywords = set(re.findall(r'\b[a-záéíóúñ]{4,}\b', text))
            overlap = len(keywords & text_keywords)
            if overlap > 0:
                results.append({
                    "chunk_id": node_id,
                    "score": overlap / len(keywords),
                    "source": data.get("source_file", ""),
                    "section": data.get("section_title", ""),
                    "text": data.get("text", "")[:300],
                    "is_question": data.get("is_question", False)
                })

        results.sort(key=lambda x: -x["score"])
        return results[:top_k]

    def find_related_documents(self, concept: str,
                                max_results: int = 10) -> list:
        """Encuentra documentos que contienen un concepto."""
        concept_lower = concept.lower()
        results = []

        for node_id, data in self.G.nodes(data=True):
            if data.get("type") != "Document":
                continue

            # Buscar en chunks del documento
            has_concept = False
            concept_count = 0
            for _, chunk_id in self.G.out_edges(node_id):
                chunk_data = self.G.nodes.get(chunk_id, {})
                if chunk_data.get("type") == "Chunk":
                    text = chunk_data.get("text", "").lower()
                    if concept_lower in text:
                        has_concept = True
                        concept_count += text.count(concept_lower)

            if has_concept:
                results.append({
                    "document": data.get("name"),
                    "path": data.get("path"),
                    "concept_frequency": concept_count,
                    "format": data.get("format")
                })

        results.sort(key=lambda x: -x["concept_frequency"])
        return results[:max_results]

    def get_document_relationships(self, doc_name: str) -> dict:
        """Devuelve las relaciones de un documento."""
        # Encontrar el nodo del documento
        doc_id = None
        for node_id, data in self.G.nodes(data=True):
            if (data.get("type") == "Document" and
                    (data.get("name") == doc_name or
                     doc_name in data.get("path", ""))):
                doc_id = node_id
                break

        if not doc_id:
            return {"error": f"Documento '{doc_name}' no encontrado"}

        data = self.G.nodes[doc_id]
        relationships = {
            "document": data.get("name"),
            "path": data.get("path"),
            "same_directory": [],
            "related_to": [],
            "chunks": 0,
            "questions_found": 0
        }

        for _, neighbor_id, edge_data in self.G.out_edges(doc_id, data=True):
            rel = edge_data.get("relation")
            neighbor_data = self.G.nodes.get(neighbor_id, {})

            if rel == "HAS_CHUNK":
                relationships["chunks"] += 1
                if neighbor_data.get("is_question"):
                    relationships["questions_found"] += 1
            elif rel == "SAME_DIRECTORY":
                relationships["same_directory"].append(
                    neighbor_data.get("name", neighbor_id))
            elif rel == "RELATED_TO":
                relationships["related_to"].append({
                    "document": neighbor_data.get("name"),
                    "similarity": edge_data.get("similarity", 0),
                    "shared_concepts": edge_data.get("shared_concepts", [])[:5]
                })

        return relationships

    def get_stats(self) -> dict:
        """Estadísticas del grafo."""
        node_types = {}
        edge_types = {}

        for _, data in self.G.nodes(data=True):
            t = data.get("type", "unknown")
            node_types[t] = node_types.get(t, 0) + 1

        for _, _, data in self.G.edges(data=True):
            r = data.get("relation", "unknown")
            edge_types[r] = edge_types.get(r, 0) + 1

        return {
            "total_nodes": self.G.number_of_nodes(),
            "total_edges": self.G.number_of_edges(),
            "node_types": node_types,
            "edge_types": edge_types,
            "documents": node_types.get("Document", 0),
            "chunks": node_types.get("Chunk", 0),
            "qa_pairs": edge_types.get("ANSWERED_BY", 0),
        }

    def find_unanswered_questions(self) -> list:
        """Encuentra chunks con preguntas que no tienen respuesta asociada."""
        unanswered = []
        for node_id, data in self.G.nodes(data=True):
            if not data.get("is_question"):
                continue
            # Verificar si tiene arista ANSWERED_BY saliente
            has_answer = any(
                edata.get("relation") == "ANSWERED_BY"
                for _, _, edata in self.G.out_edges(node_id, data=True)
            )
            if not has_answer:
                unanswered.append({
                    "chunk_id": node_id,
                    "source": data.get("source_file"),
                    "questions": data.get("questions", [])
                })
        return unanswered


def main():
    parser = argparse.ArgumentParser(description="Consulta el grafo de conocimiento")
    parser.add_argument("--graph", required=True, help="Directorio del grafo")
    parser.add_argument("--query", help="Buscar información")
    parser.add_argument("--concept", help="Documentos con este concepto")
    parser.add_argument("--doc", help="Relaciones de un documento")
    parser.add_argument("--stats", action="store_true", help="Estadísticas")
    parser.add_argument("--unanswered", action="store_true",
                        help="Preguntas sin respuesta")

    args = parser.parse_args()
    querier = GraphQuerier(args.graph)

    if args.stats:
        stats = querier.get_stats()
        print(json.dumps(stats, indent=2, ensure_ascii=False))

    if args.query:
        results = querier.search(args.query)
        print(f"\nResultados para: '{args.query}'")
        for i, r in enumerate(results, 1):
            print(f"\n{i}. [{r['source']} | {r['section']}] (score: {r['score']:.2f})")
            print(f"   {r['text'][:200]}...")

    if args.concept:
        docs = querier.find_related_documents(args.concept)
        print(f"\nDocumentos con '{args.concept}':")
        for d in docs:
            print(f"  - {d['document']} (frecuencia: {d['concept_frequency']})")

    if args.doc:
        rels = querier.get_document_relationships(args.doc)
        print(json.dumps(rels, indent=2, ensure_ascii=False))

    if args.unanswered:
        unanswered = querier.find_unanswered_questions()
        print(f"\nPreguntas sin respuesta ({len(unanswered)}):")
        for u in unanswered[:10]:
            for q in u.get("questions", []):
                print(f"  [{u['source']}] {q}")


if __name__ == "__main__":
    main()
