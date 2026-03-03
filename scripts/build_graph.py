#!/usr/bin/env python3
"""
Knowledge Graph Builder — Script principal.

Uso:
    python build_graph.py --source local --path ./docs --output ./graph
    python build_graph.py --source s3 --path s3://bucket/prefix --output ./graph
    python build_graph.py --help
"""

import os
import sys
import json
import hashlib
import argparse
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from datetime import datetime

try:
    import networkx as nx
except ImportError:
    print("Instala dependencias: pip install networkx")
    sys.exit(1)

# ─── Configuración ─────────────────────────────────────────────────────────────

SUPPORTED_FORMATS = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".doc": "docx",
    ".txt": "text",
    ".md": "markdown",
    ".markdown": "markdown",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".py": "code",
    ".js": "code",
    ".ts": "code",
    ".html": "html",
    ".htm": "html",
    ".csv": "csv",
}

EXCLUDE_PATTERNS = [
    ".git", ".svn", ".hg", "node_modules", "__pycache__",
    ".venv", "venv", ".DS_Store", "Thumbs.db", ".pytest_cache",
    "dist", "build", ".next", ".nuxt",
]

QUESTION_PATTERNS = [
    r'\?',
    r'^[¿¡]',
    r'^(what|how|why|when|who|where|which|is|are|can|could|should|would)\s',
    r'^(qué|cómo|por qué|cuándo|quién|dónde|cuál|es|son|puede|podría)\s',
]


@dataclass
class GraphConfig:
    source: str = "local"
    source_path: str = "."
    recursive: bool = True
    formats: list = field(default_factory=lambda: list(SUPPORTED_FORMATS.keys()))
    exclude_patterns: list = field(default_factory=lambda: EXCLUDE_PATTERNS.copy())
    max_file_size_mb: float = 50.0
    chunk_strategy: str = "paragraph"
    chunk_size: int = 512
    chunk_overlap: int = 50
    extract_entities: bool = True
    detect_qa_pairs: bool = True
    similarity_threshold: float = 0.75
    output_format: str = "json"
    output_path: str = "./knowledge_graph"
    use_embeddings: bool = False  # False por defecto (requiere sentence-transformers)
    llm_model: str = "claude-sonnet-4-6"
    anthropic_api_key: Optional[str] = None


# ─── Utilidades ────────────────────────────────────────────────────────────────

def file_hash(path: str) -> str:
    return hashlib.sha256(path.encode()).hexdigest()[:16]


def chunk_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def is_document(path: str, formats: list) -> bool:
    return Path(path).suffix.lower() in formats


def should_exclude(path: str, patterns: list) -> bool:
    path_parts = Path(path).parts
    return any(p in path_parts for p in patterns)


def detect_questions(text: str) -> list:
    sentences = re.split(r'[.!]\s+', text)
    questions = []
    for s in sentences:
        s = s.strip()
        if any(re.search(p, s, re.IGNORECASE) for p in QUESTION_PATTERNS):
            if len(s) > 10:
                questions.append(s)
    return questions


# ─── Extractores de texto ───────────────────────────────────────────────────────

def extract_text_txt(path: str) -> list:
    try:
        with open(path, 'r', encoding='utf-8', errors='replace') as f:
            content = f.read()
        paragraphs = [p.strip() for p in content.split('\n\n') if p.strip()]
        return [{"text": p, "section": "Contenido", "index": i}
                for i, p in enumerate(paragraphs)]
    except Exception as e:
        return [{"text": f"[Error leyendo archivo: {e}]", "section": "Error", "index": 0}]


def extract_text_markdown(path: str) -> list:
    try:
        with open(path, 'r', encoding='utf-8', errors='replace') as f:
            content = f.read()

        chunks = []
        current_section = "Introducción"
        current_text = []

        for line in content.split('\n'):
            if re.match(r'^#{1,6}\s+', line):
                if current_text:
                    text = '\n'.join(current_text).strip()
                    if text:
                        chunks.append({
                            "text": text,
                            "section": current_section,
                            "index": len(chunks)
                        })
                current_section = re.sub(r'^#{1,6}\s+', '', line).strip()
                current_text = []
            else:
                current_text.append(line)

        if current_text:
            text = '\n'.join(current_text).strip()
            if text:
                chunks.append({
                    "text": text,
                    "section": current_section,
                    "index": len(chunks)
                })

        return chunks or [{"text": content[:2000], "section": "Contenido", "index": 0}]
    except Exception as e:
        return [{"text": f"[Error: {e}]", "section": "Error", "index": 0}]


def extract_text_pdf(path: str) -> list:
    try:
        import pypdf2
        chunks = []
        with open(path, 'rb') as f:
            reader = pypdf2.PdfReader(f)
            for i, page in enumerate(reader.pages):
                text = page.extract_text()
                if text and text.strip():
                    chunks.append({
                        "text": text.strip(),
                        "section": f"Página {i+1}",
                        "index": i
                    })
        return chunks
    except ImportError:
        return [{"text": f"[pypdf2 no instalado. pip install pypdf2]",
                 "section": "Error", "index": 0}]
    except Exception as e:
        return [{"text": f"[Error leyendo PDF: {e}]", "section": "Error", "index": 0}]


def extract_text_docx(path: str) -> list:
    try:
        from docx import Document
        doc = Document(path)
        chunks = []
        current_section = "Inicio"
        current_paras = []

        for para in doc.paragraphs:
            if para.style.name.startswith('Heading'):
                if current_paras:
                    text = '\n'.join(current_paras).strip()
                    if text:
                        chunks.append({
                            "text": text,
                            "section": current_section,
                            "index": len(chunks)
                        })
                current_section = para.text.strip() or current_section
                current_paras = []
            elif para.text.strip():
                current_paras.append(para.text.strip())

        if current_paras:
            text = '\n'.join(current_paras).strip()
            if text:
                chunks.append({"text": text, "section": current_section,
                                "index": len(chunks)})

        return chunks or [{"text": "[Documento vacío]", "section": "Vacío", "index": 0}]
    except ImportError:
        return [{"text": "[python-docx no instalado. pip install python-docx]",
                 "section": "Error", "index": 0}]
    except Exception as e:
        return [{"text": f"[Error: {e}]", "section": "Error", "index": 0}]


def extract_text_json(path: str) -> list:
    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        text = json.dumps(data, ensure_ascii=False, indent=2)
        # Dividir en chunks de ~500 chars
        chunks = []
        for i in range(0, len(text), 1000):
            chunk = text[i:i+1000]
            if chunk.strip():
                chunks.append({"text": chunk, "section": f"Parte {i//1000 + 1}",
                                "index": i//1000})
        return chunks
    except Exception as e:
        return extract_text_txt(path)


def extract_text_code(path: str) -> list:
    return extract_text_txt(path)


EXTRACTORS = {
    "text": extract_text_txt,
    "markdown": extract_text_markdown,
    "pdf": extract_text_pdf,
    "docx": extract_text_docx,
    "json": extract_text_json,
    "yaml": extract_text_txt,
    "code": extract_text_code,
    "html": extract_text_txt,
    "csv": extract_text_txt,
}


# ─── Traversal de directorios ───────────────────────────────────────────────────

def discover_local_documents(root: str, config: GraphConfig) -> list:
    """Recorre el directorio y devuelve lista de archivos."""
    documents = []
    root_path = Path(root)

    for path in root_path.rglob("*") if config.recursive else root_path.glob("*"):
        if not path.is_file():
            continue
        if should_exclude(str(path), config.exclude_patterns):
            continue
        if path.suffix.lower() not in config.formats:
            continue
        size_mb = path.stat().st_size / (1024 * 1024)
        if size_mb > config.max_file_size_mb:
            print(f"  [skip] {path.name} ({size_mb:.1f} MB > límite)")
            continue
        documents.append(str(path))

    return sorted(documents)


def discover_s3_documents(uri: str, config: GraphConfig) -> list:
    """Descubre documentos en S3."""
    try:
        import boto3
        # Parsear s3://bucket/prefix
        uri = uri.replace("s3://", "")
        parts = uri.split("/", 1)
        bucket = parts[0]
        prefix = parts[1] if len(parts) > 1 else ""

        s3 = boto3.client('s3')
        documents = []
        paginator = s3.get_paginator('list_objects_v2')

        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            for obj in page.get('Contents', []):
                key = obj['Key']
                ext = Path(key).suffix.lower()
                if ext in config.formats:
                    size_mb = obj['Size'] / (1024 * 1024)
                    if size_mb <= config.max_file_size_mb:
                        documents.append(f"s3://{bucket}/{key}")

        return documents
    except ImportError:
        print("[ERROR] boto3 no instalado. pip install boto3")
        return []


# ─── Constructor principal ──────────────────────────────────────────────────────

class KnowledgeGraphBuilder:
    def __init__(self, config: Optional[GraphConfig] = None, **kwargs):
        if config:
            self.config = config
        else:
            self.config = GraphConfig(**kwargs)

        self.G = nx.DiGraph()
        self.chunks = {}  # id → chunk data
        self.stats = {
            "documents_discovered": 0,
            "documents_processed": 0,
            "chunks_created": 0,
            "relationships_created": 0,
            "concepts_found": 0,
            "qa_pairs": 0,
            "errors": 0,
            "start_time": datetime.now().isoformat()
        }

    def build(self) -> nx.DiGraph:
        """Pipeline completo de construcción del grafo."""
        print(f"\n{'='*60}")
        print(f"  GRAFO DE CONOCIMIENTO — Construyendo...")
        print(f"{'='*60}")
        print(f"  Fuente: {self.config.source}://{self.config.source_path}")
        print(f"  Salida: {self.config.output_path}")
        print(f"{'='*60}\n")

        # 1. Descubrir documentos
        documents = self._discover_documents()
        self.stats["documents_discovered"] = len(documents)
        print(f"[1/4] Documentos descubiertos: {len(documents)}")

        # 2. Procesar cada documento
        print(f"[2/4] Procesando documentos...")
        for i, doc_path in enumerate(documents):
            try:
                self._process_document(doc_path, i)
                print(f"  [{i+1}/{len(documents)}] {Path(doc_path).name}")
            except Exception as e:
                print(f"  [ERROR] {doc_path}: {e}")
                self.stats["errors"] += 1

        # 3. Crear relaciones entre documentos
        print(f"[3/4] Calculando relaciones entre documentos...")
        self._create_inter_document_relationships()

        # 4. Detectar relaciones Q&A
        print(f"[4/4] Detectando pares Pregunta-Respuesta...")
        self._detect_qa_pairs()

        self.stats["end_time"] = datetime.now().isoformat()
        print(f"\n{'='*60}")
        print(f"  COMPLETADO")
        print(f"  Nodos: {self.G.number_of_nodes()}")
        print(f"  Aristas: {self.G.number_of_edges()}")
        print(f"  Documentos: {self.stats['documents_processed']}")
        print(f"  Chunks: {self.stats['chunks_created']}")
        print(f"  Pares Q&A: {self.stats['qa_pairs']}")
        print(f"{'='*60}\n")

        return self.G

    def _discover_documents(self) -> list:
        if self.config.source == "local":
            return discover_local_documents(self.config.source_path, self.config)
        elif self.config.source == "s3":
            return discover_s3_documents(self.config.source_path, self.config)
        else:
            print(f"[WARNING] Fuente '{self.config.source}' no implementada. Usando local.")
            return discover_local_documents(self.config.source_path, self.config)

    def _process_document(self, doc_path: str, index: int):
        doc_id = file_hash(doc_path)
        doc_name = Path(doc_path).name
        ext = Path(doc_path).suffix.lower()
        fmt = SUPPORTED_FORMATS.get(ext, "text")

        # Nodo del documento
        self.G.add_node(doc_id, **{
            "type": "Document",
            "name": doc_name,
            "path": doc_path,
            "format": fmt,
            "doc_index": index,
            "directory": str(Path(doc_path).parent)
        })

        # Extraer chunks
        extractor = EXTRACTORS.get(fmt, extract_text_txt)
        raw_chunks = extractor(doc_path)

        # Procesar chunks
        prev_chunk_id = None
        for chunk_data in raw_chunks:
            text = chunk_data.get("text", "").strip()
            if len(text) < 20:  # skip chunks muy cortos
                continue

            chunk_id = f"{doc_id}_{chunk_hash(text)}"
            questions = detect_questions(text)

            chunk_node = {
                "type": "Chunk",
                "parent_doc": doc_id,
                "text": text[:1000],  # limitar para el grafo
                "text_full": text,
                "section_title": chunk_data.get("section", ""),
                "chunk_index": chunk_data.get("index", 0),
                "word_count": len(text.split()),
                "is_question": bool(questions),
                "questions": questions[:3],  # max 3 preguntas por chunk
                "source_file": doc_name,
            }

            self.G.add_node(chunk_id, **chunk_node)
            self.chunks[chunk_id] = chunk_node

            # Arista Documento → Chunk
            self.G.add_edge(doc_id, chunk_id,
                            relation="HAS_CHUNK",
                            chunk_index=chunk_data.get("index", 0))

            # Arista Chunk → Chunk anterior (secuencia)
            if prev_chunk_id:
                self.G.add_edge(prev_chunk_id, chunk_id,
                                relation="NEXT_CHUNK")

            prev_chunk_id = chunk_id
            self.stats["chunks_created"] += 1

        # Documentos en el mismo directorio → relacionar
        doc_dir = str(Path(doc_path).parent)
        for node_id, data in self.G.nodes(data=True):
            if (data.get("type") == "Document" and
                    node_id != doc_id and
                    data.get("directory") == doc_dir):
                if not self.G.has_edge(doc_id, node_id):
                    self.G.add_edge(doc_id, node_id,
                                    relation="SAME_DIRECTORY",
                                    directory=doc_dir)
                    self.stats["relationships_created"] += 1

        self.stats["documents_processed"] += 1

    def _create_inter_document_relationships(self):
        """Detecta relaciones de contenido compartido entre documentos."""
        # Buscar conceptos compartidos por keyword matching simple
        doc_keywords = {}
        for node_id, data in self.G.nodes(data=True):
            if data.get("type") == "Document":
                # Recoger todos los chunks de este documento
                chunks_text = []
                for _, chunk_id in self.G.out_edges(node_id):
                    chunk_data = self.G.nodes.get(chunk_id, {})
                    if chunk_data.get("type") == "Chunk":
                        chunks_text.append(chunk_data.get("text", ""))

                # Extraer keywords (palabras largas frecuentes)
                all_text = " ".join(chunks_text).lower()
                words = re.findall(r'\b[a-záéíóúñA-ZÁÉÍÓÚÑ]{5,}\b', all_text)
                word_freq = {}
                for w in words:
                    word_freq[w] = word_freq.get(w, 0) + 1
                top_keywords = set(w for w, f in word_freq.items() if f >= 3)
                doc_keywords[node_id] = top_keywords

        # Crear aristas entre documentos con keywords en común
        doc_ids = list(doc_keywords.keys())
        for i in range(len(doc_ids)):
            for j in range(i + 1, len(doc_ids)):
                shared = doc_keywords[doc_ids[i]] & doc_keywords[doc_ids[j]]
                if len(shared) >= 3:
                    similarity = len(shared) / max(
                        len(doc_keywords[doc_ids[i]]),
                        len(doc_keywords[doc_ids[j]]), 1
                    )
                    self.G.add_edge(doc_ids[i], doc_ids[j], **{
                        "relation": "RELATED_TO",
                        "shared_concepts": list(shared)[:10],
                        "similarity": round(similarity, 3)
                    })
                    self.stats["relationships_created"] += 1

    def _detect_qa_pairs(self):
        """Busca chunks con preguntas y les asocia posibles respuestas."""
        question_chunks = [
            (nid, data) for nid, data in self.G.nodes(data=True)
            if data.get("type") == "Chunk" and data.get("is_question")
        ]

        for q_id, q_data in question_chunks:
            q_text = " ".join(q_data.get("questions", [])).lower()
            if not q_text:
                continue

            # Buscar chunks que contengan keywords de la pregunta
            q_keywords = set(re.findall(r'\b[a-záéíóúñ]{4,}\b', q_text))

            best_match = None
            best_score = 0

            for a_id, a_data in self.G.nodes(data=True):
                if (a_data.get("type") != "Chunk" or
                        a_id == q_id or
                        a_data.get("parent_doc") == q_data.get("parent_doc")):
                    continue

                a_text = a_data.get("text", "").lower()
                a_keywords = set(re.findall(r'\b[a-záéíóúñ]{4,}\b', a_text))

                overlap = len(q_keywords & a_keywords)
                if overlap > best_score and overlap >= 2:
                    best_score = overlap
                    best_match = a_id

            if best_match:
                self.G.add_edge(q_id, best_match, **{
                    "relation": "ANSWERED_BY",
                    "keyword_overlap": best_score,
                    "confidence": min(best_score / max(len(q_keywords), 1), 1.0)
                })
                self.stats["qa_pairs"] += 1
                self.stats["relationships_created"] += 1

    def save(self, output_dir: Optional[str] = None):
        """Guarda el grafo y los artefactos asociados."""
        output_dir = output_dir or self.config.output_path
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(f"{output_dir}/stats", exist_ok=True)
        os.makedirs(f"{output_dir}/index", exist_ok=True)

        # Grafo principal (JSON)
        graph_data = nx.node_link_data(self.G)
        with open(f"{output_dir}/graph.json", "w", encoding="utf-8") as f:
            json.dump(graph_data, f, ensure_ascii=False, indent=2, default=str)

        # Índice de chunks
        chunks_index = {}
        for nid, data in self.G.nodes(data=True):
            if data.get("type") == "Chunk":
                chunks_index[nid] = {
                    "source": data.get("source_file"),
                    "section": data.get("section_title"),
                    "is_question": data.get("is_question", False),
                    "word_count": data.get("word_count", 0),
                }

        with open(f"{output_dir}/index/chunks.json", "w", encoding="utf-8") as f:
            json.dump(chunks_index, f, ensure_ascii=False, indent=2)

        # Estadísticas
        self.stats["graph_nodes"] = self.G.number_of_nodes()
        self.stats["graph_edges"] = self.G.number_of_edges()
        with open(f"{output_dir}/stats/summary.json", "w") as f:
            json.dump(self.stats, f, indent=2)

        # Informe legible
        self._generate_report(output_dir)

        print(f"Grafo guardado en: {output_dir}/")

    def _generate_report(self, output_dir: str):
        """Genera un informe markdown del grafo."""
        doc_nodes = [(n, d) for n, d in self.G.nodes(data=True)
                     if d.get("type") == "Document"]
        chunk_nodes = [(n, d) for n, d in self.G.nodes(data=True)
                       if d.get("type") == "Chunk"]
        qa_edges = [(s, t, d) for s, t, d in self.G.edges(data=True)
                    if d.get("relation") == "ANSWERED_BY"]
        related_edges = [(s, t, d) for s, t, d in self.G.edges(data=True)
                         if d.get("relation") == "RELATED_TO"]

        report = f"""# Informe del Grafo de Conocimiento

Generado: {self.stats.get('end_time', 'N/A')}
Fuente: {self.config.source}://{self.config.source_path}

## Resumen

| Métrica | Valor |
|---------|-------|
| Documentos procesados | {self.stats['documents_processed']} |
| Chunks creados | {self.stats['chunks_created']} |
| Nodos totales | {self.G.number_of_nodes()} |
| Aristas totales | {self.G.number_of_edges()} |
| Pares Q&A detectados | {self.stats['qa_pairs']} |
| Relaciones entre docs | {len(related_edges)} |
| Errores | {self.stats['errors']} |

## Documentos indexados

"""
        for doc_id, doc_data in sorted(doc_nodes, key=lambda x: x[1].get("name", "")):
            n_chunks = len([e for e in self.G.out_edges(doc_id)
                            if self.G.nodes[e[1]].get("type") == "Chunk"])
            report += f"- **{doc_data.get('name')}** ({n_chunks} chunks) — `{doc_data.get('path')}`\n"

        if qa_edges:
            report += "\n## Pares Pregunta-Respuesta detectados\n\n"
            for q_id, a_id, edge_data in qa_edges[:20]:  # max 20
                q_data = self.G.nodes.get(q_id, {})
                a_data = self.G.nodes.get(a_id, {})
                q_text = q_data.get("questions", ["?"])[0][:100]
                a_src = a_data.get("source_file", "?")
                report += f"- **Q:** {q_text}  \n"
                report += f"  **R:** (en `{a_src}`) — confianza: {edge_data.get('confidence', 0):.2f}\n\n"

        os.makedirs(f"{output_dir}/reports", exist_ok=True)
        with open(f"{output_dir}/reports/graph_report.md", "w", encoding="utf-8") as f:
            f.write(report)


# ─── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Construye un grafo de conocimiento desde un directorio de documentos"
    )
    parser.add_argument("--source", default="local",
                        choices=["local", "s3", "azure", "gcp"],
                        help="Tipo de fuente (default: local)")
    parser.add_argument("--path", default=".",
                        help="Ruta al directorio o URI cloud")
    parser.add_argument("--output", default="./knowledge_graph",
                        help="Directorio de salida")
    parser.add_argument("--formats", nargs="+", default=None,
                        help="Formatos a incluir: pdf docx txt md ...")
    parser.add_argument("--no-recursive", action="store_true",
                        help="No recorrer subdirectorios")
    parser.add_argument("--max-size", type=float, default=50.0,
                        help="Tamaño máximo de archivo en MB")

    args = parser.parse_args()

    config = GraphConfig(
        source=args.source,
        source_path=args.path,
        output_path=args.output,
        recursive=not args.no_recursive,
        max_file_size_mb=args.max_size,
    )
    if args.formats:
        config.formats = [f".{f.lstrip('.')}" for f in args.formats]

    builder = KnowledgeGraphBuilder(config)
    builder.build()
    builder.save()


if __name__ == "__main__":
    main()
