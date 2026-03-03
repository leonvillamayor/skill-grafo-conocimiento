# Procesamiento de Documentos (2026)

## Estrategias de chunking

El chunking (fragmentación) determina los nodos del grafo. Elige según el tipo de contenido y el año de publicación de la estrategia:

| Estrategia | Cuándo usar | Herramienta |
|------------|-------------|-------------|
| `fixed` | Texto continuo, longitud uniforme | tiktoken |
| `paragraph` | Documentación, prosa estructurada | nltk |
| `semantic` | Documentos temáticos heterogéneos | Chonkie, sentence-transformers |
| `contextual` | ★ Recomendado 2026, máxima calidad | Chonkie + Claude |
| `atomic_facts` | GraphRAG, hechos para entidades | LLM |

### 1. Contextual Chunking (recomendado 2026)

Genera contexto situado para cada chunk usando el documento completo. Mejora la recuperación en ~20%.

```python
from chonkie import SemanticChunker
import anthropic

class ContextualChunker:
    """
    Patrón de Vishal Mysore (2025): contextual chunking > semantic chunking.
    Cada chunk lleva consigo un resumen de su posición en el documento.
    """
    def __init__(self, chunk_size: int = 512):
        self.base_chunker = SemanticChunker(
            embedding_model="sentence-transformers/all-MiniLM-L6-v2",
            chunk_size=chunk_size,
            similarity_threshold=0.8
        )
        self.client = anthropic.Anthropic()

    def chunk(self, text: str, doc_summary: str = None) -> list[dict]:
        raw_chunks = self.base_chunker.chunk(text)

        if doc_summary is None:
            doc_summary = self._summarize_document(text)

        return [
            {
                "text": chunk.text,
                "context": self._generate_context(chunk.text, doc_summary, text),
                "start_char": chunk.start_index,
                "end_char": chunk.end_index
            }
            for chunk in raw_chunks
        ]

    def _generate_context(self, chunk_text: str, doc_summary: str, full_text: str) -> str:
        prompt = f"""Documento completo (resumen): {doc_summary}

Fragmento específico:
{chunk_text}

Explica en 1-2 oraciones el rol y contexto de este fragmento dentro del documento completo.
Sé conciso y específico."""

        response = self.client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=150,
            messages=[{"role": "user", "content": prompt}]
        )
        return response.content[0].text

    def _summarize_document(self, text: str) -> str:
        response = self.client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=200,
            messages=[{"role": "user", "content": f"Resume en 3 oraciones este documento:\n{text[:3000]}"}]
        )
        return response.content[0].text
```

### 2. Atomic Facts / Graph Fact Synthesis (GFS)

```python
class AtomicFactExtractor:
    """
    Patrón de James Stakelum (2024): convierte texto en hechos atómicos.
    Ideal para grafos de conocimiento con entidades bien definidas.
    """
    def __init__(self):
        self.client = anthropic.Anthropic()

    def extract_atomic_facts(self, text: str) -> list[str]:
        prompt = f"""Extrae hechos atómicos y auto-contenidos de este texto.
Cada hecho debe ser:
- Una sola oración completa
- Verificable individualmente
- Auto-contenido (no necesita contexto adicional)
- Específico y concreto (no abstracto)

Texto:
{text}

Devuelve solo los hechos, uno por línea, sin numeración."""

        response = self.client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=1000,
            messages=[{"role": "user", "content": prompt}]
        )
        facts = [line.strip() for line in response.content[0].text.split("\n") if line.strip()]
        return facts
```

### 3. Semantic Chunking con Chonkie

```python
from chonkie import SemanticChunker, TokenChunker, SentenceChunker

def get_chunker(strategy: str = "semantic", chunk_size: int = 512, overlap: int = 50):
    if strategy == "semantic":
        return SemanticChunker(
            embedding_model="sentence-transformers/all-MiniLM-L6-v2",
            chunk_size=chunk_size,
            similarity_threshold=0.8
        )
    elif strategy == "fixed":
        return TokenChunker(chunk_size=chunk_size, chunk_overlap=overlap)
    elif strategy == "sentence":
        return SentenceChunker(chunk_size=chunk_size, chunk_overlap=overlap)
    else:
        return TokenChunker(chunk_size=chunk_size, chunk_overlap=overlap)
```

---

## Extractores de texto por formato

### PDF (con Docling - recomendado 2026)

Docling de IBM supera a PyMuPDF y Unstructured para PDFs con tablas y columnas complejas.

```python
from docling.document_converter import DocumentConverter

class PDFExtractor:
    """Docling: mejor extractor de PDFs en 2026 (tablas, columnas, imágenes)."""
    def __init__(self):
        self.converter = DocumentConverter()

    def extract(self, file_path: str) -> dict:
        result = self.converter.convert(file_path)
        doc = result.document

        return {
            "text": doc.export_to_markdown(),
            "sections": self._extract_sections(doc),
            "tables": [t.export_to_dataframe() for t in doc.tables],
            "metadata": {
                "title": doc.name,
                "page_count": len(doc.pages)
            }
        }

    def _extract_sections(self, doc) -> list[dict]:
        sections = []
        for item in doc.body.children:
            if hasattr(item, "text"):
                sections.append({
                    "title": getattr(item, "heading", None),
                    "text": item.text,
                    "level": getattr(item, "level", 0)
                })
        return sections

# Alternativa con PyPDF2 (más simple, sin dependencias pesadas)
def extract_pdf_simple(file_path: str) -> str:
    from pypdf import PdfReader
    reader = PdfReader(file_path)
    return "\n\n".join(page.extract_text() or "" for page in reader.pages)
```

### DOCX
```python
def extract_docx(file_path: str) -> dict:
    from docx import Document
    doc = Document(file_path)

    sections = []
    current_section = {"title": None, "text": [], "level": 0}

    for para in doc.paragraphs:
        if para.style.name.startswith("Heading"):
            if current_section["text"]:
                sections.append({
                    "title": current_section["title"],
                    "text": "\n".join(current_section["text"])
                })
            level = int(para.style.name.split(" ")[-1]) if para.style.name != "Heading" else 1
            current_section = {"title": para.text, "text": [], "level": level}
        else:
            if para.text.strip():
                current_section["text"].append(para.text)

    if current_section["text"]:
        sections.append({
            "title": current_section["title"],
            "text": "\n".join(current_section["text"])
        })

    return {
        "text": "\n\n".join(p.text for p in doc.paragraphs if p.text.strip()),
        "sections": sections,
        "metadata": {"paragraph_count": len(doc.paragraphs)}
    }
```

### Markdown
```python
def extract_markdown(file_path: str) -> dict:
    import re
    with open(file_path, encoding="utf-8") as f:
        content = f.read()

    sections = []
    current = {"title": None, "text": [], "level": 0}

    for line in content.split("\n"):
        heading_match = re.match(r"^(#{1,6})\s+(.+)", line)
        if heading_match:
            if current["text"]:
                sections.append({
                    "title": current["title"],
                    "text": "\n".join(current["text"]),
                    "level": current["level"]
                })
            current = {
                "title": heading_match.group(2),
                "text": [],
                "level": len(heading_match.group(1))
            }
        else:
            current["text"].append(line)

    if current["text"]:
        sections.append({"title": current["title"],
                          "text": "\n".join(current["text"]),
                          "level": current["level"]})

    return {"text": content, "sections": sections}
```

### Código fuente
```python
def extract_code(file_path: str) -> dict:
    """Para archivos de código: extrae funciones, clases y comentarios."""
    with open(file_path, encoding="utf-8", errors="ignore") as f:
        content = f.read()

    ext = Path(file_path).suffix.lower()

    # Para Python: extraer docstrings y definiciones
    if ext == ".py":
        import ast
        try:
            tree = ast.parse(content)
            elements = []
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
                    docstring = ast.get_docstring(node) or ""
                    elements.append({
                        "type": type(node).__name__,
                        "name": node.name,
                        "docstring": docstring,
                        "line": node.lineno
                    })
            return {"text": content, "sections": elements, "language": "python"}
        except SyntaxError:
            pass

    return {"text": content, "sections": [{"text": content}], "language": ext.lstrip(".")}
```

### JSON / YAML
```python
def extract_json(file_path: str) -> dict:
    import json
    with open(file_path, encoding="utf-8") as f:
        data = json.load(f)
    text = json.dumps(data, ensure_ascii=False, indent=2)
    return {"text": text, "sections": [{"text": text}], "structured_data": data}

def extract_yaml(file_path: str) -> dict:
    import yaml
    with open(file_path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    text = yaml.dump(data, allow_unicode=True)
    return {"text": text, "sections": [{"text": text}], "structured_data": data}
```

---

## DocumentProcessor: coordinador central

```python
class DocumentProcessor:
    """Coordina la extracción y chunking para cualquier formato."""

    EXTRACTORS = {
        "pdf": extract_pdf_docling,
        "docx": extract_docx,
        "md": extract_markdown,
        "txt": lambda p: {"text": open(p).read(), "sections": []},
        "json": extract_json,
        "yaml": extract_yaml,
        "py": extract_code,
        "js": extract_code,
        "ts": extract_code,
    }

    def __init__(self, chunk_strategy: str = "contextual", chunk_size: int = 512):
        self.chunk_strategy = chunk_strategy
        self.chunker = get_chunker(chunk_strategy, chunk_size)
        if chunk_strategy == "contextual":
            self.contextual_chunker = ContextualChunker(chunk_size)

    def process(self, file_path: str, metadata: dict) -> dict:
        """Procesa un documento y devuelve chunks listos para el grafo."""
        fmt = metadata.get("format", "txt")
        extractor = self.EXTRACTORS.get(fmt, lambda p: {"text": open(p).read(), "sections": []})

        extracted = extractor(file_path)
        text = extracted.get("text", "")

        if self.chunk_strategy == "contextual":
            chunks = self.contextual_chunker.chunk(text)
        else:
            raw_chunks = self.chunker.chunk(text)
            chunks = [{"text": c.text, "context": None} for c in raw_chunks]

        return {
            "document": metadata,
            "text": text,
            "sections": extracted.get("sections", []),
            "chunks": [
                {
                    "id": f"{metadata['path']}::chunk_{i}",
                    "parent_doc": metadata["path"],
                    "text": chunk["text"],
                    "context": chunk.get("context"),
                    "chunk_index": i,
                    "strategy": self.chunk_strategy
                }
                for i, chunk in enumerate(chunks)
            ],
            "metadata": {
                "chunk_count": len(chunks),
                "total_chars": len(text),
                "sections_count": len(extracted.get("sections", []))
            }
        }
```
