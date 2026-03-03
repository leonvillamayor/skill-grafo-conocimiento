# Integración con DSPy

DSPy es el framework recomendado para todas las operaciones LLM del skill-grafo-conocimiento. En lugar de escribir prompts manualmente, define Signatures tipadas que DSPy puede optimizar automáticamente.

## Instalación
```bash
pip install dspy-ai networkx
```

## Configuración del LM

```python
import dspy

# Configurar Claude (recomendado)
lm = dspy.LM('anthropic/claude-sonnet-4-6', api_key='TU_KEY')
dspy.configure(lm=lm, track_usage=True)

# Alternativos
# dspy.configure(lm=dspy.LM('openai/gpt-4o-mini'))
# dspy.configure(lm=dspy.LM('ollama_chat/llama3', api_base='http://localhost:11434'))
```

---

## Signatures para extracción del grafo

### Extracción de entidades y relaciones

```python
from typing import Literal
import dspy

class ExtractGraphElements(dspy.Signature):
    """Extrae entidades y relaciones de un fragmento de texto para construir
    un grafo de conocimiento. Identifica conceptos clave, tecnologías,
    personas, procesos y cómo se relacionan entre sí."""

    text: str = dspy.InputField(desc="Fragmento de texto a analizar")
    source_file: str = dspy.InputField(desc="Nombre del archivo fuente")
    section_title: str = dspy.InputField(desc="Título de la sección (puede estar vacío)")

    entities: list[dict] = dspy.OutputField(
        desc="Lista de entidades: [{name, type, description}]. "
             "type puede ser: concept, technology, person, organization, process, question, answer"
    )
    relations: list[dict] = dspy.OutputField(
        desc="Lista de triplas: [{subject, predicate, object}]. "
             "predicates: USES, IMPLEMENTS, EXTENDS, PART_OF, RELATED_TO, ANSWERS, DEFINES, DEPENDS_ON"
    )
    key_concepts: list[str] = dspy.OutputField(
        desc="Los 3-5 conceptos más importantes del fragmento"
    )
    content_type: Literal["definition", "procedure", "example", "question",
                          "answer", "reference", "code", "overview"] = dspy.OutputField()
    is_question: bool = dspy.OutputField(
        desc="True si el fragmento contiene preguntas sobre conceptos"
    )
    questions_found: list[str] = dspy.OutputField(
        desc="Lista de preguntas encontradas en el texto (puede estar vacía)"
    )
```

### Detección de relaciones entre documentos

```python
class DetectDocumentRelationship(dspy.Signature):
    """Determina si dos fragmentos de documentos diferentes están relacionados
    temáticamente y describe la naturaleza de su relación."""

    chunk_a: str = dspy.InputField(desc="Fragmento del documento A")
    chunk_b: str = dspy.InputField(desc="Fragmento del documento B")
    file_a: str = dspy.InputField(desc="Archivo del fragmento A")
    file_b: str = dspy.InputField(desc="Archivo del fragmento B")

    are_related: bool = dspy.OutputField(desc="True si los fragmentos están relacionados")
    relationship_type: Literal["same_topic", "complementary", "contradictory",
                               "one_explains_other", "sequential",
                               "not_related"] = dspy.OutputField()
    shared_concepts: list[str] = dspy.OutputField(
        desc="Conceptos compartidos entre los dos fragmentos"
    )
    confidence: float = dspy.OutputField(desc="Confianza de la relación (0.0 a 1.0)")
```

### Detección de pares Pregunta-Respuesta

```python
class DetectQAPair(dspy.Signature):
    """Determina si un fragmento responde a una pregunta específica encontrada
    en otro documento. Evalúa la relevancia y completitud de la respuesta."""

    question_text: str = dspy.InputField(desc="La pregunta encontrada en el documento")
    question_context: str = dspy.InputField(
        desc="Contexto alrededor de la pregunta (fragmento completo)"
    )
    candidate_answer: str = dspy.InputField(
        desc="Fragmento candidato a contener la respuesta"
    )
    answer_source: str = dspy.InputField(desc="Archivo fuente del candidato")

    answers_question: bool = dspy.OutputField(
        desc="True si el candidato contiene una respuesta a la pregunta"
    )
    answer_quality: Literal["direct", "partial", "indirect",
                            "no_answer"] = dspy.OutputField()
    relevant_excerpt: str = dspy.OutputField(
        desc="La parte específica del candidato que responde la pregunta (max 200 chars)"
    )
    confidence: float = dspy.OutputField(desc="Confianza de que es una respuesta (0.0-1.0)")
```

### Resumen de documento

```python
class SummarizeDocument(dspy.Signature):
    """Genera un resumen conciso de un documento para incluir en el grafo
    como metadata del nodo Document."""

    document_chunks: str = dspy.InputField(
        desc="Texto concatenado de los principales fragmentos del documento"
    )
    file_name: str = dspy.InputField()
    file_format: str = dspy.InputField()

    summary: str = dspy.OutputField(desc="Resumen del documento en 2-3 oraciones")
    main_topics: list[str] = dspy.OutputField(desc="3-5 temas principales")
    document_type: Literal["technical", "conceptual", "reference", "tutorial",
                           "specification", "report", "unknown"] = dspy.OutputField()
```

---

## Módulos DSPy para el grafo

### Módulo de extracción principal

```python
class GraphElementExtractor(dspy.Module):
    """Extrae entidades y relaciones de un chunk usando ChainOfThought."""

    def __init__(self):
        self.extract = dspy.ChainOfThought(ExtractGraphElements)

    def forward(self, text: str, source_file: str, section_title: str = "") -> dspy.Prediction:
        return self.extract(
            text=text,
            source_file=source_file,
            section_title=section_title
        )
```

### Módulo de detección Q&A con BestOfN

```python
class QAPairDetector(dspy.Module):
    """Detecta pares Q&A con máxima confianza usando BestOfN."""

    def __init__(self):
        base = dspy.Predict(DetectQAPair)
        # BestOfN mejora la fiabilidad de la detección
        self.detect = dspy.BestOfN(
            module=base,
            N=3,
            reward_fn=lambda _, pred: float(pred.confidence) if pred.answers_question else 0.0,
            threshold=0.7
        )

    def forward(self, question_text: str, question_context: str,
                candidate_answer: str, answer_source: str) -> dspy.Prediction:
        return self.detect(
            question_text=question_text,
            question_context=question_context,
            candidate_answer=candidate_answer,
            answer_source=answer_source
        )
```

### Módulo de relaciones entre secciones

```python
class SectionRelationshipDetector(dspy.Module):
    """Determina relaciones entre secciones de documentos diferentes."""

    def __init__(self):
        self.detect = dspy.ChainOfThought(DetectDocumentRelationship)

    def forward(self, chunk_a: str, chunk_b: str,
                file_a: str, file_b: str) -> dspy.Prediction:
        pred = self.detect(
            chunk_a=chunk_a[:500],  # limitar para eficiencia
            chunk_b=chunk_b[:500],
            file_a=file_a,
            file_b=file_b
        )
        # Validar con Assertion de DSPy
        dspy.Assert(
            0.0 <= pred.confidence <= 1.0,
            "La confianza debe estar entre 0 y 1"
        )
        return pred
```

### Agente de consulta sobre el grafo (ReAct)

```python
class GraphQueryAgent(dspy.Module):
    """Agente que responde preguntas sobre el grafo usando herramientas de consulta."""

    def __init__(self, graph_querier):
        self.querier = graph_querier
        tools = [
            self._search_chunks,
            self._find_documents,
            self._get_doc_relationships,
            self._find_qa_pairs
        ]
        self.agent = dspy.ReAct(
            "question -> answer, sources",
            tools=tools,
            max_iters=5
        )

    def _search_chunks(self, query: str, top_k: int = 5) -> str:
        """Busca fragmentos relevantes en el grafo de conocimiento."""
        results = self.querier.search(query, top_k)
        return "\n\n".join([
            f"[{r['source']} | {r['section']}]\n{r['text']}"
            for r in results
        ])

    def _find_documents(self, concept: str) -> str:
        """Encuentra documentos que contienen un concepto específico."""
        docs = self.querier.find_related_documents(concept)
        return "\n".join([f"- {d['document']} (frecuencia: {d['concept_frequency']})"
                          for d in docs])

    def _get_doc_relationships(self, doc_name: str) -> str:
        """Obtiene las relaciones de un documento con otros documentos."""
        rels = self.querier.get_document_relationships(doc_name)
        return str(rels)

    def _find_qa_pairs(self, query: str) -> str:
        """Busca pares pregunta-respuesta relacionados con una consulta."""
        results = self.querier.search(query, top_k=10)
        qa_results = [r for r in results if r.get('is_question')]
        return "\n".join([f"Q: {r['text'][:200]}" for r in qa_results[:5]])

    def forward(self, question: str) -> dspy.Prediction:
        return self.agent(question=question)
```

---

## Construcción del grafo con DSPy

### Pipeline completo DSPy

```python
import dspy
import networkx as nx
from pathlib import Path

def build_graph_with_dspy(source_dir: str,
                           output_dir: str = "./knowledge_graph",
                           lm_model: str = "anthropic/claude-sonnet-4-6") -> nx.DiGraph:
    """
    Construye un grafo de conocimiento usando DSPy para todas las operaciones LLM.
    """
    # Configurar DSPy
    lm = dspy.LM(f'anthropic/{lm_model}' if 'claude' in lm_model else lm_model)
    dspy.configure(lm=lm, track_usage=True)

    # Inicializar módulos DSPy
    extractor = GraphElementExtractor()
    summarizer = dspy.Predict(SummarizeDocument)
    rel_detector = SectionRelationshipDetector()

    G = nx.DiGraph()

    # 1. Descubrir y procesar documentos
    from build_graph import discover_local_documents, GraphConfig, EXTRACTORS, SUPPORTED_FORMATS
    config = GraphConfig(source="local", source_path=source_dir)
    documents = discover_local_documents(source_dir, config)

    print(f"Procesando {len(documents)} documentos con DSPy...")

    all_chunks = {}

    for doc_path in documents:
        doc_id = __import__('hashlib').sha256(doc_path.encode()).hexdigest()[:16]
        doc_name = Path(doc_path).name
        ext = Path(doc_path).suffix.lower()
        fmt = SUPPORTED_FORMATS.get(ext, "text")

        # Extraer chunks del documento
        extractor_fn = EXTRACTORS.get(fmt, EXTRACTORS["text"])
        raw_chunks = extractor_fn(doc_path)

        if not raw_chunks:
            continue

        # Agregar nodo documento
        G.add_node(doc_id, type="Document", name=doc_name, path=doc_path)

        # Generar resumen del documento con DSPy
        combined_text = "\n\n".join([c["text"][:300] for c in raw_chunks[:5]])
        try:
            summary_pred = summarizer(
                document_chunks=combined_text,
                file_name=doc_name,
                file_format=fmt
            )
            G.nodes[doc_id]["summary"] = summary_pred.summary
            G.nodes[doc_id]["main_topics"] = summary_pred.main_topics
            G.nodes[doc_id]["doc_type"] = summary_pred.document_type
        except Exception:
            G.nodes[doc_id]["summary"] = ""

        # Procesar cada chunk con DSPy
        for chunk_data in raw_chunks:
            text = chunk_data.get("text", "").strip()
            if len(text) < 30:
                continue

            chunk_id = f"{doc_id}_{__import__('hashlib').sha256(text.encode()).hexdigest()[:12]}"

            # Extraer entidades y relaciones con DSPy
            try:
                extraction = extractor(
                    text=text[:800],  # limitar tokens
                    source_file=doc_name,
                    section_title=chunk_data.get("section", "")
                )

                chunk_node = {
                    "type": "Chunk",
                    "parent_doc": doc_id,
                    "text": text[:800],
                    "section_title": chunk_data.get("section", ""),
                    "content_type": extraction.content_type,
                    "key_concepts": extraction.key_concepts,
                    "is_question": extraction.is_question,
                    "questions": extraction.questions_found[:3],
                    "source_file": doc_name,
                }
                G.add_node(chunk_id, **chunk_node)
                all_chunks[chunk_id] = chunk_node

                # Añadir entidades al grafo
                for entity in extraction.entities[:10]:
                    entity_name = entity.get("name", "").lower().replace(" ", "_")
                    if entity_name:
                        entity_id = f"entity_{entity_name}"
                        if entity_id not in G:
                            G.add_node(entity_id,
                                       type="Concept",
                                       name=entity.get("name"),
                                       entity_type=entity.get("type", "concept"),
                                       description=entity.get("description", ""),
                                       frequency=1)
                        else:
                            G.nodes[entity_id]["frequency"] = \
                                G.nodes[entity_id].get("frequency", 0) + 1

                        G.add_edge(chunk_id, entity_id,
                                   relation="CONTAINS_ENTITY")
                        G.add_edge(entity_id, doc_id,
                                   relation="APPEARS_IN",
                                   frequency=G.nodes[entity_id]["frequency"])

                # Añadir relaciones entre entidades
                for rel in extraction.relations[:10]:
                    subj = rel.get("subject", "").lower().replace(" ", "_")
                    obj = rel.get("object", "").lower().replace(" ", "_")
                    pred = rel.get("predicate", "RELATED_TO")
                    if subj and obj:
                        s_id = f"entity_{subj}"
                        o_id = f"entity_{obj}"
                        if s_id in G and o_id in G:
                            G.add_edge(s_id, o_id,
                                       relation=pred,
                                       extracted_from=chunk_id)

                # Arista Documento → Chunk
                G.add_edge(doc_id, chunk_id,
                           relation="HAS_CHUNK",
                           chunk_index=chunk_data.get("index", 0))

            except Exception as e:
                print(f"  [DSPy error en {doc_name}]: {e}")
                G.add_node(chunk_id,
                           type="Chunk",
                           parent_doc=doc_id,
                           text=text[:500],
                           source_file=doc_name)
                G.add_edge(doc_id, chunk_id, relation="HAS_CHUNK")
                all_chunks[chunk_id] = G.nodes[chunk_id]

    # 2. Detectar Q&A con DSPy (solo si hay preguntas)
    print("Detectando pares Q&A con DSPy...")
    _detect_qa_with_dspy(G, all_chunks)

    # 3. Guardar y devolver
    import os, json
    os.makedirs(output_dir, exist_ok=True)
    data = nx.node_link_data(G)
    with open(f"{output_dir}/graph.json", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)

    # Mostrar uso de tokens
    print(f"\nUso de tokens DSPy: {dspy.settings.lm.history[-1] if hasattr(dspy.settings, 'lm') else 'N/A'}")
    print(f"Grafo guardado en: {output_dir}/graph.json")
    print(f"Nodos: {G.number_of_nodes()} | Aristas: {G.number_of_edges()}")

    return G


def _detect_qa_with_dspy(G: nx.DiGraph, all_chunks: dict):
    """Detecta pares pregunta-respuesta entre chunks de documentos distintos."""
    qa_detector = QAPairDetector()

    question_chunks = [
        (cid, data) for cid, data in G.nodes(data=True)
        if data.get("type") == "Chunk" and data.get("is_question")
    ]

    if not question_chunks:
        print("  No se detectaron preguntas en los documentos.")
        return

    print(f"  Analizando {len(question_chunks)} chunks con preguntas...")

    for q_id, q_data in question_chunks[:20]:  # límite para control de costos
        questions = q_data.get("questions", [])
        if not questions:
            continue

        question_text = questions[0]

        # Buscar candidatos en documentos distintos (top 5 por keyword)
        q_doc = q_data.get("parent_doc")
        candidates = [
            (cid, cdata) for cid, cdata in G.nodes(data=True)
            if cdata.get("type") == "Chunk"
            and cdata.get("parent_doc") != q_doc
            and len(cdata.get("text", "")) > 50
        ][:10]

        for a_id, a_data in candidates:
            try:
                pred = qa_detector(
                    question_text=question_text,
                    question_context=q_data.get("text", "")[:400],
                    candidate_answer=a_data.get("text", "")[:400],
                    answer_source=a_data.get("source_file", "")
                )

                if pred.answers_question and pred.confidence >= 0.6:
                    G.add_edge(q_id, a_id, **{
                        "relation": "ANSWERED_BY",
                        "answer_quality": pred.answer_quality,
                        "confidence": pred.confidence,
                        "relevant_excerpt": pred.relevant_excerpt[:200]
                    })
                    break  # un candidato por pregunta es suficiente

            except Exception:
                pass
```

---

## Optimización de los prompts con DSPy

Una vez que tengas ejemplos de extracciones correctas, puedes optimizar los módulos:

```python
def optimize_extractor(extractor: GraphElementExtractor,
                        training_examples: list[dspy.Example],
                        devset: list[dspy.Example]) -> GraphElementExtractor:
    """
    Optimiza el extractor de entidades usando MIPROv2.

    Los training_examples deben tener campos:
    - text, source_file, section_title (inputs)
    - entities, relations, key_concepts, content_type (outputs esperados)
    """

    def extraction_metric(example, pred, trace=None):
        """Evalúa la calidad de la extracción."""
        # Verifica que extrajo al menos algunas entidades
        has_entities = len(pred.entities) > 0
        # Verifica que los key_concepts son relevantes
        concept_overlap = len(
            set(pred.key_concepts) & set(example.key_concepts)
        ) / max(len(example.key_concepts), 1)
        # Penaliza si no detecta correctamente si es pregunta
        qa_correct = pred.is_question == example.is_question

        return (0.4 * int(has_entities) +
                0.4 * concept_overlap +
                0.2 * int(qa_correct))

    optimizer = dspy.MIPROv2(
        metric=extraction_metric,
        auto="light",          # "light" para pruebas, "medium" para producción
        num_threads=4,
    )

    optimized_extractor = optimizer.compile(
        extractor,
        trainset=training_examples,
        valset=devset
    )

    # Guardar optimización para reusar
    optimized_extractor.save("./optimized_extractor.json")
    print("Extractor optimizado guardado en optimized_extractor.json")

    return optimized_extractor


# Para cargar el extractor optimizado:
def load_optimized_extractor(path: str = "./optimized_extractor.json"):
    extractor = GraphElementExtractor()
    extractor.load(path)
    return extractor
```

---

## Evaluación con DSPy

```python
def evaluate_graph_quality(graph_dir: str,
                             test_examples: list[dspy.Example]) -> float:
    """
    Evalúa la calidad del grafo construido usando dspy.Evaluate.
    """
    extractor = GraphElementExtractor()

    def quality_metric(example, pred, trace=None):
        """Métrica de calidad para la extracción del grafo."""
        # F1 sobre key_concepts
        gold_concepts = set(c.lower() for c in example.key_concepts)
        pred_concepts = set(c.lower() for c in pred.key_concepts)

        if not gold_concepts and not pred_concepts:
            return 1.0
        if not gold_concepts or not pred_concepts:
            return 0.0

        tp = len(gold_concepts & pred_concepts)
        precision = tp / len(pred_concepts) if pred_concepts else 0
        recall = tp / len(gold_concepts) if gold_concepts else 0

        if precision + recall == 0:
            return 0.0
        return 2 * precision * recall / (precision + recall)

    evaluator = dspy.Evaluate(
        devset=test_examples,
        metric=quality_metric,
        num_threads=4,
        display_progress=True,
        display_table=3,
        save_as_csv=f"{graph_dir}/evaluation_results.csv"
    )

    score = evaluator(extractor)
    print(f"\nPuntuación de calidad del grafo: {score.score:.1f}%")
    return score.score
```

---

## Consultas con DSPy Streaming

```python
import asyncio
import dspy

async def stream_graph_query(question: str, graph_querier) -> None:
    """Responde preguntas sobre el grafo con streaming en tiempo real."""
    lm = dspy.LM('anthropic/claude-sonnet-4-6')
    dspy.configure(lm=lm)

    class GraphAnswer(dspy.Signature):
        """Responde preguntas sobre el grafo de conocimiento usando el contexto."""
        context: str = dspy.InputField()
        question: str = dspy.InputField()
        answer: str = dspy.OutputField(desc="Respuesta detallada citando las fuentes")
        sources: list[str] = dspy.OutputField(desc="Archivos fuente usados")

    cot = dspy.ChainOfThought(GraphAnswer)
    stream_program = dspy.streamify(cot, async_streaming=True)

    # Obtener contexto del grafo
    results = graph_querier.search(question, top_k=5)
    context = "\n\n".join([
        f"[{r['source']} | {r['section']}]\n{r['text']}"
        for r in results
    ])

    print(f"\nRespuesta: ", end="", flush=True)
    async for chunk in stream_program(context=context, question=question):
        if isinstance(chunk, dspy.Prediction):
            print(f"\n\nFuentes: {chunk.sources}")
        else:
            print(chunk, end="", flush=True)


# Ejecutar:
# asyncio.run(stream_graph_query("¿Cómo se configura autenticación?", querier))
```

---

## Uso rápido: DSPy + Grafo

```python
from references.dspy_integration import (
    build_graph_with_dspy,
    GraphQueryAgent
)
from scripts.query_graph import GraphQuerier
import asyncio

# 1. Construir el grafo con DSPy
graph = build_graph_with_dspy(
    source_dir="./mis-documentos",
    output_dir="./knowledge_graph",
    lm_model="claude-sonnet-4-6"
)

# 2. Consultar con agente ReAct
querier = GraphQuerier("./knowledge_graph")
agent = GraphQueryAgent(querier)

result = agent(question="¿Qué documentos hablan sobre configuración de seguridad?")
print(result.answer)
print("Fuentes:", result.sources)

# 3. O consultar con streaming
asyncio.run(stream_graph_query(
    "¿Cómo se implementa JWT en este proyecto?",
    querier
))
```
