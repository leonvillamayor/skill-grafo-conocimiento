# Fuentes de Datos para el Grafo de Conocimiento (2026)

## Fuentes soportadas

### Local
```python
from pathlib import Path
from typing import Generator

SUPPORTED_FORMATS = {
    "pdf": ".pdf",
    "docx": ".docx",
    "txt": ".txt",
    "md": ".md",
    "json": ".json",
    "yaml": [".yaml", ".yml"],
    "code": [".py", ".js", ".ts", ".go", ".rs", ".java", ".cs"]
}
EXCLUDE_DIRS = {".git", "node_modules", "__pycache__", ".venv", ".env", "dist", "build"}

def traverse_local_directory(root_path: str, recursive: bool = True, formats: list = None):
    root = Path(root_path).resolve()
    valid_extensions = _build_extensions_set(formats)
    pattern = "**/*" if recursive else "*"

    for file_path in root.glob(pattern):
        if any(exc in file_path.parts for exc in EXCLUDE_DIRS):
            continue
        if not file_path.is_file():
            continue
        if file_path.suffix.lower() not in valid_extensions:
            continue
        stat = file_path.stat()
        yield str(file_path), {
            "path": str(file_path),
            "relative_path": str(file_path.relative_to(root)),
            "directory": str(file_path.parent),
            "name": file_path.name,
            "format": file_path.suffix.lower().lstrip("."),
            "size_bytes": stat.st_size,
            "modified_at": stat.st_mtime
        }
```

### AWS S3
```python
import boto3

def traverse_s3_bucket(bucket: str, prefix: str = "", region: str = "us-east-1", formats: list = None):
    s3 = boto3.client("s3", region_name=region)
    paginator = s3.get_paginator("list_objects_v2")
    valid_extensions = _build_extensions_set(formats)

    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            ext = Path(key).suffix.lower()
            if ext not in valid_extensions:
                continue
            s3_uri = f"s3://{bucket}/{key}"
            yield s3_uri, {
                "path": s3_uri,
                "bucket": bucket, "key": key,
                "name": Path(key).name,
                "directory": str(Path(key).parent),
                "format": ext.lstrip("."),
                "size_bytes": obj["Size"],
                "modified_at": obj["LastModified"].timestamp()
            }

def download_s3_file(s3_uri: str) -> str:
    import tempfile
    bucket, key = s3_uri.replace("s3://", "").split("/", 1)
    s3 = boto3.client("s3")
    suffix = Path(key).suffix
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    s3.download_file(bucket, key, tmp.name)
    return tmp.name
```

### Amazon Neptune (grafos cloud-native en AWS)
```python
from gremlin_python.driver import client as gremlin_client, serializer

def create_neptune_client(neptune_endpoint: str, port: int = 8182):
    """Conecta a Amazon Neptune. Alternativa a Neo4j en AWS."""
    return gremlin_client.Client(
        f"wss://{neptune_endpoint}:{port}/gremlin", "g",
        message_serializer=serializer.GraphSONMessageSerializer()
    )

def add_document_node_neptune(g_client, doc: dict):
    g_client.submit(
        "g.addV('Document').property('id', id_).property('name', name_).property('path', path_)",
        {"id_": doc["id"], "name_": doc["name"], "path_": doc["path"]}
    )
```

### AWS Bedrock Knowledge Bases (2026)
```python
import boto3

def list_bedrock_kb_documents(kb_id: str, region: str = "us-east-1"):
    """Accede a documentos en una Amazon Bedrock Knowledge Base."""
    bedrock = boto3.client("bedrock-agent-runtime", region_name=region)
    # Retrieval de la KB como fuente de datos para el grafo
    response = bedrock.retrieve(
        knowledgeBaseId=kb_id,
        retrievalQuery={"text": "*"}
    )
    return response["retrievalResults"]
```

### Azure Blob Storage
```python
from azure.storage.blob import BlobServiceClient
from azure.identity import DefaultAzureCredential

def traverse_azure_container(account_name: str = None, connection_string: str = None,
                              container: str = None, prefix: str = "", formats: list = None):
    if connection_string:
        client = BlobServiceClient.from_connection_string(connection_string)
    else:
        credential = DefaultAzureCredential()
        client = BlobServiceClient(
            account_url=f"https://{account_name}.blob.core.windows.net",
            credential=credential
        )
    container_client = client.get_container_client(container)
    valid_extensions = _build_extensions_set(formats)

    for blob in container_client.list_blobs(name_starts_with=prefix):
        ext = Path(blob.name).suffix.lower()
        if ext not in valid_extensions:
            continue
        azure_uri = f"azure://{container}/{blob.name}"
        yield azure_uri, {
            "path": azure_uri, "container": container,
            "name": Path(blob.name).name,
            "directory": str(Path(blob.name).parent),
            "format": ext.lstrip("."),
            "size_bytes": blob.size,
            "modified_at": blob.last_modified.timestamp()
        }
```

### GCP Cloud Storage
```python
from google.cloud import storage as gcs

def traverse_gcp_bucket(bucket_name: str, prefix: str = "", project: str = None, formats: list = None):
    client = gcs.Client(project=project)
    bucket = client.bucket(bucket_name)
    valid_extensions = _build_extensions_set(formats)

    for blob in bucket.list_blobs(prefix=prefix):
        ext = Path(blob.name).suffix.lower()
        if ext not in valid_extensions:
            continue
        gcs_uri = f"gs://{bucket_name}/{blob.name}"
        yield gcs_uri, {
            "path": gcs_uri, "bucket": bucket_name,
            "name": Path(blob.name).name,
            "directory": str(Path(blob.name).parent),
            "format": ext.lstrip("."),
            "size_bytes": blob.size,
            "modified_at": blob.updated.timestamp()
        }
```

## Utilidades comunes

```python
def _build_extensions_set(formats: list = None) -> set:
    if formats is None:
        formats = list(SUPPORTED_FORMATS.keys())
    valid = set()
    for fmt in formats:
        exts = SUPPORTED_FORMATS.get(fmt, f".{fmt}")
        if isinstance(exts, list):
            valid.update(exts)
        else:
            valid.add(exts)
    return valid

def get_source_traverser(source: str, source_path: str, **kwargs):
    """Factory: devuelve el traverser correcto según la fuente."""
    if source == "local":
        return lambda: traverse_local_directory(source_path, **kwargs)
    elif source == "s3":
        bucket, prefix = source_path.replace("s3://", "").split("/", 1) if "/" in source_path.replace("s3://", "") else (source_path.replace("s3://", ""), "")
        return lambda: traverse_s3_bucket(bucket, prefix, **kwargs)
    elif source == "azure":
        return lambda: traverse_azure_container(source_path=source_path, **kwargs)
    elif source == "gcp":
        bucket = source_path.replace("gs://", "").split("/")[0]
        prefix = "/".join(source_path.replace("gs://", "").split("/")[1:])
        return lambda: traverse_gcp_bucket(bucket, prefix, **kwargs)
    else:
        raise ValueError(f"Fuente no soportada: {source}. Usa: local, s3, azure, gcp")
```
