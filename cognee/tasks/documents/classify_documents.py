import json

from cognee.modules.data.models import Data
from cognee.modules.data.processing.document_types import (
    AudioDocument,
    CodeFileDocument,
    CodeRepoDocument,
    CsvDocument,
    DltSourceDocument,
    Document,
    ImageDocument,
    PdfDocument,
    TextDocument,
    UnstructuredDocument,
)
from cognee.modules.engine.models.node_set import NodeSet, validate_node_set_names
from cognee.modules.engine.utils.generate_node_id import generate_node_id
from cognee.modules.pipelines.tasks.task import task_summary
from cognee.tasks.code_graph.code_files import is_code_sourced
from cognee.tasks.code_graph.code_repo import is_code_repo_sourced
from cognee.tasks.documents.exceptions import WrongDataDocumentInputError
from cognee.tasks.ingestion.dlt_utils import is_dlt_source_manifest, is_dlt_sourced

EXTENSION_TO_DOCUMENT_CLASS = {
    "pdf": PdfDocument,  # Text documents
    "txt": TextDocument,
    "md": TextDocument,
    "json": TextDocument,
    "xml": TextDocument,
    "yaml": TextDocument,
    "csv": CsvDocument,
    "docx": UnstructuredDocument,
    "doc": UnstructuredDocument,
    "odt": UnstructuredDocument,
    "xls": UnstructuredDocument,
    "xlsx": UnstructuredDocument,
    "ppt": UnstructuredDocument,
    "pptx": UnstructuredDocument,
    "odp": UnstructuredDocument,
    "ods": UnstructuredDocument,
    "png": ImageDocument,  # Image documents
    "dwg": ImageDocument,
    "xcf": ImageDocument,
    "jpg": ImageDocument,
    "jpx": ImageDocument,
    "apng": ImageDocument,
    "gif": ImageDocument,
    "webp": ImageDocument,
    "cr2": ImageDocument,
    "tif": ImageDocument,
    "bmp": ImageDocument,
    "jxr": ImageDocument,
    "psd": ImageDocument,
    "ico": ImageDocument,
    "heic": ImageDocument,
    "avif": ImageDocument,
    "aac": AudioDocument,  # Audio documents
    "mid": AudioDocument,
    "mp3": AudioDocument,
    "m4a": AudioDocument,
    "ogg": AudioDocument,
    "flac": AudioDocument,
    "wav": AudioDocument,
    "amr": AudioDocument,
    "aiff": AudioDocument,
}


def update_node_set(document):
    """
    Extracts node_set from document's external_metadata.

    Parses the external_metadata of the given document and updates the document's
    belongs_to_set attribute with NodeSet objects generated from the node_set found in the
    external_metadata. If the external_metadata is not valid JSON, is not a dictionary, or
    does not contain the 'node_set' key, the function has no effect and will return early.
    A node_set that is not a list of names raises instead of leaving the document untagged.

    Parameters:
    -----------

        - document: The document object which contains external_metadata from which the
          node_set will be extracted.
    """
    try:
        external_metadata = json.loads(document.external_metadata)
    except json.JSONDecodeError:
        return

    if not isinstance(external_metadata, dict):
        return

    if "node_set" not in external_metadata:
        return

    node_set = validate_node_set_names(external_metadata["node_set"])
    if node_set is None:
        return

    document.belongs_to_set = [NodeSet(name=node_set_name) for node_set_name in node_set]
    document.source_node_set = ", ".join(node_set)


def document_class_for(data_item) -> type[Document]:
    """The document class a data item classifies to. Pure — reads only fields
    already on the record (system_metadata, extension); no I/O, no config.
    User-writable external_metadata is deliberately never consulted, so users
    cannot steer records into (or out of) the DLT route.

    Single source of truth for the dispatch: classify_documents builds
    instances from it, and cognify routing (modules/cognify/routing.py)
    derives task routes from it, so classification and routing cannot
    disagree.
    """
    if is_dlt_source_manifest(data_item):
        return DltSourceDocument
    if is_dlt_sourced(data_item):
        # Tombstone: pre-manifest per-row DLT records are unsupported. Routing
        # them standard would silently send structured rows to the LLM, so
        # fail loudly instead. Delete such records or re-add the source.
        raise ValueError(
            f"Data item {getattr(data_item, 'id', '?')} is a pre-manifest per-row DLT "
            "record (system_metadata.source == 'dlt'), which is no longer supported. "
            "Delete it or re-add the DLT source to ingest it as a manifest."
        )
    if is_code_sourced(data_item):
        return CodeFileDocument
    if is_code_repo_sourced(data_item):
        return CodeRepoDocument
    extension = (data_item.extension or "").lower()
    return EXTENSION_TO_DOCUMENT_CLASS.get(extension, TextDocument)


@task_summary("Classified {n} document(s)")
async def classify_documents(data_documents: list[Data]) -> list[Document]:
    """
    Classifies a list of data items into specific document types based on their file
    extensions.

    This function processes each item in the provided list of data documents, retrieves
    relevant metadata, and creates instances of document classes mapped to their extensions.
    It ensures that the data items are valid before performing the classification and
    invokes `update_node_set` to extract and set relevant node information from the
    document's external metadata.

    Parameters:
    -----------

        - data_documents (list[Data]): A list of Data objects representing the documents to
          be classified.

    Returns:
    --------

        - list[Document]: A list of Document objects created based on the classified data
          documents.
    """
    if not isinstance(data_documents, list):
        raise WrongDataDocumentInputError("data_documents")

    documents = []
    for data_item in data_documents:
        doc_class = document_class_for(data_item)

        document = doc_class(
            id=data_item.id,
            title=f"{data_item.name}.{data_item.extension}",
            raw_data_location=data_item.raw_data_location,
            name=data_item.name,
            mime_type=data_item.mime_type,
            source_mime_type=data_item.original_mime_type,
            external_metadata=json.dumps(data_item.external_metadata, indent=4),
            importance_weight=data_item.importance_weight
            if data_item.importance_weight is not None
            else 0.5,
        )
        update_node_set(document)
        documents.append(document)

    return documents
