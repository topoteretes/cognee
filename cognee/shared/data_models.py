"""Structured-output shapes for cognify's extraction, summary and classification steps.

``KnowledgeGraph`` (with ``Node`` and ``Edge``) is the default ``graph_model``: with no
``graph_model`` argument, ``cognify()`` and ``remember()`` have it filled for every chunk:
by the LLM, or, when no LLM key is configured, by the GLiNER demo extractor. Cognee then turns
it into stored graph nodes, so callers get entities, entity types, timestamps and
relationships without defining a schema. A custom ``graph_model`` is the alternative when a
domain needs its own node types (see ``KnowledgeGraph``).

The models here are plain Pydantic ``BaseModel`` classes, not ``DataPoint`` subclasses: they
describe the answer a structured-output call must return and are never stored as they are.
Graph construction (``expand_with_nodes_and_edges``) turns a filled ``KnowledgeGraph`` into
``Entity``, ``EntityType`` and ``Timestamp`` data points, which ``add_data_points`` writes
to the graph and vector stores. A ``graph_model`` that subclasses ``DataPoint`` skips that
conversion: the LLM fills the stored node classes directly.

``SummarizedContent`` and ``DefaultContentPrediction`` are the default summarization and
classification response models in the cognify config. ``SummarizedCode`` is the response
model for LLM code summaries. The chunking enums configure the engines in
``cognee.infrastructure.data.chunking``.
"""

from enum import Enum, auto
from typing import Any

from pydantic import BaseModel, Field, field_validator

from cognee.infrastructure.llm.config import (
    get_llm_config,
)

# What the LLM is told ``Node.state`` holds; one text for both ``Node`` variants below.
NODE_STATE_DESCRIPTION = (
    "The value or status the text gives this node itself, in the text's own words, "
    "such as '20 MB' or 'deprecated'. Null when the text gives none."
)

if get_llm_config().llm_provider.lower() == "gemini":
    """
    Note: Gemini doesn't allow for an empty dictionary to be a part of the data model
    so we created new data models to bypass that issue, but other LLMs have slightly worse performance
    when creating knowledge graphs with these data models compared to the old data models
    so now there's an if statement here so that the rest of the LLMs can use the old data models.
    """

    class Node(BaseModel):
        """One extracted entity. The Gemini variant, which also requires ``label``.

        Stored the same way as the default ``Node``; see that class.
        """

        id: str
        name: str
        type: str
        description: str
        label: str
        state: str | None = Field(None, description=NODE_STATE_DESCRIPTION)

    class Edge(BaseModel):
        """One extracted relationship. Same shape and storage as the default ``Edge``."""

        source_node_id: str
        target_node_id: str
        relationship_name: str
        description: str | None = Field(
            None,
            description="Concrete one-sentence fact expressed by this edge, using endpoint names.",
        )

    class KnowledgeGraph(BaseModel):
        """Default extraction shape when ``LLM_PROVIDER`` is ``gemini``.

        Chosen once, at import, from the LLM config, to work around a Gemini
        structured-output restriction. It requires ``summary``, ``description``
        and ``Node.label`` on top of the default shape. Graph construction reads
        only ``nodes`` and ``edges``, as it does for the default ``KnowledgeGraph``.
        """

        summary: str
        description: str
        nodes: list[Node] = Field(..., default_factory=list)
        edges: list[Edge] = Field(..., default_factory=list)
else:

    class Node(BaseModel):
        """One extracted entity, stored as an ``Entity`` linked to its chunk.

        ``id`` is local to one chunk's graph: edges use it to name their endpoints,
        and it is not the stored id. The stored ``Entity`` id comes from ``name``,
        so the same name mentioned in different chunks or documents becomes one
        node. Two nodes with the same name in one chunk graph stay separate.
        A missing or empty ``name`` falls back to ``id``. If two nodes in one
        chunk graph share an ``id``, only the first is kept.

        ``type`` becomes an ``EntityType`` node the entity points to with ``is_a``.
        A blank type creates no ``EntityType``. The type ``Timestamp`` with a
        normalized time as ``name`` (``YYYY``, ``YYYY-MM``, ``YYYY-MM-DD``, ...)
        becomes a ``Timestamp`` node instead, which ``SearchType.TEMPORAL`` uses to
        find facts by date. ``description`` is stored on the entity and in the text of
        the chunk's ``contains`` edge to it.

        ``state`` is what this chunk says the entity's value or status is ("900 seconds",
        "removed"). It is stored on the chunk's ``contains`` edge, not on the entity, so
        each document keeps its own, and conflict review compares the states that
        different documents give one entity.
        """

        id: str
        name: str = ""
        type: str
        description: str
        state: str | None = Field(None, description=NODE_STATE_DESCRIPTION)

        def __init__(self, **data: Any) -> None:
            if not data.get("name"):
                data["name"] = data.get("id", "")
            super().__init__(**data)

    class Edge(BaseModel):
        """One extracted relationship between two ``Node`` entries of the same chunk graph.

        ``source_node_id`` and ``target_node_id`` name nodes by their chunk-local
        ``Node.id``. An edge whose endpoint is not among the chunk's nodes is
        skipped. ``relationship_name`` is normalized into the stored edge name.
        ``description`` becomes the stored edge's text and, with the default
        ``SUMMARY_METHOD=from_extraction``, a line of the chunk's summary. An edge
        drawn from a timestamp is reversed so the timestamp is the target.
        """

        source_node_id: str
        target_node_id: str
        relationship_name: str
        description: str | None = Field(
            None,
            description="Concrete one-sentence fact expressed by this edge, using endpoint names.",
        )

    class KnowledgeGraph(BaseModel):
        """Default ``graph_model``: the entities and relationships extracted from one chunk.

        A cognify run without a ``graph_model`` fills one per chunk with the LLM,
        or, by default when no LLM key is configured, with the GLiNER demo
        extractor. Cognee then turns it into graph data points: ``Entity`` and
        ``EntityType`` nodes, ``Timestamp`` nodes, ``contains`` edges from the chunk,
        and the extracted relationships. Relationships already in the graph are not
        written again. With an ontology resolver, construction also grounds the
        entities in the ontology. A ``graph_model`` that subclasses ``KnowledgeGraph``
        takes this path too, but construction reads only the fields defined here.
        Any other model's objects are stored as returned, attached to the chunk.
        """

        nodes: list[Node] = Field(..., default_factory=list)
        edges: list[Edge] = Field(..., default_factory=list)


class GraphQLQuery(BaseModel):
    """GraphQL query."""

    query: str


class Answer(BaseModel):
    """Answer."""

    answer: str


class ChunkStrategy(Enum):
    """How the engines in ``cognee.infrastructure.data.chunking`` split text.

    ``PARAGRAPH`` (the chunk config default), ``SENTENCE`` and ``EXACT`` are handled
    by ``DefaultChunkEngine``. ``CODE`` and ``LANGCHAIN_CHARACTER`` are handled by
    ``LangchainChunkEngine``. Cognify's own chunking does not use these engines; it
    uses the ``chunker`` passed to ``extract_chunks_from_documents``.
    """

    EXACT = "exact"
    PARAGRAPH = "paragraph"
    SENTENCE = "sentence"
    CODE = "code"
    LANGCHAIN_CHARACTER = "langchain_character"


class ChunkEngine(Enum):
    """Which engine ``create_chunking_engine`` builds; ``DEFAULT_ENGINE`` is the default."""

    LANGCHAIN_ENGINE = "langchain"
    DEFAULT_ENGINE = "default"
    HAYSTACK_ENGINE = "haystack"


class MemorySummary(BaseModel):
    """Memory summary."""

    nodes: list[Node] = Field(..., default_factory=list)
    edges: list[Edge] = Field(..., default_factory=list)


class TextSubclass(str, Enum):
    ARTICLES = "Articles, essays, and reports"
    BOOKS = "Books and manuscripts"
    NEWS_STORIES = "News stories and blog posts"
    RESEARCH_PAPERS = "Research papers and academic publications"
    SOCIAL_MEDIA = "Social media posts and comments"
    WEBSITE_CONTENT = "Website content and product descriptions"
    PERSONAL_NARRATIVES = "Personal narratives and stories"
    SPREADSHEETS = "Spreadsheets and tables"
    FORMS = "Forms and surveys"
    DATABASES = "Databases and CSV files"
    SOURCE_CODE = "Source code in various programming languages"
    SHELL_SCRIPTS = "Shell commands and scripts"
    MARKUP_LANGUAGES = "Markup languages (HTML, XML)"
    STYLESHEETS = "Stylesheets (CSS) and configuration files (YAML, JSON, INI)"
    CHAT_TRANSCRIPTS = "Chat transcripts and messaging history"
    CUSTOMER_SERVICE_LOGS = "Customer service logs and interactions"
    CONVERSATIONAL_AI = "Conversational AI training data"
    TEXTBOOK_CONTENT = "Textbook content and lecture notes"
    EXAM_QUESTIONS = "Exam questions and academic exercises"
    E_LEARNING_MATERIALS = "E-learning course materials"
    POETRY = "Poetry and prose"
    SCRIPTS = "Scripts for plays, movies, and television"
    SONG_LYRICS = "Song lyrics"
    MANUALS = "Manuals and user guides"
    TECH_SPECS = "Technical specifications and API documentation"
    HELPDESK_ARTICLES = "Helpdesk articles and FAQs"
    LEGAL_CONTRACTS = "Contracts and agreements"
    LAWS = "Laws, regulations, and legal case documents"
    POLICY_DOCUMENTS = "Policy documents and compliance materials"
    CLINICAL_TRIALS = "Clinical trial reports"
    PATIENT_RECORDS = "Patient records and case notes"
    SCIENTIFIC_ARTICLES = "Scientific journal articles"
    FINANCIAL_REPORTS = "Financial reports and statements"
    BUSINESS_PLANS = "Business plans and proposals"
    MARKET_RESEARCH = "Market research and analysis reports"
    AD_COPIES = "Ad copies and marketing slogans"
    PRODUCT_CATALOGS = "Product catalogs and brochures"
    PRESS_RELEASES = "Press releases and promotional content"
    PROFESSIONAL_EMAILS = "Professional and formal correspondence"
    PERSONAL_EMAILS = "Personal emails and letters"
    IMAGE_CAPTIONS = "Image and video captions"
    ANNOTATIONS = "Annotations and metadata for various media"
    VOCAB_LISTS = "Vocabulary lists and grammar rules"
    LANGUAGE_EXERCISES = "Language exercises and quizzes"
    LEGAL_AND_REGULATORY_DOCUMENTS = "Legal and Regulatory Documents"
    OTHER_TEXT = "Other types of text data"


class AudioSubclass(str, Enum):
    MUSIC_TRACKS = "Music tracks and albums"
    PODCASTS = "Podcasts and radio broadcasts"
    AUDIOBOOKS = "Audiobooks and audio guides"
    INTERVIEWS = "Recorded interviews and speeches"
    SOUND_EFFECTS = "Sound effects and ambient sounds"
    OTHER_AUDIO = "Other types of audio recordings"


class ImageSubclass(str, Enum):
    PHOTOGRAPHS = "Photographs and digital images"
    ILLUSTRATIONS = "Illustrations, diagrams, and charts"
    INFOGRAPHICS = "Infographics and visual data representations"
    ARTWORK = "Artwork and paintings"
    SCREENSHOTS = "Screenshots and graphical user interfaces"
    OTHER_IMAGES = "Other types of images"


class VideoSubclass(str, Enum):
    MOVIES = "Movies and short films"
    DOCUMENTARIES = "Documentaries and educational videos"
    TUTORIALS = "Video tutorials and how-to guides"
    ANIMATED_FEATURES = "Animated features and cartoons"
    LIVE_EVENTS = "Live event recordings and sports broadcasts"
    OTHER_VIDEOS = "Other types of video content"


class MultimediaSubclass(str, Enum):
    WEB_CONTENT = "Interactive web content and games"
    VR_EXPERIENCES = "Virtual reality (VR) and augmented reality (AR) experiences"
    MIXED_MEDIA = "Mixed media presentations and slide decks"
    E_LEARNING_MODULES = "E-learning modules with integrated multimedia"
    DIGITAL_EXHIBITIONS = "Digital exhibitions and virtual tours"
    OTHER_MULTIMEDIA = "Other types of multimedia content"


class Model3DSubclass(str, Enum):
    ARCHITECTURAL_RENDERINGS = "Architectural renderings and building plans"
    PRODUCT_MODELS = "Product design models and prototypes"
    ANIMATIONS = "3D animations and character models"
    SCIENTIFIC_VISUALIZATIONS = "Scientific simulations and visualizations"
    VR_OBJECTS = "Virtual objects for AR/VR applications"
    OTHER_3D_MODELS = "Other types of 3D models"


class ProceduralSubclass(str, Enum):
    TUTORIALS_GUIDES = "Tutorials and step-by-step guides"
    WORKFLOW_DESCRIPTIONS = "Workflow and process descriptions"
    SIMULATIONS = "Simulation and training exercises"
    RECIPES = "Recipes and crafting instructions"
    OTHER_PROCEDURAL = "Other types of procedural content"


class ContentType(BaseModel):
    """Base class for different types of content."""

    type: str


class TextContent(ContentType):
    type: str = "TEXTUAL_DOCUMENTS_USED_FOR_GENERAL_PURPOSES"
    subclass: list[TextSubclass]


class AudioContent(ContentType):
    type: str = "AUDIO_DOCUMENTS_USED_FOR_GENERAL_PURPOSES"
    subclass: list[AudioSubclass]


class ImageContent(ContentType):
    type: str = "IMAGE_DOCUMENTS_USED_FOR_GENERAL_PURPOSES"
    subclass: list[ImageSubclass]


class VideoContent(ContentType):
    type: str = "VIDEO_DOCUMENTS_USED_FOR_GENERAL_PURPOSES"
    subclass: list[VideoSubclass]


class MultimediaContent(ContentType):
    type: str = "MULTIMEDIA_DOCUMENTS_USED_FOR_GENERAL_PURPOSES"
    subclass: list[MultimediaSubclass]


class Model3DContent(ContentType):
    type: str = "3D_MODEL_DOCUMENTS_USED_FOR_GENERAL_PURPOSES"
    subclass: list[Model3DSubclass]


class ProceduralContent(ContentType):
    type: str = "PROCEDURAL_DOCUMENTS_USED_FOR_GENERAL_PURPOSES"
    subclass: list[ProceduralSubclass]


class DefaultContentPrediction(BaseModel):
    """Content classification the LLM fills for a sample of a file.

    The default ``classification_model`` in the cognify config, and the model
    ``classify_files`` uses with ``use_llm=True``. ``label`` picks one
    content family; its ``subclass`` list narrows it down.
    """

    label: (
        TextContent
        | AudioContent
        | ImageContent
        | VideoContent
        | MultimediaContent
        | Model3DContent
        | ProceduralContent
    )


class SummarizedContent(BaseModel):
    """Bulleted memory record produced by chunk summarization."""

    summary: str = Field(
        ...,
        description=(
            "One leading sentence stating what the input is about, "
            "followed by a bulleted list of self-contained facts."
        ),
    )
    description: str = Field("", description="Unused; kept for backwards compatibility.")

    @field_validator("description", mode="before")
    @classmethod
    def _coerce_description(cls, value: Any) -> Any:
        """Accept whatever a model puts in this field.

        ``description`` is unused and kept only for backwards compatibility,
        but it is still part of the schema handed to the LLM, so a model is
        free to fill it. Smaller local models routinely answer with a list of
        bullets instead of a string, and strict validation then fails the whole
        structured-output call -- the adapter retries, exhausts, and an entire
        cognify run dies on a field nothing reads. Observed nightly on the
        llama-cpp suite:

            ValidationError: 1 validation error for SummarizedContent
            description
              Input should be a valid string [type=string_type,
              input_value=['Natural Language Proces...'], input_type=list]

        Coerce instead of rejecting. ``summary`` -- the field that is actually
        consumed -- keeps strict validation.
        """
        if value is None:
            return ""
        if isinstance(value, (list, tuple)):
            return "\n".join(str(item) for item in value)
        if not isinstance(value, str):
            return str(value)
        return value


class SummarizedFunction(BaseModel):
    name: str
    description: str
    inputs: list[str] | None = None
    outputs: list[str] | None = None
    decorators: list[str] | None = None


class SummarizedClass(BaseModel):
    name: str
    description: str
    methods: list[SummarizedFunction] | None = None
    decorators: list[str] | None = None


class SummarizedCode(BaseModel):
    """Structured summary of one source file, filled by ``extract_code_summary``."""

    high_level_summary: str
    key_features: list[str]
    imports: list[str] = []
    constants: list[str] = []
    classes: list[SummarizedClass] = []
    functions: list[SummarizedFunction] = []
    workflow_description: str | None = None


class GraphDBType(Enum):
    NETWORKX = auto()
    NEO4J = auto()
    LADYBUG = auto()
    KUZU = auto()


# Models for representing different entities
class Relationship(BaseModel):
    type: str
    source: str | None = None
    target: str | None = None
    properties: dict[str, Any] | None = None


class DocumentType(BaseModel):
    type_id: str
    description: str
    default_relationship: Relationship = Relationship(type="is_type")


class Category(BaseModel):
    category_id: str
    name: str
    default_relationship: Relationship = Relationship(type="categorized_as")


class Document(BaseModel):
    id: str
    type: str
    title: str


class UserLocation(BaseModel):
    location_id: str
    description: str
    default_relationship: Relationship = Relationship(type="located_in")


class UserProperties(BaseModel):
    custom_properties: dict[str, Any] | None = None
    location: UserLocation | None = None


class DefaultGraphModel(BaseModel):
    node_id: str
    user_properties: UserProperties = UserProperties()
    documents: list[Document] = []
    default_fields: dict[str, Any] | None = {}
    default_relationship: Relationship = Relationship(type="has_properties")


class ChunkSummary(BaseModel):
    text: str
    chunk_id: str


class ChunkSummaries(BaseModel):
    """Relevant summary and chunk id"""

    summaries: list[ChunkSummary]
