from pathlib import Path
import sys

_BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
if _BACKEND_DIR.exists() and str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from ai_pipeline.classifier import (  # noqa: E402
    ClassifierTrainingReport,
    ClassificationResult,
    DocumentClassifier,
    LLMZeroShotClassifier,
    get_default_classifier,
    set_default_classifier,
)
from ai_pipeline.embeddings import (  # noqa: E402
    DeterministicTfidfSvdEmbedder,
    EMBEDDING_DIM,
    EmbeddingProvider,
    GeminiEmbeddingProvider,
    OllamaEmbeddingProvider,
    ResilientEmbeddingService,
    cosine_similarity_vec,
    get_offline_embedder,
)
from ai_pipeline.extractor import (  # noqa: E402
    ExtractionOutput,
    GeminiLLMProvider,
    LLMProvider,
    OllamaLLMProvider,
    RegexSpacyExtractor,
    StructuredExtractor,
)
from ai_pipeline.forensics import (  # noqa: E402
    ForensicReport,
    analyze_document_forensics,
    render_ela_heatmap_png_bytes,
)
from ai_pipeline.ocr_engine import (  # noqa: E402
    OCRBlock,
    OCREngine,
    OCRResult,
    PaddleOCRWrapper,
    TesseractWrapper,
    get_ocr_engine,
)
from ai_pipeline.preprocessing import (  # noqa: E402
    deskew_image,
    detect_skew_angle,
    detect_table_regions,
    encode_images_to_png_bytes,
    extract_embedded_pdf_blocks,
    preprocess_document,
    preprocess_page,
    rasterize_document,
    render_annotated_page_png_bytes,
    render_page_png_bytes,
)

from ai_pipeline.splitter import (  # noqa: E402
    SplitSegment,
    split_pdf_bundle,
)

__all__ = [
    "ClassificationResult",
    "ClassifierTrainingReport",
    "DeterministicTfidfSvdEmbedder",
    "DocumentClassifier",
    "EMBEDDING_DIM",
    "EmbeddingProvider",
    "ExtractionOutput",
    "ForensicReport",
    "GeminiEmbeddingProvider",
    "GeminiLLMProvider",
    "LLMProvider",
    "LLMZeroShotClassifier",
    "OCRBlock",
    "OCREngine",
    "OCRResult",
    "OllamaEmbeddingProvider",
    "OllamaLLMProvider",
    "PaddleOCRWrapper",
    "RegexSpacyExtractor",
    "ResilientEmbeddingService",
    "SplitSegment",
    "StructuredExtractor",
    "TesseractWrapper",
    "analyze_document_forensics",
    "cosine_similarity_vec",
    "deskew_image",
    "detect_skew_angle",
    "detect_table_regions",
    "encode_images_to_png_bytes",
    "extract_embedded_pdf_blocks",
    "get_default_classifier",
    "get_ocr_engine",
    "get_offline_embedder",
    "preprocess_document",
    "preprocess_page",
    "rasterize_document",
    "render_annotated_page_png_bytes",
    "render_ela_heatmap_png_bytes",
    "render_page_png_bytes",
    "set_default_classifier",
    "split_pdf_bundle",
]
