"""
DafnyDiag: Automated Timeout Diagnosis and Annotation Suggestion for Dafny Verification.

Dafny 4.x compatible implementation.
Pipeline: verify → extract features → diagnose → suggest → validate (iterative).
"""

__version__ = "1.0.0"
__author__ = "DafnyDiag Team"

from .verifier import DafnyVerifier
from .extractor import MultiLayerFeatureExtractor
from .diagnoser import TimeoutDiagnoser
from .suggester import AnnotationSuggester
from .validator import SuggestionValidator
from .main import DafnyDiag

__all__ = [
    "DafnyDiag",
    "DafnyVerifier",
    "MultiLayerFeatureExtractor",
    "TimeoutDiagnoser",
    "AnnotationSuggester",
    "SuggestionValidator",
]
