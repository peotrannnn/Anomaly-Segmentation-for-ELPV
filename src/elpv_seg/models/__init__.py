"""Auto-discovering plugin imports for all anomaly detection models."""

# Import each plugin module so @register_model decorators run automatically.
from elpv_seg.models.adversarial.gan_ae import GanAEDetector
from elpv_seg.models.base import BaseAnomalyModel
from elpv_seg.models.classical.crack_dark import CrackDarkDetector
from elpv_seg.models.clustering.kmeans_patch import KMeansPatchDetector
from elpv_seg.models.knn.patchcore import PatchCoreDetector
from elpv_seg.models.one_class.ocsvm_patch import OCSVMDetector
from elpv_seg.models.quantum.quantum_kernel import QuantumKernelDetector
from elpv_seg.models.reconstruction.conv_ae import ConvAEDetector
from elpv_seg.models.registry import (
    MODEL_REGISTRY,
    build_model,
    list_registered_models,
    register_model,
)
from elpv_seg.models.statistical.spatial_nb import SpatialGaussianNB
from elpv_seg.models.subspace.pca_patch import PCAPatchDetector

__all__ = [
    "BaseAnomalyModel",
    "ConvAEDetector",
    "CrackDarkDetector",
    "GanAEDetector",
    "KMeansPatchDetector",
    "MODEL_REGISTRY",
    "OCSVMDetector",
    "PCAPatchDetector",
    "PatchCoreDetector",
    "QuantumKernelDetector",
    "SpatialGaussianNB",
    "build_model",
    "list_registered_models",
    "register_model",
]
