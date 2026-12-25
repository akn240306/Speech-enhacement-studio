"""Fixed feature and model conventions for the complex-mask baseline."""

from ..ml.config import FeatureConfig, ModelConfig

FEATURES = FeatureConfig()
N_BINS = FEATURES.n_bins
FEATURE_WIDTH = 3 * N_BINS
INPUT_WIDTH = FEATURE_WIDTH * (2 * FEATURES.context_radius + 1)
OUTPUT_WIDTH = 2 * N_BINS
HIDDEN_SIZES = ModelConfig().hidden_sizes
FEATURE_ORDER = ("log_magnitude", "real", "imaginary")
METHOD_ID = "neural_complex_masking"
