"""The same split with FP16 in place of BF16, and with images. Run it with FlashInfer installed (docs/install.md): only its
norm refuses text layers of the wrong type, and without it that fault does not show."""

from api_cases import test_streamed_coordinates, test_swapped_pixels_only  # noqa: F401  run here too
from test_muse_dense_split import test_answers, test_status  # noqa: F401

FLAGS = ["--dense-split", "3+3", "--dtype", "float16"]
