"""Muse Glimmer 1.5 with a DFlash2 draft of fixed length and less room on the GPU than the requests need."""

from test_muse_dflash import (  # noqa: F401  run here too
    DFLASH,
    ENV,
    NEEDS,
    test_answers_as_without_a_draft,
    test_drafts_are_used,
    test_output_limit_is_exact,
    test_status,
    test_stop_string_inside_a_round,
)
from test_muse_small_pool import test_pause_and_restore  # noqa: F401

FLAGS = [*DFLASH, "--dflash-control", "fixed", "--text-model-only", "--runtime-cache-gib", "1.25", "--prefix-cache-host-gib", "8", "--max-running-requests", "16"]
