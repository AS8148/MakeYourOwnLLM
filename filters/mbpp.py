"""
Filter of the MBPP SFT source `mbpp_train` (configs/data/math_code.json).

MBPP has only 474 trainable problems, too few for a dev split: dev loss on code uses the
pipeline's own validation split of `mbpp_train` instead. The filter only drops the problems of the
course exclusion list (filters/common.py).
"""

from filters.common import in_course_exclusion_list

# Exclusion list of nanochat/rl_exclude.json that holds MBPP documents.
COURSE_SOURCE = "mbpp"


def keep_train(document, record):
    """True for a problem outside the course exclusion list."""
    return not in_course_exclusion_list(document, COURSE_SOURCE)
