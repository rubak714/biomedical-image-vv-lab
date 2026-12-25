"""Watch a value over many images and warn when it slowly walks away.

This is a control chart, the same tool that production lines use. A single dim image
says little. Ten images in a row that are each a bit dimmer say a lot.
"""

# Code written by Claude (AI). Idea and direction: Rubaiya.

from __future__ import annotations

import numpy as np

BASELINE = 20


def ewma_warning(values: np.ndarray, limit: float, memory: float = 0.15) -> int | None:
    """Position of the first warning, or None. The first 20 values set the normal state.

    EWMA is an average in which older images count less and less.
    """
    base = np.asarray(values[:BASELINE], float)
    centre, spread = base.mean(), max(base.std(ddof=1), 1e-6)
    average = 0.0
    for i, value in enumerate(values[BASELINE:], start=1):
        average = memory * (value - centre) / spread + (1 - memory) * average
        # The average settles over time, so the limit starts narrow and widens.
        width = np.sqrt(memory / (2 - memory) * (1 - (1 - memory) ** (2 * i)))
        if average < -limit * width:
            return BASELINE + i - 1
    return None
