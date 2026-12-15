"""Environment compatibility shims. Nothing here changes any computed number.

`import_scimap()` is the only supported way to import scimap in this package.

Why: on Windows with Smart App Control, the compiled extension of `fast-histogram`
(pulled in by `mpl-scatter-density`, which scimap imports at startup for one density
plot) is blocked. If, and only if, that import fails, we register a pure-numpy
stand-in with the same signatures. It is used only by scimap's density-scatter plot,
which this project does not call.
"""

from __future__ import annotations

import sys
import types

import numpy as np


def _install_fast_histogram_fallback() -> None:
    try:
        import fast_histogram  # noqa: F401

        return
    except ImportError:
        pass

    mod = types.ModuleType("fast_histogram")

    def histogram1d(x, bins, range, weights=None):
        return np.histogram(x, bins=bins, range=range, weights=weights)[0].astype(float)

    def histogram2d(x, y, bins, range, weights=None):
        return np.histogram2d(x, y, bins=bins, range=range, weights=weights)[0].astype(float)

    def histogramdd(sample, bins, range, weights=None):
        return np.histogramdd(sample, bins=bins, range=range, weights=weights)[0].astype(float)

    mod.histogram1d, mod.histogram2d, mod.histogramdd = histogram1d, histogram2d, histogramdd
    mod.__orion_fallback__ = True
    sys.modules["fast_histogram"] = mod


def import_scimap():
    _install_fast_histogram_fallback()
    import scimap as sm

    return sm
