"""Spatial single-cell analysis agent for Orion-CRC multiplex imaging."""

import warnings as _warnings

# zarr (via anndata) imports google-crc32c, whose C extension may be blocked on this machine;
# its pure-Python fallback is fine for us and the warning is noise.
_warnings.filterwarnings("ignore", message=".*google-crc32c.*", category=RuntimeWarning)
