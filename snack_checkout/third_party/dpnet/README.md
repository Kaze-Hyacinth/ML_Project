# DPNet synthesis source

Adapted from [ISRC-CAS/ACM-MM-2019-ACO](https://github.com/ISRC-CAS/ACM-MM-2019-ACO/blob/abfb5c7e70f8c14e4894bf5416aa704b3ebfda90/toolboxes/synthesize_images.py)
at commit `abfb5c7e70f8c14e4894bf5416aa704b3ebfda90`. The upstream MIT notice is in `LICENSE`.

The adapter uses the upstream item-count sampling, pose threshold, scaling,
rotation, and overlap checks. It reads the released masks from the archive,
pairs their padded coordinates with full RPC source images, and returns the
bounding-box annotations to the project runner. The unused DPNet density-map
output and the original machine-specific command-line paths have been removed.
