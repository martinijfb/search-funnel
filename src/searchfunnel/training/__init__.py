"""Model training. Importing this package caps PyTorch's MPS memory cache.

Uncapped, the MPS allocator keeps a block for every padded batch shape; during bi-encoder
training it grew to 25 GB on a 24 GB Mac and swapped at ~85 s/step (vs ~3 s/step).
This runs before any training module imports torch, which is when the cap must be set.
"""

import os

# high = hard cap; low = where the allocator starts releasing cached blocks (must be <= high)
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.6")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.4")
