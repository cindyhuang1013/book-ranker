"""Small helpers for working around PyTorch / transformers quirks."""

import itertools


def copy_weights_to_ram(model) -> None:
    """
    Copy every parameter and buffer into freshly allocated memory.

    Recent transformers versions memory-map the weights file. On CPU the tensors then
    point straight into that mapping, and some are not aligned to a 4-byte boundary.
    On macOS, CPU matrix multiplication with such tensors returns NaN. A copy is
    properly aligned. On GPU this changes nothing, because moving the model to the
    device has already made a copy.
    """
    for t in itertools.chain(model.parameters(), model.buffers()):
        t.data = t.data.clone()
