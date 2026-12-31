import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model).
    """
    # Position indices: (seq_len, 1)
    positions = np.arange(seq_len)[:, np.newaxis]

    # Dimension indices: (d_model,)
    dimensions = np.arange(d_model)

    # Calculate angles
    angles = positions / np.power(base, (2 * (dimensions // 2)) / d_model)

    # Initialize encoding matrix
    encoding = np.empty((seq_len, d_model), dtype=float)

    # Even columns use sine
    encoding[:, 0::2] = np.sin(angles[:, 0::2])

    # Odd columns use cosine
    encoding[:, 1::2] = np.cos(angles[:, 1::2])

    return encoding
