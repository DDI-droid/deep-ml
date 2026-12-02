def transpose_matrix(a: list[list[int|float]]) -> list[list[int|float]]:
    import numpy as np
    return np.array(a).T.tolist()