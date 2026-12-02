def scores(movies, taste):
    import numpy as np

    mat = np.array(movies)
    vec = np.array(taste)

    return np.dot(mat, vec)