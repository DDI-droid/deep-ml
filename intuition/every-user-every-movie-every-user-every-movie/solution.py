def all_scores(movies, tastes):
    import numpy as np

    mat1 = np.array(movies)
    mat2 = np.array(tastes)

    return np.dot(mat1, mat2)
