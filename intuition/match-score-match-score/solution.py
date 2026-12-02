def match(taste, movie):
    dot = 0

    for i in range(len(movie)):
        dot += taste[i] * movie[i]

    return dot
