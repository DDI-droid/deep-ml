def distance(a, b):
    import math
    
    ans = 0

    for i in range(len(a)):
        ans += (a[i] - b[i])**2

    return math.sqrt(ans)
