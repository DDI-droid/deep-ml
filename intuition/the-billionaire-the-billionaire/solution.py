def typical_person(salaries):
    salaries.sort()

    if len(salaries)%2 == 1:
        return salaries[len(salaries)//2]
    else:
        return (salaries[len(salaries)//2] + salaries[len(salaries)//2 - 1]) / 2 
