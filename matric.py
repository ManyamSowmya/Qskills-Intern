import numpy as np

def input_matrix(matrix_name):
    rows = int(input(f"Enter number of rows for {matrix_name}: "))
    cols = int(input(f"Enter number of columns for {matrix_name}: "))
    
    print(f"Enter elements row-wise for {matrix_name}:")
    matrix = []
    
    for i in range(rows):
        row = list(map(float, input().split()))
        if len(row) != cols:
            print("Invalid number of elements. Try again.")
            return input_matrix(matrix_name)
        matrix.append(row)
        
    return np.array(matrix)

def display_matrix(matrix, title="Result"):
    print(f"\n{title}:")
    print(np.array2string(matrix, formatter={'float_kind':lambda x: "%.2f" % x}))
    print()

while True:
    print("===== MATRIX OPERATIONS TOOL =====")
    print("1. Addition")
    print("2. Subtraction")
    print("3. Multiplication")
    print("4. Transpose")
    print("5. Determinant")
    print("6. Exit")

    choice = input("Select an operation (1-6): ")

    if choice == '1':
        A = input_matrix("Matrix A")
        B = input_matrix("Matrix B")
        if A.shape == B.shape:
            display_matrix(A + B, "Addition Result")
        else:
            print("Matrices must have the same dimensions.\n")

    elif choice == '2':
        A = input_matrix("Matrix A")
        B = input_matrix("Matrix B")
        if A.shape == B.shape:
            display_matrix(A - B, "Subtraction Result")
        else:
            print("Matrices must have the same dimensions.\n")

    elif choice == '3':
        A = input_matrix("Matrix A")
        B = input_matrix("Matrix B")
        if A.shape[1] == B.shape[0]:
            display_matrix(np.dot(A, B), "Multiplication Result")
        else:
            print("Number of columns in A must equal rows in B.\n")

    elif choice == '4':
        A = input_matrix("Matrix")
        display_matrix(A.T, "Transpose Result")

    elif choice == '5':
        A = input_matrix("Matrix")
        if A.shape[0] == A.shape[1]:
            det = np.linalg.det(A)
            print(f"\nDeterminant: {det:.2f}\n")
        else:
            print("Determinant can only be calculated for square matrices.\n")

    elif choice == '6':
        print("Exiting Matrix Operations Tool.")
        break

    else:
        print("Invalid choice. Please select between 1-6.\n")