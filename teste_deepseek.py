def fibonacci_sequence(limit):
    """Gera a sequência de Fibonacci até o valor não exceder o limite."""
    a, b = 0, 1
    sequence = []
    while b <= limit:
        sequence.append(b)
        a, b = b, a + b
    return sequence

if __name__ == "__main__":
    fib_limit = 50
    fib_seq = fibonacci_sequence(fib_limit)
    print(f"Sequência de Fibonacci até {fib_limit}:")
    print(fib_seq)
