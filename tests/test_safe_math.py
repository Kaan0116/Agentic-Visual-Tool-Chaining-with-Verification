import pytest

from verifiers.safe_math import UnsafeExpression, number_literals, safe_eval


@pytest.mark.parametrize("expr,val", [
    ("128 / (128 + 870) * 100", 128 / 998 * 100),
    ("-2000 + 5000", 3000), ("2 ** 10", 1024), ("7 // 2", 3), ("7 % 4", 3),
    ("max(3, 9, 4) - min([3, 9, 4])", 6), ("sum([1, 2, 3]) / len([1, 2, 3])", 2),
    ("round(12.856, 1)", 12.9), ("abs(-3)", 3), ("sqrt(16)", 4), ("3 × 4 ÷ 2", 6), ("2^3", 8),
])
def test_allowed(expr, val):
    assert safe_eval(expr) == pytest.approx(val)


@pytest.mark.parametrize("expr", [
    "__import__('os').system('echo hi')", "open('x')", "x + 1", "(1).real", "[1, 2][0]",
    "lambda: 1", "'a' * 3", "True + 1", "1 / 0", "10 ** 1000", "", "[1, 2]", "max(1, key=abs)",
])
def test_rejected(expr):
    with pytest.raises(UnsafeExpression):
        safe_eval(expr)


def test_number_literals():
    assert number_literals("128 / (128 + 870.5) * 100") == [128, 128, 870.5, 100]
    assert number_literals("sqrt(16) + x2") == [16]  # tanımlayıcının içindeki rakam sayılmaz


@pytest.mark.parametrize("expr", [
    "sqrt(-1)", "len(5)", "sum(1)", "min([])", "max()", "abs([1])", "sum([[1]])",  # TypeError/ValueError
    "(10 ** 100) ** 4", "(10.0 ** 100) ** 100",                                   # taşma
    "((((9 ** 99) ** 99) ** 99) ** 99)", "9 ** 99 * 9 ** 99 * 9 ** 99 * 9 ** 99",  # ara sonuç çok büyük
    "1e3 + 1", "0x10", "1_000", "2 ** -0x1",                                      # düz olmayan sayı yazımı
    "(" * 300 + "1" + ")" * 300,                                                  # derin iç içe
])
def test_errors_are_always_unsafe_expression(expr):
    with pytest.raises(UnsafeExpression):
        safe_eval(expr)


def test_number_literals_come_from_the_ast():
    assert number_literals(".5 + 2") == [0.5, 2]
    assert number_literals("-3 * (4 + 5.25)") == [3, 4, 5.25]
