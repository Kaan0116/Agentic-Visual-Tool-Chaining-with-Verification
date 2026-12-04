"""Güvenli aritmetik ifade değerlendirici (eval yerine AST).

İzin verilenler: sayılar, + - * / // % **, tekli + -, parantez, liste/tuple, ve yalnızca
abs, round, min, max, sum, len, sqrt fonksiyonları. Değişken, öznitelik, indeksleme, import,
lambda vb. her şey reddedilir.

    safe_eval("128 / (128 + 870) * 100")  -> 12.8256...
"""
from __future__ import annotations

import ast
import math
import operator
import re

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {"abs": abs, "round": round, "min": min, "max": max, "sum": sum, "len": len, "sqrt": math.sqrt}
MAX_LEN = 2000
MAX_POW = 100


class UnsafeExpression(ValueError):
    pass


def safe_eval(expr: str) -> float:
    if not isinstance(expr, str) or not expr.strip():
        raise UnsafeExpression("empty expression")
    if len(expr) > MAX_LEN:
        raise UnsafeExpression(f"expression longer than {MAX_LEN} characters")
    expr = expr.replace("×", "*").replace("÷", "/").replace("^", "**")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as e:
        raise UnsafeExpression(f"syntax error: {e.msg}") from e
    val = _ev(tree.body)
    if isinstance(val, (list, tuple)):
        raise UnsafeExpression("expression must evaluate to a single number")
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise UnsafeExpression(f"result is not a finite number: {val!r}")
    return float(val)


def _ev(node):
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise UnsafeExpression(f"only numbers are allowed, got {node.value!r}")
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        a, b = _ev(node.left), _ev(node.right)
        if isinstance(node.op, ast.Pow) and abs(b) > MAX_POW:
            raise UnsafeExpression("exponent too large")
        try:
            return _BIN[type(node.op)](a, b)
        except ZeroDivisionError as e:
            raise UnsafeExpression("division by zero") from e
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_ev(node.operand))
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_ev(e) for e in node.elts]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
        args = [_ev(a) for a in node.args]
        return _FUNCS[node.func.id](*args)
    raise UnsafeExpression(f"not allowed: {ast.dump(node)[:80]}")


_NUM_LIT = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])")


def number_literals(expr: str) -> list[float]:
    """İfadedeki sayı sabitleri (hesapta hangi değerlerin kullanıldığını denetlemek için)."""
    return [float(m.group(0)) for m in _NUM_LIT.finditer(expr or "")]
