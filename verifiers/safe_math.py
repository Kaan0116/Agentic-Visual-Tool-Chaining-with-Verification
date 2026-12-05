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
MAX_BITS = 1024  # ara sonuç sınırı: iç içe üs ((9**99)**99)**99 gibi ifadeler dakikalarca sürmesin
# Yalnızca düz ondalık yazım: 1e3, 0x10, 1_000 gibi biçimler "sayılar olgulardan gelmeli" denetimini
# atlatabilirdi (regex onları görmüyordu), bu yüzden hiç kabul edilmez.
_PLAIN_NUM = re.compile(r"\d+(?:\.\d+)?|\.\d+")


class UnsafeExpression(ValueError):
    pass


def _parse(expr: str) -> tuple[ast.Expression, str]:
    if not isinstance(expr, str) or not expr.strip():
        raise UnsafeExpression("empty expression")
    if len(expr) > MAX_LEN:
        raise UnsafeExpression(f"expression longer than {MAX_LEN} characters")
    src = expr.replace("×", "*").replace("÷", "/").replace("^", "**").strip()
    try:
        tree = ast.parse(src, mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError) as e:
        raise UnsafeExpression(f"syntax error: {getattr(e, 'msg', e)}") from e
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float))                 and not isinstance(node.value, bool):
            seg = ast.get_source_segment(src, node) or ""
            if not _PLAIN_NUM.fullmatch(seg):
                raise UnsafeExpression(f"write numbers in plain decimal form, got {seg!r}")
    return tree, src


def safe_eval(expr: str) -> float:
    tree, _ = _parse(expr)
    try:
        val = _ev(tree.body)
        if isinstance(val, (list, tuple)):
            raise UnsafeExpression("expression must evaluate to a single number")
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise UnsafeExpression(f"result is not a number: {val!r}")
        out = float(val)
    except UnsafeExpression:
        raise
    except (ArithmeticError, TypeError, ValueError, MemoryError, RecursionError) as e:
        # sqrt(-1), len(5), min([]), taşma... -> çağıran tek bir hata türü yakalasın
        raise UnsafeExpression(f"cannot evaluate: {type(e).__name__}: {e}") from e
    if not math.isfinite(out):
        raise UnsafeExpression(f"result is not a finite number: {out!r}")
    return out


def _check_size(v):
    if isinstance(v, int) and not isinstance(v, bool) and v.bit_length() > MAX_BITS:
        raise UnsafeExpression("intermediate result too large")
    return v


def _ev(node):
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise UnsafeExpression(f"only numbers are allowed, got {node.value!r}")
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        a, b = _ev(node.left), _ev(node.right)
        if isinstance(node.op, ast.Pow):
            if isinstance(b, list) or isinstance(a, list):
                raise UnsafeExpression("cannot raise a list to a power")
            if abs(b) > MAX_POW:
                raise UnsafeExpression("exponent too large")
            if isinstance(a, int) and isinstance(b, int) and abs(a) > 1 and b > 0                     and b * math.log2(abs(a)) > MAX_BITS:
                raise UnsafeExpression("intermediate result too large")
        try:
            return _check_size(_BIN[type(node.op)](a, b))
        except ZeroDivisionError as e:
            raise UnsafeExpression("division by zero") from e
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_ev(node.operand))
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_ev(e) for e in node.elts]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
        args = [_ev(a) for a in node.args]
        return _check_size(_FUNCS[node.func.id](*args))
    raise UnsafeExpression(f"not allowed: {ast.dump(node)[:80]}")


def number_literals(expr: str) -> list[float]:
    """İfadedeki sayı sabitleri, AST'den (hesapta hangi değerlerin kullanıldığını denetlemek için).
    Ayrıştırılamayan ifade için regex yedeği; safe_eval zaten onu reddeder."""
    try:
        tree, _ = _parse(expr)
    except UnsafeExpression:
        return [float(m.group(0)) for m in re.finditer(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])", expr or "")]
    consts = [n for n in ast.walk(tree)
              if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool)]
    return [float(n.value) for n in sorted(consts, key=lambda n: n.col_offset)]  # kaynak sırası


def propagated_error(expr: str, errs: list[float]) -> float:
    """Birinci dereceden mutlak hata: her sabit i kendi hatası kadar oynatılınca sonuçtaki değişimlerin
    toplamı (sum_i |f(x + e_i) - f(x)|). Fark ve oranlarda doğru büyür: 52 - 48'de 1'er birimlik hata,
    sonucun (4) yarısıdır. errs, number_literals sırasındadır."""
    tree, _ = _parse(expr)
    consts = sorted((n for n in ast.walk(tree) if isinstance(n, ast.Constant)
                     and isinstance(n.value, (int, float)) and not isinstance(n.value, bool)),
                    key=lambda n: n.col_offset)
    base = safe_eval(expr)
    total = 0.0
    for node, e in zip(consts, errs):
        if not e:
            continue
        orig = node.value
        worst = 0.0
        for sign in (1, -1):
            node.value = float(orig) + sign * e
            try:
                worst = max(worst, abs(float(_ev(tree.body)) - base))
            except (UnsafeExpression, ArithmeticError, TypeError, ValueError):
                worst = float("inf")  # örn. hata payı paydayı sıfıra götürüyor: sonuç güvenilmez
            finally:
                node.value = orig
        total += worst
    return total
