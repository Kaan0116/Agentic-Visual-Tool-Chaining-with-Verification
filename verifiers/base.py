"""Verifier taban sınıfı. Yeni verifier = verifiers/ altında bir modülde Verifier
alt sınıfı, `category` = "ocr" | "counting" | "chart". Parametresiz __init__ olmalı.

ÖNEMLİ: loop verifier'a item'ı gold cevap SİLİNMİŞ olarak verir (item.answer == "").
`trace` = şimdiye kadarki Step listesi (Step.data araçların yapılandırılmış çıktısını taşır).
"""
from common.types import Item, Verifier, VerifyResult

__all__ = ["Item", "Verifier", "VerifyResult"]
