"""Bir paketteki tüm modülleri import edip belirli bir taban sınıfın alt sınıflarını bulur.
tools/ ve verifiers/ registry'leri bunu kullanır."""
from __future__ import annotations

import importlib
import inspect
import logging
import pkgutil

log = logging.getLogger(__name__)


def discover_subclasses(package_name: str, base: type, skip_modules=("base", "registry")) -> list[type]:
    pkg = importlib.import_module(package_name)
    found: dict[str, type] = {}
    for mod in pkgutil.walk_packages(pkg.__path__, prefix=package_name + "."):
        if mod.name.rsplit(".", 1)[-1] in skip_modules or mod.name.rsplit(".", 1)[-1].startswith("_"):
            continue
        try:
            m = importlib.import_module(mod.name)
        except Exception as e:  # noqa: BLE001 - bozuk bir modül tüm sistemi düşürmesin
            log.warning("%s import edilemedi: %s", mod.name, e)
            continue
        for _, cls in inspect.getmembers(m, inspect.isclass):
            if issubclass(cls, base) and cls is not base and cls.__module__ == m.__name__ \
                    and not inspect.isabstract(cls):
                found[f"{cls.__module__}.{cls.__qualname__}"] = cls
    return list(found.values())
