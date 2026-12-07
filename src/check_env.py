"""Проверка окружения: версии библиотек и доступность GPU.

Запуск:  .venv\\Scripts\\python -m src.check_env
"""
import platform
import sys


def main():
    print("Python:", sys.version.split()[0], "|", sys.executable)
    print("ОС:", platform.platform())
    print("CPU:", platform.processor())

    import torch
    print("torch:", torch.__version__)
    cuda = torch.cuda.is_available()
    print("torch.cuda.is_available():", cuda)
    if cuda:
        p = torch.cuda.get_device_properties(0)
        print(f"GPU: {p.name}, VRAM {p.total_memory / 1024**3:.1f} ГБ")
        x = torch.ones(1000, 1000, device="cuda")
        print("Тест вычисления на GPU:", float((x @ x).sum()) == 1000.0 ** 3)

    for name in ["numpy", "pandas", "sentence_transformers", "faiss", "rank_bm25"]:
        try:
            mod = __import__(name)
            print(f"{name}: {getattr(mod, '__version__', 'ok')}")
        except ImportError:
            print(f"{name}: НЕ УСТАНОВЛЕН")


if __name__ == "__main__":
    main()
