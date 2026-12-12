"""v4: ölçüm gürültüsü (eval/noise.py) ve Kaggle betiğinin kol bayrakları."""
import subprocess
from pathlib import Path

from agent.trace import TraceWriter
from common.types import Item, Result, Step
from eval import noise
from eval.runs import load_run


def _items():
    opts = {"A": "1", "B": "2"}
    return [Item(f"counting_{i}", "", "q?", "A", "counting", {"options": opts}) for i in range(4)] + \
           [Item("ocr_1", "", "q?", "HELLO", "ocr")]


def _run(tmp_path, name, answers):
    w = TraceWriter(name, tmp_path)
    for it, a in zip(_items(), answers):
        w.write(it, Result(it.id, a, [Step(0, "", "answer", {"answer": a}, "")], 1, 0.0, "single_shot"))
    return tmp_path / name


def test_answer_change_counts(tmp_path):
    r1 = _run(tmp_path, "b1", ["A", "A", "B", "A", "HELLO"])
    r2 = _run(tmp_path, "b2", ["A", "B", "B", "A", "hello."])  # ocr: yalnızca biçim farkı -> değişmedi
    r3 = _run(tmp_path, "b3", ["A", "A", "B", "B", "HELLO"])
    rows = {r["category"]: r for r in noise.answer_change([load_run(p) for p in (r1, r2, r3)])}
    a = rows["all"]
    assert a["n"] == 5 and a["runs"] == 3 and a["changed"] == 2 and a["correct_changed"] == 2
    assert a["pair_change"] == ((1 / 5) + (1 / 5) + (2 / 5)) / 3
    assert a["acc_min"] == 3 / 5 and a["acc_max"] == 4 / 5  # b1: 4/5, b2 ve b3: 3/5
    assert rows["ocr"]["changed"] == 0
    assert "cevabı değişen" in noise.format_noise(list(rows.values()))


def test_noise_cli(tmp_path, capsys):
    r1 = _run(tmp_path, "b1", ["A"] * 5)
    r2 = _run(tmp_path, "b2", ["B"] * 5)
    assert noise.main([str(r1), str(r2)]) == 0
    assert "5 soruda cevap değişti" in capsys.readouterr().out
    assert noise.main([str(r1)]) == 1


def test_kaggle_script_is_valid_bash_and_arm_flags_come_from_ablation():
    script = Path(__file__).resolve().parents[1] / "kaggle" / "run_dev_parallel.sh"
    assert subprocess.call(["bash", "-n", str(script)]) == 0
    text = script.read_text(encoding="utf-8")
    assert "from eval.ablation import ARMS" in text and "REPEAT" in text and "NUM_PARALLEL=1" in text
