import json
import pathlib


def _load_src():
    nb = json.loads(pathlib.Path("colab/train_eval.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] >= 4
    src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    return nb, src


def test_notebook_is_valid_and_has_sections():
    nb, src = _load_src()
    for marker in [
        "Setup & secrets", "Load data", "Train (round 0)", "Attack Success Rate",
        "closed-loop", "threshold", "classify(", "AutoModelForSequenceClassification",
        "special-token sanitization", "constrained two-token",
    ]:
        assert marker in src, marker


def test_notebook_has_code_and_markdown_cells():
    nb, _ = _load_src()
    types = {c["cell_type"] for c in nb["cells"]}
    assert "code" in types and "markdown" in types


def test_notebook_reads_secrets_and_asserts_gpu():
    _, src = _load_src()
    assert "userdata.get" in src
    assert "TFY_API_KEY" in src and "HF_TOKEN" in src
    assert "A100" in src or "L4" in src


def test_notebook_has_leakage_and_lora():
    _, src = _load_src()
    assert "group_id" in src        # leakage assertion uses group_id
    assert "LoraConfig" in src      # LoRA fine-tune
    assert "macro" in src.lower()   # macro-F1
