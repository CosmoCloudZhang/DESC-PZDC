"""Synthetic tests of the pinned entry-file generator."""

import ast
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from pipeline import paths
from pipeline.submission import packaging, template

NAME = "som_augmentation"
VERSION = "20261031-01"
REQUIREMENTS = [
    "numpy>=2.0",
    "h5py>=3.8",
    "qp-prob>=1.0.0",
    "flexcode>=0.2.3",
    "xgboost>=3.4.2",
    "scikit-learn>=1.3",
]


def _template_text() -> str:
    """Read the pinned evaluator test template without changing line endings."""
    return (paths.evaluation() / "templates" / "test_template.py").read_bytes().decode(
        "utf-8"
    )


def _module(path: Path) -> object:
    """Import a generated file without running its pytest fixtures."""
    specification = importlib.util.spec_from_file_location("generated_entry", path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def _top_import_roots(node: ast.AST) -> set[str]:
    """Inspect module-executed statements while excluding function bodies."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return set()
    if isinstance(node, ast.Import):
        return {alias.name.split(".", 1)[0] for alias in node.names}
    if isinstance(node, ast.ImportFrom):
        return {node.module.split(".", 1)[0]}
    roots = set()
    for child in ast.iter_child_nodes(node):
        roots.update(_top_import_roots(child))
    return roots


def test_template_hashes() -> None:
    """The installed templates have exactly the card's recorded hashes."""
    folder = paths.evaluation() / "templates"
    assert hashlib.sha256((folder / "test_template.py").read_bytes()).hexdigest() == (
        "b1ebde8d47d2157671a31dcef5ff579643d366de23454f2d29cf4938ce1ec7cb"
    )
    assert hashlib.sha256(
        (folder / "submit_template.yaml").read_bytes()
    ).hexdigest() == (
        "f356405a1b4bd480e08579267fbeddf095a0e24f71f28fa4b3c5d1e2954e5fa4"
    )


def test_entry_fields() -> None:
    """The registered entry has the approved identity and six lower bounds."""
    entry = template.entry(NAME)
    assert entry["description"] == (
        "SOM augmentation of photo-z training sets; FlexZBoost, Rubin bands, "
        "all 16 configurations"
    )
    assert entry["version"] == VERSION
    assert entry["recipe"] == "R0"
    assert entry["survey"] == "rubin"
    assert entry["requirements"] == REQUIREMENTS


def test_write_exact_files_and_preserved_sections(tmp_path: Path) -> None:
    """Only the permitted template blocks and entry-name placeholders change."""
    files = template.write_entry_files(NAME, tmp_path)
    assert [path.relative_to(tmp_path).as_posix() for path in files] == [
        "tests/test_som_augmentation.py",
        "requirements_som_augmentation.txt",
        ".github/workflows/submit_som_augmentation.yaml",
    ]
    assert {
        path.relative_to(tmp_path).as_posix()
        for path in tmp_path.rglob("*")
        if path.is_file()
    } == {path.relative_to(tmp_path).as_posix() for path in files}
    generated = files[0].read_bytes().decode("utf-8")
    runtime = (paths.code() / "pipeline" / "submission" / "runtime.py").read_bytes()
    assert generated.count(template.BEGIN_MARKER) == 1
    assert generated.count(template.END_MARKER) == 1
    inline = generated.split(template.BEGIN_MARKER, 1)[1].split(
        template.END_MARKER, 1
    )[0]
    assert inline.encode("utf-8") == runtime
    original_lines = _template_text().replace(
        "__SUBMISSION_NAME__", NAME
    ).splitlines(keepends=True)
    for first, last in ((1, 13), (22, 23), (40, 56), (281, 362)):
        assert "".join(original_lines[first - 1:last]) in generated
    assert (
        'SUBMISSION_VERSION: str = "20261031-01"\n'
        "SUBMISSION_URL: str = os.environ.get(\n"
        '    "SOM_AUGMENTATION_SUBMISSION_URL",\n'
        '    "https://portal.nersc.gov/cfs/lsst/yhzhang/DESC-PZDC/'
        'som_augmentation_v20261031-01.tgz",\n'
        ")\n"
    ) in generated
    assert 'VERSION_FILE: str = os.path.join(SUBMIT_DIR, "VERSION")\n' in generated
    assert (
        "    if _staged_version() != SUBMISSION_VERSION:\n"
        "        if not SUBMISSION_URL:\n"
        '            raise ValueError(f"SUBMISSION_URL in tests/test_'
        '{SUBMISSION_NAME}.py has not been set")\n'
        "        submit_utils.download_and_extract_tar(SUBMISSION_URL, SUBMIT_DIR)\n"
        "        if _staged_version() != SUBMISSION_VERSION:\n"
        '            raise RuntimeError(f"{VERSION_FILE} does not hold '
        '{SUBMISSION_VERSION}")\n'
    ) in generated
    roots = _top_import_roots(ast.parse(generated))
    assert roots == {"os", "pathlib", "pytest", "pz_data_challenge"}
    assert files[1].read_bytes() == ("\n".join(REQUIREMENTS) + "\n").encode()
    workflow = (
        paths.evaluation() / "templates" / "submit_template.yaml"
    ).read_bytes().replace(b"__SUBMISSION_NAME__", NAME.encode())
    assert files[2].read_bytes() == workflow
    with pytest.raises(FileExistsError):
        template.write_entry_files(NAME, tmp_path)


def test_generated_file_imports_without_pipeline(tmp_path: Path) -> None:
    """The generated file imports in a Python subprocess without PYTHONPATH."""
    files = template.write_entry_files(NAME, tmp_path)
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    environment["SOM_AUGMENTATION_SUBMISSION_URL"] = "file:///override.tgz"
    script = (
        "import json, runpy, sys\n"
        "module = runpy.run_path(sys.argv[1])\n"
        "wrappers = [f'run_taskset_{n}_{mode}' for n in range(1, 5) "
        "for mode in ('estimation_only', 'training_and_estimation')]\n"
        "assert all(callable(module[name]) for name in wrappers)\n"
        "tests = sorted(name for name in module if name.startswith('test_'))\n"
        "assert tests == [f'test_example_taskset_{n}' for n in range(1, 5)]\n"
        "assert module['SUBMISSION_URL'] == 'file:///override.tgz'\n"
        "assert 'pipeline' not in sys.modules\n"
        "print(json.dumps({'wrappers': len(wrappers), 'tests': tests}))\n"
    )
    completed = subprocess.run(
        [sys.executable, "-s", "-P", "-c", script, str(files[0])],
        cwd=tmp_path,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(completed.stdout)["wrappers"] == 8


def test_generated_wrappers_are_positional(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every wrapper forwards paths and its task number in harness order."""
    module = _module(template.write_entry_files(NAME, tmp_path)[0])
    calls = []
    monkeypatch.setattr(module, "run_estimation_only", lambda *args: calls.append(args))
    monkeypatch.setattr(
        module, "run_training_and_estimation", lambda *args: calls.append(args)
    )
    for task in (1, 2, 3, 4):
        getattr(module, f"run_taskset_{task}_estimation_only")("model", "test", "out")
        assert calls.pop() == ("model", "test", "out")
        getattr(module, f"run_taskset_{task}_training_and_estimation")(
            "train", "test", "out"
        )
        assert calls.pop() == (task, "train", "test", "out")


def test_file_url_archive_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A synthetic packed tarball extracts through the organiser's helper."""
    from pz_data_challenge import submit_utils
    
    module = _module(template.write_entry_files(NAME, tmp_path)[0])
    monkeypatch.chdir(tmp_path)
    assert module._staged_version() == ""
    staging = tmp_path / "staging"
    staging.mkdir()
    for name in packaging.member_names():
        content = f"{VERSION}\n" if name == "VERSION" else f"dummy {name}\n"
        (staging / name).write_text(content, encoding="utf-8")
    archives = tmp_path / "archives"
    archives.mkdir()
    tarball, _ = packaging.pack(staging, archives, NAME, VERSION)
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    destination = tmp_path / "submissions" / NAME
    submit_utils.download_and_extract_tar(tarball.as_uri(), destination)
    assert module._staged_version() == VERSION


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("version", "20260230-01"),
        ("version", "20261031-1"),
        ("recipe", "R2"),
        ("survey", "rubin_roman"),
        ("requirements", ["numpy==2.0"]),
        ("requirements", ["qp>=1.0"]),
        ("requirements", ["somoclu>=1.0"]),
        ("requirements", ["galsbi>=1.0"]),
        ("requirements", ["pz-rail-base>=2.0"]),
    ],
)
def test_entry_rejects_invalid_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str, value: object
) -> None:
    """Invalid registry fields never reach the generated entry."""
    configuration = {
        "version": VERSION,
        "recipe": "R0",
        "survey": "rubin",
        "requirements": REQUIREMENTS,
    }
    configuration[field] = value
    folder = tmp_path / "config"
    folder.mkdir()
    text = "[entries.som_augmentation]\n" + "".join(
        f"{key} = {json.dumps(content)}\n"
        for key, content in configuration.items()
    )
    (folder / "entries.toml").write_text(text, encoding="utf-8")
    monkeypatch.setattr(template.paths, "code", lambda: tmp_path)
    with pytest.raises(ValueError):
        template.entry(NAME)


def test_missing_and_repeated_anchors() -> None:
    """Required anchors and the workflow placeholder must occur once."""
    source = _template_text()
    for corrupted in (
        source.replace('SUBMISSION_URL: str = ""\n', ""),
        source + 'SUBMISSION_URL: str = ""\n',
        source.replace("def run_taskset_1_estimation_only(", "def changed("),
        source + "def test_example_taskset_1(",
    ):
        with pytest.raises(ValueError):
            template.render_test_file(NAME, VERSION, "file:///test.tgz", corrupted, "")
    for workflow in ("", "__SUBMISSION_NAME__ __SUBMISSION_NAME__"):
        with pytest.raises(ValueError):
            template.render_workflow(NAME, workflow)


def test_hash_mismatch_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A changed evaluator template is rejected before creating outputs."""
    evaluator = tmp_path / "evaluator"
    folder = evaluator / "templates"
    folder.mkdir(parents=True)
    actual = paths.evaluation() / "templates"
    for name in ("test_template.py", "submit_template.yaml"):
        (folder / name).write_bytes((actual / name).read_bytes())
    with (folder / "submit_template.yaml").open("ab") as stream:
        stream.write(b"\nchanged\n")
    monkeypatch.setattr(template.paths, "evaluation", lambda: evaluator)
    destination = tmp_path / "destination"
    with pytest.raises(ValueError, match="SHA256"):
        template.write_entry_files(NAME, destination)
    assert not destination.exists()
