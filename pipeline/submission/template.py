"""Generate the entry's three files from the pinned evaluator templates."""

import argparse
import datetime
import hashlib
import json
import re
import tomllib
from pathlib import Path

from pipeline import paths
from pipeline.submission import packaging

TEST_TEMPLATE_SHA256 = (
    "b1ebde8d47d2157671a31dcef5ff579643d366de23454f2d29cf4938ce1ec7cb"
)
WORKFLOW_TEMPLATE_SHA256 = (
    "f356405a1b4bd480e08579267fbeddf095a0e24f71f28fa4b3c5d1e2954e5fa4"
)
BEGIN_MARKER = (
    "# ---- begin pipeline/submission/runtime.py "
    "(inlined byte for byte by pipeline/submission/template.py; do not edit) ----\n"
)
END_MARKER = "# ---- end pipeline/submission/runtime.py ----\n"
_REQUIREMENT_PATTERN = re.compile(r"[a-z0-9][a-z0-9._-]*>=[0-9][0-9.]*")
_DOWNLOAD_ANCHOR = (
    "    if not os.path.exists(SUBMIT_DIR):\n"
    "        if not SUBMISSION_URL:\n"
    '            raise ValueError(f"SUBMISSION_URL in tests/test_{SUBMISSION_NAME}.py'
    ' has not been set")\n'
    "        submit_utils.download_and_extract_tar(SUBMISSION_URL, SUBMIT_DIR)\n"
)
_DOWNLOAD_BLOCK = (
    "    if _staged_version() != SUBMISSION_VERSION:\n"
    "        if not SUBMISSION_URL:\n"
    '            raise ValueError(f"SUBMISSION_URL in tests/test_{SUBMISSION_NAME}.py'
    ' has not been set")\n'
    "        submit_utils.download_and_extract_tar(SUBMISSION_URL, SUBMIT_DIR)\n"
    "        if _staged_version() != SUBMISSION_VERSION:\n"
    '            raise RuntimeError(f"{VERSION_FILE} does not hold '
    '{SUBMISSION_VERSION}")\n'
)
_VERSION_BLOCK = (
    'VERSION_FILE: str = os.path.join(SUBMIT_DIR, "VERSION")\n'
    "\n\n"
    "def _staged_version() -> str:\n"
    '    """Return the staged version, or an empty string if it is unavailable."""\n'
    "    try:\n"
    '        with open(VERSION_FILE, encoding="utf-8") as stream:\n'
    "            return stream.read().strip()\n"
    "    except OSError:\n"
    '        return ""\n'
)


def _replace_once(text: str, anchor: str, replacement: str) -> str:
    """Replace one required anchor while preserving every other byte.

    Arguments
    ---------
    text
        Original template text.
    anchor
        Text that must occur exactly once.
    replacement
        Replacement for that occurrence.

    Returns
    -------
    str
        The modified template.

    Raises
    ------
    ValueError
        If the anchor is absent or repeated.
    """
    if text.count(anchor) != 1:
        raise ValueError(f"expected exactly one template anchor: {anchor!r}")
    return text.replace(anchor, replacement, 1)


def entry(name: str) -> dict:
    """Read and validate one entry in the project's registry.

    Arguments
    ---------
    name
        Entry name in lower-case snake_case.

    Returns
    -------
    dict
        The entry's validated registry fields.

    Raises
    ------
    ValueError
        If a required field or requirement is invalid.
    KeyError
        If the entry is absent from the registry.
    """
    packaging.tarball_name(name, "20261031-01")
    with (paths.code() / "config" / "entries.toml").open("rb") as stream:
        value = tomllib.load(stream)["entries"][name]
    version = value.get("version")
    if not isinstance(version, str):
        raise ValueError("entry version must be a string")
    packaging.tarball_name(name, version)
    try:
        datetime.datetime.strptime(version[:8], "%Y%m%d")
    except ValueError as error:
        raise ValueError("entry version must start with a valid date") from error
    if value.get("recipe") not in ("R0", "R1"):
        raise ValueError("entry recipe must be R0 or R1")
    if value.get("survey") != "rubin":
        raise ValueError("entry survey must be rubin")
    requirements = value.get("requirements")
    if not isinstance(requirements, list) or not requirements:
        raise ValueError("entry requirements must be a nonempty list")
    for requirement in requirements:
        if (
            not isinstance(requirement, str)
            or _REQUIREMENT_PATTERN.fullmatch(requirement) is None
        ):
            raise ValueError(f"invalid lower-bound requirement: {requirement!r}")
        distribution = requirement.split(">=", 1)[0]
        if distribution in ("qp", "somoclu", "galsbi") or distribution.startswith(
            "pz-rail"
        ):
            raise ValueError(f"forbidden requirement: {distribution}")
    return value


def _wrappers() -> str:
    """Return the eight positional harness wrappers."""
    functions = []
    for task in packaging.TASKSETS:
        functions.append(
            f"def run_taskset_{task}_estimation_only(\n"
            "    model_file: str | Path,\n"
            "    test_file: str | Path,\n"
            "    output_file: str | Path,\n"
            ") -> None:\n"
            f'    """Run estimation with the saved task-set {task} model."""\n'
            "    run_estimation_only(model_file, test_file, output_file)\n"
        )
        functions.append(
            f"def run_taskset_{task}_training_and_estimation(\n"
            "    train_file: str | Path,\n"
            "    test_file: str | Path,\n"
            "    output_file: str | Path,\n"
            ") -> None:\n"
            f'    """Train and estimate task set {task} with the fixed recipe."""\n'
            f"    run_training_and_estimation({task}, train_file, test_file, "
            "output_file)\n"
        )
    return "\n\n".join(functions) + "\n\n"


def render_test_file(
    name: str,
    version: str,
    url: str,
    template_text: str,
    runtime_text: str,
) -> str:
    """Inline the runtime and replace the four allowed template blocks.

    Arguments
    ---------
    name
        Entry name in lower-case snake_case.
    version
        Immutable entry version.
    url
        Default tarball URL.
    template_text
        Pinned evaluator test template as decoded UTF-8.
    runtime_text
        Runtime source, preserved byte for byte.

    Returns
    -------
    str
        The self-contained entry test file.

    Raises
    ------
    ValueError
        If an identity or required template anchor is invalid.
    """
    packaging.tarball_name(name, version)
    text = template_text.replace("__SUBMISSION_NAME__", name)
    url_block = (
        f"SUBMISSION_VERSION: str = {json.dumps(version)}\n"
        "SUBMISSION_URL: str = os.environ.get(\n"
        f"    {json.dumps(name.upper() + '_SUBMISSION_URL')},\n"
        f"    {json.dumps(url)},\n"
        ")\n"
    )
    text = _replace_once(text, 'SUBMISSION_URL: str = ""\n', url_block)
    public_anchor = 'PUBLIC_AREA: str = "tests/public"\n'
    text = _replace_once(text, public_anchor, public_anchor + _VERSION_BLOCK)
    text = _replace_once(text, _DOWNLOAD_ANCHOR, _DOWNLOAD_BLOCK)
    
    # Replace only the original stub region, leaving the harness tests intact.
    start_anchor = "def run_taskset_1_estimation_only("
    end_anchor = "def test_example_taskset_1("
    if text.count(start_anchor) != 1 or text.count(end_anchor) != 1:
        raise ValueError("expected one start and end of the harness stub region")
    start = text.index(start_anchor)
    end = text.index(end_anchor)
    if end <= start:
        raise ValueError("harness stub region ends before it starts")
    anchor = text[start:end]
    replacement = BEGIN_MARKER + runtime_text + END_MARKER + "\n\n" + _wrappers()
    return _replace_once(text, anchor, replacement)


def render_requirements(requirements: list[str]) -> str:
    """Render the requirements as one line per lower bound.

    Arguments
    ---------
    requirements
        Ordered lower-bound dependency strings from the registry.

    Returns
    -------
    str
        Requirements text ending with a newline.
    """
    return "\n".join(requirements) + "\n"


def render_workflow(name: str, template_text: str) -> str:
    """Substitute the entry name once in the pinned workflow.

    Arguments
    ---------
    name
        Entry name in lower-case snake_case.
    template_text
        Pinned evaluator workflow template.

    Returns
    -------
    str
        The workflow with only its entry-name placeholder changed.

    Raises
    ------
    ValueError
        If the placeholder is absent or repeated.
    """
    return _replace_once(template_text, "__SUBMISSION_NAME__", name)


def write_entry_files(name: str, destination: str | Path) -> list[Path]:
    """Write the three entry files exclusively from the pinned templates.

    Arguments
    ---------
    name
        Registry entry to render.
    destination
        Root containing tests, requirements and workflow folders.

    Returns
    -------
    list[Path]
        The generated test, requirements and workflow paths.

    Raises
    ------
    ValueError
        If a template hash or registry field is invalid.
    FileExistsError
        If any of the three destination files already exists.
    """
    configuration = entry(name)
    template_dir = paths.evaluation() / "templates"
    test_bytes = (template_dir / "test_template.py").read_bytes()
    workflow_bytes = (template_dir / "submit_template.yaml").read_bytes()
    for label, content, expected in (
        ("test", test_bytes, TEST_TEMPLATE_SHA256),
        ("workflow", workflow_bytes, WORKFLOW_TEMPLATE_SHA256),
    ):
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"{label} template SHA256 does not match its pin")
    runtime_text = (
        paths.code() / "pipeline" / "submission" / "runtime.py"
    ).read_bytes().decode("utf-8")
    version = configuration["version"]
    root = Path(destination)
    files = [
        root / "tests" / f"test_{name}.py",
        root / f"requirements_{name}.txt",
        root / ".github" / "workflows" / f"submit_{name}.yaml",
    ]
    contents = [
        render_test_file(
            name,
            version,
            packaging.portal_url(name, version),
            test_bytes.decode("utf-8"),
            runtime_text,
        ),
        render_requirements(configuration["requirements"]),
        render_workflow(name, workflow_bytes.decode("utf-8")),
    ]
    
    # Preflight all destinations before creating folders or opening any output.
    for path in files:
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    files[0].parent.mkdir(parents=True, exist_ok=True)
    files[2].parent.mkdir(parents=True, exist_ok=True)
    for path, content in zip(files, contents, strict=True):
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
    return files


def main(argv: list[str] | None = None) -> int:
    """Render a registered entry into the requested destination.

    Arguments
    ---------
    argv
        Command-line arguments, or None to read process arguments.

    Returns
    -------
    int
        Zero after all three files have been written.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry", required=True)
    parser.add_argument("--destination", type=Path, required=True)
    arguments = parser.parse_args(argv)
    files = write_entry_files(arguments.entry, arguments.destination)
    print(json.dumps([str(path) for path in files]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
