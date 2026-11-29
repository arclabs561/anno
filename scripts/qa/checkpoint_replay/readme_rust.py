"""Run the documented Rust quickstart and compare its output to the README."""
import argparse
from pathlib import Path
import re
import subprocess
import tempfile

from stacked import offline_stack


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path, help="Verified stack checkpoint directory")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    readme = (root / "README.md").read_text(encoding="utf-8")
    section = readme.split("## Find mentions in Rust\n", 1)[1].split("\n## ", 1)[0]
    example = re.search(r"^```rust,no_run\n(.+?)\n```\n\n```text\n(.+?)\n```$", section,
                        re.MULTILINE | re.DOTALL)
    if not example:
        raise ValueError("Expected a Rust quickstart followed by its example output")
    source, expected = example.groups()
    with offline_stack(args.models, bert=True) as env, tempfile.NamedTemporaryFile(
        dir=root / "crates/anno/examples", prefix="readme_ci_", suffix=".rs",
        mode="w", encoding="utf-8",
    ) as example_file:
        example_file.write(source + "\n")
        example_file.flush()
        output = subprocess.check_output(
            ["cargo", "run", "--locked", "--offline", "-p", "anno", "--no-default-features",
             "--features", "onnx-local", "--example", Path(example_file.name).stem],
            cwd=root, env=env, text=True,
        )
    if output.splitlines() != expected.splitlines():
        raise ValueError(f"README output differs. Expected {expected!r}, got {output!r}")
    print(output, end="")


if __name__ == "__main__":
    main()
