"""Publish the Anno crates in dependency order and verify their immutable registry checksums."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

CRATES = ("anno", "anno-eval", "anno-cli")


def release_version(metadata, ref):
    versions = {
        item["name"]: item["version"]
        for item in metadata["packages"]
        if item["id"] in metadata["workspace_members"] and item["name"] in CRATES
    }
    if set(versions) != set(CRATES) or len(set(versions.values())) != 1:
        raise ValueError(f"Expected all three workspace crates at one version, found {versions}")
    version = versions["anno"]
    if ref not in {"refs/heads/main", f"refs/tags/v{version}"}:
        raise ValueError(f"Ref {ref} does not identify the workspace release v{version}")
    return version


def indexed(crate, version, expected_digest):
    # The three supported names all have the same crates.io sparse-index prefix.
    request = Request(f"https://index.crates.io/an/no/{crate}",
                      headers={"User-Agent": "anno-release (github.com/arclabs561/anno)"})
    try:
        with urlopen(request, timeout=20) as response:
            for line in response:
                row = json.loads(line)
                if row["vers"] == version:
                    if row["name"] != crate or row["yanked"] or row["cksum"] != expected_digest:
                        raise ValueError(f"{crate} {version} on crates.io is yanked or differs from this build")
                    return True
    except HTTPError as error:
        if error.code != 404:
            raise
    return False


def published_commit(crate, version):
    package = f"{crate}-{version}"
    request = Request(f"https://static.crates.io/crates/{crate}/{package}.crate",
                      headers={"User-Agent": "anno-release (github.com/arclabs561/anno)"})
    with urlopen(request, timeout=30) as response:
        data = response.read()
    if not indexed(crate, version, hashlib.sha256(data).hexdigest()):
        raise ValueError(f"No registry entry for {package}")
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        info = json.load(archive.extractfile(f"{package}/.cargo_vcs_info.json"))
    commit = info["git"]["sha1"]
    if (not re.fullmatch(r"[0-9a-f]{40}", commit) or info["git"].get("dirty")
            or info["path_in_vcs"] != f"crates/{crate}"):
        raise ValueError(f"Cannot identify a clean Anno source revision for {package}")
    return commit


def audit_tag(version):
    # Cargo versions cannot contain ref wildcards, slashes or whitespace.
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?", version):
        raise ValueError(f"Invalid release version {version!r}")
    sources = {crate: published_commit(crate, version) for crate in CRATES}
    if len(set(sources.values())) != 1:
        raise ValueError(f"Published packages point to different commits: {sources}")
    commit = sources["anno"]
    ref = f"refs/tags/v{version}"
    refs = subprocess.check_output(["git", "ls-remote", "--tags", "origin", ref, ref + "^{}"], text=True)
    targets = {name: oid for oid, name in (line.split() for line in refs.splitlines())}
    observed = targets.get(ref + "^{}", targets.get(ref))
    if observed != commit:
        raise ValueError(f"All three registry archives identify {commit}; {ref} on origin is {observed or 'missing'}")
    print(f"Verified all three registry archives and {ref} at {commit}")


def publish(crate, version, target):
    package = ["-p", crate, "--locked", "--registry", "crates-io", "--target-dir", str(target)]
    subprocess.run(["cargo", "package", "--no-verify", *package], check=True)
    archive = target / "package" / f"{crate}-{version}.crate"
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if indexed(crate, version, digest):
        print(f"{crate} {version} already matches crates.io SHA-256 {digest}", flush=True)
        return

    # A registry may accept an upload even if the client loses the response.
    # In both cases the sparse index must confirm the bytes before proceeding.
    result = subprocess.run(["cargo", "publish", *package])
    for attempt in range(6):
        if indexed(crate, version, digest):
            print(f"Verified {crate} {version} on crates.io at SHA-256 {digest}", flush=True)
            return
        if attempt < 5:
            time.sleep(10)
    raise RuntimeError(f"{crate} {version} absent from crates.io after cargo publish exited {result.returncode}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("preflight")
    commands.add_parser("publish")
    audit = commands.add_parser("audit-tag", help="Compare published archive revisions with the tag on origin")
    audit.add_argument("version")
    args = parser.parse_args()
    if args.command == "audit-tag":
        try:
            audit_tag(args.version)
        except ValueError as error:
            parser.exit(1, f"{error}\n")
        return
    metadata = json.loads(subprocess.check_output([
        "cargo", "metadata", "--locked", "--format-version", "1", "--no-deps",
    ]))
    version = release_version(metadata, os.environ["GITHUB_REF"])
    print(f"Workspace release v{version} ({', '.join(CRATES)})", flush=True)
    if args.command == "publish":
        with tempfile.TemporaryDirectory(prefix="anno-publish-") as temporary:
            for crate in CRATES:
                publish(crate, version, Path(temporary))


if __name__ == "__main__":
    main()
