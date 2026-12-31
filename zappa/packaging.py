"""
Build Lambda packages that match the function rather than the machine running Zappa.

- Replace packages built for another platform with the Linux wheels locked in `uv.lock`.
- Refuse binaries that the function cannot load.
- Add bytecode, which Lambda cannot save and would otherwise compile on every cold start.
- Build and publish a dependency layer from `uv.lock`.
- Find out which packages the Lambda runtime already has.
"""

import csv
import hashlib
import json
import logging
import os
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import warnings
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Iterator, Optional

import botocore.exceptions
import requests
import urllib3

logger = logging.getLogger(__name__)

# Lambda's limit for the function and its layers together.
MAX_UNZIPPED_SIZE = 262_144_000
# Left for the application when a dependency layer is built.
LAYER_HEADROOM = 10_000_000
# Left for the handler and settings that are added to the package last.
HANDLER_HEADROOM = 1_000_000
# Part of the layer fingerprint. Change it when only the way layers are built changes.
LAYER_FORMAT = "2"

ELF_MACHINES = {"x86_64": 62, "arm64": 183}
WHEEL_ARCHITECTURES = {"x86_64": "x86_64", "arm64": "aarch64"}
MACH_O_MAGIC = {
    b"\xcf\xfa\xed\xfe",
    b"\xce\xfa\xed\xfe",
    b"\xfe\xed\xfa\xcf",
    b"\xfe\xed\xfa\xce",
    b"\xca\xfe\xba\xbe",
}

# AWS publishes each Lambda runtime as a container image, which anyone can read.
IMAGE_REGISTRY = "https://public.ecr.aws"
IMAGE_REPOSITORY = "lambda/python"
IMAGE_ARCHITECTURES = {"x86_64": "amd64", "arm64": "arm64"}
IMAGE_MANIFESTS = ", ".join(
    [
        "application/vnd.oci.image.index.v1+json",
        "application/vnd.oci.image.manifest.v1+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
        "application/vnd.docker.distribution.manifest.v2+json",
    ]
)
# Where the runtime keeps its packages: /var/runtime in older images, site-packages in newer ones.
IMAGE_PACKAGE_RECORD = re.compile(
    r"(?:\./)?var/(?:runtime|lang/lib/python[\d.]+/site-packages)/([^/]+)-([^-/]+)\.dist-info/RECORD"
)
# In the runtime, but other libraries need their own versions of the first four,
# and the last two are part of the image's Python rather than something functions use.
KEPT_PACKAGES = {"urllib3", "jmespath", "python-dateutil", "six", "pip", "setuptools"}


class PackagingError(Exception):
    """The package would not work on Lambda."""


def normalize_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def uv_project(project: Path) -> bool:
    return (project / "uv.lock").is_file() and shutil.which("uv") is not None


def uv_platform(runtime: str, architecture: str) -> str:
    # Python 3.12 and later run on Amazon Linux 2023 (glibc 2.34), older ones on Amazon Linux 2 (glibc 2.26).
    glibc = "2_34" if int(runtime.rsplit(".", 1)[1]) >= 12 else "2_17"
    return f"{WHEEL_ARCHITECTURES[architecture]}-manylinux_{glibc}"


def matches_runtime(runtime: str) -> bool:
    return runtime == "python{}.{}".format(*sys.version_info[:2])


class Distribution:
    """An installed package, read from its `.dist-info` folder."""

    def __init__(self, info: Path):
        self.info = info
        self.site = info.parent
        name, _, self.version = info.name[: -len(".dist-info")].rpartition("-")
        self.name = normalize_name(name)

    @property
    def platforms(self) -> set[str]:
        wheel = self.info / "WHEEL"
        if not wheel.is_file():
            return {"any"}
        tags = re.findall(
            r"^Tag:\s*(\S+)",
            wheel.read_text(encoding="utf-8", errors="replace"),
            re.MULTILINE,
        )
        return {platform for tag in tags for platform in tag.split("-")[-1].split(".")} or {"any"}

    def files(self) -> list[Path]:
        record = self.info / "RECORD"
        if not record.is_file():
            return []
        with record.open(newline="", encoding="utf-8") as lines:
            paths = [self.site / row[0] for row in csv.reader(lines) if row and not row[0].startswith(("..", "/"))]
        return [path for path in paths if path.is_file()]

    def has_code(self) -> bool:
        """False when the package was excluded and only its metadata is left."""
        return any(self.info not in path.parents for path in self.files())

    def runs_on(self, architecture: str) -> bool:
        suffix = f"_{WHEEL_ARCHITECTURES[architecture]}"
        return any(p == "any" or (p.startswith(("manylinux", "linux")) and p.endswith(suffix)) for p in self.platforms)

    def remove(self) -> None:
        for path in self.files():
            path.unlink()
        shutil.rmtree(self.info, ignore_errors=True)


def distributions(site: Path) -> list[Distribution]:
    return [Distribution(info) for info in sorted(site.glob("*.dist-info"))]


def run_uv(arguments: list[str], project: Path, environment: Optional[Path] = None) -> bytes:
    env = {key: value for key, value in os.environ.items() if key not in ("VIRTUAL_ENV", "UV_PYTHON", "UV_COMPILE_BYTECODE")}
    if environment:
        env.update(UV_PROJECT_ENVIRONMENT=str(environment), UV_LINK_MODE="copy")
    result = subprocess.run(
        ["uv", *arguments],
        cwd=project,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode:
        raise PackagingError(f"`uv {arguments[0]}` failed:\n{result.stderr.decode(errors='replace').strip()[-2000:]}")
    return result.stdout


def sync_for_lambda(
    project: Path,
    environment: Path,
    runtime: str,
    architecture: str,
    arguments: list[str],
) -> Path:
    """Install locked packages for the function's platform and return the site-packages folder."""
    python = sys.executable if matches_runtime(runtime) else runtime[len("python") :]
    run_uv(
        [
            "sync",
            "--frozen",
            "--quiet",
            "--no-install-project",
            "--python",
            python,
            "--python-platform",
            uv_platform(runtime, architecture),
            *arguments,
        ],
        project,
        environment,
    )
    return environment / "lib" / runtime / "site-packages"


def load_lock(project: Path) -> dict:
    try:
        import tomllib
    except ImportError:  # Python 3.10 and older
        from pip._vendor import tomli as tomllib  # type: ignore[no-redef]
    return tomllib.loads((project / "uv.lock").read_text(encoding="utf-8"))


def replace_platform_packages(
    site: Path,
    project: Path,
    runtime: str,
    architecture: str,
    exclude: Iterable[str] = (),
) -> list[str]:
    """
    Replace packages in `site` that were built for another platform with the locked Linux wheels.
    Returns the names of the replaced packages.
    """
    wrong = {dist.name: dist for dist in distributions(site) if not dist.runs_on(architecture) and dist.has_code()}
    if not wrong:
        return []
    lock = load_lock(project)
    locked = {normalize_name(package["name"]) for package in lock.get("package", [])}
    missing = sorted(set(wrong) - locked)
    if missing:
        raise PackagingError(
            f"Not in uv.lock, so no Lambda build can be installed: {', '.join(missing)}. Add them or remove them."
        )

    arguments = [argument for name in sorted(locked - set(wrong)) for argument in ("--no-install-package", name)]
    if not lock.get("conflicts"):
        # The virtual environment may hold packages from any group or extra.
        arguments += ["--all-groups", "--all-extras"]
    with tempfile.TemporaryDirectory(prefix="zappa-platform") as work:
        source = sync_for_lambda(project, Path(work) / "venv", runtime, architecture, arguments)
        built = {dist.name: dist for dist in distributions(source)}
        for name, dist in wrong.items():
            if name not in built:
                raise PackagingError(f"uv did not install {name} for {runtime} on {architecture}.")
            if built[name].version != dist.version:
                raise PackagingError(
                    f"{name} {dist.version} is installed but uv.lock has {built[name].version}. Run `uv sync` and try again."
                )
        for dist in wrong.values():
            dist.remove()
        ignore = shutil.ignore_patterns("__pycache__", "_virtualenv*", *exclude)
        shutil.copytree(source, site, ignore=ignore, dirs_exist_ok=True)
    return sorted(wrong)


def binary_problem(path: Path, architecture: str) -> Optional[str]:
    with path.open("rb") as binary:
        header = binary.read(20)
    if header[:4] == b"\x7fELF" and len(header) == 20:
        order = ">" if header[5] == 2 else "<"
        machine = struct.unpack(order + "H", header[18:20])[0]
        return None if machine == ELF_MACHINES[architecture] else "built for another processor"
    if header[:4] in MACH_O_MAGIC:
        return "built for macOS"
    if header[:2] == b"MZ":
        return "built for Windows"
    return None


def check_binaries(root: Path, architecture: str) -> None:
    """Refuse libraries that the function cannot load."""
    # Packages for any platform may carry libraries for several, and choose one when they run.
    portable = {path for dist in distributions(root) if "any" in dist.platforms for path in dist.files()}
    problems = []
    for path in sorted(root.rglob("*")):
        if not (path.suffix in (".so", ".dylib", ".pyd") or ".so." in path.name) or not path.is_file():
            continue
        problem = binary_problem(path, architecture)
        if problem and path not in portable:
            problems.append(f"  {path.relative_to(root)}: {problem}")
    if problems:
        more = f"\n  and {len(problems) - 10} more" if len(problems) > 10 else ""
        raise PackagingError(
            f"These libraries cannot run on Lambda ({architecture}):\n" + "\n".join(problems[:10]) + more + "\n"
            "Lock the project with uv so that Zappa can install Linux builds, "
            'or set "lambda_platform_packages" to false to skip this check.'
        )


def folder_size(root: Path) -> int:
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


def remove_bytecode(root: Path) -> None:
    for folder in list(root.rglob("__pycache__")):
        shutil.rmtree(folder, ignore_errors=True)


def add_bytecode(root: Path, runtime: str, lambda_path: str, max_size: int = MAX_UNZIPPED_SIZE) -> bool:
    """
    Compile every module under `root`, which Lambda will mount at `lambda_path`.
    Returns False when the package is left without bytecode.
    """
    remove_bytecode(root)
    if not matches_runtime(runtime):
        warnings.warn(
            f"No bytecode added: it must be compiled with {runtime}, the function's Python version.",
            stacklevel=2,
        )
        return False
    # Packaging changes the file dates, so the bytecode must not be checked against its source.
    # Files that do not compile, such as templates, are left as they are.
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-W",
            "ignore",
            "-m",
            "compileall",
            "-q",
            "-q",
            "-f",
            "-j",
            "0",
        ]
        + [
            "--invalidation-mode",
            "unchecked-hash",
            "-s",
            str(root),
            "-p",
            lambda_path,
            str(root),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if folder_size(root) > max_size:
        remove_bytecode(root)
        warnings.warn(
            "No bytecode added: it would take the package over Lambda's size limit.",
            stacklevel=2,
        )
        return False
    return True


def read_layer_packages(session: requests.Session, url: str) -> dict[str, list[str]]:
    """The packages in one image layer, with the globs that match their files. Nothing is saved."""
    found = {}
    with session.get(url, stream=True, timeout=30) as response:
        response.raise_for_status()
        with tarfile.open(fileobj=response.raw, mode="r|gz") as layer:
            for member in layer:
                match = IMAGE_PACKAGE_RECORD.fullmatch(member.name)
                record = layer.extractfile(member) if match and member.isfile() else None
                if match is None or record is None:
                    continue
                paths = [row[0] for row in csv.reader(record.read().decode().splitlines()) if row]
                tops = {path.split("/")[0] for path in paths}
                modules = {
                    top for top in tops if top not in ("", "..", "bin", "__pycache__") and not top.endswith(".dist-info")
                }
                found[normalize_name(match[1])] = [*sorted(modules), f"{match[1]}-*.dist-info"]
    return found


@lru_cache(maxsize=None)
def lambda_packages(runtime: str, architecture: str) -> dict[str, list[str]]:
    """Packages to leave out because the Lambda runtime has them, with the globs that match their files.

    Read from AWS's public image of the runtime, and remembered until AWS publishes a new one.
    """
    base = f"{IMAGE_REGISTRY}/v2/{IMAGE_REPOSITORY}"
    try:
        with requests.Session() as session:
            token = session.get(
                f"{IMAGE_REGISTRY}/token/",
                params={"service": "public.ecr.aws", "scope": f"repository:{IMAGE_REPOSITORY}:pull"},
                timeout=30,
            )
            token.raise_for_status()
            session.headers.update({"Authorization": f"Bearer {token.json()['token']}", "Accept": IMAGE_MANIFESTS})

            def manifest(reference: str) -> dict:
                response = session.get(f"{base}/manifests/{reference}", timeout=30)
                response.raise_for_status()
                return response.json()

            wanted = IMAGE_ARCHITECTURES[architecture]
            images = manifest(runtime[len("python") :])["manifests"]
            digest = next(image["digest"] for image in images if image.get("platform", {}).get("architecture") == wanted)
            packages = read_cache(digest)
            if packages is None:
                urls = [f"{base}/blobs/{layer['digest']}" for layer in manifest(digest)["layers"]]
                packages = {}
                with ThreadPoolExecutor(max_workers=4) as pool:
                    for found in pool.map(lambda url: read_layer_packages(session, url), urls):
                        packages.update(found)
                if "boto3" not in packages:
                    raise PackagingError("no packages were found in it")
                write_cache(digest, packages)
    except (
        PackagingError,
        requests.RequestException,
        urllib3.exceptions.HTTPError,
        tarfile.TarError,
        zlib.error,
        OSError,
        EOFError,
        KeyError,
        ValueError,
        StopIteration,
    ) as error:
        raise PackagingError(
            f"`exclude_lambda_packages` could not read AWS's public image for {runtime} on {architecture}: {error!r}. "
            "Try again, or turn the setting off."
        ) from error
    return {name: globs for name, globs in sorted(packages.items()) if name not in KEPT_PACKAGES}


def cache_file(digest: str) -> Path:
    return Path.home() / ".cache" / "zappa" / "lambda-packages" / f"{digest.replace(':', '-')}.json"


def read_cache(digest: str) -> Optional[dict[str, list[str]]]:
    try:
        return json.loads(cache_file(digest).read_text())
    except (OSError, RuntimeError, ValueError):
        return None


def write_cache(digest: str, packages: dict[str, list[str]]) -> None:
    """Remember the packages. Without a writable home folder they are read again next time."""
    try:
        path = cache_file(digest)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(f".{os.getpid()}")
        partial.write_text(json.dumps(packages))
        partial.replace(path)
    except (OSError, RuntimeError):
        logger.debug("Could not save the list of Lambda packages", exc_info=True)


class DependencyLayer:
    """A Lambda layer holding the project's locked runtime dependencies."""

    def __init__(
        self,
        name: str,
        project: Path,
        runtime: str,
        architecture: str,
        exclude: Iterable[str] = (),
        bytecode=True,
    ):
        if not uv_project(project):
            raise PackagingError("`dependency_layer` needs uv and a uv.lock file in the project folder.")
        self.project = project
        self.runtime = runtime
        self.architecture = architecture
        self.exclude = {normalize_name(package) for package in exclude}
        self.bytecode = bytecode
        self.prefix = name
        self.name = "{}-{}".format(name, {"arm64": "Arm64", "x86_64": "X86"}[architecture])
        self.digest = self.fingerprint()
        # Unzipped size, known once the layer is published.
        self.size = 0

    def fingerprint(self) -> str:
        requirements = run_uv(
            [
                "export",
                "--frozen",
                "--quiet",
                "--no-default-groups",
                "--no-emit-project",
                "--no-header",
                "--no-annotate",
            ],
            self.project,
        )
        inputs = [
            LAYER_FORMAT,
            self.runtime,
            self.architecture,
            sorted(self.exclude),
            self.bytecode,
        ]
        return hashlib.sha256(json.dumps(inputs).encode() + b"\0" + requirements).hexdigest()

    def build(self, archive: Path) -> int:
        """Write the layer to `archive` and return its unzipped size."""
        with tempfile.TemporaryDirectory(prefix="zappa-layer") as work:
            arguments = ["--no-default-groups"]
            site = sync_for_lambda(
                self.project,
                Path(work) / "venv",
                self.runtime,
                self.architecture,
                arguments,
            )
            for path in site.glob("_virtualenv*"):
                path.unlink()
            if not (site / "zappa").is_dir():
                raise PackagingError("Zappa must be a runtime dependency of the project, because its handler runs on Lambda.")
            for dist in distributions(site):
                if dist.name in self.exclude:
                    dist.remove()
            check_binaries(site, self.architecture)
            limit = MAX_UNZIPPED_SIZE - LAYER_HEADROOM
            if self.bytecode:
                add_bytecode(site, self.runtime, "/opt/python", limit)
            else:
                remove_bytecode(site)
            size = folder_size(site)
            if size > limit:
                raise PackagingError(f"The dependencies take {size / 1e6:.0f} MB. Lambda allows 262 MB with the application.")
            with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as output:
                for path in sorted(site.rglob("*")):
                    if path.is_file():
                        entry = zipfile.ZipInfo(str(Path("python") / path.relative_to(site)))
                        entry.create_system = 3
                        entry.external_attr = 0o755 << 16
                        output.writestr(entry, path.read_bytes(), zipfile.ZIP_DEFLATED)
            return size

    def versions(self, client) -> list[dict]:
        pages = client.get_paginator("list_layer_versions").paginate(LayerName=self.name)
        return [version for page in pages for version in page["LayerVersions"]]

    def publish(self, client, s3, bucket: str) -> str:
        """Return the layer version for the locked dependencies, building it only when they changed."""
        for version in self.versions(client):
            # Lambda reports only the zipped size, so the description also holds the unzipped one.
            digest, _, size = version.get("Description", "").partition(" ")
            if digest == self.digest and size.isdigit():
                self.size = int(size)
                logger.info("Reusing dependency layer %s", version["LayerVersionArn"])
                return version["LayerVersionArn"]
        key = f"{self.prefix}/layers/{self.digest}.zip"
        try:
            self.size = int(s3.head_object(Bucket=bucket, Key=key)["Metadata"]["unzipped-size"])
        except botocore.exceptions.ClientError as error:
            # S3 answers 403 for a missing object when the caller may not list the bucket.
            if error.response["Error"]["Code"] not in (
                "403",
                "404",
                "NoSuchKey",
                "NotFound",
            ):
                raise
            with tempfile.TemporaryDirectory(prefix="zappa-layer") as work:
                archive = Path(work) / "layer.zip"
                self.size = self.build(archive)
                s3.upload_file(str(archive), bucket, key, ExtraArgs={"Metadata": {"unzipped-size": str(self.size)}})
        published = client.publish_layer_version(
            LayerName=self.name,
            Description=f"{self.digest} {self.size}",
            Content={"S3Bucket": bucket, "S3Key": key},
            CompatibleRuntimes=[self.runtime],
            CompatibleArchitectures=[self.architecture],
        )
        return published["LayerVersionArn"]

    def prune(self, client, arn: str) -> None:
        """Delete older versions. Functions that still use one keep it."""
        current = int(arn.rsplit(":", 1)[1])
        for version in self.versions(client):
            if version["Version"] < current:
                try:
                    client.delete_layer_version(LayerName=self.name, VersionNumber=version["Version"])
                except botocore.exceptions.ClientError as error:
                    logger.warning("Could not delete %s: %s", version["LayerVersionArn"], error)


@contextmanager
def attached_layers(client, function: str, layers: list[str]) -> Iterator[None]:
    """
    Attach layers before the code that needs them is uploaded in the `with` block.
    If that fails, put the previous layers back so the old code keeps its dependencies.
    """
    waiter = client.get_waiter("function_updated_v2")
    waiter.wait(FunctionName=function)
    before = client.get_function_configuration(FunctionName=function)
    previous = [layer["Arn"] for layer in before.get("Layers", [])]
    if previous == layers:
        yield
        return
    try:
        try:
            client.update_function_configuration(FunctionName=function, Layers=layers)
        except botocore.exceptions.ClientError as error:
            if "exceeds the maximum allowed size" not in str(error):
                raise
            raise PackagingError(
                "The new layer does not fit next to the code that is running now, so nothing was changed. "
                'Deploy once with "include_bytecode" set to false to make the layer smaller, then turn it on again.'
            ) from error
        waiter.wait(FunctionName=function)
        yield
    except BaseException:
        restore_layers(client, function, previous, before["CodeSha256"])
        raise


def restore_layers(client, function: str, layers: list[str], code: str) -> None:
    """Attach `layers` again, unless the function already runs other code than `code`."""
    try:
        waiter = client.get_waiter("function_updated_v2")
        try:
            waiter.wait(FunctionName=function)
        except botocore.exceptions.WaiterError:
            pass  # The last update failed. Its result is read below.
        config = client.get_function_configuration(FunctionName=function)
        if config["CodeSha256"] != code or [layer["Arn"] for layer in config.get("Layers", [])] == layers:
            return
        client.update_function_configuration(FunctionName=function, Layers=layers)
        waiter.wait(FunctionName=function)
        logger.warning("The update failed, so the previous layers of %s were attached again.", function)
    except Exception as error:
        # Keep the error that stopped the update as the one that is reported.
        logger.error("Could not attach the previous layers of %s again (%s): %s", function, ", ".join(layers), error)
