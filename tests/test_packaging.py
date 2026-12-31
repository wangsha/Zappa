import io
import os
import struct
import sys
import tarfile
import tempfile
import unittest
import warnings
import zipfile
from pathlib import Path

import mock
from botocore.exceptions import ClientError

from zappa import packaging
from zappa.cli import ZappaCLI
from zappa.core import Zappa

RUNTIME = "python{}.{}".format(*sys.version_info[:2])
MACOS = b"\xcf\xfa\xed\xfe" + bytes(16)


def elf(machine):
    return b"\x7fELF\x02\x01" + bytes(12) + struct.pack("<H", machine)


ARM, X86 = elf(183), elf(62)


def install(site, name, version, tag, files):
    """Write an installed package the way an installer does."""
    info = site / f"{name}-{version}.dist-info"
    info.mkdir(parents=True)
    (info / "WHEEL").write_text(f"Wheel-Version: 1.0\nTag: {tag}\n")
    for path, content in files.items():
        (site / path).parent.mkdir(parents=True, exist_ok=True)
        (site / path).write_bytes(content)
    (info / "RECORD").write_text("".join(f"{path},,\n" for path in [*files, f"{info.name}/WHEEL", "../../bin/tool"]))


class PackagingTestCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.site = self.root / "site"
        self.site.mkdir()

    def lock(self, *names, extra=""):
        packages = "".join(f'[[package]]\nname = "{name}"\nversion = "1"\n' for name in names)
        (self.root / "uv.lock").write_text(extra + packages)

    def replace(
        self,
        new_version="1.0",
        new_tag="cp314-cp314-manylinux_2_17_aarch64.manylinux2014_aarch64",
        exclude=(),
    ):
        def sync(project, environment, runtime, architecture, arguments):
            self.arguments = arguments
            built = environment / "site"
            install(
                built,
                "Fast_Lib",
                new_version,
                new_tag,
                {"fast/new.so": ARM, "fast/__init__.py": b"new", "fast/x.gz": b""},
            )
            (built / "_virtualenv.py").write_text("")
            return built

        with mock.patch.object(packaging, "sync_for_lambda", sync):
            return packaging.replace_platform_packages(self.site, self.root, RUNTIME, "arm64", exclude)

    def test_only_packages_for_another_platform_are_replaced(self):
        install(
            self.site,
            "Fast_Lib",
            "1.0",
            "cp314-cp314-macosx_11_0_arm64",
            {"fast/old.so": MACOS, "fast/__init__.py": b"old"},
        )
        install(self.site, "pure", "1.0", "py3-none-any", {"pure.py": b""})
        self.lock("fast-lib", "pure")
        self.assertEqual(self.replace(exclude=["*.gz"]), ["fast-lib"])
        self.assertEqual(
            self.arguments,
            ["--no-install-package", "pure", "--all-groups", "--all-extras"],
        )
        self.assertFalse((self.site / "fast/old.so").exists())
        self.assertFalse((self.site / "fast/x.gz").exists())
        self.assertFalse((self.site / "_virtualenv.py").exists())
        self.assertEqual((self.site / "fast/__init__.py").read_bytes(), b"new")
        self.assertTrue((self.site / "pure.py").exists())
        packaging.check_binaries(self.site, "arm64")
        self.assertEqual(self.replace(), [], "nothing is left to replace")

    def test_conflicting_extras_are_not_combined(self):
        install(
            self.site,
            "fast_lib",
            "1.0",
            "cp314-cp314-macosx_11_0_arm64",
            {"fast/old.so": MACOS},
        )
        self.lock("fast-lib", extra='conflicts = [[{ package = "a", extra = "b" }]]\n')
        self.replace()
        self.assertEqual(self.arguments, [])

    def test_excluded_packages_are_not_installed_again(self):
        install(
            self.site,
            "fast_lib",
            "1.0",
            "cp314-cp314-macosx_11_0_arm64",
            {"fast/old.so": MACOS},
        )
        (self.site / "fast/old.so").unlink()
        self.assertEqual(self.replace(), [])

    def test_a_different_locked_version_stops_the_build(self):
        install(
            self.site,
            "fast_lib",
            "1.0",
            "cp314-cp314-macosx_11_0_arm64",
            {"fast/old.so": MACOS},
        )
        self.lock("fast-lib")
        with self.assertRaisesRegex(packaging.PackagingError, "uv sync"):
            self.replace(new_version="2.0")
        self.assertTrue((self.site / "fast/old.so").exists())

    def test_a_package_missing_from_the_lock_stops_the_build(self):
        install(
            self.site,
            "fast_lib",
            "1.0",
            "cp314-cp314-macosx_11_0_arm64",
            {"fast/old.so": MACOS},
        )
        self.lock("other")
        with self.assertRaisesRegex(packaging.PackagingError, "fast-lib"):
            self.replace()

    def test_wheel_platforms(self):
        for tag, arm, x86 in (
            ("py3-none-any", True, True),
            ("cp314-cp314-manylinux_2_28_aarch64", True, False),
            ("cp39-abi3-manylinux2014_x86_64", False, True),
            ("cp314-cp314-linux_aarch64", True, False),
            ("cp314-cp314-musllinux_1_2_aarch64", False, False),
            ("cp314-cp314-macosx_10_15_universal2", False, False),
        ):
            with self.subTest(tag), tempfile.TemporaryDirectory() as folder:
                install(Path(folder), "lib", "1.0", tag, {"lib.py": b""})
                (dist,) = packaging.distributions(Path(folder))
                self.assertEqual((dist.runs_on("arm64"), dist.runs_on("x86_64")), (arm, x86))

    def test_unusable_binaries_are_refused(self):
        for content, architecture, message in (
            (MACOS, "arm64", "macOS"),
            (X86, "arm64", "another processor"),
            (ARM, "x86_64", "another processor"),
            (b"MZ" + bytes(30), "arm64", "Windows"),
        ):
            with self.subTest(message):
                (self.site / "lib.so.1").write_bytes(content)
                with self.assertRaisesRegex(packaging.PackagingError, message):
                    packaging.check_binaries(self.site, architecture)
        (self.site / "lib.so.1").write_bytes(ARM)
        packaging.check_binaries(self.site, "arm64")

    def test_portable_packages_may_carry_several_binaries(self):
        install(
            self.site,
            "debugger",
            "1.0",
            "py2.py3-none-any",
            {"debugger/mac.dylib": MACOS, "debugger/x86.so": X86},
        )
        packaging.check_binaries(self.site, "arm64")

    def test_bytecode_is_unchecked_and_names_the_lambda_path(self):
        (self.site / "app.py").write_text("def f(): pass\n")
        (self.site / "template.py").write_text("{{ not python }} {%")
        self.assertTrue(packaging.add_bytecode(self.site, RUNTIME, "/var/task"))
        (compiled,) = (self.site / "__pycache__").iterdir()
        content = compiled.read_bytes()
        self.assertEqual(struct.unpack("<I", content[4:8])[0], 0b01)
        self.assertIn(b"/var/task/app.py", content)
        self.assertNotIn(str(self.site).encode(), content)

    def test_bytecode_is_left_out_when_it_cannot_be_used(self):
        (self.site / "app.py").write_text("x = 1\n")
        for runtime, size in (
            ("python3.1", packaging.MAX_UNZIPPED_SIZE),
            (RUNTIME, 10),
        ):
            with self.subTest(runtime), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                self.assertFalse(packaging.add_bytecode(self.site, runtime, "/var/task", size))
                self.assertEqual(len(caught), 1)
                self.assertFalse((self.site / "__pycache__").exists())

    def package(self, **options):
        project = self.root / "project"
        venv_site = self.root / "env/lib" / RUNTIME / "site-packages"
        for path in (
            project / "app/main.py",
            project / "app/migrations/one.py",
            venv_site / "dep/__init__.py",
        ):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("x = 1\n")
        cwd = os.getcwd()
        os.chdir(project)
        try:
            name = Zappa(runtime=RUNTIME, load_credentials=False).create_lambda_zip(
                venv=self.root / "env",
                use_precompiled_packages=False,
                exclude=["*.pyc"],
                **options,
            )
            with zipfile.ZipFile(name) as archive:
                names = archive.namelist()
        finally:
            os.chdir(cwd)
        self.assertEqual(len(names), len(set(names)))
        return names

    def test_packages_have_bytecode_even_when_pyc_files_are_excluded(self):
        names = self.package(include_bytecode=True)
        cache = f"__pycache__/{{}}.{sys.implementation.cache_tag}.pyc"
        self.assertIn("app/" + cache.format("main"), names)
        self.assertIn("dep/" + cache.format("__init__"), names)
        self.assertFalse([name for name in names if "__pycache__/__init__.py" in name and not name.endswith(".pyc")])

    def test_core_defaults_are_unchanged(self):
        self.assertFalse([name for name in self.package() if name.endswith(".pyc")])

    def test_dependencies_are_left_to_the_layer(self):
        names = self.package(include_site_packages=False)
        self.assertIn("app/main.py", names)
        self.assertFalse([name for name in names if name.startswith("dep/")])

    def test_the_layer_counts_towards_the_size_limit(self):
        room = packaging.MAX_UNZIPPED_SIZE - packaging.HANDLER_HEADROOM
        with mock.patch("zappa.core.add_bytecode") as add_bytecode:
            self.package(include_bytecode=True, include_site_packages=False)
            self.assertEqual(add_bytecode.call_args.args[-1], packaging.MAX_UNZIPPED_SIZE)
            self.package(include_bytecode=True, include_site_packages=False, layer_size=200_000_000)
            self.assertEqual(add_bytecode.call_args.args[-1], room - 200_000_000)
        with self.assertRaisesRegex(packaging.PackagingError, "dependency layer"):
            self.package(include_site_packages=False, layer_size=room)


class DependencyLayerTestCase(unittest.TestCase):
    def layer(self, requirements=b"dep==1", **options):
        with (
            mock.patch.object(packaging, "uv_project", return_value=True),
            mock.patch.object(packaging, "run_uv", return_value=requirements),
        ):
            return packaging.DependencyLayer("shop-live", Path("."), RUNTIME, "arm64", **options)

    def client(self, *versions):
        client = mock.MagicMock()
        client.get_paginator.return_value.paginate.return_value = [
            {"LayerVersions": [{"Version": n, "Description": text, "LayerVersionArn": f"arn:{n}"} for n, text in versions]}
        ]
        client.publish_layer_version.return_value = {"LayerVersionArn": "arn:new"}
        return client

    def test_fingerprint_changes_with_the_contents(self):
        digests = [
            self.layer().digest,
            self.layer(b"dep==2").digest,
            self.layer(exclude=["boto3"]).digest,
            self.layer(bytecode=False).digest,
        ]
        self.assertEqual(len(set(digests)), 4)
        self.assertEqual(digests[0], self.layer().digest)

    def test_unchanged_dependencies_reuse_the_version(self):
        layer, s3 = self.layer(), mock.MagicMock()
        client = self.client((3, f"{layer.digest} 1234"), (2, "old"))
        self.assertEqual(layer.publish(client, s3, "bucket"), "arn:3")
        self.assertEqual(layer.size, 1234)
        self.assertEqual(s3.mock_calls, [])
        client.publish_layer_version.assert_not_called()

    def test_new_dependencies_are_built_once(self):
        layer = self.layer()
        for code, builds in ((None, 0), ("404", 1), ("403", 1)):
            with self.subTest(code), mock.patch.object(layer, "build", return_value=1234) as build:
                s3 = mock.MagicMock()
                s3.head_object.return_value = {"Metadata": {"unzipped-size": "1234"}}
                if code:
                    s3.head_object.side_effect = ClientError({"Error": {"Code": code}}, "HeadObject")
                client = self.client()
                self.assertEqual(layer.publish(client, s3, "bucket"), "arn:new")
                self.assertEqual((build.call_count, s3.upload_file.call_count), (builds, builds))
                published = client.publish_layer_version.call_args.kwargs
                self.assertEqual(published["LayerName"], "shop-live-Arm64")
                self.assertEqual(published["Description"], f"{layer.digest} 1234")
                self.assertEqual(
                    published["Content"]["S3Key"],
                    f"shop-live/layers/{layer.digest}.zip",
                )

    def test_build(self):
        layer = self.layer(exclude=["Boto3"])

        def sync(project, environment, runtime, architecture, arguments):
            site = environment / "site"
            install(site, "zappa", "1.0", "py3-none-any", {"zappa/__init__.py": b"x = 1\n"})
            install(site, "boto3", "1.0", "py3-none-any", {"boto3/__init__.py": b"x = 1\n"})
            return site

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(packaging, "sync_for_lambda", sync):
            size = layer.build(Path(folder, "layer.zip"))
            with zipfile.ZipFile(Path(folder, "layer.zip")) as archive:
                names = archive.namelist()
                self.assertEqual(size, sum(entry.file_size for entry in archive.infolist()))
        self.assertIn("python/zappa/__init__.py", names)
        self.assertIn(
            f"python/zappa/__pycache__/__init__.{sys.implementation.cache_tag}.pyc",
            names,
        )
        self.assertFalse([name for name in names if "boto3" in name])

    def test_prune_keeps_the_current_version(self):
        client = self.client((5, "new"), (4, "old"), (3, "older"))
        client.delete_layer_version.side_effect = ClientError({"Error": {"Code": "AccessDenied"}}, "DeleteLayerVersion")
        self.layer().prune(client, "arn:5")
        self.assertEqual(
            [call.kwargs["VersionNumber"] for call in client.delete_layer_version.call_args_list],
            [4, 3],
        )

    def function(self, layers, refuse_layers=None):
        """A function that remembers its layers and code."""
        state = {"Layers": [{"Arn": arn} for arn in layers], "CodeSha256": "old"}
        client = mock.MagicMock()
        client.get_function_configuration.side_effect = lambda FunctionName: dict(state)

        def update(FunctionName, Layers):
            if refuse_layers:
                raise ClientError({"Error": {"Code": "InvalidParameterValueException", "Message": refuse_layers}}, "Update")
            state["Layers"] = [{"Arn": arn} for arn in Layers]

        client.update_function_configuration.side_effect = update
        return client, state

    def test_layers_are_attached_only_when_they_change(self):
        client, state = self.function(["a"])
        with packaging.attached_layers(client, "shop", ["a"]):
            pass
        client.update_function_configuration.assert_not_called()
        with packaging.attached_layers(client, "shop", ["a", "b"]):
            self.assertEqual(len(state["Layers"]), 2)
        client.update_function_configuration.assert_called_once_with(FunctionName="shop", Layers=["a", "b"])

    def test_previous_layers_return_only_when_the_old_code_still_runs(self):
        for code, expected in (("old", "layer:1"), ("new", "layer:2")):
            with self.subTest(code):
                client, state = self.function(["layer:1"])
                with self.assertRaisesRegex(RuntimeError, "stopped"):
                    with packaging.attached_layers(client, "shop", ["layer:2"]):
                        state["CodeSha256"] = code
                        raise RuntimeError("stopped")
                self.assertEqual(state["Layers"], [{"Arn": expected}])

    def test_a_failed_restore_keeps_the_first_error(self):
        client, _ = self.function(["layer:1"])
        with self.assertLogs(packaging.logger, "ERROR") as logs, self.assertRaisesRegex(RuntimeError, "stopped"):
            with packaging.attached_layers(client, "shop", ["layer:2"]):
                client.update_function_configuration.side_effect = RuntimeError("denied")
                raise RuntimeError("stopped")
        self.assertIn("layer:1", logs.output[0])

    def test_a_layer_that_does_not_fit_leaves_the_function_unchanged(self):
        client, state = self.function(
            ["layer:1"], "Function code combined with layers exceeds the maximum allowed size of 262144000 bytes."
        )
        uploaded = []
        with self.assertRaisesRegex(packaging.PackagingError, "include_bytecode"):
            with packaging.attached_layers(client, "shop", ["layer:2"]):
                uploaded.append(True)
        self.assertEqual((uploaded, state["Layers"]), ([], [{"Arn": "layer:1"}]))

    def test_cli_keeps_other_layers_and_replaces_its_own(self):
        cli = ZappaCLI()
        cli.zappa = mock.MagicMock()
        cli.dependency_layer = {"exclude": ["boto3"]}
        cli.layers = ["arn:layer:adapter:23", "arn:layer:shop-live-Arm64:1"]
        with mock.patch.object(cli, "get_dependency_layer") as layer:
            layer.return_value.publish.return_value = "arn:layer:shop-live-Arm64:2"
            layer.return_value.size = 1234
            cli.publish_dependency_layer()
        self.assertEqual(cli.layers, ["arn:layer:adapter:23", "arn:layer:shop-live-Arm64:2"])
        self.assertEqual(cli.dependency_layer_size, 1234)

    def test_regional_stages_share_a_layer(self):
        for stage, name in (
            ("stage", "shop-stage"),
            ("live", "shop-live"),
            ("live-eu", "shop-live"),
        ):
            cli = ZappaCLI()
            cli.api_stage, cli.project_name, cli.runtime, cli.architecture = (
                stage,
                "shop",
                RUNTIME,
                "arm64",
            )
            cli.dependency_layer = True
            cli.zappa_settings = {stage: {}}
            with mock.patch("zappa.cli.DependencyLayer") as layer:
                cli.get_dependency_layer()
            self.assertEqual(layer.call_args.kwargs["name"], name)


class LambdaPackagesTestCase(unittest.TestCase):
    """The list of packages comes from AWS's public image of the runtime."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.requested = []
        self.files = {
            "var/runtime/boto3-1.0.dist-info/RECORD": "boto3/__init__.py,,\nboto3-1.0.dist-info/RECORD,,\n../bin/x,,\n",
            "var/lang/lib/python3.13/site-packages/simplejson-3.0.dist-info/RECORD": "simplejson/__init__.py,,\n",
            "var/runtime/six-1.0.dist-info/RECORD": "six.py,,\n",
            "usr/lib/python3/site-packages/system-1.0.dist-info/RECORD": "system.py,,\n",
        }
        self.digest = "sha256:arm"
        for patch in (
            mock.patch.object(packaging.requests.Session, "get", side_effect=self.get),
            mock.patch.object(packaging.Path, "home", return_value=Path(folder.name)),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        packaging.lambda_packages.cache_clear()
        self.addCleanup(packaging.lambda_packages.cache_clear)

    def get(self, url, **kwargs):
        self.requested.append(url.rsplit("/", 1)[-1])
        response = mock.MagicMock()
        response.__enter__.return_value = response
        response.json.return_value = {
            "token": "t",
            "manifests": [
                {"digest": "sha256:x86", "platform": {"architecture": "amd64"}},
                {"digest": self.digest, "platform": {"architecture": "arm64"}},
            ],
            "layers": [{"digest": "sha256:layer"}],
        }
        response.raw = io.BytesIO()
        with tarfile.open(fileobj=response.raw, mode="w:gz") as layer:
            for name, text in self.files.items():
                member = tarfile.TarInfo(name)
                member.size = len(text)
                layer.addfile(member, io.BytesIO(text.encode()))
        response.raw.seek(0)
        return response

    def test_reads_the_runtime_and_keeps_shared_libraries(self):
        found = packaging.lambda_packages("python3.13", "arm64")
        expected = {"boto3": ["boto3", "boto3-*.dist-info"], "simplejson": ["simplejson", "simplejson-*.dist-info"]}
        self.assertEqual(found, expected)
        self.assertIn("3.13", self.requested)
        self.assertIn("sha256:arm", self.requested)

    def test_downloads_again_only_for_a_new_image(self):
        for digest, downloads in (("sha256:arm", 1), ("sha256:arm", 1), ("sha256:new", 2)):
            self.digest = digest
            packaging.lambda_packages.cache_clear()
            self.assertIn("boto3", packaging.lambda_packages("python3.13", "arm64"))
            self.assertEqual(self.requested.count("sha256:layer"), downloads)

    def test_stops_when_the_list_cannot_be_read(self):
        self.files = {}
        with self.assertRaisesRegex(packaging.PackagingError, "exclude_lambda_packages"):
            packaging.lambda_packages("python3.13", "arm64")
        with mock.patch.object(packaging.requests.Session, "get", side_effect=packaging.requests.ConnectionError("offline")):
            with self.assertRaisesRegex(packaging.PackagingError, "offline"):
                packaging.lambda_packages("python3.13", "arm64")


class ExcludeLambdaPackagesTestCase(unittest.TestCase):
    """`exclude_lambda_packages` leaves out what the Lambda runtime already has."""

    PACKAGES = {name: [name, f"{name}-*.dist-info"] for name in ("boto3", "botocore", "s3transfer")}
    GLOBS = [glob for globs in PACKAGES.values() for glob in globs]

    def setUp(self):
        patch = mock.patch("zappa.cli.lambda_packages", return_value=self.PACKAGES)
        self.lambda_packages = patch.start()
        self.addCleanup(patch.stop)

    def cli(self, **settings):
        cli = ZappaCLI()
        cli.api_stage = "live"
        cli.runtime, cli.architecture = RUNTIME, "arm64"
        cli.zappa_settings = {"live": settings}
        return cli

    def test_off_by_default(self):
        cli = self.cli(exclude_glob=["*.gz"])
        self.assertEqual(cli.get_exclude_glob(), ["*.gz"])
        self.assertEqual(cli.get_provided_packages(), {})
        self.lambda_packages.assert_not_called()

    def test_adds_to_exclude_glob_without_changing_the_setting(self):
        cli = self.cli(exclude_lambda_packages=True, exclude_glob=["*.gz"])
        for _ in range(2):
            self.assertEqual(cli.get_exclude_glob(), ["*.gz", *self.GLOBS])
        self.assertEqual(cli.stage_config["exclude_glob"], ["*.gz"])

    def test_inherited_from_another_stage(self):
        cli = self.cli(exclude_lambda_packages=True)
        cli.zappa_settings["live-eu"] = {"extends": "live"}
        cli.api_stage = "live-eu"
        self.assertEqual(cli.get_exclude_glob(), self.GLOBS)

    def test_left_out_of_the_dependency_layer(self):
        for enabled, expected in ((True, ["numpy", "boto3", "botocore", "s3transfer"]), (False, ["numpy"])):
            with self.subTest(enabled=enabled):
                cli = self.cli(exclude_lambda_packages=enabled)
                cli.project_name = "shop"
                cli.dependency_layer = {"exclude": ["numpy"]}
                with mock.patch("zappa.cli.DependencyLayer") as layer:
                    cli.get_dependency_layer()
                self.assertEqual(layer.call_args.kwargs["exclude"], expected)

    def test_package_keeps_everything_else(self):
        """Similar names and a project folder called boto3 must stay."""
        kept = {"boto3_stubs/__init__.py", "boto3_stubs-1.0.dist-info/METADATA", "jmespath/__init__.py"}
        dropped = {"boto3/__init__.py", "boto3-1.0.dist-info/METADATA", "botocore/data/s3.json", "s3transfer/__init__.py"}
        with tempfile.TemporaryDirectory() as folder:
            project, venv = Path(folder, "project"), Path(folder, "venv")
            site_packages = venv / "lib" / RUNTIME / "site-packages"
            for path in [project / "app" / "boto3" / "__init__.py", *(site_packages / name for name in kept | dropped)]:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("")
            previous = os.getcwd()
            os.chdir(project)
            try:
                archive = Zappa(runtime=RUNTIME).create_lambda_zip(
                    venv=venv,
                    use_precompiled_packages=False,
                    exclude_glob=self.cli(exclude_lambda_packages=True).get_exclude_glob(),
                    disable_progress=True,
                )
                with zipfile.ZipFile(archive) as package:
                    names = set(package.namelist())
            finally:
                os.chdir(previous)
        self.assertLessEqual(kept | {"app/boto3/__init__.py"}, names)
        self.assertEqual(dropped & names, set())
