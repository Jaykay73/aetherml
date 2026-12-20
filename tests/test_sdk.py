from dataclasses import replace
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from aether import Asset, Example, Input, Output, Pipeline, PipelineError, SklearnModel, Step, read_manifest


ROOT = Path(__file__).resolve().parent


def total(left, right):
    return left + right


def result(total):
    return {"label": str(total), "score": float(total)}


def read_asset(path):
    return path.read_text(encoding="utf-8")


def raise_for_token(token):
    raise ValueError(token)


def sizes(image):
    return list(image.size)


def row(left, right):
    return [[left, right]]


def class_id(raw_prediction):
    return int(raw_prediction[0])


def calculator(**options):
    return Pipeline(
        total, Step(result, outputs=("label", "score")), root=ROOT,
        inputs=[Input("left", "integer", minimum=0), Input("right", "integer", default=2)],
        outputs=[Output("label", "label"), Output("score", "score")],
        examples=[Example("default value", {"left": 5}, {"label": "7", "score": 7.0})],
        **options,
    )


class SDKTests(unittest.TestCase):
    def test_input_shorthands_preserve_manifest_and_defaults(self):
        declarations = (
            (Input("notes", str, default=""), Input("notes", "text", default="")),
            (Input("subscribed", bool, default=False), Input("subscribed", "toggle", default=False)),
            (Input("country", choices=["France", "Spain"], default="Spain"),
             Input("country", "choice", choices=["France", "Spain"], default="Spain")),
        )
        for shorthand, explicit in declarations:
            with self.subTest(field=shorthand.name):
                self.assertEqual(shorthand.manifest(), explicit.manifest())
                self.assertEqual(shorthand.prepare(shorthand.default), explicit.default)

    def test_input_shorthands_preserve_validation(self):
        with self.assertRaisesRegex(PipelineError, "needs a type or at least one choice"):
            Input("country", choices=[])
        with self.assertRaisesRegex(PipelineError, "duplicate choices"):
            Input("country", choices=["France", "France"])
        with self.assertRaisesRegex(PipelineError, "valid choice"):
            Input("country", choices=["France", "Spain"], default="Italy")
        with self.assertRaisesRegex(PipelineError, "valid toggle"):
            Input("subscribed", bool, default=1)

    def test_output_label_factory_preserves_instance_heading(self):
        output = Output.label("prediction", label="Recommended genre")
        self.assertEqual(output, Output("prediction", "label", "Recommended genre"))
        self.assertEqual(output.label, "Recommended genre")
        self.assertEqual(Output(**output.manifest()), output)
        self.assertEqual(replace(output, label="Prediction").label, "Prediction")
        self.assertIsNone(Output.label("prediction").label)
        self.assertIsNone(Output("prediction").label)

    def test_named_inputs_defaults_and_outputs(self):
        pipeline = calculator()
        self.assertEqual(pipeline.run({"left": 5})["outputs"], {"label": "7", "score": 7.0})
        self.assertTrue(pipeline.check()[0]["passed"])
        with self.assertRaisesRegex(PipelineError, "valid integer"):
            pipeline.run({"left": True})
        with self.assertRaisesRegex(PipelineError, "Missing required input 'left'"):
            pipeline.run({})

    def test_unknown_binding_names_the_step(self):
        with self.assertRaisesRegex(PipelineError, "Step 'total'.*'prior_output'"):
            Pipeline(
                Step(total, inputs={"left": "left", "right": "prior_output"}),
                inputs=[Input("left", "integer")], outputs=[Output("total")],
            )

    def test_failed_python_step_does_not_log_raw_input(self):
        pipeline = Pipeline(
            raise_for_token, inputs=[Input("token", "text")], outputs=[Output("raise_for_token")],
        )
        with self.assertRaises(PipelineError) as caught:
            pipeline.run({"token": "private test value"})
        self.assertNotIn("private test value", str(caught.exception))
        self.assertEqual(caught.exception.events[-1]["step"], "raise_for_token")

    def test_bundle_rejects_tampered_bytes(self):
        with TemporaryDirectory() as folder:
            package = calculator().package(Path(folder) / "valid.aether", target=None)
            manifest = read_manifest(package)
            self.assertEqual(manifest["execution"], "trusted-python")
            self.assertEqual(manifest["examples"][0]["inputs"]["right"], 2)
            tampered = Path(folder) / "tampered.aether"
            with ZipFile(package) as original, ZipFile(tampered, "w") as modified:
                for name in original.namelist():
                    content = original.read(name)
                    if name.startswith("source/"):
                        content = b"x" + content[1:]
                    modified.writestr(name, content)
            with self.assertRaisesRegex(PipelineError, "Checksum mismatch"):
                read_manifest(tampered)

    def test_dependency_errors_preserve_an_existing_output(self):
        with TemporaryDirectory() as folder:
            destination = Path(folder) / "model.aether"
            destination.write_bytes(b"existing file")
            with self.assertRaisesRegex(PipelineError, "dependency.adapter_unsupported"):
                calculator(requirements=["numpy==1.0"], runtime="onnx").package(destination)
            self.assertEqual(destination.read_bytes(), b"existing file")

    def test_missing_asset_fails_packaging(self):
        pipeline = Pipeline(
            Step(read_asset, inputs={"path": Asset("missing.txt")}),
            root=ROOT, inputs=[Input("request", "text")], outputs=[Output("read_asset", "text")],
        )
        with TemporaryDirectory() as folder:
            with self.assertRaisesRegex(PipelineError, "Asset 'missing.txt'"):
                pipeline.package(Path(folder) / "model.aether")

    @unittest.skipUnless(find_spec("sklearn"), "scikit-learn is needed")
    def test_packages_a_fitted_sklearn_pipeline(self):
        import joblib
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        fitted = make_pipeline(StandardScaler(), LogisticRegression()).fit(
            [[0, 0], [0, 1], [3, 3], [4, 3]], [0, 0, 1, 1],
        )
        pipeline = Pipeline(
            row, SklearnModel(fitted, "row", "raw_prediction"), class_id, root=ROOT,
            inputs=[Input("left", "integer"), Input("right", "integer")],
            outputs=[Output("class_id")],
        )
        values = {"left": 3, "right": 3}
        self.assertEqual(pipeline.run(values)["outputs"], {"class_id": 1})
        with TemporaryDirectory() as folder:
            bundle = pipeline.package(Path(folder) / "pipeline.aether", target=None)
            manifest = read_manifest(bundle)
            model_name = manifest["steps"][1]["model"]
            with ZipFile(bundle) as archive:
                saved = joblib.load(BytesIO(archive.read(model_name)))
            self.assertEqual(int(saved.predict([[3, 3]])[0]), 1)

    @unittest.skipUnless(find_spec("PIL"), "Pillow is needed for image checks")
    def test_image_orientation_is_explicit(self):
        from PIL import Image

        with TemporaryDirectory() as folder:
            sample = Path(folder) / "sample.jpg"
            image = Image.new("RGB", (12, 20))
            exif = image.getexif()
            exif[274] = 6
            image.save(sample, exif=exif)
            for orientation, expected in (("preserve", [12, 20]), ("exif", [20, 12])):
                pipeline = Pipeline(
                    sizes, inputs=[Input("image", "image", orientation=orientation)],
                    outputs=[Output("sizes")],
                )
                self.assertEqual(pipeline.run({"image": sample})["outputs"]["sizes"], expected)

    def test_bundle_rejects_forged_zip_sizes_and_symlinks(self):
        import hashlib
        import json
        import stat
        import struct
        from zipfile import ZIP_DEFLATED, ZipInfo
        from aether.android_profile import MANIFEST_LIMIT
        from aether.bundle import _verify

        def forge_uncompressed_size(zip_bytes: bytes, target_name: str, real_size: int, fake_size: int) -> bytes:
            data = bytearray(zip_bytes)
            real_le = struct.pack("<I", real_size)
            fake_le = struct.pack("<I", fake_size)
            name_bytes = target_name.encode("utf-8")
            # Patch LFH (sig PK\x03\x04, uncompressed size at +22) and CDH (sig PK\x01\x02, uncompressed size at +24)
            pos = 0
            while True:
                idx = data.find(b"PK\x03\x04", pos)
                if idx == -1:
                    break
                nlen = struct.unpack_from("<H", data, idx + 26)[0]
                if data[idx + 30:idx + 30 + nlen] == name_bytes and data[idx + 22:idx + 26] == real_le:
                    data[idx + 22:idx + 26] = fake_le
                pos = idx + 4
            pos = 0
            while True:
                idx = data.find(b"PK\x01\x02", pos)
                if idx == -1:
                    break
                nlen = struct.unpack_from("<H", data, idx + 28)[0]
                if data[idx + 46:idx + 46 + nlen] == name_bytes and data[idx + 24:idx + 28] == real_le:
                    data[idx + 24:idx + 28] = fake_le
                pos = idx + 4
            return bytes(data)

        # 1. Oversized manifest (real or forged header) is rejected by read_manifest / _verify
        huge_manifest = b'{"pad":"' + (b"a" * (MANIFEST_LIMIT + 64)) + b'"}'
        buf1 = BytesIO()
        with ZipFile(buf1, "w", compression=ZIP_DEFLATED) as zf:
            zf.writestr("manifest.json", huge_manifest)
        with ZipFile(BytesIO(buf1.getvalue()), "r") as zf:
            with self.assertRaisesRegex(PipelineError, "manifest exceeds"):
                _verify(zf, verify_project=False)
        forged_smaller = forge_uncompressed_size(buf1.getvalue(), "manifest.json", len(huge_manifest), 16)
        with self.assertRaises(PipelineError):
            read_manifest(BytesIO(forged_smaller))

        # 2. Asset whose ZIP header & manifest bytes are forged larger than actual decompressed stream
        small_asset = b"0" * 16
        manifest_obj = {
            "files": [{"path": "assets/blob.bin", "bytes": 512, "sha256": hashlib.sha256(small_asset).hexdigest()}]
        }
        buf2 = BytesIO()
        with ZipFile(buf2, "w", compression=ZIP_DEFLATED) as zf:
            zf.writestr("manifest.json", json.dumps(manifest_obj).encode("utf-8"))
            zf.writestr("assets/blob.bin", small_asset)
        forged_larger = forge_uncompressed_size(buf2.getvalue(), "assets/blob.bin", len(small_asset), 512)
        with ZipFile(BytesIO(forged_larger), "r") as zf:
            with self.assertRaisesRegex(PipelineError, "wrong size"):
                _verify(zf, verify_project=False, max_bytes=4096)

        # 3. Symlink entry rejected
        buf3 = BytesIO()
        with ZipFile(buf3, "w", compression=ZIP_DEFLATED) as zf:
            zf.writestr("manifest.json", b'{"files": []}')
            link = ZipInfo("assets/link.txt")
            link.external_attr = (stat.S_IFLNK | 0o777) << 16
            zf.writestr(link, "/etc/passwd")
        with ZipFile(BytesIO(buf3.getvalue()), "r") as zf:
            with self.assertRaisesRegex(PipelineError, "symbolic links"):
                _verify(zf, verify_project=False)

        # 4. Excessive entry count rejected
        buf4 = BytesIO()
        with ZipFile(buf4, "w", compression=ZIP_DEFLATED) as zf:
            zf.writestr("manifest.json", b'{"files": []}')
            for idx in range(1025):
                zf.writestr(f"assets/f{idx}.txt", b"x")
        with ZipFile(BytesIO(buf4.getvalue()), "r") as zf:
            with self.assertRaisesRegex(PipelineError, "maximum allowed entry count"):
                _verify(zf, verify_project=False)

    def test_signing_identity_validation_and_posix_permissions(self):
        import os
        import stat
        from unittest.mock import patch
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric import ec, rsa
        from aether.apk_export import load_or_create_signing_identity
        from aether.schema import SpecError

        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            with patch("pathlib.Path.home", return_value=work):
                priv, cert_der, spki_der = load_or_create_signing_identity()
                key_file = work / ".aetherml" / "standalone-signing-key.pem"
                cert_file = work / ".aetherml" / "standalone-signing-cert.pem"
                self.assertTrue(key_file.is_file())
                self.assertTrue(cert_file.is_file())
                if os.name == "posix":
                    self.assertEqual(stat.S_IMODE((work / ".aetherml").stat().st_mode), 0o700)
                    self.assertEqual(stat.S_IMODE(key_file.stat().st_mode), 0o600)

                # Reloading valid cached pair succeeds
                priv2, cert_der2, spki_der2 = load_or_create_signing_identity(key_file, cert_file)
                self.assertEqual(cert_der, cert_der2)
                self.assertEqual(spki_der, spki_der2)

                # Encrypted key raises SpecError instead of raw TypeError
                enc_key = work / "enc.pem"
                enc_key.write_bytes(
                    priv.private_bytes(
                        serialization.Encoding.PEM,
                        serialization.PrivateFormat.PKCS8,
                        serialization.BestAvailableEncryption(b"secret"),
                    )
                )
                with self.assertRaisesRegex(SpecError, "password-encrypted"):
                    load_or_create_signing_identity(enc_key, cert_file)

                # Non-EC-P256 (RSA) key rejected
                rsa_key = work / "rsa.pem"
                rsa_priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
                rsa_key.write_bytes(
                    rsa_priv.private_bytes(
                        serialization.Encoding.PEM,
                        serialization.PrivateFormat.PKCS8,
                        serialization.NoEncryption(),
                    )
                )
                with self.assertRaisesRegex(SpecError, "EC P-256"):
                    load_or_create_signing_identity(rsa_key, cert_file)

                # Mismatched EC P-256 key/cert rejected
                other_key = work / "other.pem"
                other_priv = ec.generate_private_key(ec.SECP256R1())
                other_key.write_bytes(
                    other_priv.private_bytes(
                        serialization.Encoding.PEM,
                        serialization.PrivateFormat.PKCS8,
                        serialization.NoEncryption(),
                    )
                )
                with self.assertRaisesRegex(SpecError, "does not match"):
                    load_or_create_signing_identity(other_key, cert_file)

                # Corrupt PEM certificate rejected with SpecError
                bad_cert = work / "bad.pem"
                bad_cert.write_text("not a pem cert", encoding="utf-8")
                with self.assertRaisesRegex(SpecError, "Could not load signing certificate"):
                    load_or_create_signing_identity(key_file, bad_cert)

    def test_aligned_zip_writer_closes_handle_on_exception(self):
        from aether.apk_export import _AlignedZipWriter

        with self.assertRaisesRegex(RuntimeError, "simulated export failure"):
            with TemporaryDirectory() as tmp:
                out_zip = Path(tmp) / "unsigned.apk"
                with _AlignedZipWriter(out_zip) as writer:
                    writer.add_deflated_bytes("hello.txt", b"hello")
                    raise RuntimeError("simulated export failure")
        self.assertTrue(writer._fp.closed)

    def test_resolve_arsc_icon_overrides_handles_shortened_paths(self):
        import struct
        from aether.apk_export import _resolve_arsc_icon_overrides

        def make_string_pool(items: list[str]) -> bytes:
            enc = bytearray()
            offsets = []
            for s in items:
                offsets.append(len(enc))
                raw = s.encode("utf-8")
                enc.extend([len(s), len(raw)])
                enc.extend(raw)
                enc.append(0)
            while len(enc) % 4:
                enc.append(0)
            hdr_size = 28
            sstart = hdr_size + len(items) * 4
            chunk_size = sstart + len(enc)
            out = bytearray(
                struct.pack(
                    "<HHIIIIII",
                    0x0001, hdr_size, chunk_size,
                    len(items), 0, 1 << 8, sstart, 0,
                )
            )
            for off in offsets:
                out.extend(struct.pack("<I", off))
            out.extend(enc)
            return bytes(out)

        global_pool = make_string_pool(["res/8c.png", "res/FS.png", "res/a1.xml"])
        type_pool = make_string_pool(["drawable", "mipmap"])
        key_pool = make_string_pool(["ic_launcher_foreground", "ic_launcher"])

        # Build two RES_TABLE_TYPE_TYPE chunks: drawable (nodpi=65535 -> res/8c.png) and mipmap (xxhdpi=480 -> res/FS.png)
        def make_type_chunk(tid: int, density: int, key_idx: int, str_idx: int) -> bytes:
            config = bytearray(48)
            struct.pack_into("<I", config, 0, 48)
            struct.pack_into("<H", config, 14, density)
            thdr = 20 + len(config)
            estart = thdr + 4
            entry = struct.pack("<HHI", 8, 0, key_idx) + struct.pack("<HBBI", 8, 0, 0x03, str_idx)
            csize = estart + len(entry)
            return (
                struct.pack("<HHIBBHII", 0x0201, thdr, csize, tid, 0, 0, 1, estart)
                + bytes(config)
                + struct.pack("<I", 0)
                + entry
            )

        pkg_hdr = bytearray(288)
        t1 = make_type_chunk(1, 65535, 0, 0)
        t2 = make_type_chunk(2, 480, 1, 1)
        t3_xml = make_type_chunk(2, 65534, 1, 2)
        type_off = 288
        key_off = type_off + len(type_pool)
        pkg_body = type_pool + key_pool + t1 + t2 + t3_xml
        pkg_size = 288 + len(pkg_body)
        struct.pack_into("<HHI", pkg_hdr, 0, 0x0200, 288, pkg_size)
        struct.pack_into("<I", pkg_hdr, 8, 0x7F)
        struct.pack_into("<III", pkg_hdr, 268, type_off, len(type_pool), key_off)
        pkg = bytes(pkg_hdr) + pkg_body

        arsc = struct.pack("<HHII", 0x0002, 12, 12 + len(global_pool) + len(pkg), 1) + global_pool + pkg
        overrides = {
            "res/drawable-nodpi-v4/ic_launcher_foreground.png": b"FG_PNG",
            "res/mipmap-xxhdpi-v4/ic_launcher.png": b"XXHDPI_PNG",
        }
        resolved = _resolve_arsc_icon_overrides(overrides, arsc)
        self.assertEqual(resolved.get("res/8c.png"), b"FG_PNG")
        self.assertEqual(resolved.get("res/FS.png"), b"XXHDPI_PNG")
        self.assertNotIn("res/a1.xml", resolved)


if __name__ == "__main__":
    unittest.main()
