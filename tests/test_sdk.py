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


if __name__ == "__main__":
    unittest.main()
