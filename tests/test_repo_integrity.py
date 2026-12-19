"""Repository consistency checks catching version, CLI/docs, asset, and license drift."""

import ast
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import tomllib
import unittest
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]


class _AssetRefParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.refs = []

    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if name in ("href", "src") and value:
                self.refs.append(value.strip())


class RepoIntegrityTests(unittest.TestCase):
    def test_versions_stay_in_sync(self):
        pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        py_version = pyproject["project"]["version"]

        compat = json.loads((ROOT / "aether/android_compatibility.json").read_text(encoding="utf-8"))
        android_version = compat["app_version"]

        init_text = (ROOT / "aether/__init__.py").read_text(encoding="utf-8")
        match = re.search(r'__version__\s*=\s*"([^"]+)"', init_text)
        self.assertIsNotNone(match, "Missing fallback __version__ in aether/__init__.py")

        self.assertEqual(py_version, android_version)
        self.assertEqual(py_version, match.group(1))

    def test_all_cli_commands_documented_in_docs_html(self):
        tree = ast.parse((ROOT / "aether/cli.py").read_text(encoding="utf-8"))
        commands = []
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_parser"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                commands.append(node.args[0].value)

        self.assertGreaterEqual(len(commands), 12)
        docs_text = (ROOT / "site/docs.html").read_text(encoding="utf-8")
        for cmd in commands:
            self.assertIn(f"aether {cmd}", docs_text, f"Missing docs entry for 'aether {cmd}'")

    def test_site_local_asset_links_exist(self):
        site_dir = ROOT / "site"
        for page in ("index.html", "docs.html", "open.html", "404.html"):
            parser = _AssetRefParser()
            parser.feed((site_dir / page).read_text(encoding="utf-8"))
            for ref in parser.refs:
                if ref.startswith(("#", "http://", "https://", "mailto:", "javascript:", "data:")):
                    continue
                rel = urlsplit(ref).path
                if rel.startswith("/aetherml/"):
                    rel = rel[len("/aetherml/"):]
                if not rel:
                    continue
                target = (site_dir / rel).resolve()
                self.assertTrue(
                    target.is_file(),
                    f"{page} references missing local asset/link: {ref}",
                )

    def test_license_is_canonical_apache_2(self):
        license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("Apache License", license_text)
        self.assertIn("Version 2.0, January 2004", license_text)
        self.assertIn("APPENDIX: How to apply the Apache License to your work.", license_text)
