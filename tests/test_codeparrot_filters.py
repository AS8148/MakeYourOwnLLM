"""Behaviour of the CodeParrot pretraining filter on hand-written Python files.

`keep_codeparrot_clean_python` (`scripts/data_audit/reviewed_pretrain.py`, named in the config)
keeps a whole file that has no merge conflict or HTML page, compiles on Python 3.10 and is not
generated code, a migration, a licence stub or a data dump.
"""

import sys
import unittest

import pytest

from nanochat.datapipe import doc_key
from scripts.data_audit import reviewed_pretrain as filters
from scripts.data_audit.pretrain_filters import (
    keep_codeparrot_without_html_or_conflict,
)
from scripts.data_audit.reviewed_pretrain import (
    CodeParrotStatus,
    codeparrot_bloat_reason,
    keep_codeparrot_clean_python,
)


def approximate_token_count(text):
    """Stand in for the course tokenizer: 4 ASCII characters per token, 1 token per other byte.

    Close enough to the real counts for these examples: ASCII prose and code merge into tokens of
    about 4 characters, while byte-level BPE rarely merges non-ASCII symbols such as "Ω".
    """
    ascii_chars = sum(char.isascii() for char in text)
    return ascii_chars // 4 + len(text.encode("utf-8")) - ascii_chars


def raise_error(error):
    """Return a stand-in for a compiler step that always raises `error`."""

    def fail(*args, **kwargs):
        raise error

    return fail


class CodeParrotProvenanceTests(unittest.TestCase):
    """Real merge conflicts and HTML pages are rejected; the same text quoted in Python is not."""

    def test_codeparrot_rejects_real_conflict_not_quoted_example(self):
        conflict = "<<<<<<< HEAD\nvalue = 1\n=======\nvalue = 2\n>>>>>>> topic\n"
        self.assertFalse(keep_codeparrot_without_html_or_conflict(conflict, {}))
        quoted = 'EXAMPLE = """\n' + conflict + '"""\n'
        self.assertTrue(keep_codeparrot_without_html_or_conflict(quoted, {}))
        self.assertFalse(keep_codeparrot_without_html_or_conflict(quoted + conflict, {}))
        quoted_opener = 'EXAMPLE = """\n<<<<<<< demonstration\n"""\n'
        embedded = conflict.replace("value = 1\n", quoted_opener)
        self.assertFalse(keep_codeparrot_without_html_or_conflict(embedded, {}))

    def test_codeparrot_accepts_operator_after_dedent_at_each_marker(self):
        conflict = "<<<<<<< HEAD\nvalue = 1\n=======\nvalue = 2\n>>>>>>> topic\n"
        block = "if choose:\n    value = 3\n"
        for marker in ("<<<<<<<", "=======", ">>>>>>>"):
            with self.subTest(marker=marker):
                document = conflict.replace(marker, block + marker)
                self.assertFalse(keep_codeparrot_without_html_or_conflict(document, {}))

    def test_codeparrot_conflict_gate_keeps_conservative_marker_scope(self):
        conflict = "<<<<<<< HEAD\nvalue = 1\n=======\nvalue = 2\n>>>>>>> topic\n"
        crlf = conflict.replace("=======\n", "======= \t\n").replace("\n", "\r\n").rstrip()
        indented = " " + conflict
        self.assertEqual(doc_key(conflict), doc_key(crlf))
        self.assertEqual(doc_key(conflict), doc_key(indented))
        self.assertFalse(keep_codeparrot_without_html_or_conflict(crlf, {}))
        self.assertTrue(keep_codeparrot_without_html_or_conflict(indented, {}))
        self.assertFalse(
            keep_codeparrot_without_html_or_conflict(
                conflict.replace("=======\n", "||||||| base\nvalue = 0\n=======\n"),
                {},
            )
        )
        for document in (
            "".join("# " + line for line in conflict.splitlines(keepends=True)),
            conflict.replace("=======\n", "======= not-a-separator\n"),
            conflict.replace("<<<<<<<", "<<<<<<<<"),
            conflict.replace("value = 2\n", "<<<<<<< nested\nvalue = 2\n"),
            'EXAMPLE = """\n' + conflict,
        ):
            with self.subTest(document=document):
                self.assertTrue(keep_codeparrot_without_html_or_conflict(document, {}))

    def test_codeparrot_rejects_html_document_not_python_string(self):
        html = "<!DOCTYPE html>\n<html><body><p>Example</p></body></html>\n"
        self.assertFalse(keep_codeparrot_without_html_or_conflict(html, {}))
        self.assertTrue(keep_codeparrot_without_html_or_conflict(f"PAGE = {html!r}\n", {}))


@unittest.skipUnless(sys.version_info[:2] == (3, 10), "the compile check runs on Python 3.10 only")
class CodeParrotCompileTests(unittest.TestCase):
    """A file is kept whole when it compiles; a file that only asks a Project Euler task is not."""

    def assert_status(self, source, status):
        record = {
            "content": source,
            "copies": 128,
            "repo_name": "euler-practice",
            "path": "euler/problem_24.py",
        }
        self.assertIs(filters.classify_codeparrot(source, record), status)
        self.assertIs(
            filters.keep_codeparrot_whole_python(source, record),
            status in (CodeParrotStatus.COMPILES, CodeParrotStatus.RESOURCE_ABSTENTION),
        )

    def test_whole_compilation_not_ast_only_fragment_or_execution(self):
        self.assert_status(
            'match value:\n    case 1: pass\nraise RuntimeError("do not run")',
            CodeParrotStatus.COMPILES,
        )
        for source in (
            "return 1\n",
            "def old():\n    print 42\n",
            "def ok():\n    return 7\n\nthis is not python !!!",
        ):
            with self.subTest(source=source):
                self.assert_status(source, CodeParrotStatus.INVALID_PYTHON)

    def test_native_artifacts_not_quoted_code(self):
        conflict = "<<<<<<< HEAD\nx = 1\n=======\nx = 2\n>>>>>>> other\n"
        for source in (conflict, "\x00x = 1", "<!doctype html><html>not Python</html>", "   \n"):
            self.assert_status(source, CodeParrotStatus.INELIGIBLE)
        self.assert_status('EXAMPLE = """\n' + conflict + '"""\n', CodeParrotStatus.COMPILES)

    def test_attributed_requests_and_linked_solvers_not_names_urls_or_numbers(self):
        python = "def count():\n    return sum(range(1, 18))\n"
        url = "https://projecteuler.net/problem=24"
        for header in (
            "# Project Euler\n# Problem 24\n",
            '"""Project Euler\nProblem 24\n"""\n',
            f"# {url}\n",
        ):
            self.assert_status(header + python, CodeParrotStatus.COMPILES)
        for header in (
            "# Project Euler Problem 24:\n# Find the sum of the digits of the 100th even number.\n",
            (
                f'"""{url}\n\nWe define a sequence of even integers.\n\n'
                'What is the sum of all its terms below 100?\n"""\n'
            ),
            (
                f"__problem_url__ = {url!r}\n"
                '__problem_description__ = "Find the sum of the digits of the 100th even number."\n'
            ),
        ):
            with self.subTest(header=header):
                self.assert_status(header + python, CodeParrotStatus.INELIGIBLE)
        # A short question alone does not meet the lexical request threshold.
        short = f'"""{url}\n\nWe use four numbers.\n\nWhich is largest?\n"""\n'
        self.assert_status(short + python, CodeParrotStatus.COMPILES)
        self.assert_status(
            short + python + "if __name__ == '__main__':\n    print(count())\n",
            CodeParrotStatus.INELIGIBLE,
        )

    def test_only_over_bounds_abstain_and_guards_still_apply(self):
        at_chars = "#" + "x" * 3_999_999
        at_lines = "#\r\n" * 149_999 + "pass"
        for edge, over in ((at_chars, at_chars + "x"), (at_lines, at_lines + "\r#")):
            self.assert_status(edge, CodeParrotStatus.COMPILES)
            self.assert_status(over, CodeParrotStatus.RESOURCE_ABSTENTION)
        self.assert_status(at_chars + "\x00", CodeParrotStatus.INELIGIBLE)
        euler = (
            "# Project Euler Problem 24:\n# Find the sum of the digits of the 100th even number.\n"
        )
        self.assert_status(euler + at_chars, CodeParrotStatus.INELIGIBLE)

    def test_compiler_resource_errors_keep_the_file_without_compile_credit(self):
        for error in (MemoryError, OverflowError, RecursionError):
            for target, name in ((filters.ast, "parse"), (filters, "compile")):
                with self.subTest(error=error, stage=name), pytest.MonkeyPatch.context() as mp:
                    mp.setattr(target, name, raise_error(error), raising=False)
                    self.assert_status("x = 2 + 3", CodeParrotStatus.RESOURCE_ABSTENTION)
        with pytest.MonkeyPatch.context() as mp, self.assertRaises(RuntimeError):
            mp.setattr(filters, "compile", raise_error(RuntimeError), raising=False)
            filters.keep_codeparrot_whole_python("x = 2 + 3", {})

    def test_codeparrot_bloat_catches_pybindgen_generated_bindings(self):
        pybindgen_doc = (
            "from pybindgen import Module, FileCodeSink, param, retval, cppclass, typehandlers\n"
            "import pybindgen.settings\n"
            "class ErrorHandler(pybindgen.settings.ErrorHandler):\n"
            "    def handle_error(self, wrapper, exception, traceback_):\n"
            "        return True\n"
            "def register_types(module):\n"
            "    return module\n"
        )
        self.assertEqual(filters.codeparrot_bloat_reason(pybindgen_doc), "autogen")
        normal_doc = "def add(a, b):\n    return a + b\n"
        self.assertIsNone(filters.codeparrot_bloat_reason(normal_doc))


class CodeParrotBloatTests(unittest.TestCase):
    """Generated code, migrations and data dumps are bloat; ordinary scripts are kept."""

    def setUp(self):
        # The junk and bloat rules count tokens; the stand-in avoids needing a trained tokenizer.
        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(filters, "count_bpe_tokens", approximate_token_count)
        self.addCleanup(monkeypatch.undo)

    def test_codeparrot_bloat_removes_generated_and_data_files_not_scripts(self):
        protobuf_stub = (
            "# Generated by the protocol buffer compiler.  DO NOT EDIT!\n"
            "# source: service.proto\n"
            "from google.protobuf import descriptor as _descriptor\n"
        )
        self.assertEqual(codeparrot_bloat_reason(protobuf_stub), "autogen")

        django_mig = (
            "from django.db import migrations, models\n"
            "class Migration(migrations.Migration):\n"
            "    dependencies = [('app', '0001_initial')]\n"
        )
        self.assertEqual(codeparrot_bloat_reason(django_mig), "django_migration")

        # Hand-written Apache header MUST NOT trigger autogen!
        handwritten = (
            "# -*- coding: utf-8 -*-\n"
            "# Copyright 2020 Authors. Licensed under the Apache License.\n"
            "def compute(x):\n    return x * 2\n"
        )
        self.assertIsNone(codeparrot_bloat_reason(handwritten))

        # Large pure data dump (>1000 BPE, no def/class/control flow) MUST be purged
        huge_table = (
            "DATA = [\n"
            + "".join(f"    ({i}, 'city_entry_{i}', {i * 1.25}),\n" for i in range(400))
            + "]\n"
        )
        self.assertEqual(codeparrot_bloat_reason(huge_table), "pure_data_dump")

        # Dense UTF-8/symbol pure data dump with len(chars) < 2000 but >1000 BPE MUST NOT escape!
        dense_utf8_dump = "D = '" + ("Ω" * 700) + "'\n"
        self.assertLess(len(dense_utf8_dump), 2000)
        self.assertEqual(codeparrot_bloat_reason(dense_utf8_dump), "pure_data_dump")

        # South schema migration MUST be purged!
        south_mig = (
            "from south.v2 import SchemaMigration\n"
            "class Migration(SchemaMigration):\n"
            "    def forwards(self, orm): pass\n"
        )
        self.assertEqual(codeparrot_bloat_reason(south_mig), "south_migration")

        # >8KB data-table file with 1 tiny helper def MUST be purged!
        data_with_tiny_def = (
            "SCHEMA_TABLE = {\n"
            + "".join(f"    'key_{i}': [{i}, 'val_{i}', {i * 2}],\n" for i in range(400))
            + "}\n\ndef get_entry(k):\n    return SCHEMA_TABLE.get(k)\n"
        )
        self.assertEqual(codeparrot_bloat_reason(data_with_tiny_def), "data_heavy_few_defs")

        # Doc-heavy __init__.py package docstring (like scipy.ndimage) MUST be preserved!
        doc_heavy_init = (
            '"""\n'
            + (
                "Multi-dimensional image processing documentation paragraph explaining convolution "
                "filters.\n" * 60
            )
            + '"""\nfrom .filters import *\n__all__ = ["filters"]\n'
        )
        self.assertIsNone(codeparrot_bloat_reason(doc_heavy_init))

        # Large procedural script WITH control flow (for/if) MUST be preserved!
        procedural = (
            "results = []\n"
            + "".join(f"v_{i} = {i} * 3\n" for i in range(400))
            + "for i in range(10):\n    if i % 2 == 0:\n        results.append(i)\n"
        )
        self.assertIsNone(codeparrot_bloat_reason(procedural))

    def test_codeparrot_generated_migration_stub_and_manifest_rules(self):
        # 1. autogen_v9: Sphinx conf.py, generator headers (gRPC, h2py, Magic Modules) and
        # OpenAPI/Swagger docstring markers.
        sphinx_conf = (
            "# -*- coding: utf-8 -*-\n"
            "# This file is execfile()d with the current directory set to its containing dir.\n"
            "html_theme = 'default'\n"
            "extensions = ['sphinx.ext.autodoc']\n"
        )
        self.assertEqual(codeparrot_bloat_reason(sphinx_conf), "autogen_v9")

        sphinx_quickstart = (
            "# demo documentation build configuration file, created by sphinx-quickstart on Mon "
            "Jan 1\n"
            "extensions = ['sphinx.ext.autodoc']\n"
        )
        self.assertEqual(codeparrot_bloat_reason(sphinx_quickstart), "autogen_v9")

        grpc_stub = (
            "# Generated by the gRPC Python protocol compiler plugin. DO NOT EDIT!\n"
            "import grpc\n"
            "class ServiceStub(object):\n    pass\n"
        )
        self.assertEqual(codeparrot_bloat_reason(grpc_stub), "autogen_v9")

        h2py_stub = "# Generated by h2py from /usr/include/errno.h\nEPERM = 1\nENOENT = 2\n"
        self.assertEqual(codeparrot_bloat_reason(h2py_stub), "autogen_v9")

        openapi_stub = (
            '"""\n'
            "Petstore API\n\n"
            "The version of the OpenAPI document: 1.0.0\n"
            "Generated by: https://openapi-generator.tech\n"
            '"""\n'
            "class Pet(object):\n    pass\n"
        )
        self.assertEqual(codeparrot_bloat_reason(openapi_stub), "autogen_v9")

        # 2. alembic_sqlalchemy_mig: Alembic & SQLAlchemy-migrate scripts
        alembic_mig = (
            '"""add users table"""\n'
            "from alembic import op\n"
            "import sqlalchemy as sa\n"
            "revision = 'a1b2c3d4'\n"
            "down_revision = '00000000'\n"
            "def upgrade():\n    op.create_table('users', sa.Column('id', sa.Integer))\n"
        )
        self.assertEqual(codeparrot_bloat_reason(alembic_mig), "alembic_sqlalchemy_mig")

        sa_mig = (
            "from sqlalchemy import Table, MetaData\n"
            "def upgrade(migrate_engine):\n"
            "    meta = MetaData(bind=migrate_engine)\n"
        )
        self.assertEqual(codeparrot_bloat_reason(sa_mig), "alembic_sqlalchemy_mig")

        # 3. Strict license_only_stub (evaluated BEFORE len(utf8) <= 1000 early return!)
        short_license_stub = (
            "# Copyright 2021 Example Corp.\n"
            "# Licensed under the Apache License, Version 2.0 (the 'License');\n"
            "# you may not use this file except in compliance with the License.\n"
            "# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0\n"
            "# Unless required by applicable law or agreed to in writing, software distributed "
            "under the License\n"
            "# is distributed on an 'AS IS' BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND.\n"
            "from .core import Engine\n"
            "__all__ = ['Engine']\n"
        )
        self.assertLess(len(short_license_stub.encode("utf-8")), 1000)
        self.assertEqual(codeparrot_bloat_reason(short_license_stub), "license_only_stub")

        # A short script with a licence header and an executable statement is kept.
        short_real_script = (
            "# Copyright 2021 Example Corp. Licensed under the Apache License, Version 2.0.\n"
            "# Permission is hereby granted, free of charge, to any person obtaining a copy of "
            "this software.\n"
            "# THE SOFTWARE IS PROVIDED 'AS IS', WITHOUT WARRANTY OF ANY KIND.\n"
            "import sys\n"
            "print(sum(int(a) for a in sys.argv[1:]))\n"
        )
        self.assertIsNone(codeparrot_bloat_reason(short_real_script))

        # File with a real def after a long license header MUST NOT be flagged!
        licensed_func = (
            "# Copyright 2021 Example Corp. Licensed under the MIT License.\n"
            "# Permission is hereby granted, free of charge, to any person obtaining a copy of "
            "this software\n"
            "# and associated documentation files to deal in the Software without restriction.\n"
            "def square(x):\n    return x * x\n"
        )
        self.assertIsNone(codeparrot_bloat_reason(licensed_func))

        # 4. openerp_manifest: a short file that is one dict with "name" and OpenERP manifest keys.
        openerp_manifest = (
            "{\n"
            "    'name': 'Accounting Extension',\n"
            "    'version': '1.0',\n"
            "    'depends': ['base', 'account'],\n"
            "    'installable': True,\n"
            "    'auto_install': False,\n"
            "}\n"
        )
        self.assertEqual(codeparrot_bloat_reason(openerp_manifest), "openerp_manifest")

        # Normal Python dict assignment (or dict without OpenERP keys) MUST NOT be flagged!
        normal_dict = "CONFIG = {'name': 'demo', 'host': 'localhost', 'port': 8080}\n"
        self.assertIsNone(codeparrot_bloat_reason(normal_dict))

        # 5. django_locale: DATE_FORMAT + DATETIME_FORMAT + SHORT_DATE_FORMAT
        django_loc = (
            "DATE_FORMAT = 'j F Y'\n"
            "TIME_FORMAT = 'H:i'\n"
            "DATETIME_FORMAT = 'j F Y H:i'\n"
            "SHORT_DATE_FORMAT = 'd/m/Y'\n"
        )
        self.assertEqual(codeparrot_bloat_reason(django_loc), "django_locale")


# -----------------------------------------------------------------------------
# The filter named in the config


def test_clean_python_filter_keeps_a_script_and_rejects_generated_or_invalid_code():
    script = "def add(a, b):\n    return a + b\n"
    generated = (
        "# Generated by the protocol buffer compiler.  DO NOT EDIT!\n"
        "# source: service.proto\n"
        "from google.protobuf import descriptor as _descriptor\n"
    )
    python2 = "def old():\n    print 42\n"
    assert keep_codeparrot_clean_python(script, {"content": script})
    assert not keep_codeparrot_clean_python(generated, {"content": generated})
    assert not keep_codeparrot_clean_python(python2, {"content": python2})
