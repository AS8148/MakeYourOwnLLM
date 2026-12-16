"""Tests of the FineMath junk and CodeParrot bloat rules, and of the SFT code sandboxes.

Every example is written by hand. The token counter is replaced by a stand-in, so the tests run
without a trained tokenizer.
"""

import unittest
from unittest.mock import patch

from scripts.data_audit import reviewed_pretrain
from scripts.data_audit.reviewed_pretrain import (
    codeparrot_bloat_reason,
    finemath_content_junk_reason,
    is_finemath_seo_or_oeis_junk,
)
from scripts.data_audit.reviewed_sft_clean import (
    analyze_python_synth_code,
    execute_tinygsm_solution,
    extract_python_unit_test_harness,
    sandbox_verify_python_snippet,
)


def approximate_token_count(text):
    """Stand in for the course tokenizer: 4 ASCII characters per token, 1 token per other byte.

    Close enough to the real counts for these examples: ASCII prose and code merge into tokens of
    about 4 characters, while byte-level BPE rarely merges non-ASCII symbols such as "Ω".
    """
    ascii_chars = sum(char.isascii() for char in text)
    return ascii_chars // 4 + len(text.encode("utf-8")) - ascii_chars


class TestReviewedPretrainClean(unittest.TestCase):
    def setUp(self):
        token_counter = patch.object(reviewed_pretrain, "count_bpe_tokens", approximate_token_count)
        token_counter.start()
        self.addCleanup(token_counter.stop)

    def test_finemath_oeis_seo_and_encoding_junk_keep_math_citations(self):
        oeis_page = (
            "This site is supported by donations to The OEIS Foundation.\n"
            "Please make a donation to keep the OEIS running.\n"
            "A000045 Fibonacci numbers: 0, 1, 1, 2, 3, 5, 8."
        )
        self.assertTrue(is_finemath_seo_or_oeis_junk(oeis_page))

        seo_page = (
            "# 73.85 kg to lbs - 73.85 kilograms to pounds\n"
            "How many pounds are in 73.85 kg? Use our conversion table for kilograms to pounds."
        )
        self.assertTrue(is_finemath_seo_or_oeis_junk(seo_page))

        # Real math StackExchange article that merely cites OEIS A008683 MUST NOT be flagged!
        stackexchange_math = (
            "# The Möbius Function\n"
            "The Möbius function μ(n) (OEIS A008683) is an important multiplicative function in "
            "number theory.\n"
            "Because μ(6) = (-1)^2 = 1, we evaluate the sum over divisors."
        )
        self.assertFalse(is_finemath_seo_or_oeis_junk(stackexchange_math))
        self.assertIsNone(finemath_content_junk_reason(stackexchange_math))
        # Real educational tutorials (Study.com & OpenStax Physics) MUST NOT be flagged as SEO spam!
        study_com_tutorial = (
            "# Converting 1 kg to g: How-to & Tutorial\n"
            "Instructor: Sam Taylor\n"
            "To convert 1 kg to grams, multiply by the conversion factor of 1000."
        )
        self.assertFalse(is_finemath_seo_or_oeis_junk(study_com_tutorial))

        openstax_physics = (
            "# 1.3 Unit Conversion - University Physics Volume 1 - OpenStax\n"
            "Learning Objectives: Convert 15 m to cm using the conversion factor."
        )
        self.assertFalse(is_finemath_seo_or_oeis_junk(openstax_physics))

        # Severe encoding damage, CJK spam and spaced-letter OCR are junk; a few broken math glyphs
        # (°, ∫), uppercase letter tables (A B C D E F) and long textbooks are not.
        trig_mojibake = (
            "cosec (90\ufffd + A) + x cos A cot (90\ufffd + A) = sin (90\ufffd + A). " * 2
            + "Solve for x. " * 25
        )
        self.assertIsNone(finemath_content_junk_reason(trig_mojibake))
        calc_30kb_glyphs = (
            "Integrate f(x) over [a, b] using the fundamental theorem of calculus. " * 400
        ) + ("\ufffd" * 45)
        self.assertIsNone(finemath_content_junk_reason(calc_30kb_glyphs))
        self.assertEqual(
            finemath_content_junk_reason("corrupt binary blob " + "\ufffd" * 25), "binary_corrupt"
        )
        self.assertEqual(
            finemath_content_junk_reason("Complex Geometry " + "数学代写考试辅导" * 30), "cjk_spam"
        )
        crypto_alphabet = (
            "In classical cryptography, map A B C D E F G H I J K L M N O P Q R S T U V W X Y Z to "
            "shifts. " * 30
        )
        self.assertIsNone(finemath_content_junk_reason(crypto_alphabet))
        lower_ocr = (
            "t h i s i s g a r b l e d o c r t e x t w i t h s p a c e d l e t t e r s " * 35
        )
        self.assertEqual(finemath_content_junk_reason(lower_ocr), "garbled_ocr")
        textbook_25k = (
            "# Chapter 13 Partial Derivatives\nThe partial derivative measures the rate of change. "
            * 1400
        )
        self.assertIsNone(finemath_content_junk_reason(textbook_25k))

        # Spam rules (applied to both FineMath tiers).
        self.assertEqual(
            finemath_content_junk_reason("You are watching: How many combinations? 3 * 2 = 6."),
            "spun_seo_scrape",
        )
        self.assertEqual(
            finemath_content_junk_reason(
                "What is 20% of 500? Use the calculator below to calculate percentages."
            ),
            "seo_calculator_spam",
        )
        self.assertEqual(
            finemath_content_junk_reason("Information about the 0123456789 number. | 8822.in"),
            "caller_id_or_number_farm",
        )
        self.assertEqual(
            finemath_content_junk_reason(
                "Search a number\n6125 = 5372\nBaseRepresentation bin1011111"
            ),
            "caller_id_or_number_farm",
        )
        self.assertEqual(
            finemath_content_junk_reason(
                "Teachers Pay Teachers is an online marketplace where teachers buy and sell."
            ),
            "tutor_or_marketplace_ad",
        )
        self.assertEqual(
            finemath_content_junk_reason(
                "This preview shows pages 1–3. Sign up to view the full content."
            ),
            "tutor_or_marketplace_ad",
        )
        self.assertEqual(
            finemath_content_junk_reason(
                "PHP Warning: Division by zero in /var/www/calc.php on line 42"
            ),
            "php_server_dump",
        )
        self.assertEqual(
            finemath_content_junk_reason("This item has been discontinued. SKU: TB-4021."),
            "ecommerce_product_listing",
        )
        self.assertEqual(
            finemath_content_junk_reason(
                "3 Team Parlay Calculator: Calculate your 3 Team Parlay Bets."
            ),
            "gambling_or_essay_mill",
        )
        self.assertEqual(
            finemath_content_junk_reason(
                "Order a custom essay or buy an essay from our writers today."
            ),
            "gambling_or_essay_mill",
        )
        # Real textbooks and worked answers on a tutoring site trigger no spam rule.
        real_number_theory = (
            "# Number Theory Lecture Notes\n"
            "Theorem: Every integer n > 1 has a unique prime factorization.\n"
            "A positive integer is called a deficient number if sigma(n) < 2n. Because 1 + 2 + 4 = "
            "7 < 8, 8 is deficient."
        )
        self.assertIsNone(finemath_content_junk_reason(real_number_theory))
        wyzant_worked_answer = (
            "# Factoring 6x^3 - 6 = ?\n"
            "### 3 Answers by Expert Tutors on Wyzant\n"
            "Factor out 6: 6(x^3 - 1) = 6(x - 1)(x^2 + x + 1)."
        )
        self.assertIsNone(finemath_content_junk_reason(wyzant_worked_answer))
        wyzant_tutor_profile_ad = (
            "Search 1,000 tutors WyzAnt Tutoring Tutor Tutor United States\n"
            "# Alex B. Hourly fee $50.00 Background check passed as of 1/2020."
        )
        self.assertEqual(
            finemath_content_junk_reason(wyzant_tutor_profile_ad), "tutor_or_marketplace_ad"
        )

    def test_finemath_junk_rules_catch_spam_and_keep_math_pages(self):
        # 1. metanumbers_farm
        self.assertEqual(
            finemath_content_junk_reason(
                "42019 is an odd five-digits composite number following 42018 and preceding 42020."
            ),
            "metanumbers_farm",
        )
        self.assertEqual(
            finemath_content_junk_reason("Source: metanumbers.com — properties of 42019."),
            "metanumbers_farm",
        )
        # 2. jiskha_similar_dump: only when the link list starts before 45% of the page; a long
        # answer followed by a few links is kept.
        jiskha_dump = (
            "Short question: what is 2+2?\n\n## Similar Questions\n"
            + ("1. Another unrelated math homework stub from Jiskha.\n" * 15)
            + "\nMore Similar Questions"
        )
        self.assertEqual(finemath_content_junk_reason(jiskha_dump), "jiskha_similar_dump")
        jiskha_long_body = (
            "# Detailed Calculus Solution\nBy the chain rule, d/dx f(g(x)) = f'(g(x)) g'(x). " * 25
        ) + "\n\n## Similar Questions\n1. One brief related question.\nMore Similar Questions"
        self.assertIsNone(finemath_content_junk_reason(jiskha_long_body))

        # 3. Extended essay_mill
        self.assertEqual(
            finemath_content_junk_reason(
                "Order now for customized and original essay help with calculus!"
            ),
            "gambling_or_essay_mill",
        )
        self.assertEqual(
            finemath_content_junk_reason(
                "Get your custom essay on linear algebra from expert writers."
            ),
            "gambling_or_essay_mill",
        )
        self.assertEqual(
            finemath_content_junk_reason(
                "Zero-plagiarism guarantee and free-revision policy on all orders."
            ),
            "gambling_or_essay_mill",
        )

        # 4. fake_author_seo
        fake_author = (
            "Author information\nName: Jane Doe\nBirthday: 1991-04-12\n"
            "Hobby: collecting math puzzles.\n"
        )
        self.assertEqual(finemath_content_junk_reason(fake_author), "fake_author_seo")

        # 5. non_english_cyrillic: Cyrillic pages are junk; an English page hosted on ru.scribd.com
        # with one Russian citation is kept.
        cyrillic_doc = (
            "Теорема Пифагора утверждает, что в прямоугольном треугольнике сумма квадратов катетов "
            "равна квадрату гипотенузы. "
            "Для любого треугольника со сторонами a, b и c выполняется соотношение a^2 + b^2 = c^2."
        )
        self.assertEqual(finemath_content_junk_reason(cyrillic_doc), "non_english_cyrillic")
        ru_scribd_english = (
            "Hosted mirror ru.scribd.com — MIT 18.06 Linear Algebra Lecture Notes.\n"
            "Theorem: Every symmetric real matrix A is orthogonally diagonalizable: A = Q Lambda "
            "Q^T. " * 6 + " (Cite: Колмогоров)"
        )
        self.assertIsNone(finemath_content_junk_reason(ru_scribd_english))

        # 6. non_english_latin: Spanish, French or German pages are junk; LaTeX, proper names and
        # words such as "per" in English text are not.
        spanish_doc = (
            "En este problema debemos calcular la derivada de una funcion continua para cada punto "
            "del intervalo. "
            "Cuando aplicamos las propiedades de los limites sobre esta expresion podemos "
            "demostrar que el resultado "
            "es una constante positiva para todos los valores reales que cumplen las condiciones "
            "dadas por el teorema "
            "porque tanto el numerador como el denominador son funciones diferenciables sobre todo "
            "el dominio elegido "
            "y ademas verifican todas las hipotesis fundamentales del calculo diferencial moderno. "
            * 2
        )
        self.assertEqual(finemath_content_junk_reason(spanish_doc), "non_english_latin")
        latex_and_citations = (
            "Theorem (Poincare, Bourbaki, Grothendieck, Cauchy-Schwarz): Let $f \\in "
            "C^\\infty(\\mathbb{R}^n)$ "
            "satisfy $\\int_\\Omega |\\nabla f"
            "|^2 dx < \\infty$. We compute density in gram per cubic meter and "
            "apply integration by parts with sin(x) and cos(x) over the compact manifold following "
            "de Rham and von Neumann. " * 4
        )
        self.assertIsNone(finemath_content_junk_reason(latex_and_citations))

        # 7. Low-volume precision guards + zero-FP checks
        self.assertEqual(
            finemath_content_junk_reason(
                "Checking if the site connection is secure. Cloudflare Ray ID: 8a12bc34ef567890."
            ),
            "cloudflare_captcha",
        )
        self.assertEqual(
            finemath_content_junk_reason(
                "This preview shows page 1 - 3 out of 12 pages. Sign up to view the full document."
            ),
            "paywall_preview",
        )
        self.assertEqual(
            finemath_content_junk_reason(
                "As an AI language model, I cannot solve this image directly."
            ),
            "chatgpt_prompt_leak",
        )
        self.assertEqual(
            finemath_content_junk_reason(
                "Lorem ipsum dolor sit amet, consectetur adipiscing elit."
            ),
            "lorem_ipsum",
        )
        # Single lorem ipsum sidebar snippet in a long real textbook (>3000 chars) MUST NOT trigger!
        long_with_footer_lorem = (
            "# Real Analysis Chapter 4\nEvery Cauchy sequence in R converges. " * 80
        ) + "\nLorem ipsum dolor sit amet"
        self.assertGreater(len(long_with_footer_lorem), 3000)
        self.assertIsNone(finemath_content_junk_reason(long_with_footer_lorem))

        serp_spam = "Web result 1\nWeb answer 2\nWeb math 3\nWeb guide 4\nWeb solver 5\n"
        self.assertEqual(finemath_content_junk_reason(serp_spam), "serp_web_prefix_spam")
        # Legitimate bibliography with "Web site:" MUST NOT trigger serp_web_prefix_spam!
        wiki_bib = (
            "Web site: NIST\nWeb page: MathWorld\nWeb server: Apache\nWeb link: OEIS\n"
            "Web search: ArXiv\n"
        )
        self.assertIsNone(finemath_content_junk_reason(wiki_bib))

        self.assertEqual(
            finemath_content_junk_reason(
                '412 questions match "linear algebra". Refine your search'
            ),
            "search_filter_dir",
        )
        self.assertEqual(
            finemath_content_junk_reason(
                "1..10, 11..20, 21..30, 31..40, 41..50, 51..60, 61..70, 71..80, 81..90"
            ),
            "algebra_pagination_dump",
        )
        self.assertEqual(
            finemath_content_junk_reason("Tags: 101, 202, 303, 404, 505, 606, 707, 808"),
            "scraper_numeric_tags",
        )
        self.assertEqual(
            finemath_content_junk_reason(
                "Bioprofe exercise: solve the equation below without figures."
            ),
            "bioprofe_stripped_eq",
        )

        # docplayer.net & ru.scribd.com real English university math PDFs must not be banned.
        docplayer_pdf = (
            "Downloaded from docplayer.net — Stanford Math 51 Multivariable Calculus.\n"
            "The gradient vector grad f(x, y) points in the direction of steepest ascent of a "
            "differentiable function f."
        )
        self.assertIsNone(finemath_content_junk_reason(docplayer_pdf))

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


class TestReviewedSFTCleanSandboxes(unittest.TestCase):
    def test_tinygsm_sandbox_exec_separates_finite_from_crashing(self):
        good = (
            "```python\ndef solution():\n    vals = [i * 2 for i in range(5)]\n"
            "    return sum(vals)\n```"
        )
        self.assertEqual(execute_tinygsm_solution(good), 20)

        bad_str = "```python\ndef solution():\n    return 'The answer is 20 apples'\n```"
        self.assertIsNone(execute_tinygsm_solution(bad_str))

        bad_tuple = "```python\ndef solution():\n    return (10, 20)\n```"
        self.assertIsNone(execute_tinygsm_solution(bad_tuple))

        bad_inf = "```python\ndef solution():\n    return float('inf')\n```"
        self.assertIsNone(execute_tinygsm_solution(bad_inf))

    def test_python_synth_analysis_and_sandbox(self):
        clean_code = (
            "import math\ndef is_prime(n):\n    if n < 2: return False\n"
            "    return all(n % d for d in range(2, int(math.isqrt(n)) + 1))\nassert is_prime(7)\n"
        )
        info = analyze_python_synth_code(clean_code)
        self.assertIsNotNone(info)
        self.assertTrue(info["has_assert"])
        self.assertTrue(sandbox_verify_python_snippet(clean_code))

        # Failing assert must be purged
        bad_code = "def add(a, b):\n    return a - b\nassert add(2, 3) == 5\n"
        self.assertFalse(sandbox_verify_python_snippet(bad_code))

        # Uncalled def test_*() with failing assert MUST be invoked and purged!
        uncalled_test_fail = (
            "def add(a, b):\n    return a - b\ndef test_add():\n    assert add(2, 3) == 5\n"
        )
        info_ut = analyze_python_synth_code(uncalled_test_fail)
        self.assertTrue(info_ut["has_executable_assert"])
        self.assertFalse(sandbox_verify_python_snippet(uncalled_test_fail))

        # Precondition assert inside non-test def MUST NOT be miscounted as has_executable_assert!
        precond_only = "def sq(x):\n    assert x >= 0\n    return x * x\n"
        info_pre = analyze_python_synth_code(precond_only)
        self.assertTrue(info_pre["has_assert"])
        self.assertFalse(info_pre["has_executable_assert"])

        # I/O / getpass / third-party modules must be rejected statically
        io_code = "import getpass\ndef ask():\n    return getpass.getpass()\n"
        self.assertIsNone(analyze_python_synth_code(io_code))

        # Undefined free globals (e.g. unimported typing.List or np) MUST be rejected statically!
        undef_typing = "def f(xs: List[int]) -> int:\n    return sum(xs)\n"
        self.assertIsNone(analyze_python_synth_code(undef_typing))

        # Function with no return or yield MUST be rejected statically!
        no_return = "def greet(name):\n    print('Hello', name)\n"
        self.assertIsNone(analyze_python_synth_code(no_return))

        # Parameterized test helper MUST NOT be auto-called with 0 args!
        param_test = (
            "def double(x):\n    return x * 2\n"
            "def test_double(inp, exp):\n    assert double(inp) == exp\n"
            "test_double(3, 6)\n"
        )
        self.assertTrue(sandbox_verify_python_snippet(param_test))
        ext_pt = extract_python_unit_test_harness(param_test)
        self.assertIsNotNone(ext_pt)
        self.assertNotIn("test_double()", ext_pt[1])

        # Stateful interleaved setup + assert MUST preserve order and pass!
        stateful = (
            "class Counter:\n    def __init__(self):\n        self.c = 0\n"
            "    def inc(self):\n        self.c += 1\n"
            "def make_counter():\n    return Counter()\n"
            "ctr = make_counter()\nassert ctr.c == 0\nctr.inc()\nassert ctr.c == 1\n"
        )
        self.assertTrue(sandbox_verify_python_snippet(stateful))

        # unittest.TestCase rows are excluded statically by analyze_python_synth_code, while
        # sandbox_verify_python_snippet still runs TestCase subclasses when called directly.
        ut_pass = (
            "import unittest\n"
            "def add(a, b):\n    return a + b\n"
            "class TestAdd(unittest.TestCase):\n"
            "    def test_ok(self):\n        self.assertEqual(add(2, 3), 5)\n"
            "if __name__ == '__main__':\n    unittest.main()\n"
        )
        ut_fail = ut_pass.replace("return a + b", "return a - b")
        self.assertIsNone(analyze_python_synth_code(ut_pass))
        self.assertTrue(sandbox_verify_python_snippet(ut_pass))
        self.assertFalse(sandbox_verify_python_snippet(ut_fail))

        # unittest.mock / @patch scaffolding is rejected statically: the code is not self-contained.
        mock_code = (
            "import unittest\nfrom unittest.mock import patch\n"
            "def f(x):\n    return x + 1\n"
            "class T(unittest.TestCase):\n    @patch('__main__.f')\n    def test_f(self, m):\n     "
            "   m.return_value = 2\n"
        )
        self.assertIsNone(analyze_python_synth_code(mock_code))


if __name__ == "__main__":
    unittest.main()
