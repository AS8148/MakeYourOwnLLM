"""Behaviour of the FineMath pretraining filters on hand-written pages.

The config names `keep_finemath_checked_qwen_selected` and
`keep_finemath_complement_qwen_selected` (`scripts/data_audit/reviewed_pretrain.py`). Both first
apply the rule-based checks tested here (no republished contest or LeetCode problem, not junk,
the checked-equation tier), then keep only pages whose doc_key is on a Qwen allowlist.
"""

import unittest

import pytest

from nanochat.datapipe import doc_key
from scripts.data_audit import reviewed_pretrain as filters
from scripts.data_audit.pretrain_filters import (
    keep_finemath_no_republished_problem,
)
from scripts.data_audit.reviewed_pretrain import (
    FineMathTier,
    finemath_content_junk_reason,
    is_finemath_seo_or_oeis_junk,
    keep_finemath_checked_qwen_selected,
    keep_finemath_complement_qwen_selected,
    write_pt_allowlist,
)


def approximate_token_count(text):
    """Stand in for the course tokenizer: 4 ASCII characters per token, 1 token per other byte.

    Close enough to the real counts for these examples: ASCII prose and code merge into tokens of
    about 4 characters, while byte-level BPE rarely merges non-ASCII symbols such as "Ω".
    """
    ascii_chars = sum(char.isascii() for char in text)
    return ascii_chars // 4 + len(text.encode("utf-8")) - ascii_chars


CUE = "Therefore we total the counts."


class FineMathTierTests(unittest.TestCase):
    """A page is in the checked tier only with an explained equation that is exactly right."""

    def assert_tier(self, document, tier):
        record = {"text": document, "score": 5, "url": "https://example.org/practice"}
        self.assertIs(filters.classify_finemath(document, record), tier)
        self.assertIs(
            filters.keep_finemath_eligible(document, record), tier is not FineMathTier.INELIGIBLE
        )
        self.assertIs(
            filters.keep_finemath_checked_arithmetic(document, record),
            tier is FineMathTier.CHECKED_ARITHMETIC,
        )
        self.assertIs(
            filters.keep_finemath_complement(document, record), tier is FineMathTier.COMPLEMENT
        )

    def test_checked_equations_use_exact_rationals_and_full_chains(self):
        for equation in (
            "$0.1 + 0.2 = 0.3$",
            r"$\tfrac{1}{3} + \dfrac{1}{6} = 1/2 = 0.5$",
            "$((3 − 5) × 4) ÷ 2 = -4$",
            "$-2^2 + 3⋅2 = 2 = 8 / 4$",
            "$2 ** (3 - 1) = 4$",
            "The calculation gives 3 + 4 = 7, as expected.",
        ):
            with self.subTest(equation=equation):
                self.assert_tier(f"{CUE}\r\n{equation}", FineMathTier.CHECKED_ARITHMETIC)

    def test_partial_symbolic_bounded_and_non_arithmetic_equations_do_not_qualify(self):
        for equation in (
            "x=2 + 3 = 5",
            "p12 + 3 = 5",
            "2 + 3 = 5kg",
            "2 + 3 = 5%",
            r"2 + 3 = 5\text{kg}",
            "2 + 3 = 5 ≤ 9",
            "x * 2 + 3 = 5",
            "2 + 3 = 5 + n",
            "2 + 3 = 5 = 6",
            "5 = 5",
            "2 / 0 = 5",
            "2^9 = 512",
            "$0.1 + 0.2 = 0.30000000000000004$",
            " + ".join(["1"] * 18) + " = 18",
        ):
            with self.subTest(equation=equation):
                self.assert_tier(f"{CUE}\n{equation}", FineMathTier.COMPLEMENT)

    def test_explanation_is_a_five_word_cue_within_two_physical_lines(self):
        for prefix, result in (
            (CUE + "\r\r", FineMathTier.CHECKED_ARITHMETIC),
            (CUE + "\r\n\r\n\r\n", FineMathTier.COMPLEMENT),
            ("Thus add both terms.\n", FineMathTier.COMPLEMENT),
            ("We see all the figures.\n", FineMathTier.COMPLEMENT),
        ):
            with self.subTest(prefix=prefix):
                self.assert_tier(prefix + "$2 + 3 = 5$", result)

    def test_isolated_exact_mismatch_vetoes_tier_but_not_eligible_original(self):
        good = CUE + "\n$2 + 3 = 5$\n"
        for extra, result in (
            ("\n\n$3 + 3 = 7.$", FineMathTier.COMPLEMENT),
            ("\n\n$3 + 3 = 6 = 7$", FineMathTier.COMPLEMENT),
            ("About the rounded estimate:\n$1/3 = 0.333$", FineMathTier.CHECKED_ARITHMETIC),
            ("In the exercise, is 3 + 3 = 7?", FineMathTier.CHECKED_ARITHMETIC),
            (r"$3 + 3 = 7\text{ units}$", FineMathTier.CHECKED_ARITHMETIC),
        ):
            with self.subTest(extra=extra):
                self.assert_tier(good + extra, result)

    def test_structural_and_provenance_safeguards_precede_partition(self):
        worked = CUE + "\n$2 + 3 = 5$"
        for excluded in (
            "\n \t",
            worked + "\x00",
            "<html>\n" + worked + "\n</html>",
            "# 2021 AMC 10A Problems\n" + worked,
            '# Difference between revisions of "2020 USAMO Problems"\n' + worked,
            "# GSM8K sample questions\nQuestion: Add two counts.\nAnswer: " + worked,
        ):
            with self.subTest(excluded=excluded):
                self.assert_tier(excluded, FineMathTier.INELIGIBLE)
        self.assert_tier("There was an AMC 10A exam.\n" + worked, FineMathTier.CHECKED_ARITHMETIC)

    def test_cumulative_rate_rule_holds_out_only_the_wrong_solution(self):
        question = (
            "After 20 games, Jordan Lee had 12 hits. If after 41 games, he had 33 hits, "
            "what is his average hits per baseball game?"
        )
        stale = (
            question + "\n\n26.114...\n\n#### Explanation:\n\n"
            r"$20 \times 12 = 240$"
            "\n"
            r"$41 \times 33 = 1353$"
            "\n"
            r"$240 + 1353 = 1593$"
            "\n"
            r"$\frac{1593}{61} = 26.114 \ldots$ total hits divided by total games"
        )
        self.assert_tier(stale, FineMathTier.INELIGIBLE)
        self.assert_tier(
            stale.replace("If after 41 games", "If in the next 41 games"),
            FineMathTier.CHECKED_ARITHMETIC,
        )
        correction = "\n\nCorrection: Divide the final hits by the final game count."
        self.assert_tier(stale + correction, FineMathTier.CHECKED_ARITHMETIC)


class FineMathProvenanceTests(unittest.TestCase):
    """Pages that republish a contest or LeetCode problem are rejected; citations are not."""

    def test_finemath_rejects_dated_contest_problem_headings(self):
        for date in ("2021 Fall ", "2021\u00a0"):
            with self.subTest(date=date):
                contest = f"# {date}AMC 10B Problems/Problem 23\n\n## Problem\nWrite an equation."
                self.assertFalse(keep_finemath_no_republished_problem(contest, {}))

    def test_finemath_requires_canonical_attribution_and_contiguous_mirror_content(self):
        url = "https://leetcode.ca/all/885.html"
        source = f"Formatted question description: {url}"
        title = "# 885. Grid Walk"
        body = "Given a row of cells, return its length.\n\nExample 1:\n\nInput: [1,2]\nOutput: 2"
        for header in (title, f"{title}\n\nMedium\n\n## Description", "## The Task", ""):
            with self.subTest(header=header):
                self.assertFalse(
                    keep_finemath_no_republished_problem(f"{source}\n\n{header}\n\n{body}", {})
                )
        self.assertFalse(
            keep_finemath_no_republished_problem(
                f"{title}\n\n{source}\n\nGiven a row of cells, return its length.\n\n"
                "Constraints:\n• 1 <= length <= 10",
                {},
            )
        )
        for document in (
            f"{source}\n\n{title.replace('885', '705')}\n\n{body}",
            f"{title.replace('885', '705')}\n\n{source}\n\n{body}",
            f"{title}\n\n## Description\n\n{body}\n\nSee {url} for another example.",
            f"{title}\n\n## Description\n\n{body}\n\n{source}",
            f"{source.replace(url, 'https://example.org/redirect?next=' + url)}\n\n"
            f"{title}\n\n{body}",
            f"{source}/extra\n\n{title}\n\n{body}",
            f"{source}\n\n{title}\n\nNo task is reproduced here.",
            f"{source}\n\n{title}\n\nThe grid is described here.\n\n## A separate task\n\n{body}",
            f"{title}\n\n{body}\n\nleetcode.ca",
        ):
            with self.subTest(document=document):
                self.assertTrue(keep_finemath_no_republished_problem(document, {}))

    def test_finemath_requires_both_site_provenance_and_problem_layout(self):
        notice = (
            "All contents and pictures on this website come from the Internet and are updated "
            "regularly "
            "every week. They are for personal study and research only, and should not be used for "
            "commercial purposes. Thank you for your cooperation."
        )
        title = "# 4201. Parcel Weights"
        statement = "Given each parcel's weight in grams, return the total weight."
        example = "Example 1:\n\n```Input: [12,8]\nOutput: 20\n```"
        constraints = "Constraints:\n\n• Each weight is between 1 and 30 grams."
        footer = "Easy\n\nleetcode.ca"
        page = f"{notice}\n\n{title}\n\n{statement}\n\n{example}\n\n{constraints}\n\n{footer}"
        self.assertFalse(keep_finemath_no_republished_problem(page, {}))
        self.assertFalse(
            keep_finemath_no_republished_problem(page.replace("\n", "\r\n") + "\r\n", {})
        )
        for omitted in (notice, title, statement, "Example 1:", "Output: 20", constraints):
            with self.subTest(omitted=omitted):
                self.assertTrue(keep_finemath_no_republished_problem(page.replace(omitted, ""), {}))
        for citation in (
            "Related reading: leetcode.ca",
            "leetcode.ca.example",
            "leetcode.ca\n\nMy own notes",
        ):
            with self.subTest(citation=citation):
                self.assertTrue(
                    keep_finemath_no_republished_problem(
                        page.removesuffix("leetcode.ca") + citation, {}
                    )
                )

    def test_finemath_rejects_contest_revision_archive_not_article(self):
        article = (
            "A revision of a worked example\n\n"
            "This article explains how to check an equation by substitution."
        )
        archive = '# Difference between revisions of "2019 AMC 10A Problems"\n\n' + article
        self.assertFalse(keep_finemath_no_republished_problem(archive, {}))
        self.assertTrue(keep_finemath_no_republished_problem(article, {}))


class FineMathJunkTests(unittest.TestCase):
    """Spam, templates and broken encodings are junk; mathematics that cites a site is not."""

    def setUp(self):
        # The junk and bloat rules count tokens; the stand-in avoids needing a trained tokenizer.
        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(filters, "count_bpe_tokens", approximate_token_count)
        self.addCleanup(monkeypatch.undo)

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


# -----------------------------------------------------------------------------
# The filters named in the config: rule-based tier, then the Qwen allowlist

RECORD = {"score": 5, "url": "https://example.org/practice"}
CHECKED_PAGE = f"{CUE}\n$2 + 3 = 5$"
UNLISTED_CHECKED_PAGE = f"{CUE}\n$4 + 4 = 8$"
COMPLEMENT_PAGE = f"{CUE}\n2 + 3 = 5kg"


def use_allowlist(monkeypatch, tmp_path, prefix, path_variable, documents):
    """Write an allowlist with the doc_key of each document and point the filter at it."""
    written = write_pt_allowlist(tmp_path / "allowlist.json", [doc_key(d) for d in documents])
    monkeypatch.setenv(f"{prefix}_{path_variable}", written["path"])
    monkeypatch.setenv(f"{prefix}_ALLOWLIST_SHA256", written["sha256"])


def test_checked_filter_keeps_listed_pages_with_a_checked_equation(monkeypatch, tmp_path):
    monkeypatch.delenv("CS433_FINEMATH_CHECKED_FALLBACK", raising=False)
    listed = [CHECKED_PAGE, COMPLEMENT_PAGE]
    use_allowlist(monkeypatch, tmp_path, "CS433_FINEMATH_CHECKED", "ALLOWLIST", listed)
    assert keep_finemath_checked_qwen_selected(CHECKED_PAGE, RECORD)
    assert not keep_finemath_checked_qwen_selected(UNLISTED_CHECKED_PAGE, RECORD)
    # Being on the list is not enough: the page must also be in the checked tier.
    assert not keep_finemath_checked_qwen_selected(COMPLEMENT_PAGE, RECORD)


def test_complement_filter_keeps_listed_pages_without_a_checked_equation(monkeypatch, tmp_path):
    monkeypatch.delenv("CS433_FINEMATH_COMPLEMENT_FALLBACK", raising=False)
    monkeypatch.delenv("CS433_FINEMATH_COMPLEMENT_ALLOWLIST", raising=False)
    listed = [CHECKED_PAGE, COMPLEMENT_PAGE]
    prefix = "CS433_FINEMATH_COMPLEMENT"
    use_allowlist(monkeypatch, tmp_path, prefix, "ALLOWLIST_PATH", listed)
    assert keep_finemath_complement_qwen_selected(COMPLEMENT_PAGE, RECORD)
    assert not keep_finemath_complement_qwen_selected(f"{CUE}\n3 + 4 = 7kg", RECORD)
    # The two tiers are disjoint, so a checked page is never kept as complement.
    assert not keep_finemath_complement_qwen_selected(CHECKED_PAGE, RECORD)
