from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class RepositorySmoke(unittest.TestCase):
    def test_document_heads(self):
        from html.parser import HTMLParser

        class Head(HTMLParser):
            def handle_starttag(self, tag, attrs):
                if tag == "meta":
                    attributes = dict(attrs)
                    keys.append(attributes.get("name") or attributes.get("property"))
                elif tag == "title":
                    keys.append(tag)

        for path in ['templates/base.html']:
            with self.subTest(path=path):
                keys = []
                source = (ROOT / path).read_text(encoding="utf8")
                Head().feed(source.split("</head>")[0])
                required = ['title', 'robots'] if path == 'raw_design.html' else ['title', 'description', 'og:title', 'og:description']
                for key in required:
                    self.assertEqual(keys.count(key), 1, key)

    def test_personal_pages_excluded(self):
        for page in ("result", "history"):
            self.assertIn("noindex", (ROOT / "templates" / (page + ".html")).read_text())

    def test_python_sources_compile(self):
        for relative in (
            'app.py',
            'engines/explanation_engine.py',
            'engines/fusion_engine.py',
            'engines/llm_engine.py',
            'engines/multi_condition_engine.py',
            'engines/risk_engine.py',
            'test.py',
            'train.py',
            'train_multi_condition_symptoms.py',
            'train_symptom_model.py',
        ):
            with self.subTest(path=relative):
                compile((ROOT / relative).read_bytes(), relative, "exec")

    def test_assessment_input(self):
        source = (ROOT / "templates/index.html").read_text()
        self.assertIn('action="/predict"', source)
        self.assertIn('enctype="multipart/form-data"', source)


if __name__ == "__main__":
    unittest.main()
