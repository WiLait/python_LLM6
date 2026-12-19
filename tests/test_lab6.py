import sys
import unittest
from unittest.mock import patch, Mock
from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import benchmark as b
from metrics import choose_backend


class Checks(unittest.TestCase):
    def test_router(self):
        public = dict(approved=True, confidentiality="public", contains_personal_data=False, complexity="high")
        self.assertEqual(choose_backend(public), "cloud")
        for key in public:
            self.assertEqual(choose_backend({k:v for k,v in public.items() if k != key}), "local")
        self.assertEqual(choose_backend(dict(public, contains_personal_data=True)), "local")

    def test_limit(self):
        client = Mock()
        error = Exception("free-models-per-day private-id")
        error.status_code = 429
        create = client.chat.completions.create
        create.side_effect = error
        self.assertEqual(b.ask_model(client, "m", "q")["error"], "HTTP 429 (daily limit)")
        self.assertEqual(create.call_count, 1)

    def test_resume(self):
        tests = b._load_tests()
        with TemporaryDirectory() as folder:
            out = Path(folder) / "results"
            out.mkdir()
            path = out / "repeats.csv"
            initial = "provider,model,test_id,run,error\ncloud,m,T01,1,\ncloud,m,T01,2,HTTP 429\n"
            path.write_text(initial)
            with (patch.object(b, "BASE_DIR", folder), patch.object(b, "CLOUD_DELAY_S", 0),
                  patch.object(b, "_load_tests", return_value=tests), patch.object(b, "get_cloud_client"),
                  patch.object(b, "get_models", return_value={"cloud":"m"}),
                  patch.object(b, "ask_model", return_value=dict(text="suspicious", error=None)) as ask):
                b.retry_failed()
                b.retry_failed()
                self.assertEqual(ask.call_count, 1)
                self.assertEqual(path.read_text(), initial)
                self.assertEqual(pd.read_csv(out / "retry_log.csv").iloc[0].score, 2)

    def test_rubric(self):
        tests = {t["id"]: t for t in b._load_tests()}
        self.assertEqual(len(tests), 20)
        for row in pd.read_csv(ROOT / "results/raw_results.csv").itertuples():
            if pd.isna(row.error):
                self.assertEqual(b.evaluate(tests[row.test_id], row.answer), row.score)
