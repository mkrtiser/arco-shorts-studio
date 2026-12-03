from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from zipfile import ZipFile

from tools import colab_mobile
from tools.build_colab_notebook import ROOT, notebook


class MobileJobTests(unittest.TestCase):
    def test_private_repo_zip_extracts_only_worker_files(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            with ZipFile(root / "source.zip", "w") as package:
                for name in ("requirements.txt", "config.example.json", "shorts_factory/__main__.py",
                             "tools/fetch_models.py", "state/library.json", "youtube_token.json", "video.mp4"):
                    package.writestr(f"arco-shorts-demo/{name}", "fixture")
            colab_mobile.extract_source(root / "source.zip", root / "unpacked")
            self.assertTrue((root / "unpacked" / "requirements.txt").is_file())
            self.assertTrue((root / "unpacked" / "models").is_dir())
            self.assertFalse((root / "unpacked" / "youtube_token.json").exists())
            self.assertFalse((root / "unpacked" / "state").exists())
            self.assertFalse((root / "unpacked" / "video.mp4").exists())

    def test_inbox_and_youtube_source_are_scoped(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            inbox = root / "inbox"
            inbox.mkdir()
            (root / "secret.mp4").touch()
            video = inbox / "one concert.mp4"
            video.touch()
            self.assertEqual(colab_mobile.source_argument(video.name, inbox), str(video.resolve()))
            self.assertEqual(colab_mobile.source_argument("https://youtu.be/abcdefghijk?t=19", inbox),
                             "https://www.youtube.com/watch?v=abcdefghijk")
            for bad in ("../secret.mp4", "https://youtube.com.example.invalid/?v=abcdefghijk", "https://youtu.be/"):
                with self.assertRaises(ValueError):
                    colab_mobile.source_argument(bad, inbox)

    def test_requires_rights_before_starting(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaisesRegex(ValueError, "rights_confirmed"):
                colab_mobile.run_mobile("demo.mp4", 1, False, root / "drive", root / "cache")
            self.assertFalse((root / "cache").exists())

    def test_phone_export_copies_only_ranked_clips(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            clips = root / "run" / "clips"
            clips.mkdir(parents=True)
            rendered = clips / "ordered.mp4"
            rendered.write_bytes(b"video")
            (clips / "other.mp4").write_bytes(b"do not copy")
            (root / "run" / "clips.json").write_text(json.dumps({"clips": [
                {"path": str(rendered), "start": 2.0, "end": 21.0, "score": 73, "social": {"overall": 87}},
            ]}), encoding="utf-8")
            destination = root / "results"
            destination.mkdir()
            exported = colab_mobile.export_clips(root / "run", destination)
            self.assertEqual(exported, [{"file": "clip_01.mp4", "start": 2.0, "end": 21.0, "score": 87}])
            self.assertEqual((destination / "clip_01.mp4").read_bytes(), b"video")
            self.assertFalse((destination / "other.mp4").exists())
            self.assertFalse(list(destination.glob("*.part")))

    def test_checked_in_notebook_is_the_tested_runner(self):
        received = json.loads((ROOT / "notebooks" / "Arco_Mobile.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(received, notebook())
        code = "".join(received["cells"][1]["source"])
        compile(code, "Arco_Mobile.ipynb", "exec")
