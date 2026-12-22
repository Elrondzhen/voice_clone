import hashlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import model_manager as manager


class Transfers(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.name = 'ckpts/test.pt'
        self.dest = self.root / self.name
        self.dest.parent.mkdir()
        files = patch.object(manager, 'FILES', {self.name: (6, hashlib.sha256(b'abcdef').hexdigest())})
        files.start()
        self.addCleanup(files.stop)

    def install(self, source=None):
        manager.install(source, self.root, lambda _: None)

    def test_zip(self):
        archive = self.root / 'weights.zip'
        with ZipFile(archive, 'w') as z:
            z.writestr(self.name, b'abcdef')
            z.writestr('ckpts/../unexpected', b'ignored')
        self.install(archive)
        self.assertFalse((self.root / 'unexpected').exists())
        self.assertEqual(self.dest.read_bytes(), b'abcdef')

    def test_invalid_preserves_current_file(self):
        self.dest.write_bytes(b'custom')
        src = self.root / 'test.pt'
        src.write_bytes(b'broken')
        with self.assertRaises(ValueError):
            self.install(src)
        self.assertEqual(self.dest.read_bytes(), b'custom')

    def test_resume_and_skip_verified(self):
        self.dest.with_suffix('.pt.part').write_bytes(b'abc')
        response = io.BytesIO(b'def')
        response.status = 206
        response.headers = {'Content-Range': 'bytes 3-5/6'}
        with patch.object(manager, 'urlopen', return_value=response) as get:
            self.install()
            self.install()
            get.assert_called_once()
            self.assertEqual(get.call_args.args[0].get_header('Range'), 'bytes=3-')
        self.assertEqual(self.dest.read_bytes(), b'abcdef')

    def test_server_ignores_range(self):
        self.dest.with_suffix('.pt.part').write_bytes(b'abc')
        response = io.BytesIO(b'abcdef')
        response.status = 200
        with patch.object(manager, 'urlopen', return_value=response):
            self.install()
        self.assertEqual(self.dest.read_bytes(), b'abcdef')


if __name__ == '__main__':
    unittest.main()
