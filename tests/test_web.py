"""Upload page tests with a stubbed predictor; no model assets needed."""
import io
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

try:
    from web import app as web
except ImportError:  # flask not installed
    web = None


def make_video(seconds):
    folder = Path(tempfile.mkdtemp())
    path = folder / 'clip.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', f'testsrc=duration={seconds}:size=64x64:rate=5',
                    '-pix_fmt', 'yuv420p', str(path)], check=True)
    return path


@unittest.skipUnless(web and shutil.which('ffmpeg'), 'Requires flask and ffmpeg')
class UploadPage(unittest.TestCase):
    def setUp(self):
        self.client = web.app.test_client()
        patcher = mock.patch.object(web, 'assets_ready', return_value=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def upload(self, path):
        self.addCleanup(shutil.rmtree, path.parent, True)
        return self.client.post('/api/predict', data={'video': (io.BytesIO(path.read_bytes()), path.name)},
                                content_type='multipart/form-data')

    def test_page_loads(self):
        self.assertEqual(self.client.get('/').status_code, 200)
        self.assertEqual(self.client.get('/static/app.js').status_code, 200)

    def test_rejects_long_video(self):
        res = self.upload(make_video(121))
        self.assertEqual(res.status_code, 400)
        self.assertIn('limit is 120', res.get_json()['error'])

    def test_rejects_bad_extension(self):
        res = self.client.post('/api/predict', data={'video': (io.BytesIO(b'x'), 'a.txt')},
                               content_type='multipart/form-data')
        self.assertEqual(res.status_code, 400)

    def test_prediction_flow_and_cleanup(self):
        seen = {}
        def fake(path, **kwargs):
            seen['path'] = Path(path)
            seen.update(kwargs)
            return dict(status='predicted', classification='scripted', model_probability=0.8)
        with mock.patch.object(web, 'predict_video', side_effect=fake):
            res = self.upload(make_video(30))
            self.assertEqual(res.status_code, 202)
            job = res.get_json()['job']
            for _ in range(50):
                data = self.client.get(f'/api/jobs/{job}').get_json()
                if data['state'] == 'done':
                    break
                time.sleep(0.1)
        self.assertEqual(data['result']['classification'], 'scripted')
        self.assertEqual(seen['family'], 'enhanced')
        self.assertEqual(seen['seed'], 1729)
        self.assertFalse(seen['path'].exists())


if __name__ == '__main__':
    unittest.main()
