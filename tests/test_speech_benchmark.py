"""Speech measurement regressions; no model loading or audio playback."""
import hashlib
import io
import json
from pathlib import Path
import queue
import struct
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from benchmark_speech import read_frames


class MeasurementTests(unittest.TestCase):
    def test_pcm_hash_covers_every_byte_and_resets_between_requests(self):
        first = struct.pack('<3f', 0.1, -0.2, 0.3)
        second = struct.pack('<f', 0.5)
        wire = b'{"ready":true}\n'
        for chunks in [[first[:4], first[4:]], [second]]:
            for chunk in chunks:
                wire += (json.dumps({'samples': len(chunk) // 4}) + '\n').encode() + chunk
            wire += b'{"done":true}\n'
        frames = queue.Queue()
        read_frames(io.BytesIO(wire), frames)
        hashes = []
        while not frames.empty():
            item = frames.get()
            if isinstance(item, Exception):
                self.assertIsInstance(item, EOFError)
            elif item[1].get('done'):
                hashes.append(item[1]['pcm_sha256'])
        self.assertEqual(hashes, [hashlib.sha256(pcm).hexdigest() for pcm in [first, second]])


if __name__ == '__main__':
    unittest.main()
