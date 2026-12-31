"""Speech measurement and worker build regressions; no model loading or audio playback."""
import hashlib
import io
import json
import os
from pathlib import Path
import queue
import struct
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from benchmark_speech import compute_rtf, read_frames
from build_qwen_worker import cmake_flags_for_device, link_flags_for_device, prune_old_builds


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

    def test_compute_rtf_guards_zero_duration(self):
        self.assertIsNone(compute_rtf(1.2, 0.0))
        self.assertIsNone(compute_rtf(1.2, -0.1))
        self.assertAlmostEqual(compute_rtf(1.5, 2.0), 0.75)

    def test_worker_build_flags_support_cpu_and_gpu_backends(self):
        self.assertIn('-DGGML_VULKAN=ON', cmake_flags_for_device('Vulkan'))
        self.assertIn('-lggml-vulkan', link_flags_for_device('vulkan'))
        self.assertIn('-DGGML_CUDA=ON', cmake_flags_for_device('CUDA'))
        self.assertIn('-lggml-cuda', link_flags_for_device('cuda'))
        self.assertNotIn('-lggml-vulkan', link_flags_for_device('cpu'))
        with self.assertRaises(ValueError):
            cmake_flags_for_device('unknown-backend')

    def test_prune_old_builds_keeps_active_and_newest_previous(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            active = root / 'build-echochat-active'
            newer = root / 'build-echochat-newer'
            older = root / 'build-echochat-older'
            for idx, directory in enumerate((older, newer, active), start=1):
                directory.mkdir()
                os.utime(directory, (idx * 100, idx * 100))
            removed = prune_old_builds(root, active, max_keep=2)
            self.assertEqual(removed, [older])
            self.assertTrue(active.is_dir())
            self.assertTrue(newer.is_dir())
            self.assertFalse(older.exists())


if __name__ == '__main__':
    unittest.main()
