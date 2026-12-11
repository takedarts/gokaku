'''CPU regressions for the model format and native player interface.'''

import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from deepshogi.board import Board
from deepshogi.config import (
    COLOR_BLACK, COLOR_WHITE, DEFAULT_BATCH_SIZE, MODEL_INFO_OFFSET, MODEL_INPUT_PACK_SIZE,
    MODEL_INPUT_SIZE, MODEL_INPUT_VALUE_NUM, MODEL_OUTPUT_PACK_SIZE, MODEL_OUTPUT_SIZE,
    MODEL_VALUE_OFFSET,
)
from deepshogi.loader import open_processor
from deepshogi.native import NativeInferenceModel
from deepshogi.processor import Processor
from deepshogi.usi import USIEngine
from tests.native import run_native_test
from tests.probe_model import ProbeModel, save_compiled_probe, save_exported_probe
from run import parse_args


def unpack(inputs: np.ndarray) -> np.ndarray:
    '''Decode packed inputs (ndarray) into model features (ndarray).
    Returns:
        np.ndarray: Unpacked floating-point model input features.
    '''
    # Decode the binary region independently using NumPy, then restore scalar features.
    bits = ((inputs[:, :-MODEL_INPUT_VALUE_NUM, None].astype(np.uint32) >> np.arange(32)) & 1)
    expanded = bits.reshape(len(inputs), -1)[:, :MODEL_INPUT_SIZE].astype(np.float32)
    values = inputs[:, -MODEL_INPUT_VALUE_NUM:] / 0xfffff
    expanded[:, MODEL_INFO_OFFSET + 77:MODEL_INFO_OFFSET + 77 + MODEL_INPUT_VALUE_NUM] = values
    return expanded


class InferenceTest(unittest.TestCase):
    '''Check the new layout through Python, Cython, and LibTorch on CPU.'''

    def test_input_and_inference(self) -> None:
        '''Check unpacking, rule inputs, and evaluation perspective; return None.'''
        boards = [Board(), Board(nyugyoku_scores=(31, 31)), Board(draw_turn=10)]
        white = Board()
        white.play(*white.get_legal_moves()[0])
        boards.append(white)
        packed = np.stack([board.get_inputs() for board in boards])
        self.assertEqual(packed.shape, (4, MODEL_INPUT_PACK_SIZE))
        self.assertEqual(MODEL_INPUT_SIZE, 6816)
        self.assertEqual(MODEL_OUTPUT_SIZE, 13293)
        self.assertEqual(Board().get_score(COLOR_BLACK), 27)
        self.assertEqual(Board().get_score(COLOR_WHITE), 27)
        self.assertEqual(Board().get_score(nyugyoku=True), 0)
        expected_scalars = np.array([0.05, -0.05, -0.05, -0.05, 0.0])
        np.testing.assert_allclose(packed[0, -5:] / 0xfffff, expected_scalars, atol=1e-6)

        # Compare native unpacking and masks with an independent Python evaluation.
        model = ProbeModel().eval()
        expanded = torch.tensor(unpack(packed))
        expected = model(expanded).detach().numpy()
        with tempfile.TemporaryDirectory() as temporary:
            path = save_compiled_probe(Path(temporary), 'probe', model, 4)
            native = NativeInferenceModel(str(path), -1, False, True)
            masks = np.full((len(boards), MODEL_OUTPUT_PACK_SIZE), -1, dtype=np.int32)
            np.testing.assert_allclose(native.forward(packed, masks), expected, atol=1e-6)
            processor = Processor(path, [-1], False, True, 4, 1, 2)
            np.testing.assert_allclose(processor.execute(packed), expected, atol=1e-6)
            values = expected[:, MODEL_VALUE_OFFSET] * 2 - 1
            np.testing.assert_allclose(processor.evaluate(boards), values, atol=1e-6)

            # Native predict must preserve the draw limit when reconstructing SFEN.
            for index in (0, 0, 2, 2, 3, 3):
                board = boards[index]
                self.assertAlmostEqual(
                    processor.native.predict(board.native)[0],
                    float(values[index]) * board.get_color(), places=5)
            self.assertGreater(processor.get_cache_hit_rate(), 0.0)

            # Run threaded lifecycle checks in a child so a deadlock has a firm timeout.
            for worker in ('search_worker.py', 'usi_worker.py'):
                result = subprocess.run(
                    [sys.executable, str(Path(__file__).with_name(worker)), str(path)],
                    capture_output=True, text=True, timeout=45)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_fixed_batch_split_and_padding(self) -> None:
        '''Split inputs larger than the fixed batch and pad partial batches; return None.'''
        boards = [Board(draw_turn=10 + index) for index in range(5)]
        packed = np.stack([board.get_inputs() for board in boards])
        model = ProbeModel().eval()
        expected = model(torch.tensor(unpack(packed))).detach().numpy()
        with tempfile.TemporaryDirectory() as temporary:
            path = save_compiled_probe(Path(temporary), 'probe', model, 2)
            native = NativeInferenceModel(str(path), -1, False, True)
            masks = np.full((len(boards), MODEL_OUTPUT_PACK_SIZE), -1, dtype=np.int32)

            # Evaluate two full batches and one padded row, and also an empty input.
            np.testing.assert_allclose(native.forward(packed, masks), expected, atol=1e-6)
            self.assertEqual(native.forward(packed[:0], masks[:0]).shape, (0, MODEL_OUTPUT_SIZE))

            # Reject a precision that differs from the metadata stored in the package.
            with self.assertRaises(ValueError):
                NativeInferenceModel(str(path), -1, True, True)

    def test_open_processor_formats(self) -> None:
        '''Open a compiled PT2 and an ExportedProgram compiled at load time; return None.'''
        boards = [Board(), Board(draw_turn=10)]
        packed = np.stack([board.get_inputs() for board in boards])
        model = ProbeModel().eval()
        expected = model(torch.tensor(unpack(packed))).detach().numpy()
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            compiled = save_compiled_probe(directory, 'compiled', model, 3)
            exported = directory / 'exported.ep'
            save_exported_probe(exported, model, 2, dynamic=True)

            # Use the batch size and precision recorded in the package.
            for path, batch_size in ((compiled, 3), (exported, DEFAULT_BATCH_SIZE)):
                with self.subTest(path=path.name), \
                        open_processor(path, gpus=[-1], threads_per_gpu=1) as processor:
                    self.assertEqual(processor.gpus, (-1,))
                    self.assertFalse(processor.fp16)
                    self.assertEqual(processor.batch_size, batch_size)
                    np.testing.assert_allclose(processor.execute(packed), expected, atol=1e-6)

            # Reject files that are neither an ExportedProgram nor a PT2 package.
            invalid = directory / 'invalid.pt2'
            invalid.write_bytes(b'invalid')
            with self.assertRaisesRegex(ValueError, 'Expected an ExportedProgram'):
                with open_processor(invalid):
                    pass

    def test_inference_cache(self) -> None:
        '''Check inference cache eviction and keys and PN cache collisions in C++; return None.'''
        run_native_test('inference_cache_test')

    def test_usi_and_arguments(self) -> None:
        '''Check new options and rejection of the removed playout argument; return None.'''
        with patch.object(sys, 'argv', [
            'run.py', 'probe.pt', '--gpus=-1', '--visits', '100', '--max-visits', '20',
            '--extends', '2', '--initial-value-delta', '0.02', '--initial-white-only',
            '--pucb-min-visits-rate', '0.2',
        ]):
            args = parse_args()
        self.assertEqual((args.max_visits, args.cache_size), (100, 100))
        self.assertEqual(args.extends, 2)
        self.assertTrue(args.initial_white_only)
        engine = USIEngine(Mock(), threads=1)
        for option in ('Extends', 'MaxVisits', 'InitialValueDelta',
                       'InitialWhiteOnly', 'PucbMinVisitsRate'):
            self.assertIn(option, engine.options)
        self.assertNotIn('Playouts', engine.options)
        with patch.object(sys, 'argv', ['run.py', 'probe.pt', '--playouts', '1']), \
                patch('sys.stderr', new_callable=io.StringIO), self.assertRaises(SystemExit):
            parse_args()
