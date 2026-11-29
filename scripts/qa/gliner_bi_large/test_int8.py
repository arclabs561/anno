"""Reject FP32 files renamed as quantized, including unused integer initializers."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
from onnx import TensorProto, helper

from replay import integer_weight_matmuls


class QuantizedGraph(unittest.TestCase):
    def test_requires_integer_operator_consuming_the_weight(self):
        weight = helper.make_tensor("weight", TensorProto.UINT8, [1, 1], [5])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model_quantized.onnx"
            for op, operand, valid in [("MatMulInteger", "weight", True),
                                       ("MatMul", "weight", False),
                                       ("MatMulInteger", "other", False)]:
                with self.subTest(op=op, operand=operand):
                    node = helper.make_node(op, ["x", operand], ["out"])
                    graph = helper.make_graph([node], "precision", [], [], [weight])
                    onnx.save(helper.make_model(graph), str(path))
                    if valid:
                        self.assertEqual(integer_weight_matmuls(path), 1)
                    else:
                        with self.assertRaisesRegex(ValueError, "No integer matrix multiplications"):
                            integer_weight_matmuls(path)
