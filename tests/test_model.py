import unittest
import torch
from models.model import MyModel


class TestMyModel(unittest.TestCase):
    def setUp(self):
        self.model = MyModel(input_dim=10, output_dim=1, learning_rate=0.01)
        self.test_input = torch.randn(5, 10)  # Batch of 5, input dimension 10

    def test_forward_pass(self):
        # Test the forward pass for expected dimensions
        output = self.model(self.test_input)
        self.assertEqual(output.size(), (5, 1))  # Expect batch of 5, output dimension 1

    def test_training_step(self):
        # Assuming a dummy batch
        batch = (self.test_input, torch.randn(5, 1))  # Random target values
        loss = self.model.training_step(batch, batch_idx=0)
        self.assertIsInstance(loss, torch.Tensor)  # Check if output is a tensor
        self.assertTrue(
            loss.requires_grad
        )  # Check if tensor is part of the computation graph


if __name__ == "__main__":
    unittest.main()
