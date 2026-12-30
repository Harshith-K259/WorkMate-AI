
import unittest

from src.learning.learning_activity_generator import (
    distribute_marks,
)


class RubricAllocationEdgeCaseTests(unittest.TestCase):

    def test_boolean_total_marks_rejected(self):
        with self.assertRaises(ValueError):
            distribute_marks(True, 1)

    def test_boolean_criterion_count_rejected(self):
        with self.assertRaises(ValueError):
            distribute_marks(100, True)

    def test_float_total_marks_rejected(self):
        with self.assertRaises(ValueError):
            distribute_marks(100.5, 2)

    def test_float_criterion_count_rejected(self):
        with self.assertRaises(ValueError):
            distribute_marks(100, 2.5)

    def test_string_total_marks_rejected(self):
        with self.assertRaises(ValueError):
            distribute_marks("100", 2)

    def test_string_criterion_count_rejected(self):
        with self.assertRaises(ValueError):
            distribute_marks(100, "2")

    def test_zero_criterion_count_rejected(self):
        with self.assertRaises(ValueError):
            distribute_marks(100, 0)

    def test_negative_criterion_count_rejected(self):
        with self.assertRaises(ValueError):
            distribute_marks(100, -1)

    def test_insufficient_marks_rejected(self):
        with self.assertRaises(ValueError):
            distribute_marks(2, 3)

    def test_valid_integer_distribution(self):
        self.assertEqual(
            distribute_marks(80, 3),
            [27, 27, 26]
        )


if __name__ == "__main__":
    unittest.main()
