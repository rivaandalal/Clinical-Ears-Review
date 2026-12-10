import unittest
import numpy as np
from clinical_ears.context import summarize_pretrained


class ContextTests(unittest.TestCase):
    def test_original_independent_sigmoid_outputs_never_normalized(self):
        x=np.zeros((2,521),np.float32)
        x[0,37]=.8;x[1,37]=.9;x[1,514]=.7;x[0,0]=.6
        result=summarize_pretrained(x)
        self.assertAlmostEqual(result['Wheeze'],.9)
        self.assertAlmostEqual(result['White noise'],.7)
        self.assertGreater(sum(result.values()),1)

    def test_reject_wrong_taxonomy_width_or_invalid_values(self):
        for x in (np.zeros((2,4)),np.full((1,521),np.nan),np.full((1,521),1.1)):
            with self.assertRaises(ValueError):summarize_pretrained(x)


if __name__=='__main__':unittest.main()
