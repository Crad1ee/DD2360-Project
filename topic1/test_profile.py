import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from analyse import HERE, projection, counters, training, kernels, run


class ProfileTests(unittest.TestCase):
    def test_tables(self):
        with TemporaryDirectory() as dest:
            run(HERE/'t4',Path(dest))
            for path in (HERE/'tables').glob('*.csv'):
                self.assertEqual((Path(dest)/path.name).read_bytes(),path.read_bytes())

    def test_missing_cast(self):
        src = (HERE/'t4/w4-stats.csv').read_text()
        with self.assertRaises(ValueError):
            projection(src.replace(',180,3.0,',',179,3.0,',1),4)

    def test_wrong_launch(self):
        src = (HERE/'t4/w4-stats.csv').read_text()
        with self.assertRaises(ValueError):
            kernels(src.replace(',240,1027618.8',',239,1027618.8'),4)

    def test_missing_step(self):
        src = (HERE/'t4/4a.txt').read_text()
        with self.assertRaises(ValueError):
            training(src.replace('step   13/', 'step   14/'),4)

    def test_wrong_nvtx(self):
        src = (HERE/'t4/w0-ncu.txt').read_text()
        with self.assertRaises(ValueError):
            counters(src.replace('<2,up>','<2,down>'),0)

    def test_notebook_matches_scripts(self):
        nb = json.loads((HERE/'DD2360_Topic1.ipynb').read_text())
        code = ''.join(nb['cells'][1]['source'])
        compile(code, 'colab', 'exec')
        for script in ('collect.sh','instrument.py'):
            self.assertIn((HERE/script).read_text(),code)


if __name__ == '__main__':
    unittest.main()
