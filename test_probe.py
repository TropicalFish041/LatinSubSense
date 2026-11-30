import tempfile
import unittest
from pathlib import Path
from probe import mine, read_rows, exact_piece, word_pieces


class ProbeTest(unittest.TestCase):
    def test_alignment(self):
        self.assertEqual(exact_piece([(0, 0), (0, 6), (6, 7)], 6, 7), 2)
        self.assertIsNone(exact_piece([(0, 0), (0, 7)], 6, 7))
        self.assertIsNone(exact_piece([(0, 0), (0, 1), (1, 2)], 0, 2))

    def test_word_coverage(self):
        self.assertEqual(word_pieces([(0, 0), (0, 6), (6, 7)], 0, 7), [1, 2])
        self.assertEqual(word_pieces([(0, 5), (6, 7)], 0, 7), [])
        self.assertEqual(word_pieces([(0, 8)], 0, 7), [])

    def test_mining(self):
        text = ('1\tcorpora\tcorpus\tNOUN\t_\tCase=Nom|Gender=Neut|Number=Plur\t2\tnsubj\t_\t_\n'
                '2\trecurrunt\trecurro\tVERB\t_\t_\t0\troot\t_\t_\n\n')
        with tempfile.TemporaryDirectory() as d:
            source = Path(d) / 'fixture.conllu'
            output = Path(d) / 'contexts.csv'
            source.write_text(text, encoding='utf-8')
            mine([source], output)
            rows = list(read_rows(output, 'case'))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['sentence'][rows[0]['target_start']:rows[0]['target_end']], 'a')
            self.assertEqual(list(read_rows(output, 'prefix')), [])
            self.assertIn('recurro', output.read_text(encoding='utf-8'))


if __name__ == '__main__':
    unittest.main()
