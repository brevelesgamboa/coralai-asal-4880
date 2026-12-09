"""Tests for the read-only 'All results' index (no Tk, no simulation)."""

import json
from pathlib import Path
import tempfile
import unittest

from scripts import coralai_results_index as index


def make(root, relative, text='x'):
    path = Path(root) / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


class DiscoverTests(unittest.TestCase):
    def test_weeks_sort_numerically_and_everything_is_listed(self):
        with tempfile.TemporaryDirectory() as tmp:
            for rel in ['results/week10/b/x.txt', 'results/week2/a/x.txt', 'results/week9/loose.json',
                        'results/optional/atlas_validation/x.txt', 'illumination_results/test1/pop.pkl',
                        'illumination_results/res.py', 'docs/guide.md']:
                make(tmp, rel)
            groups = index.discover(tmp)
            headings = [heading for heading, _ in groups]
            self.assertEqual(headings, ['Week 2', 'Week 9', 'Week 10', 'Optional extras', 'JAX search archives', 'Guides'])
            listed = {entry.rel for _, entries in groups for entry in entries}
            self.assertEqual(listed, {'results/week2/a', 'results/week9/loose.json', 'results/week10/b',
                                      'results/optional/atlas_validation', 'illumination_results/test1',
                                      'illumination_results/res.py', 'docs/guide.md'})
            kinds = {entry.rel: entry.is_dir for _, entries in groups for entry in entries}
            self.assertTrue(kinds['results/week2/a'])
            self.assertFalse(kinds['results/week9/loose.json'])

    def test_missing_sources_are_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(index.discover(tmp), [])

    def test_children_are_capped_but_the_remainder_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i in range(5):
                make(tmp, f'many/f{i}.txt')
            shown, hidden = index.list_children(Path(tmp) / 'many', limit=3)
            self.assertEqual((len(shown), hidden), (3, 2))

    def test_folders_come_before_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            make(tmp, 'a_file.txt')
            make(tmp, 'z_folder/inner.txt')
            shown, _ = index.list_children(tmp)
            self.assertEqual([path.name for path in shown], ['z_folder', 'a_file.txt'])


class RepositoryTests(unittest.TestCase):
    """Run against this checkout: nothing saved under results/ may be unreachable."""

    def test_every_results_folder_is_listed(self):
        results = index.ROOT / 'results'
        if not results.is_dir():
            self.skipTest('no results folder in this checkout')
        expected = {child.relative_to(index.ROOT).as_posix()
                    for week in results.iterdir() if week.is_dir() for child in week.iterdir()}
        listed = {entry.rel for _, entries in index.discover(index.ROOT) for entry in entries}
        self.assertEqual(expected - listed, set())

    def test_other_tab_notes_point_at_real_folders(self):
        if not (index.ROOT / 'results').is_dir():
            self.skipTest('no results folder in this checkout')
        missing = [rel for rel in index.OTHER_TABS if not (index.ROOT / rel).exists()]
        self.assertEqual(missing, [])


class PreviewTests(unittest.TestCase):
    def test_json_is_reindented(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = make(tmp, 'a.json', json.dumps({'a': 1, 'b': [1, 2]}))
            self.assertIn('\n  "a": 1', index.preview_text(path))

    def test_large_text_shows_start_and_says_so(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = make(tmp, 'big.txt', 'y' * (index.MAX_TEXT_BYTES + 50))
            text = index.preview_text(path)
            self.assertIn('Showing the first', text)
            self.assertLess(len(text), index.MAX_TEXT_BYTES + 200)

    def test_table_is_aligned_with_header_rule(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = make(tmp, 't.csv', 'name,value\nalpha,1\nbeta,22\n')
            lines = index.preview_table(path).splitlines()
            self.assertEqual(lines[0].split(), ['name', 'value'])
            self.assertTrue(set(lines[1]) <= {'-', ' '})
            self.assertEqual(lines[3].split(), ['beta', '22'])

    def test_table_rows_are_capped_with_a_note(self):
        with tempfile.TemporaryDirectory() as tmp:
            body = 'n\n' + '\n'.join(str(i) for i in range(index.MAX_TABLE_ROWS + 30)) + '\n'
            text = index.preview_table(make(tmp, 't.csv', body))
            self.assertIn('Showing the first', text)
            self.assertNotIn(str(index.MAX_TABLE_ROWS + 25), text.split('[')[0])

    def test_binary_and_image_are_named_not_dumped(self):
        with tempfile.TemporaryDirectory() as tmp:
            blob = Path(tmp) / 'pop.pkl'
            blob.write_bytes(b'\x00\x01\x02')
            kind, text = index.preview(blob)
            self.assertEqual(kind, 'binary')
            self.assertIn('binary data file', text)
            self.assertEqual(index.kind_of('a/b.PNG'), 'image')
            self.assertEqual(index.kind_of('a/b.csv'), 'table')

    def test_folder_overview_prefers_readme_then_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'run'
            make(folder, 'summary.json', '{"k": 1}')
            self.assertEqual(index.find_overview(folder).name, 'summary.json')
            make(folder, 'README.md', '# Hello\nbody')
            self.assertEqual(index.find_overview(folder).name, 'README.md')
            self.assertIn('Hello', index.describe_folder(folder))

    def test_folder_without_overview_says_so(self):
        with tempfile.TemporaryDirectory() as tmp:
            make(tmp, 'run/a.txt')
            self.assertIn('No README or summary', index.describe_folder(Path(tmp) / 'run'))


if __name__ == '__main__':
    unittest.main()
