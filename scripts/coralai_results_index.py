"""Read-only index of every saved result in the repository.

The "All results" tab of the desktop workbench uses this module so that every
week's output (not only the few archives other tabs load) can be browsed.
Nothing here simulates, downloads or writes; it only lists and previews files.
"""
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]

# Top-level repository folders that hold saved outputs: (folder, label for non-week folders).
SOURCES = (('results', None), ('illumination_results', 'JAX search archives'), ('docs', 'Guides'))

TEXT_SUFFIXES = {'.md', '.txt', '.json', '.csv', '.tsv', '.log', '.yaml', '.yml', '.py', '.cmd', '.sh', '.cfg', '.lock'}
IMAGE_SUFFIXES = {'.png', '.gif', '.jpg', '.jpeg', '.bmp'}
TABLE_SUFFIXES = {'.csv', '.tsv'}
OVERVIEW_NAMES = ('README.md', 'readme.md', 'README.txt', 'README', 'summary.json')

MAX_TEXT_BYTES = 200_000     # larger files are previewed from the top only
MAX_TABLE_ROWS = 200
MAX_COLUMN_WIDTH = 28
MAX_CHILDREN = 1500          # per folder in the tree; the rest is reported, not hidden silently

# Folders that other tabs already load. Everything else is browsable only here.
OTHER_TABS = {
    'results/week14/shared_three_mode_study_20261205': 'World galleries, Compare, Simulation presets',
    'results/week14/shared_three_mode_secondary_20261206': 'Compare (measurements)',
    'results/week14/original_coralai_illumination_smoke_20261205': 'World galleries, Compare, Simulation presets',
    'results/week14/food_geometry_pilot_20261202': 'Simulation presets (food shapes only)',
    'results/week14/spiral_food_pilot_20261202': 'Simulation presets (food shapes only)',
    'results/optional/atlas_validation': 'World galleries',
    **{f'illumination_results/test{i}': 'World galleries' for i in range(1, 6)},
}


@dataclass(frozen=True)
class Entry:
    path: Path
    rel: str          # repository-relative, forward slashes (also the tree id)
    group: str        # tree heading, e.g. "Week 14"
    is_dir: bool

    @property
    def name(self):
        return self.path.name

    @property
    def other_tabs(self):
        return OTHER_TABS.get(self.rel)


def group_for(source, parts, label=None):
    """Return (sort key, heading) for the first folder level below a source."""
    if source == 'results' and parts:
        match = re.fullmatch(r'week(\d+)', parts[0])
        if match:
            return (int(match.group(1)), f'Week {int(match.group(1))}')
        if parts[0] == 'optional':
            return (900, 'Optional extras')
        return (950, parts[0])
    return (1000 + [name for name, _ in SOURCES].index(source), label or source)


def kind_of(path):
    suffix = Path(path).suffix.lower()
    if suffix in IMAGE_SUFFIXES:
        return 'image'
    if suffix in TABLE_SUFFIXES:
        return 'table'
    if suffix in TEXT_SUFFIXES or Path(path).name in {'README', 'LICENSE'}:
        return 'text'
    return 'binary'


def list_children(folder, limit=MAX_CHILDREN):
    """Folders first, then files, each alphabetical. Returns (paths, number_not_shown)."""
    folder = Path(folder)
    try:
        with os.scandir(folder) as scan:
            items = [(not item.is_dir(follow_symlinks=False), item.name.lower(), Path(item.path)) for item in scan]
    except OSError:
        return [], 0
    items.sort()
    paths = [path for _, _, path in items]
    return paths[:limit], max(0, len(paths) - limit)


def discover(root=ROOT):
    """Group every saved-output folder and loose file by week, in week order.

    Returns [(heading, [Entry, ...])]. Missing source folders are skipped.
    """
    root = Path(root)
    found = {}
    for source, label in SOURCES:
        base = root / source
        if not base.is_dir():
            continue
        if source == 'results':
            # results/weekN/<folder>: the week is the heading, its contents are the entries.
            for week in list_children(base)[0]:
                if week.is_dir():
                    key = group_for(source, [week.name])
                    for child in list_children(week)[0]:
                        found.setdefault(key, []).append(make_entry(root, child, key[1]))
                else:
                    key = group_for(source, [week.name])
                    found.setdefault(key, []).append(make_entry(root, week, key[1]))
        else:
            key = group_for(source, [], label)
            for child in list_children(base)[0]:
                found.setdefault(key, []).append(make_entry(root, child, key[1]))
    return [(key[1], entries) for key, entries in sorted(found.items())]


def make_entry(root, path, group):
    return Entry(path, Path(path).relative_to(root).as_posix(), group, Path(path).is_dir())


def find_overview(folder):
    """The README or summary that best introduces a folder, or None."""
    for name in OVERVIEW_NAMES:
        candidate = Path(folder) / name
        if candidate.is_file():
            return candidate
    return None


def read_head(path, limit=MAX_TEXT_BYTES):
    with open(path, 'rb') as stream:
        data = stream.read(limit + 1)
    return data[:limit].decode('utf-8', errors='replace'), len(data) > limit


def preview_text(path):
    """Text of a file; JSON is re-indented when it fits. Large files show their start."""
    text, truncated = read_head(path)
    if Path(path).suffix.lower() == '.json' and not truncated:
        try:
            text = json.dumps(json.loads(text), indent=2)
        except ValueError:
            pass
    if truncated:
        size = Path(path).stat().st_size
        text += f'\n\n[Showing the first {MAX_TEXT_BYTES:,} of {size:,} bytes.]'
    return text


def format_table(rows, max_rows=MAX_TABLE_ROWS, width=MAX_COLUMN_WIDTH):
    columns = max((len(row) for row in rows), default=0)
    clipped = [[(cell if len(cell) <= width else cell[:width - 1] + '~') for cell in row] + [''] * (columns - len(row))
               for row in rows[:max_rows + 1]]
    widths = [max((len(row[i]) for row in clipped), default=0) for i in range(columns)]
    lines = ['  '.join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip() for row in clipped]
    if len(clipped) > 1:
        lines.insert(1, '  '.join('-' * w for w in widths))
    return '\n'.join(lines)


def preview_table(path):
    """Aligned text for a CSV/TSV: header plus up to MAX_TABLE_ROWS rows."""
    text, truncated = read_head(path)
    delimiter = '\t' if Path(path).suffix.lower() == '.tsv' else ','
    rows = list(csv.reader(text.splitlines(), delimiter=delimiter))
    if truncated and rows:
        rows.pop()  # last line may be cut mid-row
    body = format_table(rows)
    notes = []
    if len(rows) > MAX_TABLE_ROWS + 1 or truncated:
        notes.append(f'Showing the first {min(len(rows) - 1, MAX_TABLE_ROWS)} data rows; open the file for the rest.')
    return body + ('\n\n[' + ' '.join(notes) + ']' if notes else '')


def preview(path):
    """Return (kind, text) for a file; image and binary files carry a short note instead of text."""
    path = Path(path)
    kind = kind_of(path)
    size = path.stat().st_size
    if kind == 'text':
        return kind, preview_text(path)
    if kind == 'table':
        return kind, preview_table(path)
    if kind == 'image':
        return kind, f'{path.name} ({size:,} bytes)'
    return kind, f'{path.name} is a binary data file ({size:,} bytes). It is part of the saved result but is not shown here.'


def describe_folder(folder):
    """Plain-text introduction for a folder: other-tab note, overview file text, then its contents."""
    folder = Path(folder)
    children, hidden = list_children(folder)
    folders = sum(1 for child in children if child.is_dir())
    lines = [f'{folder.name}: {folders} folder(s), {len(children) - folders} file(s)'
             + (f' (plus {hidden} more not listed)' if hidden else '')]
    overview = find_overview(folder)
    if overview:
        lines += ['', f'--- {overview.name} ---', preview_text(overview)]
    else:
        lines += ['', 'No README or summary in this folder. Open an item on the left to read it.']
    return '\n'.join(lines)
