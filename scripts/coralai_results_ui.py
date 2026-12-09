"""'All results' tab: browse every saved output in the repository, read-only.

Other tabs load a fixed few archives. This one lists every week's results,
illumination archives and guides so nothing saved this semester is out of reach.
It never simulates, downloads or modifies files.
"""
import os
from pathlib import Path
import subprocess
import sys
import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageTk

from scripts import coralai_results_index as index

MAX_UPSCALE = 4


class ResultsBrowser(ttk.Frame):
    def __init__(self, parent, desktop, root=index.ROOT):
        super().__init__(parent)
        self.desktop, self.root = desktop, Path(root).resolve()
        self.loaded, self.photo, self.groups = False, None, []
        self.filter = tk.StringVar()
        self.status = tk.StringVar(value='Opening this tab lists every saved result in the repository.')
        self.title = tk.StringVar()
        ttk.Label(self, textvariable=self.status, wraplength=1800).pack(fill='x')
        pane = ttk.Panedwindow(self, orient='horizontal')
        pane.pack(fill='both', expand=True)
        left, right = ttk.Frame(pane), ttk.Frame(pane)
        pane.add(left, weight=3)
        pane.add(right, weight=7)

        ttk.Label(left, text='Filter by name').pack(anchor='w')
        entry = tk.Entry(left, textvariable=self.filter)
        entry.pack(fill='x')
        entry.bind('<Return>', lambda event: desktop.safe(self.fill))
        ttk.Button(left, text='Filter list', command=lambda: desktop.safe(self.fill)).pack(fill='x')
        ttk.Button(left, text='Reload from disk', command=lambda: desktop.safe(self.reload)).pack(fill='x')
        ttk.Button(left, text='Open selected in file explorer', command=lambda: desktop.safe(self.open_external)).pack(fill='x')
        holder = ttk.Frame(left)
        holder.pack(fill='both', expand=True, pady=(4, 0))
        self.tree = ttk.Treeview(holder, show='tree', selectmode='browse')
        scroll = ttk.Scrollbar(holder, orient='vertical', command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right', fill='y')
        self.tree.pack(side='left', fill='both', expand=True)
        self.tree.bind('<<TreeviewSelect>>', lambda event: desktop.safe(self.show))
        self.tree.bind('<<TreeviewOpen>>', lambda event: desktop.safe(self.expand))

        ttk.Label(right, textvariable=self.title, wraplength=1200).pack(fill='x')
        body = ttk.Frame(right)
        body.pack(fill='both', expand=True)
        self.body = body
        self.text = tk.Text(body, wrap='none', state='disabled')
        ysb = ttk.Scrollbar(body, orient='vertical', command=self.text.yview)
        xsb = ttk.Scrollbar(body, orient='horizontal', command=self.text.xview)
        self.text.configure(yscrollcommand=ysb.set, xscrollcommand=xsb.set)
        self.image_label = ttk.Label(body, anchor='center')
        self.text_widgets = (ysb, xsb)
        desktop._mono_texts.append(self.text)
        self.show_text('Select a week, folder or file on the left.')
        self.bind('<Map>', lambda event: self.first_show())

    # ----- listing -----
    def first_show(self):
        if not self.loaded:
            self.desktop.safe(self.reload)

    def reload(self):
        self.groups = index.discover(self.root)
        self.loaded = True
        self.fill()

    def fill(self):
        needle = self.filter.get().strip().lower()
        self.tree.delete(*self.tree.get_children())
        folders = files = 0
        for heading, entries in self.groups:
            shown = [entry for entry in entries if not needle or needle in entry.name.lower() or needle in heading.lower()]
            if not shown:
                continue
            node = self.tree.insert('', 'end', iid='group:' + heading, text=f'{heading}  ({len(shown)})', open=bool(needle))
            for entry in shown:
                self.add_entry(node, entry.rel, entry.name, entry.is_dir, entry.other_tabs)
                folders += entry.is_dir
                files += not entry.is_dir
        total = sum(len(entries) for _, entries in self.groups)
        self.status.set(f'{total} saved folders/files in {len(self.groups)} groups; showing {folders + files}. '
                        'Items marked "also in" are loaded by another tab too; everything can be read here. Read-only.')

    def add_entry(self, parent, rel, name, is_dir, other_tabs=None):
        label = name + (f'    [also in: {other_tabs}]' if other_tabs else '')
        self.tree.insert(parent, 'end', iid=rel, text=label)
        if is_dir:
            self.tree.insert(rel, 'end', iid=rel + '#pending', text='...')

    def expand(self):
        rel = self.tree.focus()
        pending = rel + '#pending'
        if not rel or not self.tree.exists(pending):
            return
        self.tree.delete(pending)
        children, hidden = index.list_children(self.path_for(rel))
        for child in children:
            child_rel = child.relative_to(self.root).as_posix()
            self.add_entry(rel, child_rel, child.name, child.is_dir(), index.OTHER_TABS.get(child_rel))
        if hidden:
            self.tree.insert(rel, 'end', iid=rel + '#more', text=f'... {hidden} more not listed (open the folder in the file explorer)')

    def path_for(self, rel):
        path = (self.root / rel).resolve()
        if path != self.root and not path.is_relative_to(self.root):
            raise ValueError('That path is outside the repository')
        return path

    # ----- preview -----
    def selected(self):
        chosen = self.tree.selection()
        return chosen[0] if chosen else None

    def show(self):
        iid = self.selected()
        if not iid or iid.endswith(('#pending', '#more')):
            return
        if iid.startswith('group:'):
            count = len(self.tree.get_children(iid))
            self.title.set(iid[len('group:'):])
            self.show_text(f'{count} item(s). Click the arrow to expand, then select a folder to read its README or summary.')
            return
        path = self.path_for(iid)
        note = index.OTHER_TABS.get(iid)
        self.title.set(iid + (f'\nAlso shown in: {note}' if note else '\nShown only in this tab'))
        if path.is_dir():
            self.show_text(index.describe_folder(path))
            return
        kind, text = index.preview(path)
        if kind == 'image':
            self.show_image(path, text)
        else:
            self.show_text(text)

    def show_text(self, content):
        self.image_label.pack_forget()
        if not self.text.winfo_ismapped():
            for widget, side, fill in ((self.text_widgets[0], 'right', 'y'), (self.text_widgets[1], 'bottom', 'x')):
                widget.pack(side=side, fill=fill)
            self.text.pack(side='left', fill='both', expand=True)
        self.text.configure(state='normal')
        self.text.delete('1.0', 'end')
        self.text.insert('1.0', content)
        self.text.configure(state='disabled')
        self.text.yview_moveto(0)

    def show_image(self, path, caption):
        for widget in (*self.text_widgets, self.text):
            widget.pack_forget()
        with Image.open(path) as source:
            source.seek(0)  # animated GIFs show their first frame
            picture = source.convert('RGB')
        self.update_idletasks()
        width, height = max(self.body.winfo_width(), 300) - 8, max(self.body.winfo_height(), 300) - 8
        scale = min(width / picture.width, height / picture.height)
        if scale < 1:
            picture = picture.resize((max(1, int(picture.width * scale)), max(1, int(picture.height * scale))), Image.LANCZOS)
        elif scale > 1.5:  # small saved frames: enlarge without blurring cells
            factor = min(MAX_UPSCALE, int(scale))
            picture = picture.resize((picture.width * factor, picture.height * factor), Image.NEAREST)
        self.photo = ImageTk.PhotoImage(picture)
        self.image_label.configure(image=self.photo)
        self.image_label.pack(fill='both', expand=True)
        self.title.set(self.title.get() + f'\n{caption}')

    def open_external(self):
        iid = self.selected()
        if not iid or iid.startswith('group:') or iid.endswith(('#pending', '#more')):
            raise ValueError('Select a folder or file first')
        path = self.path_for(iid)
        if hasattr(os, 'startfile'):
            os.startfile(path)  # Windows
        elif sys.platform == 'darwin':
            subprocess.Popen(['open', str(path)])
        else:
            subprocess.Popen(['xdg-open', str(path)])
