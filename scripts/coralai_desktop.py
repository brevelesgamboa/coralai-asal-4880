"""Event-driven native workbench. One launcher, existing backend subprocess APIs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import time
import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageTk
from scripts.coralai_gui_fonts import Typography, saved_scale, store_scale
from scripts.coralai_gui_controls import EntryField, ImageCache, ScrollPanel, integer, target
from scripts.coralai_workbench import (Workbench, ROOT, RAW, configuration, read_json,
                                      atomic_json, MEASUREMENTS, digest, validate_shape_for_config)
from scripts.coralai_atlas import AtlasLibrary, demo_spec, validate_budget
from scripts.coralai_atlas_jobs import AtlasJobs
from scripts.coralai_gui_display import (derived_display, DISPLAY_LEGEND, HSV_DISPLAY_LEGEND,
                                        export_display, export_contact_sheet)


ATLAS_VIEW_CHOICES = (
    'Derived: High-contrast HSV colonies',
    'Derived: Min/Max R-energy G-infra B-ID',
    'Recorded: Binary scoring mask (224x224)',
)
LIVE_VIEW_CHOICES = (
    'Derived: High-contrast HSV colonies',
    'Derived: R-energy G-infra B-rotation',
    'Binary occupancy scoring view',
)


def detect_initial_ui_scale(root, requested):
    """Return an explicit UI scale or pick a readable default on Fedora/HiDPI screens."""
    if requested is not None:
        return float(requested)
    try:
        tk_scaling = float(root.tk.call('tk', 'scaling'))
        screen_w = int(root.winfo_screenwidth())
        screen_h = int(root.winfo_screenheight())
    except tk.TclError:
        return 1.25
    if screen_w >= 2200 or screen_h >= 1300 or tk_scaling < 1.15:
        return 1.25
    return 1.15


class Desktop:
    def __init__(self, root, args):
        self.root, self.args = root, args
        self.model, self.jobs = Workbench(), AtlasJobs()
        self.library = AtlasLibrary(self.model.catalog)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='saved-artifacts')
        self.futures, self.fields, self.search_fields = [], [], []
        self._mono_texts, self._scaled_combos = [], []
        self.cache = ImageCache(48)
        self.thumb_cache = ImageCache(256)
        self.atlas = self.entry = self.image = self.photo = self.display_provenance = None
        self.thumb_photos = {}
        self.entry_thumb_tokens = {}
        self.recent_run_records = []
        self.preview_token = self.frame_stamp = self.frame_update = None
        self.live_state = None
        self.live_static_image = None
        self.closing = self.busy = self.thumb_inflight = self.thumb_rescan = False
        self.preview_generation = self.archive_generation = 0
        self.ui_seconds = []
        self.worker_poll_time=0.
        self.last_sim = (time.monotonic(), 0)
        self.sim_samples = [self.last_sim]
        self.spec = demo_spec()
        self.active_search_plan = None
        self.target_settings = {'prompt': 'branching colonies'}
        self.source = 'recorded'
        self.loaded_label = self.model.catalog.presets[1].label if len(self.model.catalog.presets) > 1 else 'Default config'
        self.pending_modified = False
        self._last_job_log_tail = None
        self._last_completed_job = None
        self._last_terminal_run = None
        self._warmup_ticks = 0
        if args.config:
            self.model.pending = configuration(read_json(args.config))
            self.model.provenance = {'configuration_source': str(args.config.resolve()), 'sha256': digest(args.config)}
            self.loaded_label = f'Config file: {Path(args.config).name}'
        root.title('Coralai workbench')
        if args.dpi_scale:
            root.tk.call('tk', 'scaling', args.dpi_scale)
        ratio=max(1.,float(root.tk.call('tk','scaling'))/(96/72))
        # Window dimensions are logical pixels, like the font-size control.
        # Scaling fonts alone made tabs disappear in a small physical window.
        width=min(round(args.window_size[0]*ratio),round(root.winfo_screenwidth()*.95))
        height=min(round(args.window_size[1]*ratio),round(root.winfo_screenheight()*.9))
        root.geometry(f'{width}x{height}')
        root.minsize(min(round(960*ratio),width),min(round(640*ratio),height))
        self.style = ttk.Style(root)
        self.typography = Typography(root, self.style)
        self.preferences_path = getattr(args, "preferences", None) or RAW / "ui_preferences.json"
        root.option_add('*Entry.insertBackground', '#1660bb')
        root.option_add('*Entry.insertWidth', 2)
        self.current_ui_scale = detect_initial_ui_scale(root, getattr(args, 'ui_scale', None))
        if getattr(args, 'ui_scale', None) is None:
            self.current_ui_scale = saved_scale(self.preferences_path, self.current_ui_scale)
        self.message = tk.StringVar(root, 'Choose a preset or saved archive. Start always creates a new execution.')
        self.status_text = tk.StringVar(root, 'Ready')
        top_bar = ttk.Frame(root)
        top_bar.pack(fill='x', padx=6, pady=(4, 2))
        ttk.Label(top_bar, textvariable=self.status_text, style='Status.TLabel',width=1).pack(side='left', fill='x', expand=True)
        ttk.Label(top_bar, text='Text size:').pack(side='left', padx=(8, 4))
        self.ui_scale_var = tk.StringVar(root, value=f'{round(self.current_ui_scale * 100)}%')
        self.ui_scale_combo = ttk.Combobox(top_bar, textvariable=self.ui_scale_var, state='readonly',
                                           width=6, values=['100%', '125%', '150%', '175%'])
        self.ui_scale_combo.pack(side='right')
        self.ui_scale_combo.bind('<<ComboboxSelected>>', lambda _event: self.change_ui_scale())
        self._scaled_combos.append(self.ui_scale_combo)
        from scripts.coralai_exports import ExportPanel
        self.exports=ExportPanel(self)
        ttk.Button(top_bar,text='Exports',command=self.exports.show).pack(side='right',padx=4)
        self.book = ttk.Notebook(root)
        self.book.pack(fill='both', expand=True)
        self.run_tab, self.atlas_tab, self.launch_tab, self.study_tab = [ttk.Frame(self.book) for _ in range(4)]
        for tab, label in zip((self.run_tab,self.atlas_tab,self.launch_tab,self.study_tab),
                              ('Run original Coralai','Browse atlases','Create / search','Study / measurements')):
            self.book.add(tab, text=label)
        self.make_run()
        self.make_atlas()
        self.make_launch()
        self.make_study()
        from scripts.coralai_food_editor import FoodEditor
        self.food_editor = FoodEditor(self.book, self)
        self.book.add(self.food_editor, text='Food designer')
        from scripts.coralai_comparison_ui import ComparisonWorkspace
        self.comparison=ComparisonWorkspace(self.book,self)
        self.book.add(self.comparison,text='Compare')
        self.apply_ui_scale(self.current_ui_scale)
        self.message_label = ttk.Label(root, textvariable=self.message, wraplength=1200)
        self.message_label.pack(fill='x', padx=6, pady=3)
        root.bind('<Configure>', lambda e: self._set_wrap((self.message_label,), max(320, e.width - 24)) if e.widget is root else None, add='+')
        # No application key shortcuts. Native Entry/Treeview bindings own input.
        root.protocol('WM_DELETE_WINDOW', self.close)
        self.book.select({'run':self.run_tab, 'atlases':self.atlas_tab, 'launch':self.launch_tab,
                          'study':self.study_tab, 'measurements':self.study_tab, 'food':self.food_editor, 'compare':self.comparison}.get(args.tab,self.run_tab))
        self.root.after(16, self.poll)

    def _set_wrap(self, labels, width):
        for lbl in labels:
            if getattr(lbl, '_wrap_w', None) != width:
                lbl._wrap_w = width
                lbl.configure(wraplength=width)

    def apply_ui_scale(self, scale):
        """All widget families share named fonts; changing scale preserves drafts."""
        self.current_ui_scale = max(.75, min(2., float(scale)))
        fonts = self.typography.apply(self.current_ui_scale)
        editor_fields = self.food_editor.fields if hasattr(self, 'food_editor') else []
        for field in (*self.fields, *self.search_fields, *editor_fields):
            field.apply_scale(fonts['entry'], error_wrap=round(420*fonts['unit']))
        if hasattr(self, 'food_editor'):
            self.food_editor.apply_scale(fonts)
        for widget in self._mono_texts:
            widget.configure(font=fonts['mono'])
        for combo in self._scaled_combos:
            combo.configure(font=fonts['body'])

    def change_ui_scale(self):
        raw = self.ui_scale_var.get().strip().rstrip('%')
        try:
            scale = float(raw) / 100.0
        except ValueError:
            return
        self.apply_ui_scale(scale)
        store_scale(self.preferences_path, self.current_ui_scale)
        self.message.set(f'UI text size set to {round(self.current_ui_scale * 100)}%.')

    def safe(self, action):
        try:
            return action()
        except Exception as error:
            self.message.set(str(error))
            return None

    def async_call(self, action, done):
        self.futures.append((self.pool.submit(action), done))

    def button(self, parent, label, action):
        button = ttk.Button(parent, text=label, command=lambda:self.safe(action))
        button.pack(fill='x', pady=2)
        return button

    def tree(self, parent, height=12, thumbnails=False):
        frame = ttk.Frame(parent); frame.pack(fill='both', expand=True)
        tree = ttk.Treeview(frame, show='tree', selectmode='browse', height=height)
        scroll = ttk.Scrollbar(frame, command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        tree.pack(side='left', fill='both', expand=True); scroll.pack(side='right',fill='y')
        # Native Treeview bindings handle wheel, press/release, arrows, Home/End,
        # PageUp/PageDown and selection. Coordinates stay within one toolkit.
        return tree

    def field(self, parent, label, value, parse, apply, collection, on_commit=None):
        field = EntryField(parent, label, value, parse, apply, on_commit=on_commit)
        field.pack(fill='x', pady=(2, 2))
        collection.append(field)
        return field

    def commit(self, fields):
        valid = [field.commit() for field in fields]
        if not all(valid):
            fields[valid.index(False)].entry.focus_set()
            raise ValueError('Correct the highlighted entry before starting or saving')

    def make_run(self):
        pane = ttk.Panedwindow(self.run_tab, orient='horizontal'); pane.pack(fill='both',expand=True)
        presets = ttk.Frame(pane); settings_panel = ScrollPanel(pane, width=420); view = ttk.Frame(pane)
        pane.add(presets,weight=2); pane.add(settings_panel,weight=3); pane.add(view,weight=5)
        settings = settings_panel.body
        ttk.Label(presets,text='Named configurations').pack(anchor='w')
        self.presets = self.tree(presets, height=10)
        groups = {}
        for index, preset in enumerate(self.model.catalog.presets):
            group = 'Food layouts at native geometry' if preset.label.startswith('Food:') else 'Verified original Coralai'
            if group not in groups: groups[group] = self.presets.insert('', 'end', text=group, open=True)
            self.presets.insert(groups[group], 'end', iid=f'p{index}', text=preset.label)
        self.presets.selection_set('p1')
        self.button(presets,'Load selected settings', self.load_preset)
        ttk.Label(presets, text='Recent new executions').pack(anchor='w', pady=(10, 2))
        self.recent_runs_tree = self.tree(presets, height=5)
        run_btns = ttk.Frame(presets); run_btns.pack(fill='x')
        ttk.Button(run_btns, text='Inspect run view', command=lambda: self.safe(self.inspect_recent_run)).pack(side='left', fill='x', expand=True, padx=(0, 2))
        ttk.Button(run_btns, text='Refresh runs', command=lambda: self.safe(self.refresh_recent_runs)).pack(side='left', fill='x', expand=True)

        pending_box = ttk.LabelFrame(settings, text='Pending configuration (used on Start)', style='Section.TLabelframe')
        pending_box.pack(fill='x', pady=(2, 6))
        self.transfer_notice = tk.StringVar(value=f'Loaded preset: {self.loaded_label}')
        self.transfer_label = ttk.Label(pending_box, textvariable=self.transfer_notice, style='Notice.TLabel', wraplength=380)
        self.transfer_label.pack(fill='x', padx=4, pady=(2, 2))
        self.pending_text = tk.StringVar()
        self.pending_label = ttk.Label(pending_box, textvariable=self.pending_text, style='Pending.TLabel', wraplength=380)
        self.pending_label.pack(fill='x', padx=4, pady=(0, 4))
        settings.bind('<Configure>', lambda e: self._set_wrap((self.transfer_label, self.pending_label), max(240, e.width - 28)) if e.widget is settings else None, add='+')

        on_edit = lambda ok: self.refresh_pending_summary(edited=True) if ok else None
        self.seed = self.field(settings,'Simulation seed',self.model.pending['seed'],integer(0,2**32-1),
            lambda value:self.model.pending.update(seed=value),self.fields, on_commit=on_edit)
        self.food_interval = self.field(settings,'Food move interval (0 off)',0,integer(0,2**31-1),
            lambda value:self.model.pending['env_options'].update(shift_interval=value),self.fields, on_commit=on_edit)
        self.food_cells = self.field(settings,'Food movement cells (+y, wraps)',1,integer(0,2**31-1),
            lambda value:self.model.pending['env_options'].update(shift_cells=value),self.fields, on_commit=on_edit)
        self.world_shape = self.field(settings,'Grid size (48, 100, 200, 400)',self.model.pending['shape'],
            lambda text: validate_shape_for_config(self.model.pending, integer(32, 512)(text)),
            lambda value:self.model.pending.update(shape=value),self.fields, on_commit=on_edit)
        self.steps = self.field(settings,'Updates (steps)',self.model.pending['steps'],integer(1,100000),
            lambda value:self.model.pending.update(steps=value),self.fields, on_commit=on_edit)
        self.mutation = tk.BooleanVar(value=self.model.pending['mutation_enabled'])
        ttk.Checkbutton(settings,text='Mutation enabled',variable=self.mutation,
                        command=lambda:(self.model.pending.update(mutation_enabled=self.mutation.get()),
                                        self.refresh_pending_summary(edited=True))).pack(anchor='w', pady=2)
        self.button(settings,'Start NEW execution',self.start_simulation)
        self.button(settings,'Pause',lambda:self.model.command('pause'))
        self.button(settings,'Resume',lambda:self.model.command('resume'))
        self.button(settings,'Stop / reset',self.stop_simulation)
        self.button(settings,'Save effective pending configuration',self.save_config)
        ttk.Label(settings, text='Live view mode:').pack(anchor='w', pady=(6, 0))
        self.live_view_mode = tk.StringVar(value=LIVE_VIEW_CHOICES[0])
        live_combo = ttk.Combobox(settings, textvariable=self.live_view_mode, state='readonly', values=list(LIVE_VIEW_CHOICES))
        live_combo.pack(fill='x', pady=(2, 4))
        live_combo.bind('<<ComboboxSelected>>', lambda _e: self.on_live_mode_change())
        self._scaled_combos.append(live_combo)
        self.live_scoring = tk.BooleanVar(value=False)
        self.button(settings,'Show live view',self.show_live)
        self.button(settings,'Export current live view',self.export_live)
        settings_panel.refresh_wheel()

        self.run_banner = tk.StringVar(value='No new execution started in this session yet. Press Start NEW execution to launch.')
        self.run_banner_label = ttk.Label(view, textvariable=self.run_banner, style='ActiveRun.TLabel', wraplength=650)
        self.run_banner_label.pack(fill='x')
        self.live_canvas = tk.Canvas(view,background='#101722',highlightthickness=0)
        self.live_canvas.pack(fill='both',expand=True)
        self.live_legend = ttk.Label(view,text='High-contrast HSV colony display; green background shows residual food energy.',wraplength=650)
        self.live_legend.pack(fill='x')
        view.bind('<Configure>', lambda e: self._set_wrap((self.run_banner_label, self.live_legend), max(240, e.width - 24)) if e.widget is view else None, add='+')
        self.live_canvas.bind('<Configure>',lambda event:self.show_live(force=True))
        self.sync_run(source_label=self.loaded_label)
        self.refresh_recent_runs()

    def refresh_pending_summary(self, edited=False):
        if edited:
            self.pending_modified = True
        pending = self.model.pending
        env_opts = pending.get('env_options') or {}
        layout = 'user food design' if env_opts.get('food_design') else (env_opts.get('resource_layout') or {}).get('kind')
        env_desc = f"{pending['env']} ({layout})" if layout else pending['env']
        mut_desc = 'enabled' if pending['mutation_enabled'] else 'disabled'
        state_desc = 'Modified in form (used on Start)' if self.pending_modified else 'Clean match with loaded settings'
        self.pending_text.set(
            f"Source: {self.loaded_label}\n"
            f"World: {pending['shape']} x {pending['shape']} | Steps: {pending['steps']} | Env: {env_desc}\n"
            f"Seed: {pending['seed']} | Food shift: interval {env_opts.get('shift_interval', 0)}, +{env_opts.get('shift_cells', 1)}y | Mutation: {mut_desc}\n"
            f"State: {state_desc}"
        )
        if edited:
            self.transfer_notice.set(f'Updated pending settings (based on {self.loaded_label})')
        self.refresh_inherited_summary()

    def sync_run(self, source_label=None):
        if source_label is not None:
            self.loaded_label = source_label
            self.pending_modified = False
        pending = self.model.pending
        self.seed.reset(pending['seed'])
        self.food_interval.reset(pending['env_options'].get('shift_interval',0))
        self.food_cells.reset(pending['env_options'].get('shift_cells',1))
        self.world_shape.reset(pending['shape'])
        self.steps.reset(pending['steps'])
        self.mutation.set(pending['mutation_enabled'])
        self.refresh_pending_summary(edited=False)
        env_opts = pending.get('env_options') or {}
        self.transfer_notice.set(
            f"TRANSFERRED: {self.loaded_label} | seed={pending['seed']} | {pending['shape']}x{pending['shape']} | "
            f"{pending['steps']} steps | shift={env_opts.get('shift_interval', 0)}/{env_opts.get('shift_cells', 1)}"
        )

    def refresh_recent_runs(self):
        self.recent_run_records = self.model.recent_runs(limit=12)
        self.recent_runs_tree.delete(*self.recent_runs_tree.get_children())
        for idx, run in enumerate(self.recent_run_records):
            short = run['execution_id'][-8:]
            label = f"{short} | {run['status']} | seed {run['seed']} | {run['shape']}x{run['shape']} ({run['completed_updates']}/{run['steps']})"
            self.recent_runs_tree.insert('', 'end', iid=f'r{idx}', text=label)

    def inspect_recent_run(self):
        selected = self.recent_runs_tree.selection()
        if not selected or not selected[0].startswith('r'):
            raise ValueError('Select a recent new execution first')
        run = self.recent_run_records[int(selected[0][1:])]
        self.run_banner.set(
            f"INSPECTING NEW RUN {run['execution_id'][-8:]} ({run['status']}) | seed {run['seed']} | "
            f"{run['shape']}x{run['shape']} | {run['completed_updates']}/{run['steps']} updates | {run['directory']}"
        )
        if run['live_state'] is not None:
            path = run['live_state']
            def load_tensor():
                import torch
                return torch.load(path, map_location='cpu', weights_only=True)
            def loaded(frame):
                self.live_static_image = None
                self.live_state = frame['state']
                self.live_origin={'execution_id':run['execution_id'],'source':str(path)}
                self.frame_update = frame.get('completed_updates', run['completed_updates'])
                self.frame_stamp = f"inspected:{run['execution_id']}:{self.frame_update}"
                self.show_live(force=True)
                self.message.set(f"Loaded state from {run['directory']}")
            self.async_call(load_tensor, loaded)
        elif run['final_screenshot'] is not None:
            shot = run['final_screenshot']
            def loaded_png(img):
                self.live_state = None
                self.frame_update = None
                self.live_static_image = img
                self.live_origin={'execution_id':run['execution_id'],'source':str(shot),'source_sha256':digest(shot),'operation':'copy recorded screenshot'}
                self.frame_stamp = f"inspected_png:{run['execution_id']}"
                self.paint(self.live_canvas, img, ('live-png', self.frame_stamp))
                self.live_legend.configure(text=f'Saved run screenshot: {shot.name}')
                self.message.set(f"Loaded screenshot from {run['directory']}")
            self.async_call(lambda: Image.open(shot).convert('RGB'), loaded_png)
        else:
            self.message.set(f"No preview image saved yet in {run['directory']} (status: {run['status']}).")

    def on_live_mode_change(self):
        self.live_scoring.set(self.live_view_mode.get() == LIVE_VIEW_CHOICES[2])
        self.show_live(force=True)

    def load_preset(self):
        selected = self.presets.selection()
        if not selected or not selected[0].startswith('p'): return
        preset = self.model.catalog.presets[int(selected[0][1:])]
        self.model.load(preset)
        self.sync_run(source_label=preset.label)
        self.message.set(f'Transferred settings from "{preset.label}". Press Start NEW execution to run.')

    def prepare_run(self):
        self.commit(self.fields)
        validate_shape_for_config(self.model.pending, self.model.pending['shape'])
        self.model.pending['mutation_enabled'] = self.mutation.get()
        self.refresh_pending_summary(edited=False)
        return configuration(self.model.pending)

    def start_simulation(self):
        if self.jobs.active or self.closing: raise ValueError('Finish or cancel the search worker first')
        effective = self.prepare_run()
        self.model.start(); self.frame_stamp = None; self.live_state = None; self.live_static_image = None
        self._last_terminal_run = None
        short = self.model.job.name[-8:]
        self.run_banner.set(
            f"STARTING NEW RUN {short} | source: {self.loaded_label} | seed {effective['seed']} | "
            f"{effective['shape']}x{effective['shape']} | 0/{effective['steps']} updates | {self.model.job}"
        )
        self.refresh_recent_runs()
        self.message.set(f'New execution started: {self.model.job}')

    def stop_simulation(self):
        if self.model.active:
            self.model.command('stop'); self.message.set('Stopping at an update boundary; output is retained.')
        else:
            self.live_state = None; self.live_static_image = None; self.live_canvas.delete('all')
            self.run_banner.set('Live view cleared. No active execution.')

    def save_config(self):
        self.prepare_run(); self.message.set(str(self.model.save_config()))

    def make_atlas(self):
        pane = ttk.Panedwindow(self.atlas_tab,orient='horizontal'); pane.pack(fill='both',expand=True)
        left, middle, right = [ttk.Frame(pane) for _ in range(3)]
        pane.add(left,weight=2);pane.add(middle,weight=2);pane.add(right,weight=6)
        ttk.Label(left,text='Saved archives by backend').pack(anchor='w')
        self.archives = self.tree(left)
        self.refresh_archives()
        self.archives.bind('<<TreeviewSelect>>',self.choose_archive)
        self.button(left,'Refresh saved archives',self.refresh_archives)
        ttk.Label(middle,text='Entries: arrow keys or scroll').pack(anchor='w')
        self.entries = self.tree(middle)
        ttk.Style().configure('Entries.Treeview',rowheight=56)
        self.entries.configure(style='Entries.Treeview')
        self.entries.bind('<<TreeviewSelect>>',self.choose_entry)
        self.entries.bind('<Expose>',lambda event:self.root.after_idle(self.visible_thumbnails))
        self.entries.bind('<MouseWheel>',lambda event:self.root.after(60,self.visible_thumbnails),add='+')
        self.entries.bind('<ButtonRelease-4>',lambda event:self.root.after(60,self.visible_thumbnails),add='+')
        self.entries.bind('<ButtonRelease-5>',lambda event:self.root.after(60,self.visible_thumbnails),add='+')
        self.entries.configure(yscrollcommand=lambda first,last:self.entry_scroll(first,last))
        view_bar = ttk.Frame(right); view_bar.pack(fill='x', pady=(2, 2))
        ttk.Label(view_bar, text='Original view mode:').pack(side='left', padx=(0, 6))
        self.atlas_view_mode = tk.StringVar(value=ATLAS_VIEW_CHOICES[0])
        atlas_mode_combo = ttk.Combobox(view_bar, textvariable=self.atlas_view_mode, state='readonly', values=list(ATLAS_VIEW_CHOICES))
        atlas_mode_combo.pack(side='left', fill='x', expand=True)
        atlas_mode_combo.bind('<<ComboboxSelected>>', lambda _e: self.on_atlas_mode_change())
        self._scaled_combos.append(atlas_mode_combo)
        self.scoring = tk.BooleanVar(value=False)
        self.atlas_canvas = tk.Canvas(right,background='#101722',highlightthickness=0)
        self.atlas_canvas.pack(fill='both',expand=True)
        self.atlas_canvas.bind('<Configure>',lambda event:self.redraw_preview())
        self.summary = tk.StringVar(); self.legend = tk.StringVar()
        self.summary_label = ttk.Label(right,textvariable=self.summary,wraplength=750)
        self.summary_label.pack(fill='x')
        self.legend_label = ttk.Label(right,textvariable=self.legend,wraplength=750)
        self.legend_label.pack(fill='x')
        def _wrap_right(event):
            if event.widget is right:
                self._set_wrap((self.summary_label, self.legend_label), max(240, event.width - 24))
        right.bind('<Configure>', _wrap_right, add='+')
        buttons = ttk.Frame(right); buttons.pack(fill='x')
        self.button(buttons,'Load selected settings for NEW original run',self.load_entry)
        self.button(buttons,'Export selected view PNG',self.export_selected)
        self.button(buttons,'Export contact sheet and individual PNGs',self.export_sheet)
        highres_bar = ttk.Frame(buttons); highres_bar.pack(fill='x', pady=2)
        ttk.Label(highres_bar, text='High-res JAX render size:').pack(side='left', padx=(0, 6))
        self.highres_size = tk.StringVar(value='512')
        highres_combo = ttk.Combobox(highres_bar, textvariable=self.highres_size, state='readonly', width=6, values=['512', '768', '1024'])
        highres_combo.pack(side='left', padx=(0, 6))
        self._scaled_combos.append(highres_combo)
        ttk.Button(highres_bar, text='Re-run selected at high resolution', command=lambda: self.safe(self.render_highres_jax)).pack(side='left', fill='x', expand=True)
        ttk.Label(buttons,text='High resolution uses one NEW simulation of the selected entry, without CLIP; trajectories may differ.',wraplength=700).pack(fill='x')
        self.button(buttons,'Native saved-gallery export',lambda:self.native_action('export'))
        self.button(buttons,'Re-execute selected entry with recorded source checks',lambda:self.native_action('reexecute'))
        self.details = tk.BooleanVar(value=False)
        ttk.Checkbutton(right,text='Show technical provenance',variable=self.details,command=self.update_details).pack(anchor='w')
        self.details_frame = ttk.Frame(right)
        self.details_text = tk.Text(self.details_frame,height=6,wrap='word',state='disabled',takefocus=False)
        self._mono_texts.append(self.details_text)
        details_scroll = ttk.Scrollbar(self.details_frame,command=self.details_text.yview)
        self.details_text.configure(yscrollcommand=details_scroll.set)
        self.details_text.pack(side='left',fill='both',expand=True)
        details_scroll.pack(side='right',fill='y')

    def refresh_archives(self):
        self.library.refresh()
        self.archives.delete(*self.archives.get_children())
        for backend,label in [('original','Original Coralai: recorded configuration searches'),('jax','JAX: controller archives')]:
            group=self.archives.insert('','end',text=label,open=True)
            for index,atlas in enumerate(self.library.archives):
                if atlas.backend==backend:self.archives.insert(group,'end',iid=f'a{index}',text=atlas.label)

    def entry_scroll(self, first, last):
        # Preserve the native scrollbar installed by tree().
        frame=self.entries.master
        for child in frame.winfo_children():
            if isinstance(child,ttk.Scrollbar):child.set(first,last)
        self.root.after_idle(self.visible_thumbnails)

    def toggle_scoring_view(self):
        self.show_selected()
        self.root.after_idle(self.visible_thumbnails)

    def choose_archive(self, event=None):
        selected=self.archives.selection()
        if not selected or not selected[0].startswith('a'):return
        atlas=self.library.archives[int(selected[0][1:])]
        self.atlas=self.entry=None
        self.thumb_photos.clear();self.entry_thumb_tokens.clear();self.thumb_inflight=self.thumb_rescan=False
        self.entries.delete(*self.entries.get_children())
        self.message.set('Loading saved archive in background; no simulation or model inference.')
        self.archive_generation+=1;self.preview_generation+=1
        generation=self.archive_generation
        def done(value):
            if generation!=self.archive_generation or self.closing:return
            self.atlas=value;self.entry=None
            self.thumb_photos.clear();self.entry_thumb_tokens.clear()
            self.entries.delete(*self.entries.get_children())
            for index,entry in enumerate(value.entries):self.entries.insert('','end',iid=f'e{index}',text=entry.label)
            if value.entries:
                self.entries.selection_set('e0');self.entries.focus('e0');self.entries.see('e0')
                self.root.after_idle(self.visible_thumbnails)
            self.message.set(f'Viewing {len(value.entries)} saved entries. {value.backend} backend.')
        self.async_call(lambda:atlas.load(self.model.catalog),done)

    def choose_entry(self, event=None):
        selected=self.entries.selection()
        if self.atlas is None or not selected:return
        self.entry=self.atlas.entries[int(selected[0][1:])]
        self.show_selected()

    def on_atlas_mode_change(self):
        self.scoring.set(self.atlas_view_mode.get() == ATLAS_VIEW_CHOICES[2])
        self.toggle_scoring_view()

    def _active_display_mode(self, atlas=None):
        atlas = atlas or self.atlas
        if atlas is not None and atlas.backend != 'original':
            return 'scoring'
        mode_var = getattr(self, 'atlas_view_mode', None)
        if mode_var is not None:
            choice = mode_var.get()
            if choice == ATLAS_VIEW_CHOICES[0]:
                return 'hsv'
            if choice == ATLAS_VIEW_CHOICES[1]:
                return 'minmax'
            return 'scoring'
        return 'scoring' if self.scoring.get() else 'minmax'

    def _build_thumbnail_image(self, atlas, index, display_mode):
        entry=atlas.entries[index]
        if display_mode in {'hsv', 'minmax'} and atlas.backend=='original':
            try:image,_=self.cache.get(('display',str(atlas.directory),entry.row,display_mode),lambda:derived_display(atlas,entry,mode=display_mode))
            except (ValueError,FileNotFoundError):image=entry.image()
        else:
            image=entry.image()
        return image.resize((44,44),Image.Resampling.NEAREST)

    def visible_thumbnails(self):
        if self.atlas is None or self.closing:return
        atlas=self.atlas
        atlas_dir=str(atlas.directory)
        display_mode=Desktop._active_display_mode(self,atlas)
        generation=self.archive_generation
        batch=[]
        more_visible=False
        # Decode only visible rows missing thumbnails for the active display mode,
        # capped at 24 per batch, off the UI thread when not cached yet.
        for iid in self.entries.get_children():
            if not self.entries.bbox(iid):continue
            index=int(iid[1:])
            token=(atlas_dir,index,display_mode)
            if self.entry_thumb_tokens.get(iid)==token and self.entries.item(iid,'image'):
                continue
            photo=self.thumb_photos.get(token)
            if photo is not None:
                self.entries.item(iid,image=photo)
                self.entry_thumb_tokens[iid]=token
                continue
            key=('thumb',atlas_dir,index,display_mode)
            with self.thumb_cache.lock:
                cached=self.thumb_cache.values.get(key)
                if cached is not None:
                    self.thumb_cache.values.move_to_end(key)
            if cached is not None:
                photo=ImageTk.PhotoImage(cached,master=self.root)
                self.thumb_photos[token]=photo
                self.entries.item(iid,image=photo)
                self.entry_thumb_tokens[iid]=token
                continue
            if len(batch)<24:
                batch.append((iid,index,token,key))
            else:
                more_visible=True
                break
        if not batch:
            return
        if self.thumb_inflight:
            self.thumb_rescan=True
            return
        self.thumb_inflight=True
        self.thumb_rescan=False
        def decode_batch():
            decoded=[]
            for iid,index,token,key in batch:
                img=self.thumb_cache.get(key,lambda idx=index:self._build_thumbnail_image(atlas,idx,display_mode))
                decoded.append((iid,token,img))
            return decoded
        def apply_batch(decoded):
            self.thumb_inflight=False
            if generation!=self.archive_generation or self.closing:return
            if Desktop._active_display_mode(self,self.atlas)!=display_mode:
                self.root.after_idle(self.visible_thumbnails)
                return
            for iid,token,img in decoded:
                if not self.entries.exists(iid):continue
                photo=self.thumb_photos.get(token) or ImageTk.PhotoImage(img,master=self.root)
                self.thumb_photos[token]=photo
                self.entries.item(iid,image=photo)
                self.entry_thumb_tokens[iid]=token
            if more_visible or self.thumb_rescan:
                self.thumb_rescan=False
                self.root.after_idle(self.visible_thumbnails)
        self.async_call(decode_batch,apply_batch)

    def show_selected(self):
        if self.entry is None:return
        atlas,entry=self.atlas,self.entry
        self.preview_generation+=1;generation=self.preview_generation
        display_mode=Desktop._active_display_mode(self,atlas)
        self.message.set('Loading recorded scoring pixels.' if display_mode=='scoring' else f'Loading matching saved state for derived {display_mode.upper()} display.')
        def build():
            if display_mode=='scoring':return entry.image(),None
            try:return derived_display(atlas,entry,mode=display_mode)
            except (ValueError,FileNotFoundError) as error:
                return entry.image(),{'unavailable':str(error)}
        def done(value):
            if generation!=self.preview_generation or self.closing:return
            self.image,self.display_provenance=value;self.preview_token=(str(atlas.directory),entry.row,display_mode)
            unavailable=(self.display_provenance or {}).get('unavailable')
            derived_active=bool(self.display_provenance and not unavailable)
            if derived_active:
                self.legend.set(HSV_DISPLAY_LEGEND if display_mode=='hsv' else DISPLAY_LEGEND)
            else:
                self.legend.set(atlas.legend)
            config=entry.config or {}
            shape=config.get('shape','unrecorded');steps=config.get('steps','unrecorded')
            if atlas.kind=='jax':
                shape=atlas.metadata.get('substrate',{}).get('settings',{}).get('grid','see provenance')
                steps=atlas.metadata.get('arguments',{}).get('rollout_steps','see provenance')
            kind_label=(f'derived {display_mode.upper()} preview {self.image.width} x {self.image.height} (scoring image 224 x 224)'
                        if derived_active else f'recorded image {self.image.width} x {self.image.height}')
            self.summary.set(f'{atlas.label} | {entry.label} | world {shape}, duration {steps} updates | {kind_label}. Canvas zoom adds no simulation detail.')
            self.message.set(unavailable or 'Saved result loaded. Load selected settings sets up a new trajectory.')
            self.redraw_preview();self.update_details()
        key=('display',str(atlas.directory),entry.row,display_mode)
        self.async_call(lambda:self.cache.get(key,build),done)

    def redraw_preview(self):
        if self.image is not None:self.paint(self.atlas_canvas,self.image,self.preview_token)

    def paint(self, canvas, image, identity):
        size=(max(1,canvas.winfo_width()),max(1,canvas.winfo_height()))
        key=('scaled',identity,size)
        def build():
            ratio=min(size[0]/image.width,size[1]/image.height)
            return image.resize((max(1,int(image.width*ratio)),max(1,int(image.height*ratio))),Image.Resampling.NEAREST)
        scaled=self.cache.get(key,build)
        token=(id(canvas),key)
        if getattr(canvas,'display_token',None)==token:return
        canvas.display_token=token
        canvas.photo=ImageTk.PhotoImage(scaled,master=self.root)
        canvas.delete('all');canvas.create_image(size[0]/2,size[1]/2,image=canvas.photo)

    def update_details(self):
        self.details_text.configure(state='normal');self.details_text.delete('1.0','end')
        if self.details.get() and self.entry:
            self.details_text.insert('1.0',json.dumps({'attribution':self.atlas.attribution,
                'recorded':self.entry.provenance,'derived':self.display_provenance},indent=2))
            if not self.details_frame.winfo_ismapped():
                self.details_frame.pack(fill='x',pady=(2,0))
        else:
            if self.details_frame.winfo_ismapped():
                self.details_frame.pack_forget()
        self.details_text.configure(state='disabled')

    def load_entry(self):
        if self.entry is None or self.atlas.backend!='original':raise ValueError('Choose an original-Coralai entry; JAX controllers use a different simulator')
        self.model.pending=configuration(self.entry.config);self.model.provenance=deepcopy(self.entry.provenance)
        self.sync_run(source_label=f'Atlas: {self.atlas.label} / {self.entry.label}')
        self.book.select(self.run_tab)
        self.message.set(f'Transferred {self.entry.label} settings to Run tab. Press Start NEW execution to launch.')

    def export_selected(self):
        if self.image is None or self.entry is None:raise ValueError('Select an individual saved entry first')
        expected=(str(self.atlas.directory),self.entry.row,self._active_display_mode(self.atlas))
        if self.preview_token!=expected:raise ValueError('Wait for the selected view to finish loading')
        path=self.exports.destinations.choose(self.root,name='selected_view.png')
        if path is None:return
        image,provenance,atlas,entry=self.image,self.display_provenance,self.atlas,self.entry
        def work():
            if provenance and 'unavailable' not in provenance:return export_display(image,provenance,path=path)
            return atlas.export_png(entry.row,path=path)
        self.exports.submit('Selected saved view PNG',path,work)

    def export_sheet(self):
        if self.atlas is None:raise ValueError('Choose an archive first')
        destination=self.exports.destinations.bundle(self.root,'gallery')
        if destination is None:return
        atlas=self.atlas
        display_mode=Desktop._active_display_mode(self,atlas)
        derived=atlas.backend=='original' and display_mode!='scoring'
        tile=max(384, self.image.width if self.image is not None and atlas.backend=='jax' else 384)
        self.exports.submit('Contact sheet and individual PNGs',destination,
            lambda:export_contact_sheet(atlas,tile=tile,derived=derived,
                display_mode=('hsv' if display_mode=='hsv' else 'minmax'),destination=destination))

    def render_highres_jax(self):
        if self.atlas is None or self.atlas.backend!='jax':
            raise ValueError('Select a verified JAX controller archive (seed0_eval42_20261127 or a JAX GUI job) first')
        if self.model.active or self.jobs.active:
            raise ValueError('Stop the active worker first')
        if self.entry is None:raise ValueError('Select one entry to run again at high resolution')
        size=int(self.highres_size.get())
        destination=self.exports.destinations.bundle(self.root,'highres')
        if destination is None:return
        self.jobs.start(spec={'render_size':size},atlas=self.atlas,entry=self.entry,operation='highres',output_dir=destination)
        self.exports.track_job(self.jobs.job,'New high-resolution JAX simulation result (no CLIP)',destination)
        self.active_search_plan={'operation':'highres','backend':'jax','render_size':size,'evaluations':1}
        self._warmup_ticks=0
        self._last_completed_job=None
        self.message.set(f'Running selected controller again for {size}px output ({self.jobs.job}); no CLIP; new trajectory.')

    def native_action(self, operation):
        if self.atlas is None:raise ValueError('Choose an archive first')
        if self.model.active or self.jobs.active:raise ValueError('Stop the active worker first')
        if operation=='reexecute' and self.entry is None:raise ValueError('Choose an entry first')
        destination=self.exports.destinations.bundle(self.root,'native_gallery') if operation=='export' else None
        if operation=='export' and destination is None:return
        self.jobs.start(atlas=self.atlas,entry=self.entry,operation=operation,output_dir=destination)
        if destination is not None:self.exports.track_job(self.jobs.job,'Native saved-gallery export',destination)
        self.active_search_plan={'operation':operation,'backend':self.atlas.backend,'evaluations':1}
        self._warmup_ticks=0
        self._last_completed_job=None
        self.message.set('Native backend action in fresh storage. Re-execution is a new trajectory.')

    def make_launch(self):
        frame=ttk.Frame(self.launch_tab);frame.pack(fill='both',expand=True)
        left_panel=ScrollPanel(frame,width=400);left_panel.pack(side='left',fill='both',expand=True)
        right_panel=ScrollPanel(frame,width=440);right_panel.pack(side='right',fill='both',expand=True)
        left,right=left_panel.body,right_panel.body
        self.mode=tk.StringVar(value='JAX controller atlas')
        ttk.Label(left,text='Search mode:').pack(anchor='w')
        mode=ttk.Combobox(left,textvariable=self.mode,state='readonly',values=[
            'JAX controller atlas','Original configuration atlas','Original supervised target search','Original temporal-novelty search'])
        mode.pack(fill='x',pady=(2,4));mode.bind('<<ComboboxSelected>>',lambda event:self.change_mode())
        self._scaled_combos.append(mode)
        self.profile=tk.StringVar(value='Small development demo')
        ttk.Label(left,text='Preset workload profile:').pack(anchor='w')
        profiles=ttk.Combobox(left,textvariable=self.profile,state='readonly',values=[
            'Small development demo','Historical 128-world style, current JAX adaptation'])
        profiles.pack(fill='x',pady=(2,6));profiles.bind('<<ComboboxSelected>>',lambda event:self.load_profile())
        self._scaled_combos.append(profiles)
        self.launch_inputs={}
        for key,label,high in [('pop_size','Archive / optimizer population',128),('n_child','Children per archive iteration',32),
                               ('n_iters','Iterations',1000),('rollout_steps','Updates per world',4096),
                               ('optimizer_seed','Optimizer seed',2**32-1),('simulation_seed','Development simulation seed',2**32-1)]:
            low=0 if key in {'n_iters','optimizer_seed','simulation_seed'} else 1
            self.launch_inputs[key]=self.field(left,label,self.spec[key],integer(low,high),
                lambda value,key=key:self.spec.update({key:value}),self.search_fields)
        ttk.Label(left,text='JAX world grid size:').pack(anchor='w',pady=(4,0))
        self.jax_grid=tk.StringVar(value=str(self.spec.get('grid',128)))
        self.jax_grid_combo=ttk.Combobox(left,textvariable=self.jax_grid,state='readonly',values=['128','256','512'])
        self.jax_grid_combo.pack(fill='x',pady=(2,4))
        self.jax_grid_combo.bind('<<ComboboxSelected>>',lambda _e:self.spec.update(grid=int(self.jax_grid.get())))
        self._scaled_combos.append(self.jax_grid_combo)
        ttk.Label(left,text='JAX visual archive render resolution:').pack(anchor='w',pady=(2,0))
        self.jax_render_size=tk.StringVar(value=str(self.spec.get('render_size',224)))
        self.jax_render_combo=ttk.Combobox(left,textvariable=self.jax_render_size,state='readonly',values=['224','512','768'])
        self.jax_render_combo.pack(fill='x',pady=(2,4))
        self.jax_render_combo.bind('<<ComboboxSelected>>',lambda _e:self.spec.update(render_size=int(self.jax_render_size.get())))
        self._scaled_combos.append(self.jax_render_combo)

        self.target=self.field(right,'Supervised-search target',self.target_settings['prompt'],target,
            lambda value:self.target_settings.update(prompt=value),self.search_fields)
        hint_label = ttk.Label(right,text='Used in Original supervised target search. Native text entry supports spaces, selection, clipboard and composed text. Enter commits; Escape cancels; Tab moves focus.',wraplength=500)
        hint_label.pack(fill='x')
        self.workload=tk.StringVar(value='Press Preview workload after editing. Nothing runs until explicit Start.')
        workload_label = ttk.Label(right,textvariable=self.workload,style='Pending.TLabel',wraplength=550)
        workload_label.pack(fill='x',pady=8)
        self.button(right,'Preview workload',self.preview_workload)
        self.button(right,'Save search plan / target',self.save_plan)
        self.button(right,'Start selected search',self.start_search)
        self.button(right,'Cancel active search',self.jobs.cancel)
        self.button(right,'Open generated archive',self.open_generated)
        self.button(right,'Load selected search config to Run tab',self.load_supervised_result)
        self.recipe=tk.StringVar()
        recipe_label = ttk.Label(right,textvariable=self.recipe,wraplength=550)
        recipe_label.pack(fill='x',pady=(6,2))
        self.inherited_summary=tk.StringVar()
        inherited_label = ttk.Label(right,textvariable=self.inherited_summary,style='Notice.TLabel',wraplength=550)
        inherited_label.pack(fill='x',pady=(0,6))
        note_label = ttk.Label(right,text='Original and JAX simulations have different physics and renderers. CLIP scoring remains 224x224 even when JAX visual archive renders use 512 or 768 pixels. These jobs do not extend the completed study.',wraplength=550)
        note_label.pack(fill='x',pady=(0,8))

        progress_box = ttk.LabelFrame(right, text='Search / Job Progress', style='Section.TLabelframe')
        progress_box.pack(fill='both', expand=True, pady=(4, 4))
        self.job_banner_var = tk.StringVar(value='Idle - press Start selected search when ready.')
        self.job_banner_label = ttk.Label(progress_box, textvariable=self.job_banner_var, style='ActiveRun.TLabel', wraplength=540)
        self.job_banner_label.pack(fill='x', padx=4, pady=(4, 4))
        self.job_progress_var = tk.DoubleVar(value=0.0)
        self.job_progress_bar = ttk.Progressbar(progress_box, mode='determinate', variable=self.job_progress_var, maximum=100.0)
        self.job_progress_bar.pack(fill='x', padx=4, pady=(0, 4))
        self.job_meta_var = tk.StringVar(value='No search worker active yet.')
        self.job_meta_label = ttk.Label(progress_box, textvariable=self.job_meta_var, wraplength=540)
        self.job_meta_label.pack(fill='x', padx=4, pady=(0, 4))
        log_frame = ttk.Frame(progress_box); log_frame.pack(fill='both', expand=True, padx=4, pady=(0, 4))
        self.job_log_text = tk.Text(log_frame, height=6, wrap='word', state='disabled', takefocus=False)
        self._mono_texts.append(self.job_log_text)
        job_scroll = ttk.Scrollbar(log_frame, command=self.job_log_text.yview)
        self.job_log_text.configure(yscrollcommand=job_scroll.set)
        self.job_log_text.pack(side='left', fill='both', expand=True); job_scroll.pack(side='right', fill='y')

        def _wrap_launch(event):
            if event.widget is right:
                self._set_wrap((hint_label, workload_label, recipe_label, inherited_label, note_label, self.job_banner_label, self.job_meta_label), max(240, event.width - 28))
        right.bind('<Configure>', _wrap_launch, add='+')
        left_panel.refresh_wheel()
        right_panel.refresh_wheel()
        self.refresh_inherited_summary()

    def refresh_inherited_summary(self):
        if not hasattr(self, 'inherited_summary'):
            return
        if self.mode.get().startswith('Original'):
            p = self.model.pending
            env_opts = p.get('env_options') or {}
            layout = 'user food design' if env_opts.get('food_design') else (env_opts.get('resource_layout') or {}).get('kind') or 'plain'
            self.inherited_summary.set(
                f"Inherited Run tab settings: {self.loaded_label} | {p['shape']}x{p['shape']} | "
                f"{p['steps']} steps | trail ({layout}) | mutation={'on' if p['mutation_enabled'] else 'off'}. "
                'Food mask and reserves stay fixed. Temporal/atlas modes vary shift_interval 10..60 and shift_cells 1..8; supervised varies radiate_interval and infra_decay.'
            )
        else:
            self.inherited_summary.set('JAX uses its separate prototype configuration. Original-Coralai food designs require an Original search mode.' if (self.model.pending.get('env_options') or {}).get('food_design') else '')

    def change_mode(self):
        self.spec=demo_spec('original' if self.mode.get().startswith('Original') else 'jax')
        for key,field in self.launch_inputs.items():field.reset(self.spec[key])
        self.profile.set('Small development demo')
        supervised=self.mode.get() in {'Original supervised target search','Original temporal-novelty search'}
        is_jax=self.mode.get()=='JAX controller atlas'
        for key in ['n_child','rollout_steps']:
            self.launch_inputs[key].entry.configure(state='disabled' if supervised else 'normal')
        self.jax_grid.set(str(self.spec.get('grid', 128 if is_jax else 48)))
        self.jax_render_size.set(str(self.spec.get('render_size', 224)))
        self.jax_grid_combo.configure(state='readonly' if is_jax else 'disabled')
        self.jax_render_combo.configure(state='readonly' if is_jax else 'disabled')
        self.recipe.set('Original searches inherit pending Run settings. Supervised uses two development seeds. Temporal uses one seed and its existing 200-update sampling schedule. Original atlas requires 48x48/200 and records every 20 updates. Nothing runs before Start.' if self.mode.get().startswith('Original') else '')
        self.refresh_inherited_summary()

    def load_profile(self):
        if self.profile.get().startswith('Historical'):
            profile=read_json(ROOT/'configs/coralai_gui_profiles.json')['historical_128_adaptation']
            self.spec=deepcopy(profile['spec']);self.mode.set('JAX controller atlas')
            for key in ['n_child','rollout_steps']:self.launch_inputs[key].entry.configure(state='normal')
            self.spec.setdefault('grid', 128)
            self.spec.setdefault('render_size', 224)
            self.jax_grid.set(str(self.spec['grid']))
            self.jax_render_size.set(str(self.spec['render_size']))
            self.jax_grid_combo.configure(state='readonly')
            self.jax_render_combo.configure(state='readonly')
            self.recipe.set(profile['evidence']['adaptation']+' Missing: '+profile['evidence']['missing'])
        else:self.change_mode();self.recipe.set('')
        for key,field in self.launch_inputs.items():field.reset(self.spec[key])
        self.refresh_inherited_summary()

    def search_plan(self):
        supervised=self.mode.get()=='Original supervised target search'
        active_fields=[f for f in self.search_fields if (f is not self.target or supervised)]
        self.commit(active_fields)
        if supervised:
            from scripts.coralai_gui_search import supervised_plan
            return supervised_plan(self.spec,self.target_settings['prompt'],self.model.pending)
        if self.mode.get()=='Original temporal-novelty search':
            from scripts.coralai_gui_search import temporal_plan
            return temporal_plan(self.spec,self.model.pending)
        if self.mode.get()=='JAX controller atlas':
            if (self.model.pending.get('env_options') or {}).get('food_design'):
                raise ValueError('Original-Coralai food designs require an Original search mode. Load a non-design Run preset before using the separate JAX prototype.')
            if hasattr(self,'jax_grid'):
                self.spec['grid']=int(self.jax_grid.get())
            if hasattr(self,'jax_render_size'):
                self.spec['render_size']=int(self.jax_render_size.get())
        else:
            self.spec['grid']=48
            self.spec['render_size']=224
            from scripts.coralai_gui_search import temporal_plan
            return temporal_plan(self.spec,self.model.pending,illumination=True)
        return {'operation':'generate','spec':validate_budget(self.spec)}

    def preview_workload(self):
        plan=self.search_plan()
        spec=plan.get('spec',plan)
        if plan['operation'] in {'supervised','temporal'}:
            shape = plan['config']['shape']
            rsize = 224
            detail = f"Original {shape}x{shape}, {plan['operation']}" + (f", prompt={plan['settings']['prompt']!r}" if plan['operation']=='supervised' else ', fresh references')
        else:
            detail = f"{spec['backend'].upper()} grid {spec['grid']}x{spec['grid']}, archive render {spec['render_size']}px"
            rsize = spec['render_size']
        self.workload.set(
            f"Planned: {spec['evaluations']} simulator executions, {spec['total_updates']} total updates ({detail}). "
            f"Runtime is unmeasured for this plan. Sequential evaluation; CLIP at 224x224, archive {rsize}px."
        )
        return plan

    def save_plan(self):
        import uuid
        plan=self.preview_workload();RAW.mkdir(parents=True,exist_ok=True)
        path=RAW/f'search_plan_{uuid.uuid4().hex}.json';atomic_json(path,plan)
        self.message.set(str(path))

    def start_search(self):
        if self.model.active or self.jobs.active:raise ValueError('Stop the active worker first')
        plan=self.preview_workload()
        self.active_search_plan=deepcopy(plan)
        self._warmup_ticks=0
        self._last_job_log_tail=None
        self._last_completed_job=None
        if plan['operation'] in {'supervised','temporal'}:
            self.jobs.start(spec=plan,operation=plan['operation'])
            planned = plan['evaluations']
        else:
            self.jobs.start(spec=plan['spec'])
            planned = plan['spec']['evaluations']
        self.job_progress_var.set(4.0)
        self.job_banner_var.set(f'STARTING {plan["operation"].upper()} WORKER ({self.jobs.job.name[-8:]}) - checking offline CLIP weights & launching...')
        self.job_meta_var.set(f'Job folder: {self.jobs.job} | Planned: 0/{planned} evaluations | Elapsed: 0s')
        self.message.set(f'Search worker started: {self.jobs.job}')

    def open_generated(self):
        path=self.jobs.generated_archive
        if path is None:
            if self.jobs.supervised_config is not None:
                raise ValueError('This search saves selected_config.json. Click "Load selected search config to Run tab".')
            raise ValueError('No generated archive is saved yet')
        atlas = self.library.register(path)
        self.refresh_archives()
        self.book.select(self.atlas_tab)
        index = next((i for i, a in enumerate(self.library.archives) if a.directory.resolve() == atlas.directory.resolve()), None)
        if index is not None:
            iid = f'a{index}'
            self.archives.selection_set(iid); self.archives.focus(iid); self.archives.see(iid)
            self.choose_archive()
        self.message.set(f'Opened generated archive: {atlas.label}')

    def load_supervised_result(self):
        path = self.jobs.supervised_config
        if path is None:
            raise ValueError('No selected_config.json is available in the current search job yet')
        config = configuration(read_json(path))
        self.model.pending = config
        self.model.provenance = {'configuration_source': str(path), 'sha256': digest(path)}
        self.sync_run(source_label=f'Search selection ({self.jobs.job.name[-8:]})')
        self.book.select(self.run_tab)
        self.message.set(f'Transferred selected config from {path.name} to pending Run settings.')

    def make_study(self):
        study_head = ttk.Label(self.study_tab,text='Completed shared three-mode study. These are saved measurements, not a combined complexity score.',wraplength=1000)
        study_head.pack(fill='x',pady=(4,6))
        self.button(self.study_tab,'Open completed study archive',lambda:self.open_study(False))
        self.button(self.study_tab,'Open recorded study atlas image',lambda:self.open_study(True))
        row=ttk.Frame(self.study_tab);row.pack(fill='x',pady=(8,4))
        ttk.Label(row,text='Preset for measurements:').pack(side='left',padx=(0,8))
        preset_labels=[p.label for p in self.model.catalog.presets]
        self.study_preset=tk.StringVar(value=preset_labels[1] if len(preset_labels)>1 else '')
        self.study_combo=ttk.Combobox(row,textvariable=self.study_preset,state='readonly',values=preset_labels)
        self.study_combo.pack(side='left',fill='x',expand=True)
        self._scaled_combos.append(self.study_combo)
        def _pick_study_preset(event=None):
            idx=self.study_combo.current()
            if idx>=0:
                iid=f'p{idx}';self.presets.selection_set(iid);self.presets.focus(iid);self.presets.see(iid)
                self.show_measurements()
        self.study_combo.bind('<<ComboboxSelected>>',_pick_study_preset)
        self.presets.bind('<<TreeviewSelect>>',lambda event:self.sync_study_preset(),add='+')
        self.button(self.study_tab,'Inspect measurements for selected preset',self.show_measurements)
        self.measurements=tk.StringVar()
        meas_label=ttk.Label(self.study_tab,textvariable=self.measurements,wraplength=1100)
        meas_label.pack(fill='x',pady=10)
        self.study_tab.bind('<Configure>',lambda e:self._set_wrap((study_head, meas_label), max(320, e.width - 24)) if e.widget is self.study_tab else None,add='+')

    def sync_study_preset(self):
        selected=self.presets.selection()
        if selected and selected[0].startswith('p'):
            self.study_preset.set(self.model.catalog.presets[int(selected[0][1:])].label)

    def open_study(self, gallery):
        self.book.select(self.atlas_tab)
        if gallery:
            self.preview_generation+=1;generation=self.preview_generation
            self.message.set('Loading recorded confirmation contact sheet in background.')
            def load_sheet():
                return Image.open(self.model.catalog.atlas()).convert('RGB')
            def done(img):
                if generation!=self.preview_generation or self.closing:return
                self.image=img
                self.preview_token='study-gallery';self.display_provenance=None
                self.summary.set('Recorded completed-study contact sheet; no simulation or inference.')
                self.legend.set('Recorded occupancy scoring images. White occupied, black empty.')
                self.entry=None;self.redraw_preview();self.update_details()
                self.message.set('Loaded recorded study contact sheet.')
            self.async_call(load_sheet,done)
        else:
            index=next(i for i,a in enumerate(self.library.archives) if a.kind=='study')
            iid=f'a{index}'
            self.archives.selection_set(iid);self.archives.focus(iid);self.archives.see(iid)

    def show_measurements(self):
        selected=self.presets.selection()
        if selected and selected[0].startswith('p'):
            index=int(selected[0][1:])
        elif hasattr(self,'study_combo') and self.study_combo.current()>=0:
            index=self.study_combo.current()
        else:
            return
        preset=self.model.catalog.presets[index]
        values=self.model.catalog.measurements(preset)
        self.measurements.set(f'Preset: {preset.label}\n\n'+'\n\n'.join(f'{label}: {values.get(label, "unavailable")}\n{description}'
            for label,(_,description) in MEASUREMENTS.items()))

    def _live_mode(self):
        choice = self.live_view_mode.get() if hasattr(self, 'live_view_mode') else ''
        if choice == LIVE_VIEW_CHOICES[0]:
            return 'hsv'
        if choice == LIVE_VIEW_CHOICES[2] or self.live_scoring.get():
            return 'scoring'
        return 'rotation'

    def show_live(self, force=False):
        if self.live_state is None:
            if self.live_static_image is not None:
                self.paint(self.live_canvas, self.live_static_image, ('live-png', self.frame_stamp))
            return
        from scripts.coralai_rendering import (render_rotation_rgb, render_colony_hsv_rgb,
                                               render_scoring_state, rgb_image)
        mode = self._live_mode()
        identity = ('live', self.frame_stamp, mode)
        if mode == 'scoring':
            builder = lambda: rgb_image(render_scoring_state(self.live_state))
            legend = 'Binary occupancy scoring: white occupied, black empty.'
        elif mode == 'hsv':
            builder = lambda: render_colony_hsv_rgb(self.live_state)
            legend = 'High-contrast HSV colony display (non-scoring): distinct hues per genome ID, green background shows residual food energy.'
        else:
            builder = lambda: render_rotation_rgb(self.live_state)
            legend = 'R energy, G infrastructure, B rotation; existing per-channel max normalization. Food boundaries guide resources; they are not walls.'
        image = self.cache.get(identity, builder)
        self.live_legend.configure(text=legend)
        self.paint(self.live_canvas, image, identity)

    def export_live(self):
        if self.live_state is None and self.live_static_image is None:raise ValueError('No saved live view is available')
        path=self.exports.destinations.choose(self.root,name='live_view.png')
        if path is None:return
        mode,state,update=self._live_mode(),self.live_state,self.frame_update
        origin=getattr(self,'live_origin',{})
        identity=origin.get('execution_id') or (self.model.job.name if self.model.job else 'unavailable')
        if self.live_static_image is not None:
            image=self.live_static_image
            self.exports.submit('Saved run screenshot PNG',path,lambda:export_display(image,origin,path=path))
        else:
            self.exports.submit('Saved live-state PNG',path,lambda:self.model.export_png(image=state,
                scoring=(mode=='scoring'),frame_update=update,mode=mode,path=path,execution_id=identity))

    def poll(self):
        started=time.perf_counter()
        pending,self.futures=self.futures,[]
        for future,done in pending:
            if future.done():
                if future.exception() is not None:
                    self.busy=False;self.thumb_inflight=False
                self.safe(lambda future=future,done=done:done(future.result()))
            else:self.futures.append((future,done))
        if self.closing:
            if not self.futures:self.pool.shutdown(wait=False);self.root.destroy();return
        else:
            now=time.monotonic()
            if now-self.worker_poll_time>=.1:
                self.worker_poll_time=now
                self.safe(self.poll_workers)
        self.ui_seconds.append(time.perf_counter()-started)
        self.ui_seconds=self.ui_seconds[-300:]
        self.root.after(16,self.poll)

    def poll_workers(self):
        status=self.model.status();search=self.jobs.status()
        if self.jobs.job is not None:self.exports.observe_job(self.jobs.job,search)
        now=time.monotonic();updates=status.get('completed_updates',0)
        if updates < self.last_sim[1]:
            self.sim_samples=[(now,updates)]
        else:
            self.sim_samples.append((now,updates))
            self.sim_samples=[s for s in self.sim_samples if now-s[0]<=1.0] or [self.sim_samples[-1]]
        base_t,base_u=self.sim_samples[0]
        ups=(updates-base_u)/(now-base_t) if now>base_t and updates>=base_u else 0
        self.last_sim=(now,updates)
        effective=self.model.effective
        identity=f" | seed {effective['seed']}, {effective['shape']}x{effective['shape']}, run {self.model.job.name[-8:]}" if effective else ''
        text=f"Simulation {status['status']}: {updates} updates, recent {ups:.1f} updates/s{identity} | Search {search['status']} {search.get('stage','')}"
        if text!=self.status_text.get():self.status_text.set(text)
        if effective and self.model.job is not None:
            short=self.model.job.name[-8:]
            total=effective['steps']
            prefix='LIVE NEW RUN' if status['status'] in {'starting','running','paused'} else f"FINISHED RUN ({status['status'].upper()})"
            banner=(f"{prefix} {short} | seed {effective['seed']} | {effective['shape']}x{effective['shape']} | "
                    f"step {updates}/{total} ({ups:.1f} u/s) | {self.model.job}")
            if banner!=self.run_banner.get():self.run_banner.set(banner)
            if status['status'] in {'completed','interrupted','failed'}:
                term=(str(self.model.job),status['status'])
                if term!=self._last_terminal_run:
                    self._last_terminal_run=term
                    self.refresh_recent_runs()
        if self.jobs.job is not None and hasattr(self,'job_banner_var'):
            jstatus=search.get('status','starting')
            stage=search.get('stage','initializing worker')
            done_evals=search.get('evaluated_candidates')
            done_iters=search.get('completed_iterations')
            elapsed=int(search.get('elapsed_seconds',0))
            planned=self.active_search_plan.get('spec',self.active_search_plan or {}).get('evaluations') if self.active_search_plan else None
            if jstatus=='completed':
                pct=100.0
            elif done_evals and planned:
                pct=max(5.0,min(99.0,100.0*float(done_evals)/float(planned)))
            elif jstatus in {'starting','checking requirements','running'}:
                self._warmup_ticks=(self._warmup_ticks+1)%12
                pct=float(8*(self._warmup_ticks+1))
            else:
                pct=0.0
            self.job_progress_var.set(pct)
            eval_str=f"{done_evals}/{planned}" if (done_evals is not None and planned) else (str(done_evals) if done_evals is not None else '0')
            iter_str=f" | iter {done_iters}" if done_iters is not None else ''
            jbanner=f"JOB {self.jobs.job.name[-8:]} [{jstatus.upper()}] | {stage} | elapsed {elapsed}s"
            if jstatus=='failed' and search.get('error'):
                jbanner=f"JOB {self.jobs.job.name[-8:]} FAILED: {search['error'].splitlines()[0]}"
            elif jstatus=='completed':
                if search.get('operation')=='highres':
                    jbanner="HIGH-RES SIMULATION FINISHED | Verify output in Exports"
                elif search.get('operation')=='export':
                    jbanner='SAVED GALLERY WRITTEN | Verify output in Exports'
                elif search.get('operation') in {'supervised','temporal'}:
                    jbanner=f"SEARCH COMPLETE | Click 'Load selected search config to Run tab' | elapsed {elapsed}s"
                else:
                    jbanner=f"SEARCH COMPLETE | Click 'Open generated archive' to inspect results | elapsed {elapsed}s"
            if jbanner!=self.job_banner_var.get():self.job_banner_var.set(jbanner)
            meta_line=f"Folder: {self.jobs.job} | Evals: {eval_str}{iter_str} | Stage: {stage}"
            if meta_line!=self.job_meta_var.get():self.job_meta_var.set(meta_line)
            tail=search.get('log_tail','')
            if tail!=self._last_job_log_tail:
                self._last_job_log_tail=tail
                self.job_log_text.configure(state='normal')
                self.job_log_text.delete('1.0','end')
                self.job_log_text.insert('1.0',tail or '(waiting for backend output...)')
                self.job_log_text.see('end')
                self.job_log_text.configure(state='disabled')
            if jstatus in {'completed','interrupted','failed'}:
                done_tok=(str(self.jobs.job),jstatus)
                if done_tok!=self._last_completed_job:
                    self._last_completed_job=done_tok
                    if jstatus=='completed' and search.get('operation')=='highres':
                        self.message.set("High-resolution simulation finished. Export verification is in progress.")
        # Disk/state work only while a simulation is active or just finalized.
        if self.model.job:
            path=self.model.job/'control/live_state.pt'
            if path.exists() and path.stat().st_mtime_ns!=self.frame_stamp and not self.busy:
                self.busy=True;stamp=path.stat().st_mtime_ns;frame_job=self.model.job
                def read_frame():
                    import torch
                    return torch.load(path,map_location='cpu',weights_only=True)
                def got_frame(frame):
                    self.busy=False
                    if self.model.job!=frame_job:return
                    self.frame_stamp=stamp;self.live_static_image=None
                    self.live_state=frame['state'];self.frame_update=frame['completed_updates']
                    self.live_origin={'execution_id':frame_job.name,'source':str(path)}
                    self.show_live()
                future=self.pool.submit(read_frame)
                # Reset busy even if a worker fails to read a frame.
                def done(frame):got_frame(frame)
                self.futures.append((future,done))

    def close(self):
        if self.closing:return
        self.closing=True;self.model.command('stop');self.jobs.cancel()
        self.message.set('Stopping workers and retaining output. Closing after finalization.')
        self.async_call(lambda:(self.model.close(),self.jobs.close()),lambda result:None)


def main():
    parser=argparse.ArgumentParser(description='Coralai native desktop workbench')
    parser.add_argument('--config',type=Path)
    parser.add_argument('--window-size',type=int,nargs=2,default=(1440,900))
    parser.add_argument('--ui-scale',type=float,default=None,help='Optional UI font scale multiplier (0.75..2.0); auto-detected otherwise')
    parser.add_argument('--dpi-scale',type=float,help='Optional Tk pixel/point scaling override; platform default otherwise')
    parser.add_argument('--tab',choices=['run','atlases','launch','study','measurements','food','compare'],default='run')
    args=parser.parse_args()
    if args.ui_scale is not None and not .75<=args.ui_scale<=2:parser.error('UI scale must be 0.75..2')
    if args.dpi_scale is not None and not .5<=args.dpi_scale<=4:parser.error('Tk scaling must be 0.5..4 pixels per point')
    try:root=tk.Tk()
    except tk.TclError as error:raise SystemExit(f'Native Tk cannot connect to the desktop: {error}. No simulation or search started.')
    Desktop(root,args)
    root.mainloop()


if __name__=='__main__':main()
