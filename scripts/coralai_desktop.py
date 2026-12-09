"""Event-driven native workbench. One launcher, existing backend subprocess APIs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import os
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
from scripts.coralai_gui_display import (derived_display,
                                        export_display, export_contact_sheet, CONTENT_DISPLAY_LEGEND)
from scripts.coralai_gui_policy import (SEARCH_CAPABILITIES, ModeDrafts, Draft, protect_draft,
    example_name, example_group, world_name, gallery_presentation, simulation_name)

from scripts.coralai_world_view import (FrameData, WorldFrame, FOOD_PREVIEW, image_only_metadata, legend as world_legend)
from scripts.coralai_world_view_ui import WorldViewer


ATLAS_VIEW_CHOICES = (
    'Controller-content colors',
    'Derived: Min/Max R-energy G-infra B-ID',
    'Recorded: Binary scoring mask (224x224)',
)
LIVE_VIEW_CHOICES = (
    'Controller-content colors',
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
        self.inspection_cache = ImageCache(4)
        self.thumb_cache = ImageCache(256)
        self.atlas = self.entry = self.image = self.photo = self.display_provenance = None
        self.thumb_photos = {}
        self.entry_thumb_tokens = {}
        self.recent_run_records = []
        self.preview_token = self.frame_stamp = self.frame_update = None
        self.live_state = None
        self.live_data = FrameData()
        self.live_static_image = None
        self.closing = self.busy = self.thumb_inflight = self.thumb_rescan = False
        self.preview_generation = self.archive_generation = 0
        self.ui_seconds = []
        self.worker_poll_time=0.
        self.last_sim = (time.monotonic(), 0)
        self.sim_samples = [self.last_sim]
        self.spec = demo_spec()
        self.mode_drafts = ModeDrafts()
        self.view_kind = 'live'
        self.view_generation = 0
        self.active_search_plan = None
        self.target_settings = {'prompt': 'branching colonies'}
        self.source = 'recorded'
        self.loaded_label = self.model.catalog.presets[1].label if len(self.model.catalog.presets) > 1 else 'Default config'
        self.pending_modified = False
        self._last_job_log_tail = None
        self._last_completed_job = None
        self._last_terminal_run = None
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
        self.message = tk.StringVar(root, 'Choose an environment, adjust settings, then Start simulation.')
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
        ttk.Button(top_bar,text='Details / Help',command=self.show_help).pack(side='right',padx=4)
        self.book = ttk.Notebook(root)
        self.book.pack(fill='both', expand=True)
        self.run_tab, self.atlas_tab, self.launch_tab, self.study_tab = [ttk.Frame(self.book) for _ in range(4)]
        for tab, label in zip((self.run_tab,self.atlas_tab,self.launch_tab,self.study_tab),
                              ('Simulation','World galleries','Create / search','Study / measurements')):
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
        from scripts.coralai_results_ui import ResultsBrowser
        self.results_browser=ResultsBrowser(self.book,self)
        self.book.add(self.results_browser,text='All results')
        self.apply_ui_scale(self.current_ui_scale)
        self.message_label = ttk.Label(root, textvariable=self.message, wraplength=1200)
        self.message_label.pack(fill='x', padx=6, pady=3)
        root.bind('<Configure>', lambda e: self._set_wrap((self.message_label,), max(320, e.width - 24)) if e.widget is root else None, add='+')
        # No application key shortcuts. Native Entry/Treeview bindings own input.
        root.protocol('WM_DELETE_WINDOW', self.close)
        self.book.select({'run':self.run_tab, 'atlases':self.atlas_tab, 'launch':self.launch_tab,
                          'study':self.study_tab, 'measurements':self.study_tab, 'food':self.food_editor, 'compare':self.comparison, 'results':self.results_browser}.get(args.tab,self.run_tab))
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
        for name in ('live_viewer','atlas_viewer'):
            if hasattr(self,name):getattr(self,name).apply_scale(fonts)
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

    def run_snapshot(self):
        values = []
        for field in self.fields:
            try: value = field.model.parse(field.variable.get())
            except ValueError: value = ('draft', field.variable.get())
            values.append(value)
        return values, self.mutation.get()

    def guard_run(self):
        return not self.run_draft.dirty(self.run_snapshot()) or protect_draft(self.root, 'simulation settings', self.save_config)

    def guard_replacement(self):
        run_dirty = self.run_draft.dirty(self.run_snapshot())
        design_dirty = hasattr(self, 'food_editor') and self.food_editor.dirty
        if not run_dirty and not design_dirty: return True
        def save():
            if design_dirty: self.food_editor.save()
            if run_dirty: self.save_config()
            return True
        return protect_draft(self.root, 'environment and simulation settings', save)

    def refresh_environment_selector(self):
        from scripts.coralai_food_designs import library_items
        selected = self.presets.selection()
        selected_path = None
        if selected and selected[0].startswith('d') and hasattr(self,'environment_items'):
            selected_path = self.environment_items[int(selected[0][1:])]['path']
        self.presets.delete(*self.presets.get_children())
        source = self.environment_source.get()
        if source == 'Examples':
            groups = {}
            for index, preset in enumerate(self.model.catalog.presets):
                if index == 2: continue  # Same configuration as handmade; recorded runs stay distinct.
                name = example_group(index)
                if name not in groups:
                    groups[name] = self.presets.insert('', 'end', text=name, open=index<13)
                self.presets.insert(groups[name], 'end', iid=f'p{index}', text=example_name(preset))
        elif source == 'My environments':
            self.environment_items = library_items()
            for index, row in enumerate(self.environment_items):
                settings = row.get('settings',{})
                suffix = f" | {row['grid'][0]} cells | move every {settings.get('shift_interval',0)} updates" if row.get('grid') else ''
                self.presets.insert('', 'end', iid=f'd{index}', text=row['name']+suffix)
            if not self.environment_items: self.message.set('No saved environments yet. Create a design or import a bundle.')
        else:
            name = self.food_editor.name.variable.get() if hasattr(self, 'food_editor') else 'Current design'
            self.presets.insert('', 'end', iid='current', text=name)
        if source=='My environments' and selected_path is not None:
            for index,row in enumerate(self.environment_items):
                if row['path']==selected_path: self.presets.selection_set(f'd{index}')
        elif selected and self.presets.exists(selected[0]): self.presets.selection_set(selected[0])

    def select_environment(self):
        # Modal waits dispatch queued Treeview events on this same UI thread.
        if getattr(self, '_selecting_environment', False): return
        selected = self.presets.selection()
        if not selected: return
        iid = selected[0]
        key = iid
        if iid.startswith('d'): key = str(self.environment_items[int(iid[1:])]['path'])
        if key == getattr(self, '_environment_loaded', 'p1'): return
        self._selecting_environment = True
        try:
            if iid.startswith('p'):
                if not self.load_preset(iid):
                    self.restore_environment_selection()
                    return
            elif iid.startswith('d'):
                row = self.environment_items[int(iid[1:])]
                if not self.guard_replacement():
                    self.restore_environment_selection()
                    return
                if row['reference'] is None: raise ValueError(f'Cannot read environment: {row["path"]}')
                self.food_editor.open(row['path'], guarded=True)
                # The editor is a copy; running the library item uses its exact saved inputs.
                from scripts.coralai_food_designs import pending_design
                self.model.pending = pending_design(self.food_editor.imported_config or self.model.pending, row['reference'])
                self.model.provenance = {'food_design': row['reference'], 'operation': 'library environment'}
                self.sync_run(source_label=row['name'])
                self.preview_environment()
            elif iid == 'current':
                if self.food_editor.use() is None:
                    self.restore_environment_selection()
                    return
                self.preview_environment()
            else: return
            self._environment_loaded = key
            if self.presets.exists(iid): self.presets.selection_set(iid)
        finally:
            self._selecting_environment = False

    def restore_environment_selection(self):
        key = getattr(self, '_environment_loaded', 'p1')
        self.presets.selection_remove(*self.presets.selection())
        if key is not None and self.presets.exists(key): self.presets.selection_set(key)
        elif self.environment_source.get() == 'My environments':
            for index, row in enumerate(self.environment_items):
                if str(row['path']) == key: self.presets.selection_set(f'd{index}')

    def preview_environment(self):
        from scripts.coralai_food_designs import from_config
        from external.coralai.experiments.coral_dev.food_design import preview
        self.view_kind = 'environment'; self.view_generation += 1
        token = self.view_generation
        config, provenance = deepcopy(self.model.pending), deepcopy(self.model.provenance)
        editor_token = self.food_editor.snapshot() if hasattr(self,'food_editor') else None
        def work():
            design = from_config(config, provenance)
            return design, preview(design), FrameData(reserves=design.capacity.copy())
        def done(value):
            if token != self.view_generation: return
            design, image, data = value
            if editor_token is not None and self.food_editor.snapshot() == editor_token:
                self.food_editor.replace(design)
            self.live_state = None; self.live_static_image = image; self.live_data = data
            self.live_origin = {'operation':'environment preview', 'configuration':config, 'provenance':provenance, 'renderer':FOOD_PREVIEW, 'backend':'original', 'environment_preview_id':token}
            self.frame_update = None; self.frame_stamp = ('environment', token)
            self.run_banner.set(f'Environment: {self.loaded_label} | {config["shape"]} x {config["shape"]} cells')
            self.live_legend.configure(text='Food reserves: green covered cells, dark empty cells')
            self.show_live(force=True)
        self.async_call(work, done)

    def edit_environment(self):
        self.book.select(self.food_editor)
        if self.environment_source.get() != 'Current design': self.food_editor.copy_pending()

    def show_help(self):
        window = tk.Toplevel(self.root); window.title('Details / Help'); window.geometry('950x650')
        text = tk.Text(window, wrap='word', padx=12, pady=12)
        text.pack(fill='both', expand=True)
        text.insert('1.0', 'Choose an environment, edit settings, then Start simulation. Food-region boundaries guide resources; they are not physical walls. Repeated simulations can follow different trajectories, including with the same seed.\n\n'
            'Interactive colony colors use canonical controller contents for hue, infrastructure for brightness and energy for glow. Gray occupied cells lack a content mapping. Older recorded colors can use local IDs. Binary occupancy scoring is a separate view.\n\n'
            'An initial reserve budget measures stored food at update zero. Release schedules control delivery and remain separate. Geometry uses the same compiler for preview and execution. Original Coralai designs require the original CPU backend.\n\n'
            'Saved results retain their recorded physics, renderer and source identities. Loading settings prepares a new run using the current backend. World gallery dates are recorded collection labels unless explicitly identified as job timestamps. Early JAX galleries have unrecorded execution dates and weeks.\n\n'
            'Controller diversity: entropy of deployed controller contents in bits. Sampled controller-content persistence: fraction retained between the specified sampled observations. Smoothed resource entropy: spatial resource distribution, in bits; entropy settings and observation windows appear in Study and Compare details.\n\n')
        current = {'simulation_settings':self.model.pending, 'provenance':self.model.provenance,
                   'viewed_image':getattr(self,'live_origin',{}), 'active_simulation':str(self.model.job),
                   'search_job':str(self.jobs.job), 'environment_library':getattr(self,'environment_items',[]),
                   'last_saved_settings':getattr(self,'last_settings_path',None),
                   'last_saved_search_plan':getattr(self,'last_plan_path',None),
                   'applied_food_preview':self.food_editor.shape_controls.applied_details()}
        text.insert('end', json.dumps(current, indent=2, default=str)); text.configure(state='disabled')

    def make_run(self):
        pane = ttk.Panedwindow(self.run_tab, orient='horizontal'); pane.pack(fill='both',expand=True)
        presets = ttk.Frame(pane); settings_panel = ScrollPanel(pane, width=420); view = ttk.Frame(pane)
        pane.add(presets,weight=2); pane.add(settings_panel,weight=3); pane.add(view,weight=5)
        settings = settings_panel.body
        ttk.Label(presets,text='Environment').pack(anchor='w')
        self.environment_source = tk.StringVar(value='Examples')
        selector = ttk.Combobox(presets, textvariable=self.environment_source, state='readonly',
                               values=['Examples','My environments','Current design'])
        selector.pack(fill='x'); self._scaled_combos.append(selector)
        selector.bind('<<ComboboxSelected>>', lambda e: self.safe(self.refresh_environment_selector))
        self.presets = self.tree(presets, height=10)
        self.refresh_environment_selector()
        self.presets.selection_set('p1')
        self.presets.bind('<<TreeviewSelect>>',lambda e:self.safe(self.select_environment))
        self.button(presets,'Edit environment',self.edit_environment)
        ttk.Label(presets, text='Recent simulations').pack(anchor='w', pady=(10, 2))
        self.recent_runs_tree = self.tree(presets, height=5)
        run_btns = ttk.Frame(presets); run_btns.pack(fill='x')
        ttk.Button(run_btns, text='Inspect run view', command=lambda: self.safe(self.inspect_recent_run)).pack(side='left', fill='x', expand=True, padx=(0, 2))
        ttk.Button(run_btns, text='Refresh runs', command=lambda: self.safe(self.refresh_recent_runs)).pack(side='left', fill='x', expand=True)

        pending_box = ttk.LabelFrame(settings, text='Simulation settings', style='Section.TLabelframe')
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
        self.world_shape = self.field(settings,'Square grid size (32..512 cells)',self.model.pending['shape'],
            lambda text: validate_shape_for_config(self.model.pending, integer(32, 512)(text)),
            lambda value:self.model.pending.update(shape=value),self.fields, on_commit=on_edit)
        self.steps = self.field(settings,'Updates (steps)',self.model.pending['steps'],integer(1,100000),
            lambda value:self.model.pending.update(steps=value),self.fields, on_commit=on_edit)
        self.mutation = tk.BooleanVar(value=self.model.pending['mutation_enabled'])
        ttk.Checkbutton(settings,text='Mutation enabled',variable=self.mutation,
                        command=lambda:(self.model.pending.update(mutation_enabled=self.mutation.get()),
                                        self.refresh_pending_summary(edited=True))).pack(anchor='w', pady=2)
        self.start_button = self.button(settings,'Start simulation',self.start_simulation)
        self.pause_button = self.button(settings,'Pause',lambda:self.model.command('pause'))
        self.resume_button = self.button(settings,'Resume',lambda:self.model.command('resume'))
        self.stop_button = self.button(settings,'Stop',self.stop_simulation)
        self.button(settings,'Clear view',self.clear_view)
        self.button(settings,'Save simulation settings',self.save_config)
        ttk.Label(settings, text='Live view mode:').pack(anchor='w', pady=(6, 0))
        self.live_view_mode = tk.StringVar(value=LIVE_VIEW_CHOICES[0])
        live_combo = ttk.Combobox(settings, textvariable=self.live_view_mode, state='readonly', values=list(LIVE_VIEW_CHOICES))
        live_combo.pack(fill='x', pady=(2, 4))
        live_combo.bind('<<ComboboxSelected>>', lambda _e: self.on_live_mode_change())
        self._scaled_combos.append(live_combo)
        self.live_scoring = tk.BooleanVar(value=False)
        self.button(settings,'View current simulation',self.view_current_simulation)
        self.button(settings,'Export full world PNG',self.export_live)
        settings_panel.refresh_wheel()

        self.run_banner = tk.StringVar(value='Choose an environment to preview.')
        self.run_banner_label = ttk.Label(view, textvariable=self.run_banner, style='ActiveRun.TLabel', wraplength=650)
        self.run_banner_label.pack(fill='x')
        self.live_viewer = WorldViewer(view, self)
        self.live_viewer.pack(fill='both', expand=True)
        self.live_canvas = self.live_viewer.canvas
        self.live_legend = ttk.Label(view,text=CONTENT_DISPLAY_LEGEND,wraplength=650)
        view.bind('<Configure>', lambda e: self._set_wrap((self.run_banner_label, self.live_legend), max(240, e.width - 24)) if e.widget is view else None, add='+')
        self.sync_run(source_label=self.loaded_label)
        self._environment_loaded = None
        for field in self.fields:
            field.variable.trace_add('write', lambda *_: self.invalidate_workload())
        self.refresh_recent_runs()

    def refresh_pending_summary(self, edited=False):
        self.pending_modified = hasattr(self, 'run_draft') and self.run_draft.dirty(self.run_snapshot())
        pending = self.model.pending
        env_opts = pending.get('env_options') or {}
        layout = 'user food design' if env_opts.get('food_design') else (env_opts.get('resource_layout') or {}).get('kind')
        env_desc = f"{pending['env']} ({layout})" if layout else pending['env']
        mut_desc = 'enabled' if pending['mutation_enabled'] else 'disabled'
        state_desc = 'Edited settings' if self.pending_modified else 'Ready'
        self.pending_text.set(
            f"{self.loaded_label}\n"
            f"World: {pending['shape']} x {pending['shape']} | Updates: {pending['steps']} | Food shape: {env_desc}\n"
            f"Seed: {pending['seed']} | Food shift: interval {env_opts.get('shift_interval', 0)}, +{env_opts.get('shift_cells', 1)}y | Mutation: {mut_desc}\n"
            f"State: {state_desc}"
        )
        if edited:
            self.transfer_notice.set('Edited settings apply on Start')
            self.invalidate_workload()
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
        self.loaded_run_config = deepcopy(pending)
        self.run_draft = Draft(self.run_snapshot())
        self.refresh_pending_summary(edited=False)
        env_opts = pending.get('env_options') or {}
        self.transfer_notice.set(
            f"{self.loaded_label} | Start when ready"
        )
        fixed = bool(env_opts.get('food_design') or env_opts.get('resource_layout'))
        self.world_shape.entry.configure(state='disabled' if fixed else 'normal')
        self.world_shape.label_widget.configure(text=f'Square grid: {pending["shape"]} cells (saved geometry)' if fixed else 'Square grid size (32..512 cells)')
        self.invalidate_workload()
        self._environment_loaded = None
        self.presets.selection_remove(*self.presets.selection())

    def refresh_recent_runs(self):
        self.recent_run_records = self.model.recent_runs(limit=12)
        self.recent_runs_tree.delete(*self.recent_runs_tree.get_children())
        for idx, run in enumerate(self.recent_run_records):
            label = simulation_name(run)
            self.recent_runs_tree.insert('', 'end', iid=f'r{idx}', text=label)

    def inspect_recent_run(self):
        selected = self.recent_runs_tree.selection()
        if not selected or not selected[0].startswith('r'):
            raise ValueError('Select a recent new execution first')
        run = self.recent_run_records[int(selected[0][1:])]
        self.view_kind = 'saved'; self.view_generation += 1
        token = self.view_generation
        self.live_state = self.live_static_image = None
        self.live_origin = {}; self.frame_update = None
        self.live_viewer.clear()
        self.run_banner.set(
            f"Saved simulation: {simulation_name(run)}"
        )
        if run['live_state'] is not None:
            path = run['live_state']
            def load_tensor():
                from scripts.coralai_world_view import load_live_payload
                return load_live_payload(path, run['execution_id'])
            def loaded(frame):
                if token != self.view_generation: return
                self.live_static_image = None
                self.live_state = frame['state']
                self.live_data = frame['_inspection']
                self.live_origin={'execution_id':run['execution_id'],'source':str(path),
                    'source_payload_sha256':frame['_source_sha256'],
                    **{k:frame[k] for k in ('physics_contract','simulator_provenance','controller_signature_definition','controller_mapping_unavailable') if k in frame}}
                self.frame_update = frame.get('completed_updates', run['completed_updates'])
                self.frame_stamp = f"inspected:{run['execution_id']}:{self.frame_update}"
                self.show_live(force=True)
                self.message.set('Saved simulation loaded.')
            self.async_call(load_tensor, loaded)
        elif run['final_screenshot'] is not None:
            shot = run['final_screenshot']
            def loaded_png(img):
                if token != self.view_generation: return
                self.live_state = None
                self.frame_update = None
                self.live_static_image = img
                self.live_origin={'execution_id':run['execution_id'],'source':str(shot),'source_sha256':digest(shot),'operation':'copy recorded screenshot'}
                self.frame_stamp = f"inspected_png:{run['execution_id']}"
                self.live_data = FrameData()
                self.show_live(force=True)
                self.live_legend.configure(text=f'Saved run screenshot: {shot.name}')
                self.message.set('Saved simulation image loaded.')
            self.async_call(lambda: Image.open(shot).convert('RGB'), loaded_png)
        else:
            self.message.set(f"No preview image saved yet in {run['directory']} (status: {run['status']}).")

    def on_live_mode_change(self):
        self.live_scoring.set(self.live_view_mode.get() == LIVE_VIEW_CHOICES[2])
        self.show_live(force=True)

    def load_preset(self, iid=None):
        if iid is None:
            selected = self.presets.selection()
            if not selected:return
            iid = selected[0]
        if not iid.startswith('p'):return
        preset = self.model.catalog.presets[int(iid[1:])]
        if not self.guard_replacement(): return False
        self.model.load(preset)
        self.sync_run(source_label=example_name(preset))
        self.preview_environment()
        self.message.set('Environment ready. Adjust settings, then Start simulation.')
        return True

    def prepare_run(self):
        self.commit(self.fields)
        validate_shape_for_config(self.model.pending, self.model.pending['shape'])
        self.model.pending['mutation_enabled'] = self.mutation.get()
        self.refresh_pending_summary(edited=False)
        return configuration(self.model.pending)

    def start_simulation(self):
        if self.jobs.active or self.closing: raise ValueError('Finish or cancel the search worker first')
        effective = self.prepare_run()
        if self.environment_source.get()=='Current design' and self._environment_loaded=='current':
            from scripts.coralai_food_designs import pending_design
            reference = self.food_editor.run_reference()
            current = pending_design(effective, reference)
            # Explicit simulation-form edits override the design's saved movement.
            for key in ('shift_interval','shift_cells'):
                if effective['env_options'].get(key) != self.loaded_run_config['env_options'].get(key):
                    current['env_options'][key] = effective['env_options'][key]
            self.model.pending = configuration(current)
            self.model.provenance = {'food_design':reference,'operation':'current design at Start'}
            self.sync_run(source_label=f'Food design: {self.food_editor.model.design.name}')
            self._environment_loaded = 'current'
            if self.presets.exists('current'): self.presets.selection_set('current')
            effective = self.model.pending
        self.model.start(); self.frame_stamp = None; self.live_state = None; self.live_static_image = None
        self.live_viewer.clear()
        self.view_kind = 'live'; self.view_generation += 1
        self._last_terminal_run = None
        self.run_banner.set(f"Starting simulation: {self.loaded_label} | seed {effective['seed']} | {effective['shape']} x {effective['shape']} | 0/{effective['steps']} updates")
        self.refresh_recent_runs()
        self.message.set('Simulation started.')

    def stop_simulation(self):
        if self.model.active:
            self.model.command('stop'); self.message.set('Stopping at an update boundary; output is retained.')

    def clear_view(self):
        self.view_kind = 'cleared'; self.view_generation += 1
        self.live_state = self.live_static_image = None
        self.live_origin = {}; self.frame_update = None
        self.live_viewer.clear()
        self.live_legend.configure(text='')
        self.run_banner.set('View cleared')

    def view_current_simulation(self):
        self.view_kind = 'live'; self.view_generation += 1; self.frame_stamp = None
        self.live_state = self.live_static_image = None
        self.live_viewer.clear()
        self.poll_workers()

    def save_config(self):
        self.prepare_run()
        path = self.model.save_config()
        self.run_draft.accept(self.run_snapshot())
        self.last_settings_path = str(path)
        self.message.set('Simulation settings saved. Location is in Details / Help.')
        return path

    def make_atlas(self):
        pane = ttk.Panedwindow(self.atlas_tab,orient='horizontal'); pane.pack(fill='both',expand=True)
        left, middle, right = [ttk.Frame(pane) for _ in range(3)]
        pane.add(left,weight=2);pane.add(middle,weight=2);pane.add(right,weight=6)
        ttk.Label(left,text='World galleries').pack(anchor='w')
        self.archives = self.tree(left)
        self.refresh_archives()
        self.archives.bind('<<TreeviewSelect>>',self.choose_archive)
        self.button(left,'Refresh world galleries',self.refresh_archives)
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
        ttk.Label(view_bar, text='Display:').pack(side='left', padx=(0, 6))
        self.atlas_view_mode = tk.StringVar(value=ATLAS_VIEW_CHOICES[0])
        atlas_mode_combo = ttk.Combobox(view_bar, textvariable=self.atlas_view_mode, state='readonly', values=list(ATLAS_VIEW_CHOICES))
        self.atlas_mode_combo = atlas_mode_combo
        atlas_mode_combo.pack(side='left', fill='x', expand=True)
        atlas_mode_combo.bind('<<ComboboxSelected>>', lambda _e: self.on_atlas_mode_change())
        self._scaled_combos.append(atlas_mode_combo)
        self.scoring = tk.BooleanVar(value=False)
        self.atlas_viewer = WorldViewer(right, self)
        self.atlas_viewer.pack(fill='both', expand=True)
        self.atlas_canvas = self.atlas_viewer.canvas
        self.summary = tk.StringVar(); self.legend = tk.StringVar()
        self.summary_label = ttk.Label(right,textvariable=self.summary,wraplength=750)
        self.summary_label.pack(fill='x')
        self.legend_label = ttk.Label(right,textvariable=self.legend,wraplength=750)
        def _wrap_right(event):
            if event.widget is right:
                self._set_wrap((self.summary_label, self.legend_label), max(240, event.width - 24))
        right.bind('<Configure>', _wrap_right, add='+')
        buttons = ttk.Frame(right); buttons.pack(fill='x')
        self.load_entry_button = self.button(buttons,'Run these settings',self.load_entry)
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
        self.button(buttons,'Export saved gallery',lambda:self.native_action('export'))
        self.button(buttons,'Re-execute selected entry with recorded source checks',lambda:self.native_action('reexecute'))
        self.details = tk.BooleanVar(value=False)
        ttk.Checkbutton(right,text='Details',variable=self.details,command=self.update_details).pack(anchor='w')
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
        groups, families = {}, {}
        for index, atlas in enumerate(self.library.archives):
            group_name, label, family = gallery_presentation(atlas)
            if group_name not in groups:
                groups[group_name] = self.archives.insert('', 'end', text=group_name, open=not group_name.startswith('Developer'))
            parent = groups[group_name]
            if family:
                key, family_label = family
                if key not in families: families[key] = self.archives.insert(parent, 'end', text=family_label, open=True)
                parent = families[key]
            self.archives.insert(parent, 'end', iid=f'a{index}', text=label)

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
        self.atlas_viewer.clear()
        self.image = None; self.preview_token = None
        self.thumb_photos.clear();self.entry_thumb_tokens.clear();self.thumb_inflight=self.thumb_rescan=False
        self.entries.delete(*self.entries.get_children())
        self.message.set('Loading world gallery...')
        self.archive_generation+=1;self.preview_generation+=1
        generation=self.archive_generation
        def done(value):
            if generation!=self.archive_generation or self.closing:return
            self.atlas=value;self.entry=None
            self.atlas_mode_combo.configure(state='readonly' if value.backend=='original' else 'disabled')
            self.thumb_photos.clear();self.entry_thumb_tokens.clear()
            self.entries.delete(*self.entries.get_children())
            for index,entry in enumerate(value.entries):self.entries.insert('','end',iid=f'e{index}',text=world_name(entry))
            if value.entries:
                self.entries.selection_set('e0');self.entries.focus('e0');self.entries.see('e0')
                self.root.after_idle(self.visible_thumbnails)
            self.message.set(f'{len(value.entries)} saved worlds | {value.backend} backend')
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
            try:image,_=self.cache.get(('display',str(atlas.directory),entry.row,display_mode),lambda:derived_display(atlas,entry,mode='content' if display_mode=='hsv' else display_mode))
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
            image = entry.image()
            if atlas.backend == 'original':
                try:
                    derived, provenance, data = derived_display(atlas, entry,
                        mode='content' if display_mode=='hsv' else 'minmax', include_data=True)
                    if display_mode=='scoring':
                        provenance = provenance | {'renderer':'occupancy_binary_nearest_v1',
                            'operation':'view recorded scoring image with matching saved state'}
                        return image, provenance, data
                    return derived, provenance, data
                except (ValueError, FileNotFoundError) as error:
                    return image, {'unavailable':str(error)}, FrameData()
            return image, None, FrameData()
        def done(value):
            if generation!=self.preview_generation or self.closing:return
            self.image,self.display_provenance,data=value
            image_data, recorded_timing = image_only_metadata(atlas, entry)
            if data.grid is None:data = image_data
            self.preview_token=(str(atlas.directory),entry.row,display_mode)
            unavailable=(self.display_provenance or {}).get('unavailable')
            derived_active=bool(display_mode!='scoring' and self.display_provenance and not unavailable)
            renderer = ((self.display_provenance or {}).get('renderer') if not unavailable else None)
            if not renderer:
                renderer = ('occupancy_binary_nearest_v1' if atlas.backend=='original' else
                            'jax_recorded_rgb' if atlas.kind!='legacy' else 'unrecorded')
            self.legend.set(world_legend(renderer, atlas.legend))
            config=entry.config or {}
            shape=config.get('shape','unrecorded');steps=config.get('steps','unrecorded')
            if atlas.kind=='jax':
                shape=atlas.metadata.get('substrate',{}).get('settings',{}).get('grid','see provenance')
                steps=atlas.metadata.get('arguments',{}).get('rollout_steps','see provenance')
            kind_label=(f'derived {display_mode.upper()} preview {self.image.width} x {self.image.height} (scoring image 224 x 224)'
                        if derived_active else f'recorded image {self.image.width} x {self.image.height}')
            self.summary.set(f'{gallery_presentation(atlas)[1]} | {world_name(entry)} | {shape} cells, {steps} updates | {kind_label}')
            provenance = deepcopy(entry.provenance) | recorded_timing | (self.display_provenance or {}) | {
                'atlas':str(atlas.directory), 'entry_id':entry.identity, 'backend':atlas.backend,
                'renderer':renderer, 'display_mode':'controller-content' if display_mode=='hsv' else display_mode}
            if atlas.kind=='jax':
                provenance['recorded_renderer_source_sha256'] = deepcopy(atlas.metadata.get('world_source_sha256',{}))
            self.atlas_viewer.set_frame(WorldFrame(self.image, provenance, renderer, data, atlas.legend), self.preview_token)
            self.message.set(unavailable or 'Saved result loaded. Run these settings prepares a new trajectory.')
            self.update_details()
        key=('inspectable-display',str(atlas.directory),entry.row,display_mode)
        self.async_call(lambda:self.inspection_cache.get(key,build),done)

    def redraw_preview(self):
        if self.image is not None:
            if self.preview_token=='study-gallery':
                self.atlas_viewer.set_frame(WorldFrame(self.image,
                    {'operation':'recorded contact sheet','source':str(self.model.catalog.atlas())},
                    'unrecorded', recorded_legend='Recorded occupancy contact sheet; each tile is a separate result.'), self.preview_token)
            else:self.atlas_viewer.schedule_draw()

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
                'directory':str(self.atlas.directory), 'entry_id':self.entry.identity, 'row':self.entry.row,
                'collection_metadata':self.atlas.metadata,
                'recorded':self.entry.provenance,'derived':self.display_provenance},indent=2))
            if not self.details_frame.winfo_ismapped():
                self.details_frame.pack(fill='x',pady=(2,0))
        else:
            if self.details_frame.winfo_ismapped():
                self.details_frame.pack_forget()
        self.details_text.configure(state='disabled')

    def load_entry(self):
        if self.entry is None or self.atlas.backend!='original':raise ValueError('Choose an original-Coralai entry; JAX controllers use a different simulator')
        if not self.guard_replacement(): return
        self.model.pending=configuration(self.entry.config);self.model.provenance=deepcopy(self.entry.provenance)
        self.sync_run(source_label=f'Atlas: {self.atlas.label} / {self.entry.label}')
        self.book.select(self.run_tab)
        self.message.set('Selected world settings ready. Choose Start simulation.')

    def export_selected(self):
        if self.image is None or self.entry is None:raise ValueError('Select an individual saved entry first')
        expected=(str(self.atlas.directory),self.entry.row,self._active_display_mode(self.atlas))
        if self.preview_token!=expected:raise ValueError('Wait for the selected view to finish loading')
        frame = self.atlas_viewer.frame
        if frame is None:raise ValueError('Wait for the saved world to load')
        image, provenance = frame.image, deepcopy(frame.provenance)
        path=self.exports.destinations.choose(self.root,name='selected_view.png')
        if path is not None:
            self.exports.submit('Selected saved view PNG',path,lambda:export_display(image,provenance,path=path))

    def export_sheet(self):
        if self.atlas is None:raise ValueError('Choose a world gallery first')
        destination=self.exports.destinations.bundle(self.root,'gallery')
        if destination is None:return
        atlas=self.atlas
        display_mode=Desktop._active_display_mode(self,atlas)
        derived=atlas.backend=='original' and display_mode!='scoring'
        tile=max(384, self.image.width if self.image is not None and atlas.backend=='jax' else 384)
        self.exports.submit('Contact sheet and individual PNGs',destination,
            lambda:export_contact_sheet(atlas,tile=tile,derived=derived,
                display_mode=('content' if display_mode=='hsv' else 'minmax'),destination=destination))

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
        if self.atlas is None:raise ValueError('Choose a world gallery first')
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
        self.mode_selection=tk.StringVar(value=SEARCH_CAPABILITIES[self.mode.get()].title)
        ttk.Label(left,text='Search mode:').pack(anchor='w')
        mode=ttk.Combobox(left,textvariable=self.mode_selection,state='readonly',
            values=[cap.title for cap in SEARCH_CAPABILITIES.values()])
        def choose_mode(event=None):
            self.mode.set(next(key for key,cap in SEARCH_CAPABILITIES.items() if cap.title==self.mode_selection.get()))
            self.change_mode()
        mode.pack(fill='x',pady=(2,4));mode.bind('<<ComboboxSelected>>',choose_mode)
        self._scaled_combos.append(mode)
        self.profile=tk.StringVar(value='Small development demo')
        ttk.Label(left,text='Preset workload profile:').pack(anchor='w')
        profiles=ttk.Combobox(left,textvariable=self.profile,state='readonly',values=[
            'Small development demo','128-world JAX gallery'])
        profiles.pack(fill='x',pady=(2,6));profiles.bind('<<ComboboxSelected>>',lambda event:self.load_profile())
        self._scaled_combos.append(profiles)
        self.launch_inputs={}
        for key,label,high in [('pop_size','Archive / optimizer population',128),('n_child','Children per archive iteration',32),
                               ('n_iters','Iterations',1000),('rollout_steps','Updates per world',4096),
                               ('optimizer_seed','Optimizer seed',2**32-1),('simulation_seed','Development simulation seed',2**32-1)]:
            low=0 if key in {'n_iters','optimizer_seed','simulation_seed'} else 1
            self.launch_inputs[key]=self.field(left,label,self.spec[key],integer(low,high),
                lambda value,key=key:self.spec.update({key:value}),self.search_fields)
        self.grid_row = ttk.Frame(left); self.grid_row.pack(fill='x')
        ttk.Label(self.grid_row,text='World grid size (cells):').pack(anchor='w',pady=(4,0))
        self.jax_grid=tk.StringVar(value=str(self.spec.get('grid',128)))
        self.jax_grid_combo=ttk.Combobox(self.grid_row,textvariable=self.jax_grid,state='readonly',values=['128','256','512'])
        self.jax_grid_combo.pack(fill='x',pady=(2,4))
        self.jax_grid_combo.bind('<<ComboboxSelected>>',lambda _e:self.spec.update(grid=int(self.jax_grid.get())))
        self._scaled_combos.append(self.jax_grid_combo)
        self.render_row = ttk.Frame(left); self.render_row.pack(fill='x')
        ttk.Label(self.render_row,text='Saved image size (pixels):').pack(anchor='w',pady=(2,0))
        self.jax_render_size=tk.StringVar(value=str(self.spec.get('render_size',224)))
        self.jax_render_combo=ttk.Combobox(self.render_row,textvariable=self.jax_render_size,state='readonly',values=['224','512','768'])
        self.jax_render_combo.pack(fill='x',pady=(2,4))
        self.jax_render_combo.bind('<<ComboboxSelected>>',lambda _e:self.spec.update(render_size=int(self.jax_render_size.get())))
        self._scaled_combos.append(self.jax_render_combo)

        self.target=self.field(right,'Text target',self.target_settings['prompt'],target,
            lambda value:self.target_settings.update(prompt=value),self.search_fields)
        hint_label = ttk.Label(right,text='',wraplength=500)
        hint_label.pack(fill='x')
        self.workload=tk.StringVar(value='Press Preview workload after editing. Nothing runs until explicit Start.')
        workload_label = ttk.Label(right,textvariable=self.workload,style='Pending.TLabel',wraplength=550)
        workload_label.pack(fill='x',pady=8)
        self.button(right,'Preview workload',self.preview_workload)
        self.button(right,'Save search plan / target',self.save_plan)
        self.search_start_button = self.button(right,'Start search',self.start_search)
        self.search_cancel_button = self.button(right,'Cancel search',self.jobs.cancel)
        self.search_open_button = self.button(right,'Open world gallery',self.open_generated)
        self.search_load_button = self.button(right,'Run selected settings',self.load_supervised_result)
        self.recipe=tk.StringVar()
        recipe_label = ttk.Label(right,textvariable=self.recipe,wraplength=550)
        recipe_label.pack(fill='x',pady=(6,2))
        self.inherited_summary=tk.StringVar()
        inherited_label = ttk.Label(right,textvariable=self.inherited_summary,style='Notice.TLabel',wraplength=550)
        inherited_label.pack(fill='x',pady=(0,6))
        note_label = ttk.Label(right,text='',wraplength=550)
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
        for field in self.search_fields:
            field.variable.trace_add('write', lambda *_: self.invalidate_workload())
        for variable in (self.jax_grid, self.jax_render_size):
            variable.trace_add('write', lambda *_: self.invalidate_workload())
        self.apply_search_capability()
        self.refresh_inherited_summary()

    def invalidate_workload(self):
        if hasattr(self, 'workload'):
            self.workload.set('Settings changed. Preview workload before Start.')
        self.workload_plan = None

    def apply_search_capability(self):
        cap = SEARCH_CAPABILITIES[self.mode.get()]
        self.mode_selection.set(cap.title)
        self.grid_row.pack(fill='x'); self.render_row.pack(fill='x')
        for key, field in self.launch_inputs.items():
            field.pack_forget()
            if key in cap.bounds:
                low, high = cap.bounds[key]
                field.model.parse = integer(low, high)
                label = {'pop_size': 'Worlds to keep' if 'atlas' in self.mode.get() else 'Population',
                         'n_child':'Children per iteration', 'n_iters':'Iterations', 'rollout_steps':'Updates per world',
                         'optimizer_seed':'Search seed', 'simulation_seed':'Simulation seed'}[key]
                field.label_widget.configure(text=f'{label} ({low}..{high})')
                field.pack(fill='x', pady=2, before=self.grid_row)
        self.target.pack_forget()
        if cap.target: self.target.pack(fill='x', before=self.target.master.winfo_children()[1])
        for row in (self.grid_row, self.render_row):
            row.pack_forget()
            if cap.grid: row.pack(fill='x')
        self.recipe.set(cap.note)
        self.refresh_inherited_summary()

    def active_search_fields(self):
        cap = SEARCH_CAPABILITIES[self.mode.get()]
        return [self.launch_inputs[key] for key in cap.bounds] + ([self.target] if cap.target else [])

    def refresh_inherited_summary(self):
        if not hasattr(self, 'inherited_summary'):
            return
        if self.mode.get().startswith('Original'):
            p = self.model.pending
            env_opts = p.get('env_options') or {}
            layout = 'user food design' if env_opts.get('food_design') else (env_opts.get('resource_layout') or {}).get('kind') or 'plain'
            self.inherited_summary.set(
                f"Environment: {self.loaded_label} | {p['shape']}x{p['shape']} cells | "
                f"{p['steps']} updates | {layout} | mutation {'on' if p['mutation_enabled'] else 'off'}"
            )
        else:
            self.inherited_summary.set('JAX uses its separate prototype configuration. Original-Coralai food designs require an Original search mode.' if (self.model.pending.get('env_options') or {}).get('food_design') else '')

    def change_mode(self):
        self.spec['grid'] = int(self.jax_grid.get())
        self.spec['render_size'] = int(self.jax_render_size.get())
        texts = {key:field.variable.get() for key,field in self.launch_inputs.items()}
        self.spec, texts, profile = self.mode_drafts.switch(self.mode.get(), self.spec, texts, self.profile.get())
        for key, field in self.launch_inputs.items():
            field.reset(self.spec[key])
            if key in texts: field.variable.set(texts[key])
        self.profile.set(profile)
        self.jax_grid.set(str(self.spec.get('grid',128)))
        self.jax_render_size.set(str(self.spec.get('render_size',224)))
        self.apply_search_capability()
        self.invalidate_workload()

    def load_profile(self):
        if self.profile.get().startswith('Historical') or self.profile.get()=='128-world JAX gallery':
            if SEARCH_CAPABILITIES[self.mode.get()].backend != 'jax':
                self.profile.set('Small development demo')
                raise ValueError('The 128-world profile requires JAX. Select JAX explicitly to use it; current settings were preserved.')
            profile=read_json(ROOT/'configs/coralai_gui_profiles.json')['historical_128_adaptation']
            self.spec=deepcopy(profile['spec'])
            self.spec.setdefault('grid', 128)
            self.spec.setdefault('render_size', 224)
            self.jax_grid.set(str(self.spec['grid']))
            self.jax_render_size.set(str(self.spec['render_size']))
            self.jax_grid_combo.configure(state='readonly')
            self.jax_render_combo.configure(state='readonly')
        else:self.spec=demo_spec(SEARCH_CAPABILITIES[self.mode.get()].backend)
        self.jax_grid.set(str(self.spec.get('grid',128)))
        self.jax_render_size.set(str(self.spec.get('render_size',224)))
        for key,field in self.launch_inputs.items():field.reset(self.spec[key])
        self.apply_search_capability()
        self.invalidate_workload()

    def search_plan(self):
        supervised=self.mode.get()=='Original supervised target search'
        active_fields=self.active_search_fields() if hasattr(self,'active_search_fields') else [f for f in self.search_fields if (f is not self.target or supervised)]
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
            self.spec['rollout_steps']=200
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
            f"{spec['evaluations']} simulations, {spec['total_updates']} total updates ({detail}). "
            f"Scoring: 224 x 224 pixels. Saved images: {rsize} pixels."
        )
        self.workload_plan = deepcopy(plan)
        return plan

    def save_plan(self):
        import uuid
        plan=self.preview_workload();RAW.mkdir(parents=True,exist_ok=True)
        path=RAW/f'search_plan_{uuid.uuid4().hex}.json';atomic_json(path,plan)
        self.last_plan_path = str(path)
        self.message.set('Search plan saved. Location is in Details / Help.')

    def start_search(self):
        if self.model.active or self.jobs.active:raise ValueError('Stop the active worker first')
        plan=self.preview_workload()
        self.active_search_plan=deepcopy(plan)
        self._last_job_log_tail=None
        self._last_completed_job=None
        if plan['operation'] in {'supervised','temporal'}:
            self.jobs.start(spec=plan,operation=plan['operation'])
            planned = plan['evaluations']
        else:
            self.jobs.start(spec=plan['spec'])
            planned = plan['spec']['evaluations']
        self.job_progress_var.set(0.)
        self.set_job_progress(None)
        self.job_banner_var.set('Starting search: checking local model and dependencies...')
        self.job_meta_var.set(f'0/{planned} evaluations | elapsed 0s')
        self.message.set('Search started.')

    def open_generated(self):
        path=self.jobs.generated_archive
        if path is None:
            if self.jobs.supervised_config is not None:
                raise ValueError('This search saves a selected configuration. Choose Run selected settings.')
            raise ValueError('No world gallery has been saved yet')
        atlas = self.library.register(path)
        self.refresh_archives()
        self.book.select(self.atlas_tab)
        index = next((i for i, a in enumerate(self.library.archives) if a.directory.resolve() == atlas.directory.resolve()), None)
        if index is not None:
            iid = f'a{index}'
            self.archives.selection_set(iid); self.archives.focus(iid); self.archives.see(iid)
            self.choose_archive()
        self.message.set(f'Opened world gallery: {gallery_presentation(atlas)[1]}')

    def load_supervised_result(self):
        path = self.jobs.supervised_config
        if path is None:
            raise ValueError('No selected_config.json is available in the current search job yet')
        config = configuration(read_json(path))
        if self.jobs.active: raise ValueError('Wait for the search to finish before loading its selection')
        if not self.guard_replacement(): return
        self.model.pending = config
        self.model.provenance = {'configuration_source': str(path), 'sha256': digest(path)}
        self.sync_run(source_label=f'Search selection ({self.jobs.job.name[-8:]})')
        self.book.select(self.run_tab)
        self.message.set('Search selection ready. Choose Start simulation.')

    def make_study(self):
        study_head = ttk.Label(self.study_tab,text='Shared three-mode study | Week 14 | 2026-12-05 | Original Coralai',wraplength=1000)
        study_head.pack(fill='x',pady=(4,6))
        self.button(self.study_tab,'Open study world gallery',lambda:self.open_study(False))
        self.button(self.study_tab,'Open recorded study atlas image',lambda:self.open_study(True))
        row=ttk.Frame(self.study_tab);row.pack(fill='x',pady=(8,4))
        ttk.Label(row,text='Preset for measurements:').pack(side='left',padx=(0,8))
        self.study_indices = [i for i in range(len(self.model.catalog.presets)) if i!=2]
        preset_labels=[example_name(self.model.catalog.presets[i]) for i in self.study_indices]
        self.study_preset=tk.StringVar(value=preset_labels[1] if len(preset_labels)>1 else '')
        self.study_combo=ttk.Combobox(row,textvariable=self.study_preset,state='readonly',values=preset_labels)
        self.study_combo.pack(side='left',fill='x',expand=True)
        self._scaled_combos.append(self.study_combo)
        def _pick_study_preset(event=None):
            idx=self.study_combo.current()
            if idx>=0:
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
            self.study_preset.set(example_name(self.model.catalog.presets[int(selected[0][1:])]))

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
        if hasattr(self,'study_combo') and self.study_combo.current()>=0:
            index=self.study_indices[self.study_combo.current()]
        elif selected and selected[0].startswith('p'):
            index=int(selected[0][1:])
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
        from scripts.coralai_rendering import (render_rotation_rgb, render_content_hsv_rgb,
            render_scoring_state, rgb_image, CONTENT_HSV_RGB, ROTATION_RGB, OCCUPANCY)
        if self.live_state is None:
            if self.live_static_image is not None:
                origin = deepcopy(getattr(self,'live_origin',{}))
                renderer = origin.get('renderer','unrecorded')
                data = self.live_data if renderer==FOOD_PREVIEW else FrameData()
                self.live_viewer.set_frame(WorldFrame(self.live_static_image, origin, renderer, data),
                                           ('live-png', self.frame_stamp))
            return
        mode = self._live_mode()
        identity = ('live', self.frame_stamp, mode)
        state, data = self.live_state, self.live_data
        if mode == 'scoring':
            builder = lambda: rgb_image(render_scoring_state(state))
            renderer = OCCUPANCY
        elif mode == 'hsv':
            builder = lambda: render_content_hsv_rgb(state, data.mapping)
            renderer = CONTENT_HSV_RGB
        else:
            builder = lambda: render_rotation_rgb(state)
            renderer = ROTATION_RGB
        provenance = deepcopy(getattr(self,'live_origin',{})) | {
            'backend':'original', 'completed_updates':self.frame_update,
            'renderer':renderer, 'display_mode':'controller-content' if mode=='hsv' else mode, 'operation':'display completed-update state'}
        generation = self.view_generation
        def done(image):
            if (self.closing or generation!=self.view_generation or self.live_state is not state
                    or self._live_mode()!=mode):return
            self.live_legend.configure(text=world_legend(renderer))
            self.live_viewer.set_frame(WorldFrame(image, provenance, renderer, data), identity)
        self.async_call(lambda:self.cache.get(identity,builder),done)

    def export_live(self):
        frame = self.live_viewer.frame
        if frame is None:raise ValueError('Load a world before exporting')
        # Snapshot before the native dialog can service frame polling.
        image, provenance = frame.image, deepcopy(frame.provenance)
        path = self.exports.destinations.choose(self.root,name='world_full.png')
        if path is not None:
            self.exports.submit('Full viewed world PNG',path,lambda:export_display(image,provenance,path=path))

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
        self.update_actions(status, search)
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
        identity=f" | seed {effective['seed']}, {effective['shape']}x{effective['shape']}" if effective else ''
        text=f"Simulation {status['status']}: {updates} updates, recent {ups:.1f} updates/s{identity} | Search {search['status']} {search.get('stage','')}"
        if text!=self.status_text.get():self.status_text.set(text)
        if effective and self.model.job is not None:
            total=effective['steps']
            banner=(f"Simulation {status['status']} | seed {effective['seed']} | {effective['shape']} x {effective['shape']} | "
                    f"{updates}/{total} updates ({ups:.1f} updates/s)")
            if self.view_kind=='live' and banner!=self.run_banner.get():self.run_banner.set(banner)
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
            if jstatus=='completed': pct=100.0
            elif done_evals and planned: pct=min(100.,100.*float(done_evals)/float(planned))
            elif jstatus in {'starting','checking requirements','running'}: pct=None
            else: pct=0.
            self.set_job_progress(pct)
            eval_str=f"{done_evals}/{planned}" if (done_evals is not None and planned) else (str(done_evals) if done_evals is not None else '0')
            iter_str=f" | iter {done_iters}" if done_iters is not None else ''
            jbanner=f"Job {jstatus} | {stage} | elapsed {elapsed}s"
            if jstatus=='failed' and search.get('error'):
                jbanner=f"Job failed: {search['error'].splitlines()[0]}"
            elif jstatus=='completed':
                if search.get('operation')=='highres':
                    jbanner="HIGH-RES SIMULATION FINISHED | Verify output in Exports"
                elif search.get('operation')=='export':
                    jbanner='SAVED GALLERY WRITTEN | Verify output in Exports'
                elif search.get('operation') in {'supervised','temporal'}:
                    jbanner=f"Search complete | Run selected settings | elapsed {elapsed}s"
                else:
                    jbanner=f"Search complete | Open world gallery | elapsed {elapsed}s"
            if jbanner!=self.job_banner_var.get():self.job_banner_var.set(jbanner)
            meta_line=f"Evaluations: {eval_str}{iter_str} | {stage}"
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
        if self.model.job and self.view_kind == 'live':
            path=self.model.job/'control/live_state.pt'
            if path.exists() and path.stat().st_mtime_ns!=self.frame_stamp and not self.busy and time.monotonic()-getattr(self,'last_frame_read',0.)>=.25:
                self.last_frame_read=time.monotonic()
                self.busy=True;stamp=path.stat().st_mtime_ns;frame_job=self.model.job
                view_token = self.view_generation
                def read_frame():
                    from scripts.coralai_world_view import load_live_payload
                    return load_live_payload(path, frame_job.name)
                def got_frame(frame):
                    self.busy=False
                    if self.model.job!=frame_job or self.view_kind!='live' or view_token!=self.view_generation:return
                    self.frame_stamp=stamp;self.live_static_image=None
                    self.live_state=frame['state'];self.frame_update=frame['completed_updates']
                    self.live_data=frame['_inspection']
                    self.live_origin={'execution_id':frame_job.name,'source':str(path),
                        'source_payload_sha256':frame['_source_sha256'],
                        **{k:frame[k] for k in ('physics_contract','simulator_provenance','controller_signature_definition','controller_mapping_unavailable') if k in frame}}
                    self.show_live()
                future=self.pool.submit(read_frame)
                # Reset busy even if a worker fails to read a frame.
                def done(frame):got_frame(frame)
                self.futures.append((future,done))

    def set_job_progress(self, percent):
        mode = 'indeterminate' if percent is None else 'determinate'
        if str(self.job_progress_bar.cget('mode')) != mode:
            self.job_progress_bar.stop(); self.job_progress_bar.configure(mode=mode)
            if percent is None: self.job_progress_bar.start(60)
        if percent is not None: self.job_progress_var.set(percent)

    def update_actions(self, status, search):
        active = self.model.active
        busy = self.jobs.active
        states = {
            'start_button': not active and not busy,
            'pause_button': active and status['status']=='running',
            'resume_button': active and status['status']=='paused',
            'stop_button': active and status['status'] not in {'stopping','completed','interrupted','failed'},
            'search_start_button': not active and not busy,
            'search_cancel_button': busy,
            'search_open_button': self.jobs.generated_archive is not None,
            'search_load_button': not busy and self.jobs.supervised_config is not None,
            'load_entry_button': self.entry is not None and self.atlas is not None and self.atlas.backend=='original' and self.entry.config is not None,
        }
        for name, enabled in states.items():
            if hasattr(self,name): getattr(self,name).configure(state='normal' if enabled else 'disabled')

    def close(self):
        if self.closing:return
        if not self.guard_replacement():return
        self.closing=True;self.model.command('stop');self.jobs.cancel()
        self.message.set('Stopping workers and retaining output. Closing after finalization.')
        self.async_call(lambda:(self.model.close(),self.jobs.close()),lambda result:None)


def main():
    parser=argparse.ArgumentParser(description='Coralai native desktop workbench')
    parser.add_argument('--config',type=Path)
    parser.add_argument('--data-root',type=Path,help='Copied data root mirroring repository-relative .cache/results locations')
    parser.add_argument('--window-size',type=int,nargs=2,default=(1440,900))
    parser.add_argument('--ui-scale',type=float,default=None,help='Optional UI font scale multiplier (0.75..2.0); auto-detected otherwise')
    parser.add_argument('--dpi-scale',type=float,help='Optional Tk pixel/point scaling override; platform default otherwise')
    parser.add_argument('--tab',choices=['run','atlases','launch','study','measurements','food','compare','results'],default='run')
    args=parser.parse_args()
    if args.data_root:
        if not args.data_root.is_dir():parser.error('Data root must be an existing directory')
        os.environ['CORALAI_DATA_ROOT']=str(args.data_root.resolve())
    if args.ui_scale is not None and not .75<=args.ui_scale<=2:parser.error('UI scale must be 0.75..2')
    if args.dpi_scale is not None and not .5<=args.dpi_scale<=4:parser.error('Tk scaling must be 0.5..4 pixels per point')
    try:root=tk.Tk()
    except tk.TclError as error:raise SystemExit(f'Native Tk cannot connect to the desktop: {error}. No simulation or search started.')
    Desktop(root,args)
    root.mainloop()


if __name__=='__main__':main()
