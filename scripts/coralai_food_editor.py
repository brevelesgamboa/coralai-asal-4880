"""Native Tk food-layout designer within the existing workbench."""
from copy import deepcopy
from pathlib import Path
import math
import tkinter as tk
from tkinter import ttk, filedialog

import numpy as np
from PIL import Image, ImageTk
from scripts.coralai_gui_controls import EntryField, ScrollPanel, integer
from scripts.coralai_food_designs import (EditorModel, USER_DESIGNS, Viewport, from_config,
    generated_mask, load_design, pending_design, reserve_value, stroke_cells,
    GEOMETRY_FIELDS, geometry_area, geometry_error)
from scripts.coralai_gui_policy import Draft, design_snapshot, protect_draft
from external.coralai.experiments.coral_dev.food_design import (
    Design, compile_design, dimensions, distribute_budget, preview, trail_settings, sha, save_design)


class FoodEditor(ttk.Frame):
    def __init__(self, parent, desktop):
        super().__init__(parent)
        self.desktop = desktop
        self.model = EditorModel()
        self.fields = []
        self.generation = 0
        self.stroke_start = self.previous = None
        self.stroke_original = None
        self.photo = self.viewport = None
        self._view = None
        self._draw_pending = False
        self.reference = None
        self._resetting = True
        self._library_reference = None
        pane = ttk.Panedwindow(self, orient='horizontal')
        pane.pack(fill='both', expand=True)
        panel, drawing = ScrollPanel(pane, width=440), ttk.Frame(pane)
        self.controls_panel = panel
        pane.add(panel, weight=3); pane.add(drawing, weight=7)
        controls = panel.body
        ttk.Label(controls, text='Original Coralai finite food', style='Banner.TLabel').pack(anchor='w')
        self.label(controls, 'Green cells hold finite food reserves. Changes are saved as a copy.')
        self.name = self.field(controls, 'Design name', 'Untitled food', self.parse_name)
        self.width = self.field(controls, 'Square grid size (32..512 cells)', 48, integer(32, 512))
        self.button(controls, 'New blank grid', self.blank)
        self.button(controls, 'Copy simulation environment', self.copy_pending)
        row = ttk.Frame(controls); row.pack(fill='x')
        self.button(row, 'Open file', self.open, side='left')
        self.button(row, 'Save environment', self.save, side='left')
        row = ttk.Frame(controls); row.pack(fill='x')
        self.button(row, 'Import environment bundle', self.import_environment, side='left')
        self.button(row, 'Export environment bundle', self.export_environment, side='left')
        self.saved_label = tk.StringVar(value='Current design')
        ttk.Label(controls, textvariable=self.saved_label, wraplength=410).pack(fill='x')
        self.tool = tk.StringVar(value='Brush')
        ttk.Label(controls, text='Food shape / tool').pack(anchor='w')
        tools = ttk.Combobox(controls, textvariable=self.tool, values=['Brush', 'Eraser', 'Rectangle', 'Ring', 'Two patches', 'Spiral'], state='readonly')
        tools.pack(fill='x', pady=(8, 2)); desktop._scaled_combos.append(tools)
        tools.bind('<<ComboboxSelected>>', lambda e: self.show_tool())
        self.brush = self.field(controls, 'Brush / eraser size (cells)', 1, integer(1, 64))
        self.reserve = self.field(controls, 'New-cell reserve (float32 units)', 20., reserve_value)
        self.uniform_button = self.button(controls, 'Uniform reserve on food', self.uniform)
        self.budget = self.field(controls, 'Initial reserve budget (whole units)', 1000, integer(0, 2**40))
        self.lock = tk.BooleanVar(value=False)
        ttk.Checkbutton(controls, text='Lock initial reserve budget', variable=self.lock,
                        command=lambda: desktop.safe(self.toggle_lock)).pack(anchor='w')
        self.label(controls, 'The lock fixes the initial reserve total. Release schedules are separate.')
        row = ttk.Frame(controls); row.pack(fill='x')
        self.button(row, 'Undo (20 edits)', self.undo, side='left')
        self.button(row, 'Clear', self.clear, side='left')
        generator = ttk.LabelFrame(controls, text='Food shape')
        self.generator = generator
        generator.pack(fill='x', pady=6)
        self.area = self.field(generator, 'Covered cells', 180, lambda text: geometry_area(text, self.model.design.capacity.shape[0]))
        self.radius = self.field(generator, 'Radius (cells)', 14., self.positive)
        self.inner = self.field(generator, 'Spiral inner radius (cells)', 4., self.positive)
        self.turns = self.field(generator, 'Spiral turns', 1.5, self.positive)
        self.generate_button = ttk.Button(generator, text='Apply shape', command=lambda: desktop.safe(lambda: self.generate(self.shape_kind())))
        self.generate_button.pack(fill='x')
        self.geometry_message = tk.StringVar()
        ttk.Label(generator, textvariable=self.geometry_message, foreground='#b83030', wraplength=400).pack(fill='x')
        self.label(generator, 'Area, spacing and edge clearance are checked together.')
        movement = ttk.LabelFrame(controls, text='Food movement and release')
        movement.pack(fill='x', pady=6)
        self.interval = self.field(movement, 'Move every N updates (0 off)', 0, integer(0, 2**31-1))
        self.cells = self.field(movement, 'Move cells along +y (wraps)', 1, integer(0, 2**31-1))
        self.reverse = self.field(movement, 'Reverse strictly after update (0 off)', 0, integer(0, 2**31-1))
        self.rate = self.field(movement, 'Release per food cell per update', .02, reserve_value)
        self.schedule = tk.StringVar()
        ttk.Label(movement, textvariable=self.schedule, wraplength=410).pack(fill='x')
        self.label(movement, 'Remaining reserves move with grid-edge wrapping.')
        self.button(controls, 'Use in Run', self.use)
        self.button(controls, 'Use in Search', self.use_search)
        self.label(controls, 'Original Coralai CPU. Simulation: 32..512 cells. Illumination: 48 cells and 200 updates. Movement searches require interval 10..60 updates and distance 1..8 cells.')
        self.accounting = tk.StringVar()
        ttk.Label(drawing, textvariable=self.accounting, wraplength=1100, style='Notice.TLabel').pack(fill='x', padx=6, pady=6)
        top = ttk.Frame(drawing); top.pack(fill='x')
        ttk.Label(top, text='Preview zoom (grid stays fixed):').pack(side='left')
        self.zoom = tk.StringVar(value='Fit')
        combo = ttk.Combobox(top, textvariable=self.zoom, state='readonly', width=7, values=['Fit', '1x', '2x', '4x', '8x', '16x', '32x'])
        combo.pack(side='left'); desktop._scaled_combos.append(combo)
        combo.bind('<<ComboboxSelected>>', lambda e: self.draw())
        frame = ttk.Frame(drawing); frame.pack(fill='both', expand=True)
        frame.rowconfigure(0, weight=1); frame.columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(frame, background='#101722', highlightthickness=0, borderwidth=0, takefocus=True)
        xbar, ybar = ttk.Scrollbar(frame, orient='horizontal', command=self.canvas.xview), ttk.Scrollbar(frame, command=self.canvas.yview)
        self.canvas.configure(xscrollcommand=lambda first,last: self.view_changed('x', xbar, first, last),
                              yscrollcommand=lambda first,last: self.view_changed('y', ybar, first, last))
        self.canvas.grid(row=0, column=0, sticky='nsew'); ybar.grid(row=0, column=1, sticky='ns'); xbar.grid(row=1, column=0, sticky='ew')
        self.canvas.bind('<Configure>', lambda e: self.draw())
        self.canvas.bind('<ButtonPress-1>', lambda e: desktop.safe(lambda: self.press(e)))
        self.canvas.bind('<B1-Motion>', lambda e: desktop.safe(lambda: self.drag(e)))
        self.canvas.bind('<ButtonRelease-1>', lambda e: desktop.safe(lambda: self.release(e)))
        self.canvas.bind('<Escape>', lambda e: self.cancel_stroke())
        self.canvas.bind('<MouseWheel>', lambda e: self.canvas.yview_scroll(-1 if e.delta > 0 else 1, 'units'))
        self.canvas.bind('<Button-4>', lambda e: self.canvas.yview_scroll(-1, 'units'))
        self.canvas.bind('<Button-5>', lambda e: self.canvas.yview_scroll(1, 'units'))
        self.label(drawing, 'Food reserves: x right, y down. Drag to paint. Escape cancels a stroke.')
        self.update_labels()
        self.show_tool()
        self._resetting = False
        self.draft = Draft(self.snapshot())
        self.lock.trace_add('write', lambda *_: self.draft_edited())

    def label(self, parent, text):
        label = ttk.Label(parent, text=text, wraplength=410)
        label.pack(fill='x', pady=3)
        parent.bind('<Configure>', lambda e: label.configure(wraplength=max(180, e.width-24)) if e.widget is parent else None, add='+')

    def button(self, parent, text, action, side='top'):
        button = ttk.Button(parent, text=text, command=lambda: self.desktop.safe(action))
        button.pack(side=side, fill='x', expand=side!='top', pady=2)
        return button

    def field(self, parent, label, value, parse):
        field = EntryField(parent, label, value, parse)
        field.pack(fill='x', pady=2)
        parent.bind('<Configure>', lambda e: field.label_widget.configure(wraplength=max(180,e.width-24)) if e.widget is parent else None, add='+')
        self.fields.append(field)
        field.variable.trace_add('write', lambda *_: self.draft_edited())
        return field

    def snapshot(self):
        fields = {key: getattr(self, key) for key in ('name','width','reserve','brush','area','radius','inner','turns','interval','cells','reverse','rate')}
        if self.lock.get(): fields['budget'] = self.budget
        return design_snapshot(self.model.design, fields, self.lock.get())

    @property
    def dirty(self):
        return hasattr(self, 'draft') and self.draft.dirty(self.snapshot())

    def guard(self):
        return not self.dirty or protect_draft(self, 'current environment', self.save)

    def draft_edited(self):
        if self._resetting: return
        self.generation += 1
        if hasattr(self, 'draft'):
            self.saved_label.set('Unsaved changes' if self.dirty else 'Current design')
        self.desktop.invalidate_workload()

    def shape_kind(self):
        return {'Ring':'ring','Two patches':'two_patches','Spiral':'spiral'}.get(self.tool.get())

    def show_tool(self):
        kind = self.shape_kind()
        for key in ('area','radius','inner','turns'):
            field = getattr(self, key)
            field.pack_forget()
            if key in GEOMETRY_FIELDS.get(kind, ()):
                field.pack(fill='x', pady=2, before=self.generate_button)
        self.generator.pack_forget()
        if kind: self.generator.pack(fill='x', pady=6, before=self.interval.master)
        self.reserve.pack_forget(); self.uniform_button.pack_forget()
        if self.tool.get() != 'Eraser':
            self.reserve.pack(fill='x', before=self.budget, pady=2)
            self.uniform_button.pack(fill='x', before=self.budget, pady=2)
        self.brush.pack_forget()
        if self.tool.get() in ('Brush','Eraser'):
            self.brush.pack(fill='x', before=self.reserve if self.tool.get()=='Brush' else self.budget, pady=2)
        self.budget.entry.configure(state='normal' if self.lock.get() else 'disabled')
        self.radius.label_widget.configure(text='Spiral outer radius (cells)' if kind=='spiral' else 'Ring radius (cells)')
        n = self.model.design.capacity.shape[0]
        self.area.label_widget.configure(text=f'Covered cells (1..{(n-2)**2}; feasibility checked)')

    @staticmethod
    def parse_name(text):
        if not text.strip() or len(text) > 120:
            raise ValueError('Enter a name of 1 to 120 characters')
        return text

    @staticmethod
    def positive(text):
        try: value = float(text)
        except ValueError: raise ValueError('Enter a finite positive value') from None
        if not np.isfinite(value) or value <= 0:
            raise ValueError('Enter a finite positive value')
        return value

    def commit(self, fields):
        self.desktop.commit(fields)

    def apply_scale(self, fonts):
        self.controls_panel.canvas.configure(width=round(360*fonts['unit']))

    def current_settings(self):
        self.commit([self.interval, self.cells, self.reverse, self.rate])
        return trail_settings(self.model.design.settings | dict(
            shift_interval=self.interval.model.committed, shift_cells=self.cells.model.committed,
            reverse_after_update=self.reverse.model.committed, inject_rate=self.rate.model.committed))

    def prepare(self):
        fields = [self.name, self.width]
        if self.tool.get() != 'Eraser': fields.append(self.reserve)
        if self.tool.get() in ('Brush','Eraser'): fields.append(self.brush)
        if self.lock.get(): fields.append(self.budget)
        self.commit(fields)
        if dimensions([self.width.model.committed]*2) != self.model.design.capacity.shape:
            message = f'Current grid is {self.model.design.capacity.shape[0]} cells. Choose New blank grid to use {self.width.model.committed} cells.'
            self.width.error.set(message)
            raise ValueError(message)
        self.model.design.name = self.name.model.committed
        self.model.design.settings = self.current_settings()
        self.model.brush_reserve = self.reserve.model.committed
        if self.lock.get() and self.model.locked_budget != self.budget.model.committed:
            self.apply_lock()
        compile_design(self.model.design)

    def update_labels(self):
        c = compile_design(self.model.design)
        span = c['reserve_range']
        reserve = 'none (empty mask)' if span is None else f'{span[0]:.9g}' if span[0] == span[1] else f'{span[0]:.9g} to {span[1]:.9g} (varies)'
        self.accounting.set(f"Grid: {self.model.design.capacity.shape[0]} x {self.model.design.capacity.shape[1]} | Covered cells: {c['covered_cells']}\n"
                            f"Reserve per food cell: {reserve} | Compiled initial reserve total: {c['initial_reserve_total']:.17g}\n"
                            f"Initial budget lock: {self.model.locked_budget if self.model.locked_budget is not None else 'off'} | Finite reserves, no replenishment")
        schedule = self.model.design.settings['release_schedule']
        self.schedule.set(f'Copied release schedule: {schedule}' if schedule else 'Release schedule: every update; no replenishment')
        self.draw()

    def replace(self, design):
        self._resetting = True
        self.imported_config = None
        self.generation += 1
        self.cancel_stroke()
        self.model = EditorModel(design)
        self.lock.set(False); self.reference = None
        self._library_reference = None
        self.name.reset(design.name)
        self.width.reset(design.capacity.shape[0])
        settings = design.settings
        for entry, key in [(self.interval, 'shift_interval'), (self.cells, 'shift_cells'),
                           (self.reverse, 'reverse_after_update'), (self.rate, 'inject_rate')]:
            entry.reset(settings[key])
        self.saved_label.set('Current design')
        self.update_labels()
        self.show_tool()
        self._resetting = False
        self.draft = Draft(self.snapshot())

    def blank(self):
        if not self.guard(): return
        self.commit([self.name, self.width])
        shape = dimensions([self.width.model.committed]*2)
        self.replace(Design(self.name.model.committed, np.zeros(shape, dtype=np.float32)))

    def copy_pending(self):
        if not self.guard(): return
        self.desktop.prepare_run()
        config, provenance = deepcopy(self.desktop.model.pending), deepcopy(self.desktop.model.provenance)
        self.desktop.message.set('Copying exact initial reserves from pending original-Coralai settings...')
        self.generation += 1
        token = self.generation
        self.desktop.async_call(lambda: from_config(config, provenance),
            lambda design: self.replace(design) if self.generation == token else None)

    def open(self, path=None, guarded=False):
        if not guarded and not self.guard(): return False
        path = path or filedialog.askopenfilename(parent=self, title='Open an environment copy', initialdir=USER_DESIGNS,
                                                   filetypes=[('Food environment', '*.json')])
        if path:
            design = load_design(path)
            design.provenance = {'operation': 'editable copy', 'source_spec': str(Path(path).resolve()),
                                 'source_spec_sha256': sha(Path(path).read_bytes()),
                                 'source_provenance': design.provenance}
            design.name = 'Copy of ' + design.name[:112]
            self.replace(design)
            companion = Path(path).parent / 'config.json'
            if companion.is_file():
                from scripts.coralai_workbench import configuration, read_json
                config = configuration(read_json(companion))
                reference = config['env_options'].get('food_design')
                if not reference or Path(reference['spec_file']).resolve() != Path(path).resolve():
                    raise ValueError('Saved companion configuration references a different environment')
                self.imported_config = config
            return True

    def save(self):
        self.prepare()
        if self._library_reference and not self.dirty: return self._library_reference
        self.reference = self.model.save()
        self._library_reference = self.reference
        self.draft.accept(self.snapshot())
        self.saved_label.set(f'Saved: {self.model.design.name}')
        self.desktop.refresh_environment_selector()
        self.desktop.message.set(f'Saved environment: {self.model.design.name}')
        return self.reference

    def use(self):
        if not self.desktop.guard_run(): return
        reference = self.run_reference()
        # This is a pending boundary. An active run and its effective config stay intact.
        base = getattr(self, 'imported_config', None) or self.desktop.model.pending
        self.desktop.model.pending = pending_design(base, reference)
        self.imported_config = None
        self.desktop.model.provenance = {'food_design': reference, 'operation': 'new exploratory run from user design'}
        self.desktop.sync_run(source_label=f'Food design: {self.model.design.name}')
        self.desktop.environment_source.set('Current design')
        self.desktop.refresh_environment_selector()
        self.desktop._environment_loaded = 'current'
        self.desktop.presets.selection_set('current')
        self.desktop.book.select(self.desktop.run_tab)
        self.desktop.message.set('Environment ready. Choose Start simulation.')
        return reference

    def run_reference(self):
        self.prepare()
        if self._library_reference and not self.dirty: return self._library_reference
        token = self.snapshot()
        if self.reference and getattr(self,'_staged_snapshot',None) == token: return self.reference
        import uuid
        from scripts.coralai_workbench import RAW
        self.reference = save_design(self.model.design, RAW/'design_drafts'/uuid.uuid4().hex)
        self._staged_snapshot = token
        return self.reference

    def use_search(self):
        if self.use() is None: return
        if not self.desktop.mode.get().startswith('Original'):
            self.desktop.mode.set('Original supervised target search')
            self.desktop.change_mode()
        self.desktop.refresh_inherited_summary()
        self.desktop.book.select(self.desktop.launch_tab)
        self.desktop.message.set('Environment ready for original-Coralai search. Preview the workload before Start.')

    def export_environment(self):
        from scripts.coralai_environment_bundle import export_bundle
        path = self.desktop.exports.destinations.bundle(self, 'environment')
        if path is None:return
        reference = self.run_reference()
        config = deepcopy(getattr(self, 'imported_config', None) or self.desktop.model.pending)
        self.desktop.exports.submit('Portable original-Coralai environment inputs', path,
            lambda: export_bundle(reference, config, path))

    def import_environment(self):
        from scripts.coralai_environment_bundle import import_bundle
        path = filedialog.askopenfilename(parent=self, title='Import portable environment',
            initialdir=self.desktop.exports.destinations.initial(),
            filetypes=[('Coralai environment bundle', '*.coralai-env.zip'), ('ZIP archive', '*.zip')])
        if not path:return
        if not self.guard():return
        token = self.snapshot()
        def loaded(value):
            reference, config = value
            self.desktop.refresh_environment_selector()
            if self.snapshot() != token:
                self.desktop.message.set('Imported into My environments. Current edits were preserved.')
                return
            self.replace(load_design(reference))
            self.reference = reference
            self._library_reference = reference
            self.imported_config = config
            self.saved_label.set(f'Imported: {self.model.design.name}')
            self.desktop.message.set('Imported environment ready. Use in Run or Use in Search applies its settings.')
        self.desktop.async_call(lambda: import_bundle(path), loaded)

    def apply_lock(self):
        self.commit([self.budget])
        budget = self.budget.model.committed
        candidate = distribute_budget(self.model.design.capacity > 0, budget)
        self.model.remember()
        self.model.design.capacity = candidate
        self.model.locked_budget = budget

    def toggle_lock(self):
        try:
            if self.lock.get():
                self.apply_lock()
            else:
                self.model.locked_budget = None
        except ValueError:
            self.lock.set(self.model.locked_budget is not None)
            raise
        self.update_labels()
        self.show_tool()
        self.draft_edited()

    def uniform(self):
        self.commit([self.reserve])
        self.model.set_reserve(self.reserve.model.committed)
        self.edited()

    def undo(self):
        self.cancel_stroke()
        self.model.undo()
        self.edited()

    def clear(self):
        self.model.change(np.zeros_like(self.model.design.capacity, dtype=bool))
        self.edited()

    def generate(self, kind):
        if kind not in GEOMETRY_FIELDS: raise ValueError('Choose Ring, Two patches or Spiral')
        self.prepare()
        self.commit([getattr(self, key) for key in GEOMETRY_FIELDS[kind]])
        shape = self.model.design.capacity.shape
        args = (kind, shape, self.area.model.committed, self.radius.model.committed, self.inner.model.committed, self.turns.model.committed)
        self.generation += 1
        token = self.generation
        self.geometry_message.set('Checking shape...')
        def work():
            try: return generated_mask(*args), None
            except ValueError as error: return None, geometry_error(error, *args)
        def done(result):
            if token != self.generation:
                self.desktop.message.set('Discarded generator preview because the design was edited meanwhile.')
                return
            mask, error = result
            self.geometry_message.set(error or '')
            if error: return
            self.model.change(mask)
            self.edited()
            self.desktop.message.set('Native food generator applied. Inspect the compiled reserve budget before running.')
        self.desktop.async_call(work, done)

    def edited(self):
        self.generation += 1
        self.saved_label.set('Unsaved changes' if self.dirty else 'Current design')
        self.update_labels()
        self.desktop.invalidate_workload()

    def view_changed(self, axis, bar, first, last):
        bar.set(first, last)
        value = (float(first), float(last))
        if self._view is None:
            self._view = {}
        if self._view.get(axis) == value:
            return
        self._view[axis] = value
        if not self._draw_pending:
            self._draw_pending = True
            self.after_idle(self.draw)

    def draw(self):
        self._draw_pending = False
        if not hasattr(self, 'canvas'):
            return
        w, h = self.model.design.capacity.shape
        cw, ch = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        if self.zoom.get() == 'Fit':
            scale = min(cw/w, ch/h)
        else:
            scale = float(self.zoom.get()[:-1])
        # Use the exact rendered integer dimensions for pointer transforms.
        pw, ph = max(1, round(w*scale)), max(1, round(h*scale))
        scale = pw/w
        left, top = max(0, (cw-pw)/2), max(0, (ch-ph)/2)
        self.viewport = Viewport(w, h, scale, left, top)
        self.canvas.configure(scrollregion=(0, 0, max(cw, pw), max(ch, ph)))
        # Rasterize only visible cells when zoomed. A 512-grid at 32x must not
        # allocate a 16384-square Tk image just to show one viewport.
        vx, vy = self.canvas.canvasx(0), self.canvas.canvasy(0)
        x0, y0 = max(0, math.floor((vx-left)/scale)), max(0, math.floor((vy-top)/scale))
        x1, y1 = min(w, math.ceil((vx+cw-left)/scale)), min(h, math.ceil((vy+ch-top)/scale))
        if x1 <= x0 or y1 <= y0:
            self.canvas.delete('preview')
            return
        tile = preview(self.model.design).crop((x0, y0, x1, y1))
        tile = tile.resize((max(1,round((x1-x0)*scale)), max(1,round((y1-y0)*scale))), Image.Resampling.NEAREST)
        self.photo = ImageTk.PhotoImage(tile)
        self.canvas.delete('preview')
        self.canvas.create_image(left+x0*scale, top+y0*scale, image=self.photo, anchor='nw', tags='preview')
        self.canvas.tag_lower('preview')

    def event_cell(self, event):
        if self.viewport is None:
            return None
        return self.viewport.cell(self.canvas.canvasx(event.x), self.canvas.canvasy(event.y))

    def press(self, event):
        if self.shape_kind(): return
        self.prepare()
        self.canvas.focus_set()
        cell = self.event_cell(event)
        if cell is None:
            return
        self.generation += 1
        self.stroke_start = self.previous = cell
        self.stroke_original = self.model.design.capacity.copy()
        if self.tool.get() != 'Rectangle':
            self.paint_to(cell)

    def paint_to(self, cell):
        if self.stroke_original is None:
            return
        mask = self.model.design.capacity > 0
        size = self.brush.model.committed
        for x, y in stroke_cells(self.previous, cell):
            lo, hi = size//2, (size+1)//2
            mask[max(0, x-lo):x+hi, max(0, y-lo):y+hi] = self.tool.get() != 'Eraser'
        self.model.change(mask, remember=False)
        self.previous = cell
        self.update_labels()

    def drag(self, event):
        cell = self.event_cell(event)
        if cell is None or self.stroke_start is None:
            return
        if self.tool.get() == 'Rectangle':
            a, b = self.stroke_start, cell
            v = self.viewport
            self.canvas.delete('outline')
            self.canvas.create_rectangle(v.left+min(a[0],b[0])*v.scale, v.top+min(a[1],b[1])*v.scale,
                v.left+(max(a[0],b[0])+1)*v.scale, v.top+(max(a[1],b[1])+1)*v.scale,
                outline='#f2cf5c', width=2, tags='outline')
        else:
            self.paint_to(cell)

    def release(self, event):
        if self.stroke_original is None:
            return
        cell = self.event_cell(event)
        try:
            if self.tool.get() == 'Rectangle' and cell is not None:
                x0, y0 = self.stroke_start; x1, y1 = cell
                mask = self.model.design.capacity > 0
                mask[min(x0,x1):max(x0,x1)+1, min(y0,y1):max(y0,y1)+1] = True
                self.model.change(mask, remember=False)
            if not np.array_equal(self.stroke_original, self.model.design.capacity):
                self.model.history.append(self.stroke_original)
                self.model.history = self.model.history[-self.model.limit:]
            self.stroke_original = None
            self.edited()
        finally:
            self.cancel_stroke()

    def cancel_stroke(self):
        if self.stroke_original is not None:
            self.model.design.capacity = self.stroke_original
        self.stroke_original = self.stroke_start = self.previous = None
        if hasattr(self, 'canvas'):
            self.canvas.delete('outline')
            self.update_labels()
