"""Native Tk world viewer. Events and all widget updates stay on the UI thread."""
from copy import deepcopy
import json
import tkinter as tk
from tkinter import ttk
from PIL import ImageTk
from scripts.coralai_gui_controls import ScrollPanel
from scripts.coralai_rendering import CONTENT_HSV_RGB, content_swatch
from scripts.coralai_world_view import ViewTransform, viewport_image, viewport_export, legend, brief_legend


class WorldViewer(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent)
        self.app = app
        self.frame = None; self.token = None; self.pinned = self.hovered = None
        self.transform = ViewTransform()
        self._drag = None; self._draw_pending = False
        toolbar = ttk.Frame(self); toolbar.pack(fill='x')
        for text, action in [('Fit world', self.fit), ('Actual size', self.actual)]:
            ttk.Button(toolbar, text=text, command=action).pack(side='left')
        self.zoom_label = ttk.Label(toolbar, text='100%'); self.zoom_label.pack(side='left', padx=4)
        actions = ttk.Frame(self); actions.pack(fill='x')
        ttk.Button(actions, text='Export viewport', command=lambda:app.safe(self.export)).pack(side='left')
        self.expanded = tk.BooleanVar(self, True)
        ttk.Checkbutton(actions, text='World inspector', variable=self.expanded,
                        command=self.toggle).pack(side='right')
        content = ttk.Frame(self); content.pack(fill='both', expand=True)
        self.inspector = ScrollPanel(content, width=245)
        self.inspector.pack(side='right', fill='y')
        self.canvas = tk.Canvas(content, background='#101722', highlightthickness=1,
                                highlightbackground='#58687a', highlightcolor='#2587df', takefocus=True)
        self.canvas.pack(side='left', fill='both', expand=True)
        body = self.inspector.body
        self.summary = ttk.Label(body, text='No frame', wraplength=235, justify='left'); self.summary.pack(fill='x')
        self.cell_label = ttk.Label(body, text='Hover a cell. Click to pin.', wraplength=235, justify='left')
        self.cell_label.pack(fill='x', pady=(8, 0))
        ttk.Button(body, text='Clear selection', command=self.clear_selection).pack(anchor='w')
        ttk.Label(body, text='Legend').pack(anchor='w', pady=(8, 0))
        self.legend_label = ttk.Label(body, wraplength=235, justify='left'); self.legend_label.pack(fill='x')
        self.group_title = ttk.Label(body, text='Leading controller colors', wraplength=235)
        self.group_title.pack(anchor='w', pady=(8, 0))
        self.groups = ttk.Frame(body); self.groups.pack(fill='x')
        ttk.Button(body, text='Definitions / source', command=self.details).pack(anchor='w', pady=(6, 0))
        self.gestures = ttk.Label(body, text='Wheel: zoom at pointer\nMiddle or right drag: pan\nClick: pin cell\nActual size: 1 image pixel per canvas pixel', wraplength=235)
        self.gestures.pack(fill='x', pady=6)
        body.bind('<Configure>', self._wrap, add='+')
        self.inspector.refresh_wheel()
        self.canvas.bind('<Configure>', self.resize)
        self.canvas.bind('<Motion>', self.motion)
        self.canvas.bind('<Leave>', self.leave)
        self.canvas.bind('<Button-1>', self.pin)
        self.canvas.bind('<MouseWheel>', self.wheel)
        # Tk 9 can report remapped button numbers for these X11 sequences.
        # The supported event binding itself supplies the wheel direction.
        self.canvas.bind('<Button-4>', lambda event:self.wheel(event, steps=1))
        self.canvas.bind('<Button-5>', lambda event:self.wheel(event, steps=-1))
        for button in (2, 3):
            self.canvas.bind(f'<ButtonPress-{button}>', self.pan_start)
            self.canvas.bind(f'<B{button}-Motion>', self.pan_move)
            self.canvas.bind(f'<ButtonRelease-{button}>', self.pan_end)
        for key in ('plus', 'equal', 'KP_Add'):
            self.canvas.bind(f'<KeyPress-{key}>', lambda e:self.key_zoom(1.25))
        for key in ('minus', 'KP_Subtract'):
            self.canvas.bind(f'<KeyPress-{key}>', lambda e:self.key_zoom(1/1.25))

    def _wrap(self, event=None):
        width = max(120, (event.width if event else self.inspector.body.winfo_width())-12)
        for label in (self.summary, self.legend_label, self.cell_label, self.gestures, self.group_title):label.configure(wraplength=width)

    def apply_scale(self, fonts):
        self.inspector.canvas.configure(width=round(245*fonts['unit']))
        self.app.root.after_idle(self._wrap)

    def toggle(self):
        if self.expanded.get():self.inspector.pack(side='right', fill='y', before=self.canvas)
        else:self.inspector.pack_forget()

    def clear(self):
        self.frame = None; self.token = None; self.pinned = self.hovered = None
        self.canvas.delete('all'); self.canvas.photo = None
        self.summary.configure(text='No frame'); self.legend_label.configure(text='')
        for child in self.groups.winfo_children():child.destroy()
        self.cell_label.configure(text='Hover a cell. Click to pin.')

    def set_frame(self, frame, token):
        if self.token == token and self.frame is not None:return
        changed_world = self.frame is None or self.frame.world_key != frame.world_key
        changed_size = self.transform.source != frame.image.size
        self.frame, self.token = frame, token
        if changed_world:self.pinned = self.hovered = None
        self.transform.source = frame.image.size
        if changed_world:self.transform.fit()
        elif changed_size:
            # Renderer resolutions can differ while representing the same grid.
            previous_size = self._source_size
            if self.transform.fitting:self.transform.fit()
            else:
                self.transform.scale *= previous_size[0]/frame.image.width
                self.transform._clamp()
            self.hovered = None
        self._source_size = frame.image.size
        self.summary.configure(text=frame.summary())
        self.legend_label.configure(text=brief_legend(frame.renderer, frame.recorded_legend))
        for child in self.groups.winfo_children():child.destroy()
        if frame.renderer == CONTENT_HSV_RGB and frame.data.groups:
            for group in frame.data.groups:
                row = ttk.Frame(self.groups); row.pack(fill='x')
                swatch = '#%02x%02x%02x' % content_swatch(group['signature'])
                tk.Label(row, text='  ', background=swatch).pack(side='left', padx=(0, 5))
                share = group['count']/frame.data.occupied
                ttk.Label(row, text=f"{group['count']:,} cells ({share:.1%})").pack(side='left')
            # Full share definition and controller signatures remain in Details.
        else:
            ttk.Label(self.groups, text='Unavailable for this view', wraplength=230).pack(anchor='w')
        self.update_cell(); self.draw()

    def resize(self, event):
        self.transform.resize((event.width, event.height)); self.hovered = None
        self.update_cell(); self.schedule_draw()

    def schedule_draw(self):
        if not self._draw_pending:
            self._draw_pending = True
            self.app.root.after_idle(self.draw)

    def draw(self):
        self._draw_pending = False
        if self.frame is None or not self.winfo_exists():return
        # One canvas-sized crop, never a fully enlarged world.
        image = viewport_image(self.frame.image, self.transform)
        self.canvas.photo = ImageTk.PhotoImage(image, master=self.canvas)
        self.canvas.delete('world'); self.canvas.delete('selection')
        self.canvas.create_image(0, 0, anchor='nw', image=self.canvas.photo, tags='world')
        self.draw_selection()
        self.zoom_label.configure(text=f'{self.transform.scale*100:.0f}%')

    def draw_selection(self):
        self.canvas.delete('selection')
        if self.frame and self.pinned is not None and self.frame.data.grid:
            box = self.transform.grid_box(self.pinned, self.frame.data.grid)
            self.canvas.create_rectangle(*box, outline='#ffe66a', width=2, tags='selection')

    def fit(self):
        self.transform.fit(); self.hovered = None; self.update_cell(); self.draw()

    def actual(self):
        self.transform.actual(); self.hovered = None; self.update_cell(); self.draw()

    def wheel(self, event, steps=None):
        if self.frame is not None:
            delta = getattr(event, 'delta', 0)
            if steps is None:steps = max(-4., min(4., delta/120))
            if steps:
                self.transform.zoom_at(event.x, event.y, 1.25**steps); self.schedule_draw()
                self.hovered = self.transform.cell_at(event.x, event.y, self.frame.data.grid); self.update_cell()
        return 'break'

    def key_zoom(self, factor):
        if self.frame is not None:
            self.transform.zoom_at(*(v/2 for v in self.transform.viewport), factor)
            self.hovered = None; self.update_cell(); self.schedule_draw()
        return 'break'

    def motion(self, event):
        if self.frame is not None:
            self.hovered = self.transform.cell_at(event.x, event.y, self.frame.data.grid)
            if self.pinned is None:self.update_cell()

    def leave(self, _event):
        self.hovered = None
        if self.pinned is None:self.update_cell()

    def pin(self, event):
        self.canvas.focus_set()
        if self.frame is not None:
            self.pinned = self.transform.cell_at(event.x, event.y, self.frame.data.grid)
            self.hovered = self.pinned
            self.update_cell(); self.draw_selection()
        return 'break'

    def clear_selection(self):
        self.pinned = None; self.update_cell(); self.draw_selection()

    def pan_start(self, event):
        self.canvas.focus_set(); self._drag = (event.x, event.y); return 'break'

    def pan_move(self, event):
        if self._drag:
            self.transform.pan(event.x-self._drag[0], event.y-self._drag[1])
            self._drag = (event.x, event.y); self.schedule_draw()
            self.hovered = None
            self.update_cell()
        return 'break'

    def pan_end(self, _event):self._drag = None; return 'break'

    def update_cell(self):
        if self.frame is None:return
        cell = self.frame.data.cell(self.pinned if self.pinned is not None else self.hovered)
        if cell is None:
            text = 'Cell state unavailable' if self.frame.data.grid is None else 'Hover a cell. Click to pin.'
        else:
            def value(key):
                v = cell[key]
                return 'unavailable' if v is None else (f'{v:.6g}' if isinstance(v, float) else str(v))
            label = 'Pinned' if self.pinned is not None else 'Cell'
            if self.frame.data.state is None and self.frame.data.reserves is None:label += ' (projected)'
            text = (f'{label}: ({cell["x"]}, {cell["y"]})\n'
                    f'Occupied: {value("occupied")}\nController ID: {value("controller_id")}\n'
                    f'Energy: {value("energy")}\nInfrastructure: {value("infrastructure")}\nFood reserve: {value("food")}')
        self.cell_label.configure(text=text)

    def details(self):
        if self.frame is None:return
        window = tk.Toplevel(self); window.title('World inspector definitions'); window.geometry('760x580')
        text = tk.Text(window, wrap='word', padx=10, pady=10); text.pack(fill='both', expand=True)
        text.insert('end', legend(self.frame.renderer, self.frame.recorded_legend)+'\n\n'
            'Coordinates: x right, y down; zero based. Occupancy uses controller ID >= 0. '
            'Energy, infrastructure and food reserves use native simulator units. Local controller IDs can be compacted. '
            'Content hue uses the first 64 bits of the canonical SHA256 signature from secondary_measurements_v1. '
            'Color is a display aid and can collide. It does not establish ancestry or a diversity score. '
            'Leading groups combine identical contents; shares divide their cell count by all occupied cells. '
            'Food reserves require a timestamp-matched resource snapshot. Image-only results have no cell readings. '
            'Selection outlines are omitted from viewport exports.\n\n')
        text.insert('end', json.dumps({'renderer': self.frame.renderer, 'source':self.frame.provenance,
            'leading_content_groups':self.frame.data.groups,
            'selected_cell':self.frame.data.cell(self.pinned)}, indent=2, default=str))
        text.configure(state='disabled')

    def export(self):
        if self.frame is None:raise ValueError('Load a world before exporting its viewport')
        # Snapshot before opening a native dialog, which may service worker polling.
        frame, transform = self.frame, deepcopy(self.transform)
        path = self.app.exports.destinations.choose(self.app.root, name='world_viewport.png')
        if path is None:return
        def work():
            from scripts.coralai_gui_display import export_display
            image, provenance = viewport_export(frame, transform)
            return export_display(image, provenance, path=path)
        self.app.exports.submit('Viewed world viewport PNG', path, work)
