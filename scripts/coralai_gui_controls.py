"""Native text editing and bounded image caches for the single desktop GUI.

Tk Entry class bindings receive platform text input, including composed text.
The application never translates key codes into characters.
"""
from collections import OrderedDict
from dataclasses import dataclass
from threading import RLock
import tkinter as tk
from tkinter import ttk


def integer(minimum, maximum):
    def parse(text):
        try:
            value = int(text)
        except ValueError:
            raise ValueError(f'Enter a whole number from {minimum} to {maximum}') from None
        if not minimum <= value <= maximum:
            raise ValueError(f'Enter an integer from {minimum} to {maximum}')
        return value
    return parse


def target(text):
    if not text.strip() or ';' in text:
        raise ValueError('Enter one nonempty target without a semicolon')
    return text


@dataclass
class EditBuffer:
    committed: object
    parse: object = str
    apply: object = lambda value: None
    text: str = ''
    error: str = ''

    def __post_init__(self):
        self.text = str(self.committed)

    def commit(self):
        try:
            value = self.parse(self.text)
        except ValueError as error:
            self.error = str(error) or 'Enter a valid value'
            return False
        self.apply(value)
        self.committed, self.error = value, ''
        return True

    def cancel(self):
        self.text, self.error = str(self.committed), ''


class EntryField(ttk.Frame):
    """One persistent StringVar, native caret/selection/IME and commit validation."""
    def __init__(self, parent, label, value, parse=str, apply=lambda value: None, on_commit=None):
        super().__init__(parent)
        self.on_commit = on_commit
        self.model = EditBuffer(value, parse, apply)
        self.label_widget = ttk.Label(self, text=label)
        self.label_widget.pack(anchor='w')
        self.variable = tk.StringVar(self, value=self.model.text)
        self.error = tk.StringVar(self)
        self.entry = tk.Entry(self, textvariable=self.variable, insertwidth=2,
                              exportselection=False, takefocus=True)
        self.entry.pack(fill='x', pady=(2, 0))
        self.error_label = ttk.Label(self, textvariable=self.error, foreground='#b83030', wraplength=420)
        self.error_label.pack(anchor='w')
        self.variable.trace_add('write', self._changed)
        self.entry.bind('<Return>', self._enter)
        self.entry.bind('<KP_Enter>', self._enter)
        self.entry.bind('<Escape>', self._cancel)
        self.entry.bind('<FocusOut>', self._leave)
        self.entry.bind('<FocusIn>', self._reveal)
        # Tab retains Tk's class binding for traversal, even for invalid drafts.
        # BackSpace/Delete/arrows/Home/End/clipboard/space use Tk class bindings.

    def apply_scale(self, font, error_wrap=420):
        self.entry.configure(font=font)
        self.error_label.configure(wraplength=error_wrap)

    def _changed(self, *_):
        self.model.text = self.variable.get()

    def commit(self):
        success = self.model.commit()
        self.error.set(self.model.error)
        on_commit = getattr(self, 'on_commit', None)
        if on_commit is not None:
            on_commit(success)
        return success

    def _enter(self, event):
        self.commit()
        return 'break'

    def _cancel(self, event):
        self.model.cancel()
        self.variable.set(self.model.text)
        self.error.set('')
        return 'break'

    def _leave(self, event):
        self.commit()

    def _reveal(self, event):
        parent=self.master
        while parent is not None:
            if hasattr(parent,'canvas') and hasattr(parent,'body'):
                canvas=parent.canvas
                top=self.entry.winfo_rooty()-parent.body.winfo_rooty()
                height=canvas.winfo_height()
                visible=float(canvas.canvasy(0))
                bottom=top+self.entry.winfo_height()
                if top<visible or bottom>visible+height:
                    canvas.yview_moveto(max(0,top-12)/max(1,parent.body.winfo_height()))
                break
            parent=parent.master

    def reset(self, value):
        """Only explicit preset/reset actions call this, never the poll loop."""
        self.model.committed = value
        self._cancel(None)


class ImageCache:
    """Bounded LRU. Keys include source identity and requested display size."""
    def __init__(self, limit=32):
        self.limit = limit
        self.values = OrderedDict()
        self.builds = 0
        self.lock = RLock()

    def get(self, key, build):
        with self.lock:
            if key in self.values:
                self.values.move_to_end(key)
                return self.values[key]
        value = build()  # Decoding in a worker never holds the UI cache lock.
        with self.lock:
            self.values[key] = value
            self.builds += 1
            self.values.move_to_end(key)
            while len(self.values) > self.limit:
                self.values.popitem(last=False)
        return value


class ScrollPanel(ttk.Frame):
    """Native widgets in a resizable Tk scrolling viewport, without hit testing."""
    def __init__(self, parent, width=360):
        super().__init__(parent)
        self.canvas = tk.Canvas(self, highlightthickness=0, width=width)
        scrollbar = ttk.Scrollbar(self, command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side='right', fill='y')
        self.canvas.pack(side='left', fill='both', expand=True)
        self.body = ttk.Frame(self.canvas)
        window = self.canvas.create_window(0, 0, window=self.body, anchor='nw')
        self.body.bind('<Configure>',lambda event:self.canvas.configure(scrollregion=self.canvas.bbox('all')))
        self.canvas.bind('<Configure>',lambda event:self.canvas.itemconfigure(window,width=event.width))
        self._attach_wheel = None
        self.after_idle(self._bind_wheel)

    def refresh_wheel(self):
        if self._attach_wheel is not None:
            self._attach_wheel(self.body)

    def _bind_wheel(self):
        def scroll(event):
            first, last = self.canvas.yview()
            if first <= 0.0 and last >= 1.0:
                return 'break'
            if getattr(event, 'num', None) in (4, 5):
                units = -3 if event.num == 4 else 3
            else:
                delta = getattr(event, 'delta', 0)
                if delta == 0:
                    return 'break'
                units = -int(delta / 120) if abs(delta) >= 120 else (-1 if delta > 0 else 1)
            self.canvas.yview_scroll(units, 'units')
            return 'break'

        def attach(widget):
            if not getattr(widget, '_wheel_bound', False):
                for sequence in ('<MouseWheel>', '<Button-4>', '<Button-5>'):
                    widget.bind(sequence, scroll, add='+')
                widget._wheel_bound = True
            for child in widget.winfo_children():
                attach(child)

        self._attach_wheel = attach
        attach(self.canvas)
        attach(self.body)
