"""One typography policy for Tk widgets, ttk themes, popdowns and dialogs."""
import json
import tkinter as tk
from tkinter import font
from scripts.coralai_workbench import atomic_json


def saved_scale(path, fallback):
    try:
        record=json.loads(path.read_text())
        value=float(record['ui_scale'])
        return value if record['schema_version']==1 and .75<=value<=2 else fallback
    except (OSError,ValueError,KeyError,TypeError):
        return fallback


def scalable_family(root, candidates):
    available={name.casefold():name for name in font.families(root)}
    for candidate in candidates:
        if candidate.casefold() not in available:continue
        family=available[candidate.casefold()]
        probe=font.Font(root=root,family=family,size=-18)
        small=probe.metrics('linespace')
        probe.configure(size=-36)
        if small>=16 and probe.metrics('linespace')>=small*1.4:
            return family
    raise RuntimeError('Tk cannot resolve a scalable desktop font')


class Typography:
    def __init__(self, root, style):
        self.root,self.style=root,style
        self.pending=False
        self.scale=1.
        self.theme=None
        self.faces={}
        self.sans=scalable_family(root,['DejaVu Sans','Liberation Sans','Inter','Noto Sans','Arial','Bitstream Charter'])
        self.mono=scalable_family(root,['DejaVu Sans Mono','Liberation Mono','Menlo','Courier New','Courier'])
        self.root.bind('<<ThemeChanged>>',self.theme_changed,add='+')

    def theme_changed(self, event):
        if event.widget is self.root and self.style.theme_use()!=self.theme and not self.pending:
            self.pending=True
            self.root.after_idle(self._theme_refresh)

    def _theme_refresh(self):
        self.pending=False
        self.apply(self.scale)

    def named(self, name, family, pixels, weight='normal'):
        if name in self.faces:
            face=self.faces[name]
        else:
            try:face=font.nametofont(name,root=self.root)
            except tk.TclError:face=font.Font(root=self.root,name=name,exists=False)
        face.configure(family=family,size=-pixels,weight=weight)
        self.faces[name]=face  # Keep newly created named fonts alive in Tcl.
        return face

    def apply(self, scale):
        self.scale=max(.75,min(2.,float(scale)))
        self.theme=self.style.theme_use()
        # Tk reports physical pixels per point. Negative sizes specify pixels,
        # giving a readable floor even when a desktop reports a small DPI.
        ratio=max(1.,float(self.root.tk.call('tk','scaling'))/(96/72))
        unit=ratio*self.scale
        body=max(14,round(18*unit));heading=max(15,round(20*unit));mono=max(14,round(17*unit))
        for name in ['TkDefaultFont','TkTextFont','TkMenuFont','TkCaptionFont',
                     'TkSmallCaptionFont','TkIconFont','TkTooltipFont']:
            self.named(name,self.sans,body)
        self.named('TkHeadingFont',self.sans,heading,'bold')
        self.named('TkFixedFont',self.mono,mono)
        self.named('CoralaiBannerFont',self.sans,max(16,round(22*unit)),'bold')
        self.named('CoralaiEntryFont',self.sans,heading)
        self.root.option_add('*Font','TkDefaultFont')
        self.root.option_add('*Entry.Font','CoralaiEntryFont')
        self.root.option_add('*Text.Font','TkFixedFont')
        self.root.option_add('*Listbox.font','TkDefaultFont')
        self.root.option_add('*TCombobox*Listbox.font','TkDefaultFont')
        self.style.configure('.',font='TkDefaultFont',padding=max(3,round(4*unit)))
        for name in ['TLabel','TCheckbutton','TCombobox','TButton']:
            self.style.configure(name,font='TkDefaultFont')
        self.style.configure('TButton',padding=(round(10*unit),round(6*unit)))
        self.style.configure('TNotebook.Tab',font='TkHeadingFont',padding=(round(12*unit),round(6*unit)))
        line=font.nametofont('TkDefaultFont',root=self.root).metrics('linespace')
        self.style.configure('Treeview',font='TkDefaultFont',rowheight=max(round(28*unit),line+round(8*unit)))
        self.style.configure('Entries.Treeview',font='TkDefaultFont',rowheight=max(round(54*unit),line+round(8*unit)))
        for name in ['Section.TLabelframe.Label','Status.TLabel','Notice.TLabel']:
            self.style.configure(name,font='TkHeadingFont')
        self.style.configure('Notice.TLabel',foreground='#0b5394')
        self.style.configure('Pending.TLabel',font='TkDefaultFont',background='#eef4fb',foreground='#102a43',padding=round(6*unit))
        self.style.configure('ActiveRun.TLabel',font='CoralaiBannerFont',background='#e6f0fa',foreground='#0a3660',padding=round(7*unit))
        return {'entry':'CoralaiEntryFont','mono':'TkFixedFont','body':'TkDefaultFont','unit':unit}


def store_scale(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(path,{'schema_version':1,'ui_scale':value})
