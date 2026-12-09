"""Comparison tab using existing Tk widgets and the saved-artifact worker pool."""
import json
import tkinter as tk
from tkinter import ttk
from scripts.coralai_gui_policy import simulation_name


def result_name(record):
    if record.identity.startswith('workbench:'):
        return simulation_name({'config':record.config, 'seed':record.config.get('seed'),
            'shape':record.config.get('shape'), 'status':record.meta.get('status','recorded'),
            'completed_updates':record.meta.get('completed_steps','?'), 'steps':record.config.get('steps')})
    title = record.label.split(' | ')[0]
    title = title.replace('Supervised selection = handmade, ', '').replace(', Supervised selection = handmade', '')
    title = title.replace('Archive ', 'World ').replace('original smoke archive', 'Integration test world')
    return f'{title} | seed {record.config.get("seed")} | repeat {record.replicate if record.replicate is not None else "unrecorded"}'


class ComparisonWorkspace(ttk.Frame):
    def __init__(self,parent,desktop):
        super().__init__(parent)
        self.desktop=desktop;self.library=None;self.records=[];self.selected=[]
        self.images=[];self.data=None;self.token=0
        self.message=tk.StringVar(value='Load saved simulations to compare their recorded captures.')
        ttk.Label(self,textvariable=self.message,wraplength=1800).pack(fill='x')
        pane=ttk.Panedwindow(self,orient='horizontal');pane.pack(fill='both',expand=True)
        left,right=ttk.Frame(pane),ttk.Frame(pane);pane.add(left,weight=2);pane.add(right,weight=8)
        self.filter=tk.StringVar()
        ttk.Label(left,text='Filter worlds or seeds').pack(anchor='w')
        tk.Entry(left,textvariable=self.filter).pack(fill='x')
        ttk.Button(left,text='Filter list',command=self.fill).pack(fill='x')
        box=ttk.Frame(left);box.pack(fill='both',expand=True)
        self.tree=ttk.Treeview(box,show='tree',selectmode='extended',height=10)
        bar=ttk.Scrollbar(box,command=self.tree.yview);self.tree.configure(yscrollcommand=bar.set)
        self.tree.pack(side='left',fill='both',expand=True);bar.pack(side='right',fill='y')
        ttk.Label(left,text='Ctrl-click two or three simulations.',wraplength=350).pack(fill='x')
        ttk.Button(left,text='Load saved simulations',command=lambda:desktop.safe(self.reload)).pack(fill='x')
        ttk.Button(left,text='Compare selected',command=lambda:desktop.safe(self.select)).pack(fill='x')
        ttk.Button(left,text='Export comparison bundle',command=lambda:desktop.safe(self.export)).pack(fill='x')
        top=ttk.Frame(right);top.pack(fill='x')
        self.independent=tk.BooleanVar(value=False)
        self.sync_toggle = ttk.Checkbutton(top,text='Independent saved updates',variable=self.independent,command=lambda:desktop.safe(self.render))
        self.sync_toggle.pack(side='left')
        self.update=tk.StringVar()
        self.timeline=ttk.Combobox(top,textvariable=self.update,state='readonly',width=8)
        self.timeline.pack(side='left');desktop._scaled_combos.append(self.timeline)
        self.timeline.bind('<<ComboboxSelected>>',lambda e:desktop.safe(self.render))
        ttk.Button(top,text='Previous',command=lambda:self.step(-1)).pack(side='left')
        ttk.Button(top,text='Next',command=lambda:self.step(1)).pack(side='left')
        self.mode=tk.StringVar(value='hsv')
        mode=ttk.Combobox(top,textvariable=self.mode,state='readonly',values=['hsv','minmax','scoring'],width=10)
        mode.pack(side='right');desktop._scaled_combos.append(mode)
        mode.bind('<<ComboboxSelected>>',lambda e:desktop.safe(self.render))
        views=ttk.Frame(right);views.pack(fill='both',expand=True)
        self.canvases=[];self.labels=[];self.times=[];self.time_boxes=[];self.columns=[]
        for i in range(3):
            column=ttk.Frame(views);views.columnconfigure(i,weight=1);column.grid(row=0,column=i,sticky='nsew');self.columns.append(column)
            label=ttk.Label(column,text='Choose a saved simulation',wraplength=450);label.pack(fill='x');self.labels.append(label)
            variable=tk.StringVar();self.times.append(variable)
            combo=ttk.Combobox(column,textvariable=variable,state='disabled',width=8);combo.pack(anchor='w');self.time_boxes.append(combo);desktop._scaled_combos.append(combo)
            combo.bind('<<ComboboxSelected>>',lambda e:desktop.safe(self.render))
            canvas=tk.Canvas(column,background='#101722',highlightthickness=0);canvas.pack(fill='both',expand=True);self.canvases.append(canvas)
            canvas.bind('<Configure>',lambda e:self.redraw())
            column.bind('<Configure>',lambda e,l=label:l.configure(wraplength=max(150,e.width-12)),add='+')
        views.rowconfigure(0,weight=1)
        self.legend=tk.StringVar()
        ttk.Label(right,textvariable=self.legend,wraplength=1500).pack(fill='x')
        lower=ttk.Frame(right)
        self.show_details = tk.BooleanVar(value=False)
        ttk.Checkbutton(right,text='Measurement definitions and comparison details',variable=self.show_details,
            command=lambda:lower.pack(fill='both',expand=False) if self.show_details.get() else lower.pack_forget()).pack(anchor='w')
        self.details=tk.Text(lower,height=12,wrap='word',state='disabled')
        scrollbar=ttk.Scrollbar(lower,command=self.details.yview);self.details.configure(yscrollcommand=scrollbar.set)
        self.details.pack(side='left',fill='both',expand=True);scrollbar.pack(side='right',fill='y')
        desktop._mono_texts.append(self.details)

    def reload(self):
        self.message.set('Loading recorded execution identities and capture schedules...')
        def load():
            from scripts.coralai_comparison import Library
            library=Library(catalog=self.desktop.model.catalog)
            return library,library.discover()
        def done(value):
            selected={self.records[int(i)].identity for i in self.tree.selection() if i.isdigit() and int(i)<len(self.records)}
            self.library,self.records=value;self.fill(selected)
            self.message.set(f'{len(self.records)} saved simulations loaded.')
        self.desktop.async_call(load,done)

    def fill(self, selected=None):
        if selected is None:
            selected={self.records[int(i)].identity for i in self.tree.selection() if i.isdigit() and int(i)<len(self.records)}
        self.tree.delete(*self.tree.get_children())
        term=self.filter.get().lower()
        groups={}
        for i,record in enumerate(self.records):
            label = result_name(record)
            if term not in (label+' '+record.identity).lower():continue
            group = ('Shared three-mode study | Week 14 | 2026-12-05 | Original Coralai' if record.identity.startswith('study:') else
                     'Developer / integration checks | Week 14 | 2026-12-05 | Original Coralai' if record.identity.startswith('original-smoke:') else 'Recent simulations | Original Coralai')
            if group not in groups: groups[group]=self.tree.insert('','end',text=group,open=not group.startswith('Developer'))
            self.tree.insert(groups[group],'end',iid=str(i),text=label)
            if record.identity in selected:self.tree.selection_add(str(i))

    def select(self):
        from scripts.coralai_comparison import common_updates
        selected=[self.records[int(i)] for i in self.tree.selection() if i.isdigit()]
        if len(selected) not in (2,3):raise ValueError('Select two or three saved simulations')
        if any(not r.captures for r in selected):raise ValueError('A selected simulation has no saved timestamped captures')
        self.selected=selected;self.data=None;self.images=[]
        common=common_updates(selected);self.timeline.configure(values=common)
        self.update.set(common[-1] if common else '')
        self.independent.set(not bool(common))
        self.sync_toggle.configure(state='normal' if common else 'disabled')
        self.common = common
        for i in range(3):
            if i<len(selected):
                self.columns[i].grid();record=selected[i]
                self.time_boxes[i].configure(values=sorted(record.captures));self.times[i].set(max(record.captures))
                self.labels[i].configure(text=result_name(record))
            else:self.columns[i].grid_remove()
        self.render()

    def step(self,delta):
        values=list(self.timeline.cget('values'))
        if not values or self.independent.get():return
        index=values.index(self.update.get());self.update.set(values[max(0,min(len(values)-1,index+delta))]);self.desktop.safe(self.render)

    def render(self):
        if not self.selected:return
        if not getattr(self,'common',self.timeline.cget('values')) or not self.update.get():
            self.independent.set(True)
            self.sync_toggle.configure(state='disabled')
        manual=self.independent.get()
        self.timeline.configure(state='disabled' if manual else 'readonly')
        for combo in self.time_boxes:combo.configure(state='readonly' if manual else 'disabled')
        updates=[int(self.times[i].get()) for i in range(len(self.selected))] if manual else [int(self.update.get())]*len(self.selected)
        self.token+=1;token=self.token;mode=self.mode.get();selected=list(self.selected)
        self.message.set('Reading saved captures and existing measurements...');self.data=None
        def work():
            from scripts.coralai_comparison import compare
            return compare(self.library,selected,updates,mode)
        def done(result):
            if token!=self.token:return
            self.images,self.data=result
            self.legend.set(self.data['legend'])
            for i,(record,u) in enumerate(zip(selected,updates)):
                self.labels[i].configure(text=f'{result_name(record)}\nSaved update: {u}')
            self.redraw();self.describe()
            self.message.set('Synchronized saved captures at a common update.' if not manual else
                ('No common saved update. Each column shows its own recorded update.' if not getattr(self,'common',[]) else 'Independent saved updates.'))
        self.desktop.async_call(work,done)

    def redraw(self):
        for i,image in enumerate(self.images):
            self.desktop.paint(self.canvases[i],image,('comparison',self.token,i))

    def describe(self):
        data=self.data
        lines=[data['compatibility']['classification'],data['compatibility']['caution'],
            'Differing fields: '+', '.join(data['compatibility']['differences']),
            'Unknown fields: '+', '.join(data['compatibility']['unknown']),
            'Frame values: occupancy fraction; controller diversity bits; resource entropy bits, all grid, h=0.1.',
            'Entropy: H2(p0)+(1-p0)*(H2(positive bins)+log2(h)); zero atom retained, positive bins uniformly smoothed. Negative values are valid.',
            'Controller diversity groups deployed controller contents.']
        for source,measure in zip(data['sources'],data['measurements']):
            compact={k:source[k] for k in ['identity','phase','replicate','seed','grid','configured_duration','completed_updates','physics','initial_controller_identity','initial_controller_identity_definition','initial_controller_provenance','initial_reserve_total']}
            lines+=['\n'+json.dumps(compact,indent=2),json.dumps(measure,indent=2)]
        lines+=['\nFrozen study summaries, distinct from the selected single executions:',data['study_summary']['meaning'],
                json.dumps(data['study_summary']['windows'],indent=2),json.dumps(data['study_summary']['rows'],indent=2),
                '\nDefinitions and units:',json.dumps(data['definitions'],indent=2),
                '\nFull recorded simulator, runtime, effective configuration and environment differences:',
                json.dumps(data['compatibility']['differences'],indent=2)]
        self.details.configure(state='normal');self.details.delete('1.0','end');self.details.insert('1.0','\n'.join(lines));self.details.configure(state='disabled')

    def export(self):
        if self.data is None:raise ValueError('Wait for a comparison to finish loading')
        destination=self.desktop.exports.destinations.bundle(self,'comparison')
        if destination is None:return
        images,data=list(self.images),self.data
        def write():
            from scripts.coralai_comparison import export_comparison
            return export_comparison(images,data,destination)
        self.desktop.exports.submit('Saved-execution comparison: PNG, JSON and manifest',destination,write)
