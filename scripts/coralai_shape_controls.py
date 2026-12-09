"""Native sliders and debounced, coalesced geometry checks for FoodEditor."""
from copy import deepcopy
import json
import math
from threading import Event
import tkinter as tk
from tkinter import ttk

from scripts.coralai_food_designs import GEOMETRY_FIELDS
from scripts.coralai_gui_controls import integer
from scripts.coralai_shape_limits import ShapeRequest, analyze, concise_error
from external.coralai.experiments.coral_dev.food_design import compile_design


class EntrySlider:
    """A separate scale variable never normalizes a native entry buffer."""
    def __init__(self, field, discrete=False):
        self.field, self.discrete = field, discrete
        self.positions = ()
        self.bounds = None
        self.pending = False
        self.syncing = False
        self.variable = tk.DoubleVar(field, value=0.)
        self.scale = ttk.Scale(field, variable=self.variable, command=self.moved, state='disabled')
        self.scale.pack(fill='x', before=field.error_label)
        self.text = tk.StringVar(field)
        ttk.Label(field, textvariable=self.text, wraplength=400).pack(fill='x', before=field.error_label)
        field.variable.trace_add('write', lambda *_: self.sync())
        self.sync()

    def configure(self, values=None, bounds=None):
        self.pending = False
        self.positions = tuple(values or ())
        self.bounds = bounds
        enabled = len(self.positions)>1 if self.discrete else bool(bounds and bounds[1]>bounds[0]>0)
        low, high = (0,max(1,len(self.positions)-1)) if self.discrete else (bounds if enabled else (0,1))
        self.syncing = True
        try:self.scale.configure(from_=low, to=high, state='normal' if enabled else 'disabled')
        finally:self.syncing = False
        self.sync()

    def mark_pending(self):
        self.pending = True
        self.sync()

    def sync(self):
        raw = self.field.variable.get()
        try: value = self.field.model.parse(raw)
        except ValueError: value = None
        current = f'{value:g}' if value is not None else 'editing'
        if self.discrete:
            if not self.positions:
                self.text.set(f'Validated choices pending | Current entry: {current}')
                return
            low,high=self.positions[0],self.positions[-1]
            suffix = ' (not a validated choice)' if value not in self.positions else ''
            self.text.set(f'Validated min: {low} | max: {high} | current: {current}{suffix}')
            position = min(range(len(self.positions)),key=lambda i:abs(self.positions[i]-value)) if value is not None else None
        else:
            if self.bounds is None:
                self.text.set(f'Guide pending | Current: {current}')
                return
            if self.bounds[1]<=self.bounds[0]:
                self.text.set(f'Guide unavailable; Fit area first | Current: {current}')
                return
            low,high=self.bounds
            prefix='Last guide' if self.pending else 'Guide'
            self.text.set(f'{prefix} min: {low:.4g} | max: {high:.4g} | current: {current}')
            position = min(high,max(low,value)) if value is not None else None
        if position is not None:
            self.syncing=True
            try:self.variable.set(position)
            finally:self.syncing=False

    def moved(self, raw):
        if self.syncing or str(self.scale.cget('state'))=='disabled':return
        if self.discrete:
            value = self.positions[max(0,min(len(self.positions)-1,round(float(raw))))]
        else:
            low,high=self.bounds
            value = min(high,max(low,round(float(raw),3)))
        self.field.variable.set(str(value))
        self.field.commit()


class ShapeControls:
    def __init__(self, editor, drawing):
        self.editor = editor
        self.sliders = {key:EntrySlider(getattr(editor,key),key=='area') for key in ('area','radius','inner','turns')}
        self.generation=0
        self.timer=None
        self.busy=False
        self.waiting=False
        self.cancel=Event()
        self.raw=None
        self.family_raw=None
        self.report=None
        self.fit_button=ttk.Button(editor.generator,text='Fit area to shape',command=lambda:editor.desktop.safe(self.fit),state='disabled')
        self.fit_button.pack(fill='x')
        ttk.Label(editor.generator,text='Area slider: checked choices with possible gaps. Radius and turns: preliminary guides; exact checking follows.',wraplength=400).pack(fill='x')
        self.show_details=tk.BooleanVar(editor,value=False)
        self.details_frame=ttk.Frame(editor.generator)
        ttk.Checkbutton(editor.generator,text='Shape constraint details',variable=self.show_details,
            command=lambda:self.details_frame.pack(fill='x') if self.show_details.get() else self.details_frame.pack_forget()).pack(anchor='w')
        self.details=tk.Text(self.details_frame,height=10,wrap='word',state='disabled')
        bar=ttk.Scrollbar(self.details_frame,command=self.details.yview)
        self.details.configure(yscrollcommand=bar.set)
        self.details.pack(side='left',fill='both',expand=True);bar.pack(side='right',fill='y')
        editor.desktop._mono_texts.append(self.details)
        self.applied_text=tk.StringVar(editor)
        ttk.Label(drawing,textvariable=self.applied_text,wraplength=1100,style='Notice.TLabel').pack(fill='x',before=editor.canvas.master)
        self.refresh_applied()

    def raw_key(self):
        editor=self.editor;kind=editor.shape_kind()
        return (kind,editor.width.variable.get(),tuple((key,getattr(editor,key).variable.get()) for key in GEOMETRY_FIELDS.get(kind,())))

    def show_details_text(self, value):
        self.details.configure(state='normal');self.details.delete('1.0','end')
        self.details.insert('1.0',value if isinstance(value,str) else json.dumps(value,indent=2))
        self.details.configure(state='disabled')

    def request(self):
        editor=self.editor;kind=editor.shape_kind()
        if kind not in GEOMETRY_FIELDS:raise ValueError('Choose Ring, Two patches or Spiral')
        size=integer(32,512)(editor.width.variable.get())
        area=integer(1,512**2)(editor.area.variable.get())
        values={key:getattr(editor,key).model.parse(getattr(editor,key).variable.get())
                for key in GEOMETRY_FIELDS[kind] if key!='area'}
        return ShapeRequest(kind,size,area,**values)

    def changed(self):
        if self.editor._resetting or self.editor.desktop.closing:return
        self.refresh_applied()
        raw=self.raw_key()
        if raw==self.raw:
            self.update_buttons()
            return
        self.raw=raw;self.generation+=1;self.cancel.set();self.report=None;self.waiting=False
        family_raw=(raw[0],raw[1],tuple((key,value) for key,value in raw[2] if key!='area'))
        if family_raw!=self.family_raw:
            self.family_raw=family_raw
            self.sliders['area'].configure(values=())
        for key in ('radius','inner','turns'):self.sliders[key].mark_pending()
        if self.timer is not None:self.editor.desktop.root.after_cancel(self.timer);self.timer=None
        self.editor.generate_button.configure(state='disabled');self.fit_button.configure(state='disabled')
        if self.editor.shape_kind() is None:return
        self.show_details_text('Validation pending for the current requested fields.')
        self.editor.geometry_message.set('Unapplied changes. Checking requested shape...')
        self.editor.desktop.message.set('Food shape changed. The applied preview is unchanged.')
        self.timer=self.editor.desktop.root.after(250,self.submit)

    def submit(self):
        self.timer=None
        if self.editor.desktop.closing:return
        if self.busy:self.waiting=True;return
        try:request=self.request()
        except ValueError as error:
            self.editor.geometry_message.set(f'Unapplied: {error}. Preview unchanged.')
            self.show_details_text(str(error))
            return
        self.busy=True;self.waiting=False;token=self.generation
        self.cancel=Event();cancel=self.cancel
        def work():
            try:return analyze(request,cancel.is_set),None
            except Exception as error:return None,str(error)
        def done(result):
            self.busy=False
            if self.editor.desktop.closing:return
            if token!=self.generation:
                if self.waiting and self.timer is None:
                    self.waiting=False;self.timer=self.editor.desktop.root.after(0,self.submit)
                return
            report,error=result
            if error:
                self.editor.geometry_message.set(f'Unapplied: {error}. Preview unchanged.')
                self.editor.desktop.message.set('Shape not applied. '+error)
                self.show_details_text({'parameters':request.parameters(),'error':error})
                return
            if report is None:return
            self.report=report
            self.sliders['area'].configure(values=report['choices'])
            for key in ('radius','inner','turns'):self.sliders[key].configure(bounds=report['guides'][key])
            self.update_buttons()
        self.editor.desktop.async_call(work,done)

    def resource_error(self):
        editor=self.editor
        fields=[editor.name,editor.reserve,editor.interval,editor.cells,editor.reverse,editor.rate]
        if editor.lock.get():fields.append(editor.budget)
        for field in fields:
            try:field.model.parse(field.variable.get())
            except ValueError as error:return str(error)
        if editor.lock.get() and integer(0,2**40)(editor.budget.variable.get())==0:
            return 'A positive food area needs a positive locked reserve budget.'
        return ''

    def update_buttons(self):
        editor=self.editor;report=self.report
        if report is None:return
        valid=report['checked'].valid
        same_grid=report['request'].size==editor.model.design.capacity.shape[0]
        error=self.resource_error() if valid else concise_error(report)
        if not same_grid:error='Choose New blank grid to apply the requested grid size.'
        enabled=valid and same_grid and not error
        editor.generate_button.configure(state='normal' if enabled else 'disabled')
        self.fit_button.configure(state='normal' if report['fit'] is not None else 'disabled')
        if error:
            count=compile_design(editor.model.design)['covered_cells']
            editor.geometry_message.set(f'Unapplied: {error} Preview still has {count} applied cells.')
            editor.desktop.message.set('Shape not applied. '+error)
        elif self.matches_applied(report['request']):
            editor.geometry_message.set('Requested settings match the applied preview.')
        else:
            editor.geometry_message.set('Valid requested shape. Unapplied changes: choose Apply shape.')
        self.show_details_text(report['details']|{'exact_validation_error':report['checked'].error,
            'applied_preview':self.applied_details()})

    def matches_applied(self,request):
        return self.applied_record().get('parameters')==request.parameters()

    def applied_details(self):
        design=self.editor.model.design;compiled=compile_design(design)
        return {'name':design.name,'grid':list(design.capacity.shape),'covered_cells':compiled['covered_cells'],
                'mask_sha256':compiled['mask_sha256'],'recorded_shape':self.applied_record(compiled),
                'provenance':deepcopy(design.provenance)}

    def applied_record(self, compiled=None):
        design=self.editor.model.design
        compiled=compiled if compiled is not None else compile_design(design)
        record=design.provenance.get('applied_food_shape',{})
        if not isinstance(record,dict) or record.get('version')!=1:return {}
        params=record.get('parameters',{})
        if not isinstance(params,dict) or not isinstance(params.get('kind'),str) or params['kind'] not in GEOMETRY_FIELDS:return {}
        if (params.get('grid')!=list(design.capacity.shape) or type(params.get('area')) is not int
                or params['area']!=compiled['covered_cells'] or record.get('mask_sha256')!=compiled['mask_sha256']):return {}
        names=('radius','inner_radius','turns') if params['kind']=='spiral' else ('radius',) if params['kind']=='ring' else ()
        if any(type(params.get(key)) not in (int,float) or not math.isfinite(params[key]) or params[key]<=0 for key in names):return {}
        if params['kind']=='spiral' and params['inner_radius']>=params['radius']:return {}
        return record

    def fit(self):
        if self.report is None or self.report['fit'] is None:raise ValueError('Wait for validated area choices')
        area=self.report['fit']
        if self.request().area==area:
            self.editor.geometry_message.set('Requested area is already valid. Choose Apply shape when ready.')
            return
        self.editor.area.variable.set(str(area));self.editor.area.commit()
        self.editor.desktop.message.set(f'Area set to {area} cells. Other shape parameters are unchanged; choose Apply shape after validation.')

    def apply(self,kind):
        editor=self.editor
        if kind!=editor.shape_kind():raise ValueError('Choose the requested shape tool first')
        request=self.request()
        if self.report is None or self.report['request']!=request:
            self.changed()
            editor.desktop.message.set('Wait for requested-shape validation before Apply.')
            return
        self.update_buttons()
        if str(editor.generate_button.cget('state'))=='disabled':return
        previous=deepcopy(editor.model)
        try:
            editor.commit([getattr(editor,key) for key in GEOMETRY_FIELDS[kind]])
            editor.prepare()
            editor.model.change(self.report['checked'].mask)
            compiled=compile_design(editor.model.design)
            geometry={key:deepcopy(value) for key,value in self.report['checked'].geometry.items()
                      if key not in {'capacity_assignment','normalization'}}
            editor.model.design.provenance['applied_food_shape']={
                'version':1,'parameters':request.parameters(),'mask_sha256':compiled['mask_sha256'],
                'geometry':geometry,'new_cell_reserve':editor.model.brush_reserve,
                'locked_initial_budget':editor.model.locked_budget}
        except ValueError as error:
            editor.model=previous
            editor.generate_button.configure(state='disabled')
            editor.geometry_message.set(f'Shape not applied: {error}. Preview unchanged.')
            editor.desktop.message.set(editor.geometry_message.get())
            return
        editor.edited()
        self.update_buttons()
        editor.desktop.message.set(f'Applied {kind.replace("_"," ")}: {request.area} cells.')

    def refresh_applied(self):
        design=self.editor.model.design;compiled=compile_design(design)
        record=design.provenance.get('applied_food_shape',{})
        if isinstance(record,dict) and record and record.get('mask_sha256')!=compiled['mask_sha256']:
            design.provenance['source_food_shape']=design.provenance.pop('applied_food_shape')
        record=self.applied_record(compiled)
        params=record.get('parameters',{})
        text=f'Applied preview: {compiled["covered_cells"]} cells | {design.capacity.shape[0]} x {design.capacity.shape[1]}'
        if params:
            text+=' | '+params['kind'].replace('_',' ')
            if 'radius' in params:text+=f' | radius {params["radius"]:g}'
            if 'inner_radius' in params:text+=f' | inner {params["inner_radius"]:g} | turns {params["turns"]:g}'
        else:text+=' | saved or edited mask'
        self.applied_text.set(text)
