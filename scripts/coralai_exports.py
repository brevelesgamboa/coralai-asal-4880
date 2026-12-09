"""Shared export destinations, verified results and saved-image preview for Tk."""
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
import shutil
import os
import subprocess
import tkinter as tk
from tkinter import ttk, filedialog
import uuid

from PIL import Image, ImageTk
from scripts.coralai_workbench import ROOT, RAW, atomic_json, read_json, digest

EXPORTS = ROOT/'data/exports/coralai'
PREFERENCES = RAW/'export_preferences.json'


@dataclass
class Result:
    description: str
    path: str
    main_image: str
    manifest: str | None = None


def verify_result(description, path, main_image=None):
    path = Path(path).resolve()
    if not path.exists():raise ValueError(f'Export output is missing: {path}')
    if path.is_file():
        image=path
        files=[path]+([path.with_suffix('.json')] if path.with_suffix('.json').is_file() else [])
        if len(files)>1:
            expected=read_json(files[1]).get('sha256')
            if expected is not None and digest(path)!=expected:raise ValueError('Export image hash mismatch')
    else:
        if main_image is None:
            image=next((path/name for name in ['comparison.png','contact_sheet.png','gallery.png','gallery_001.png','preview.png'] if (path/name).is_file()),None)
        else:image=Path(main_image).resolve()
        if image is None or not image.is_relative_to(path):raise ValueError('Export has no supported main image')
        files=sorted(p for p in path.rglob('*') if p.is_file() and p.name!='workbench_export.json')
        # Check hashes supplied by the existing exporters before declaring success.
        for name in ['manifest.json','export.json']:
            manifest=path/name
            if not manifest.is_file():continue
            info=read_json(manifest)
            for relative,expected in info.get('files',{}).items():
                asset=(path/relative).resolve()
                if not asset.is_relative_to(path) or digest(asset)!=expected:raise ValueError('Export file hash mismatch')
            if info.get('contact_sheet_sha256') and digest(path/'contact_sheet.png')!=info['contact_sheet_sha256']:
                raise ValueError('Contact sheet hash mismatch')
            for entry in info.get('entries',[]):
                if 'path' in entry and 'sha256' in entry:
                    asset=(path/entry['path']).resolve()
                    if not asset.is_relative_to(path) or digest(asset)!=entry['sha256']:raise ValueError('Individual image hash mismatch')
                elif 'export_preview_sha256' in entry:
                    if digest(path/f"candidate_{entry['candidate_id']:06d}/preview.png")!=entry['export_preview_sha256']:
                        raise ValueError('Export preview hash mismatch')
    for file in files:
        if file.suffix.lower()=='.png':
            with Image.open(file) as im:im.verify()
    with Image.open(image) as im:im.verify()
    manifest_path=(path/'workbench_export.json') if path.is_dir() else path.with_suffix('.export.json')
    atomic_json(manifest_path,{'description':description,'verified_at':datetime.now(timezone.utc).isoformat(),
        'main_image':str(image),'files':{f.relative_to(path).as_posix() if path.is_dir() else f.name:digest(f) for f in files},
        'operation':'Verify existing exported files; no simulation or model inference',
        'export_source_sha256':{p.relative_to(ROOT).as_posix():digest(p) for p in [Path(__file__),ROOT/'scripts/coralai_rendering.py',ROOT/'scripts/coralai_gui_display.py']}})
    return Result(description,str(path),str(image),str(manifest_path))


def show_in_folder(path, run=subprocess.run, which=shutil.which, platform=None):
    """Select with Explorer or Fedora FileManager1, then open the parent folder."""
    path=Path(path).resolve()
    errors=[]
    if (platform or os.name)=='nt':
        explorer = str(Path(os.environ.get('WINDIR',r'C:\Windows'))/'explorer.exe')
        commands = [[explorer,'/select,',str(path)], [explorer,str(path.parent)]] if path.is_file() else [[explorer,str(path)]]
        for command in commands:
            try:
                result=run(command,check=False,capture_output=True,text=True,timeout=10)
                if result.returncode==0:return
                errors.append(result.stderr.strip())
            except (OSError,subprocess.SubprocessError) as error:errors.append(str(error))
        raise ValueError('Could not open Explorer. Use the visible path or Copy path. '+'; '.join(errors))
    if path.is_file() and which('gdbus'):
        try:
            # D-Bus expects a GVariant string array. Single quotes are URI escaped.
            uri=path.as_uri().replace("'",'%27')
            result=run(['gdbus','call','--session','--dest','org.freedesktop.FileManager1',
                '--object-path','/org/freedesktop/FileManager1','--method','org.freedesktop.FileManager1.ShowItems',
                "['"+uri+"']",''],check=False,capture_output=True,text=True,timeout=10)
            if result.returncode==0:return
            errors.append(result.stderr.strip())
        except (OSError, subprocess.SubprocessError) as error:errors.append(str(error))
    folder=path if path.is_dir() else path.parent
    commands=[]
    if which('gio'):commands.append(['gio','open',str(folder)])
    if which('xdg-open'):commands.append(['xdg-open',str(folder)])
    if which('flatpak-spawn'):
        commands.append(['flatpak-spawn','--host','gio','open',str(folder)])
    for command in commands:
        try:
            result=run(command,check=False,capture_output=True,text=True,timeout=10)
            if result.returncode==0:return
            errors.append(result.stderr.strip())
        except (OSError,subprocess.SubprocessError) as error:errors.append(str(error))
    raise ValueError('Could not open file explorer. Use the visible path or Copy path. '+ '; '.join(errors))


class Destinations:
    def __init__(self, preferences=PREFERENCES, default=EXPORTS):
        self.preferences, self.default = Path(preferences), Path(default).resolve()
        try:self.data=read_json(self.preferences)
        except (OSError,ValueError):self.data={}
        if self.data.get('version')!=1:self.data={}
        self.recent=self.data.get('recent',[])[:12]

    def initial(self):
        path=Path(self.data.get('last_destination',self.default))
        return path if path.is_dir() else self.default

    def remember(self, folder):
        self.data.update(version=1,last_destination=str(Path(folder).resolve()),recent=self.recent)
        self.preferences.parent.mkdir(parents=True,exist_ok=True)
        atomic_json(self.preferences,self.data)

    def choose(self, parent, multiple=False, name='coralai.png', dialogs=filedialog):
        self.default.mkdir(parents=True,exist_ok=True)
        if multiple:
            chosen=dialogs.askdirectory(parent=parent,title='Choose export destination folder',initialdir=self.initial(),mustexist=True)
        else:
            chosen=dialogs.asksaveasfilename(parent=parent,title='Save exported PNG',initialdir=self.initial(),
                initialfile=name,defaultextension='.png',filetypes=[('PNG image','*.png')])
        if not chosen:return None
        path=Path(chosen).resolve()
        if not multiple and path.suffix.lower()!='.png':raise ValueError('Choose a PNG filename ending in .png')
        if not multiple and (path.exists() or path.with_suffix('.json').exists() or path.with_suffix('.export.json').exists()):
            raise ValueError('Choose a fresh filename; existing exports are preserved')
        self.remember(path if multiple else path.parent)
        return path

    def add(self,result):
        self.recent=[asdict(result)]+[r for r in self.recent if r['path']!=result.path]
        self.recent=self.recent[:12]
        self.remember(self.initial())

    def bundle(self, parent, prefix):
        chosen=self.choose(parent,multiple=True)
        return chosen/f'{prefix}_{uuid.uuid4().hex}' if chosen else None


def copy_path(root,path):
    root.clipboard_clear();root.clipboard_append(str(Path(path).resolve()));root.update_idletasks()


class ImagePreview:
    def __init__(self, desktop, path):
        self.desktop,self.path=desktop,Path(path)
        self.image=self.photo=None
        self.window=tk.Toplevel(desktop.root);self.window.title('Export preview: '+self.path.name)
        self.window.geometry('1000x800')
        self.status=tk.StringVar(value='Loading existing image...')
        ttk.Label(self.window,textvariable=self.status,wraplength=900).pack(fill='x')
        self.zoom=tk.StringVar(value='Fit')
        combo=ttk.Combobox(self.window,textvariable=self.zoom,values=['Fit','25%','50%','100%','200%','400%'],state='readonly',width=8)
        combo.pack(anchor='w');combo.bind('<<ComboboxSelected>>',lambda e:self.draw())
        frame=ttk.Frame(self.window);frame.pack(fill='both',expand=True)
        frame.rowconfigure(0,weight=1);frame.columnconfigure(0,weight=1)
        self.canvas=tk.Canvas(frame,background='#101722',highlightthickness=0)
        self.xbar=ttk.Scrollbar(frame,orient='horizontal',command=lambda *a:self.scroll('x',*a))
        self.ybar=ttk.Scrollbar(frame,command=lambda *a:self.scroll('y',*a))
        self.canvas.grid(row=0,column=0,sticky='nsew');self.xbar.grid(row=1,column=0,sticky='ew');self.ybar.grid(row=0,column=1,sticky='ns')
        self.canvas.configure(xscrollcommand=self.xbar.set,yscrollcommand=self.ybar.set)
        self.canvas.bind('<Configure>',lambda e:self.draw())
        self.canvas.bind('<MouseWheel>',lambda e:self.scroll('y','scroll',-1 if e.delta>0 else 1,'units'))
        self.canvas.bind('<Button-4>',lambda e:self.scroll('y','scroll',-1,'units'))
        self.canvas.bind('<Button-5>',lambda e:self.scroll('y','scroll',1,'units'))
        def read():
            with Image.open(self.path) as im:return im.convert('RGB')
        def loaded(image):
            if not self.window.winfo_exists():return
            self.image=image;self.status.set(f'{self.path} | {image.width} x {image.height} | existing exported pixels');self.draw()
        desktop.async_call(read,loaded)

    def scroll(self,axis,*args):
        getattr(self.canvas,axis+'view')(*args);self.draw()

    def draw(self):
        if self.image is None:return
        cw,ch=max(1,self.canvas.winfo_width()),max(1,self.canvas.winfo_height())
        scale=min(cw/self.image.width,ch/self.image.height) if self.zoom.get()=='Fit' else float(self.zoom.get()[:-1])/100
        w,h=max(1,round(self.image.width*scale)),max(1,round(self.image.height*scale))
        self.canvas.configure(scrollregion=(0,0,max(cw,w),max(ch,h)))
        # Only scale a visible tile for large images.
        x,y=max(0,int(self.canvas.canvasx(0)/scale)),max(0,int(self.canvas.canvasy(0)/scale))
        right,bottom=min(self.image.width,x+int(cw/scale)+2),min(self.image.height,y+int(ch/scale)+2)
        tile=self.image.crop((x,y,right,bottom))
        tile=tile.resize((max(1,round(tile.width*scale)),max(1,round(tile.height*scale))),Image.Resampling.NEAREST)
        self.photo=ImageTk.PhotoImage(tile,master=self.window)
        self.canvas.delete('all');self.canvas.create_image(max(0,(cw-w)/2)+x*scale,max(0,(ch-h)/2)+y*scale,image=self.photo,anchor='nw')


class ExportPanel:
    """One result/progress panel shared by every user-facing export action."""
    def __init__(self,desktop,preferences=PREFERENCES):
        self.desktop=desktop;self.destinations=Destinations(preferences)
        self.window=None;self.current=None;self.pending_jobs={}

    def show(self):
        if self.window is not None and self.window.winfo_exists():
            self.window.deiconify();self.window.lift();return
        self.window=tk.Toplevel(self.desktop.root);self.window.title('Exports');self.window.geometry('1100x620')
        self.description=tk.StringVar(value='Recent exports. Preview loads existing pixels only.')
        ttk.Label(self.window,textvariable=self.description,wraplength=1000).pack(fill='x',padx=8,pady=8)
        self.path=tk.StringVar()
        entry=tk.Entry(self.window,textvariable=self.path,state='readonly',readonlybackground='white',exportselection=False)
        entry.pack(fill='x',padx=8);entry.bind('<FocusIn>',lambda e:entry.selection_range(0,'end'))
        self.progress=ttk.Progressbar(self.window,mode='indeterminate');self.progress.pack(fill='x',padx=8,pady=6)
        buttons=ttk.Frame(self.window);buttons.pack(fill='x')
        self.preview_button=ttk.Button(buttons,text='Preview',command=lambda:self.desktop.safe(self.preview))
        self.preview_button.pack(side='left')
        ttk.Button(buttons,text='Show in folder',command=self.locate).pack(side='left')
        ttk.Button(buttons,text='Copy path',command=lambda:self.desktop.safe(lambda:copy_path(self.desktop.root,self.path.get()))).pack(side='left')
        ttk.Label(self.window,text='Recent exports (select to reopen)').pack(anchor='w',padx=8,pady=(12,2))
        self.list=tk.Listbox(self.window,exportselection=False)
        self.list.pack(fill='both',expand=True,padx=8,pady=6)
        self.list.bind('<<ListboxSelect>>',lambda e:self.select_recent())
        self.refresh()
        if self.current:self.present(self.current)
        else:self.preview_button.configure(state='disabled')

    def refresh(self):
        self.list.delete(0,'end')
        for row in self.destinations.recent:self.list.insert('end',row['description']+' | '+Path(row['path']).name)

    def present(self,result):
        self.current=result;self.show()
        self.progress.stop();self.description.set(result.description);self.path.set(result.path)
        self.preview_button.configure(state='normal')

    def complete(self,result):
        self.destinations.add(result);self.present(result);self.refresh()
        self.desktop.message.set('Export complete: '+result.path)

    def failed(self,description,path,error):
        self.show();self.progress.stop();self.preview_button.configure(state='disabled')
        self.description.set(description+' failed or cancelled: '+str(error));self.path.set(str(Path(path).resolve()))
        self.desktop.message.set(self.description.get()+' | Partial output: '+self.path.get())

    def begin(self,description,path):
        self.show();self.preview_button.configure(state='disabled')
        self.description.set(description+' in progress...');self.path.set(str(Path(path).resolve()));self.progress.start(15)

    def submit(self,description,path,work):
        self.begin(description,path)
        def task():
            try:return verify_result(description,work()),None
            except Exception as error:return None,str(error)
        def done(result):
            value,error=result
            if error:self.failed(description,path,error)
            else:self.complete(value)
        self.desktop.async_call(task,done)

    def preview(self):
        if self.current is None:return
        return ImagePreview(self.desktop,self.current.main_image)

    def locate(self):
        path=self.path.get()
        self.desktop.async_call(lambda: self.open_folder(path),lambda error:self.desktop.message.set(error or 'Opened export location'))

    @staticmethod
    def open_folder(path):
        try:show_in_folder(path);return None
        except Exception as error:return str(error)

    def select_recent(self):
        selected=self.list.curselection()
        if selected:
            result=Result(**self.destinations.recent[selected[0]])
            if not Path(result.main_image).is_file():
                self.failed('Recorded export',result.path,'Output no longer exists');return
            self.present(result)

    def track_job(self,job,description,output):
        self.pending_jobs[str(job)]={'description':description,'path':str(output)}
        self.begin(description,output)

    def observe_job(self,job,status):
        info=self.pending_jobs.get(str(job))
        if info is None:return
        state=status.get('status')
        if state not in {'completed','failed','interrupted'}:
            if self.window is not None and self.window.winfo_exists():
                self.description.set(info['description']+' | '+status.get('stage',state or 'starting'))
            return
        self.pending_jobs.pop(str(job))
        if state!='completed':
            self.failed(info['description'],info['path'],status.get('error',state)+f' | Worker logs: {job}');return
        self.submit(info['description'],info['path'],lambda:Path(info['path']))
