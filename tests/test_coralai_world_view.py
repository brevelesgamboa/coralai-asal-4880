"""Viewer fixtures only: no simulation updates, searches or image inference."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS
import hashlib
import json
import os
import tempfile
import time
import tkinter as tk
import unittest
from unittest.mock import Mock, patch
import numpy as np
import torch
from PIL import Image

from external.coralai.coralai.controller_identity import (SignatureCache, controller_signature, display_architecture)
from external.coralai.coralai.interactive import InteractiveControl
from scripts.coralai_world_view import (FrameData, WorldFrame, ViewTransform, viewport_image,
    viewport_export, legend, load_live_payload, FOOD_PREVIEW, image_only_metadata)
from scripts.coralai_rendering import (render_colony_hsv_rgb, render_content_hsv_rgb,
    render_genome_rgb, render_rotation_rgb, render_scoring_state, CONTENT_HSV_RGB,
    COLONY_HSV_RGB, OCCUPANCY, GENOME_RGB, ROTATION_RGB, content_swatch)
from scripts.coralai_world_view_ui import WorldViewer
from scripts.coralai_gui_display import derived_display
from scripts.coralai_workbench import atomic_json, read_json
from scripts.coralai_atlas import AtlasLibrary
from scripts.coralai_desktop import Desktop


def state_fixture():
    state = np.zeros((1,14,8,6),np.float32)
    state[0,13] = -1
    state[0,13,1:4,1:5] = 0
    state[0,13,4:7,1:5] = 2
    state[0,0] = .3; state[0,1] = .8
    return state


def controllers(n=3):
    return ([torch.full((1,10,24), float(i)/4) for i in range(n)],
            [torch.full((1,10,1), float(i)/8) for i in range(n)])


def frame_fixture(update=20, identity='viewed'):
    state=state_fixture(); weights,biases=controllers()
    data=FrameData(state, np.ones((8,6),np.float32)*2, SignatureCache().mapping(weights,biases))
    return WorldFrame(render_content_hsv_rgb(state,data.mapping),
        {'execution_id':identity,'completed_updates':update,'physics_contract':'fixture','renderer':CONTENT_HSV_RGB},
        CONTENT_HSV_RGB,data)


class TransformTests(unittest.TestCase):
    def test_fit_letterbox_edges_and_explicit_cells(self):
        t=ViewTransform(source=(80,40),viewport=(400,300));t.fit()
        self.assertEqual(t.scale,5);self.assertEqual(t.offset,(0,50))
        for pointer,expected in [((0,50),(0,0)),((399,249),(7,3)),((150,125),(3,1)),
                                  ((20,49),None),((400,100),None),((20,250),None),((-1,50),None)]:
            self.assertEqual(t.cell_at(*pointer,(8,4)),expected)
        self.assertEqual(t.bounds(),(0.,0.,80.,40.))

    def test_pointer_zoom_pan_and_resize(self):
        t=ViewTransform((80,40),(400,300));t.fit()
        before=t.source_at(180,140)
        t.zoom_at(180,140,3)
        np.testing.assert_allclose(t.source_at(180,140),before)
        self.assertEqual(t.cell_at(180,140,(8,4)),(3,1))
        t.pan(-30,-45)
        np.testing.assert_allclose(t.source_at(180,140),(before[0]+2,before[1]+3))
        center=t.source_at(200,150);t.resize((600,500))
        np.testing.assert_allclose(t.source_at(300,250),center)
        t.pan(1e6,1e6);self.assertEqual(t.offset,(0.,0.))
        t.pan(-1e6,-1e6);self.assertEqual(t.offset,(-600.,-100.))
        t.fit();t.resize((800,400));self.assertEqual(t.scale,10.)
        t.actual();self.assertEqual(t.scale,1.);self.assertFalse(t.fitting)
        self.assertEqual(t.cell_at(0,0,(8,4)),None)

    def test_binary_image_resolution_maps_to_world_grid(self):
        t=ViewTransform((224,224),(448,448));t.fit()
        self.assertEqual(t.cell_at(224,224,(48,48)),(24,24))
        self.assertEqual(t.cell_at(447,447,(48,48)),(47,47))
        self.assertEqual(t.grid_box((24,24),(48,48)),(224.,224.,234.,234.))

    def test_scoring_raster_cell_edges_use_actual_nearest_samples(self):
        t=ViewTransform((224,224),(448,448));t.fit()
        for source_pixel,cell in [(0,0),(4,0),(5,1),(8,1),(9,2),(13,2),(14,3),(223,47)]:
            self.assertEqual(t.cell_at((source_pixel+.8)*2,10,(48,48))[0],cell)
        source=Image.fromarray(np.tile(np.arange(48,dtype=np.uint8),(48,1)))
        scoring=source.resize((224,224),Image.Resampling.NEAREST)
        for pixel in range(224):
            self.assertEqual(t.cell_at((pixel+.8)*2,10,(48,48))[0],scoring.getpixel((pixel,5)))
        # At lower scoring resolution, inspect the cells actually sampled.
        t=ViewTransform((224,224),(448,448));t.fit()
        self.assertEqual(t.cell_at(1,1,(512,512)),(1,1))

    def test_crop_before_enlarge_and_bounded_output_at_extreme_zoom(self):
        image=Image.fromarray(np.arange(48*48*3,dtype=np.uint8).reshape(48,48,3))
        t=ViewTransform(image.size,(200,120));t.fit();t.zoom_at(100,60,1000)
        with patch.object(image,'crop',wraps=image.crop) as crop:
            result=viewport_image(image,t)
        self.assertEqual(result.size,(200,120))
        left,top,right,bottom=crop.call_args.args[0]
        self.assertLessEqual(right-left,2);self.assertLessEqual(bottom-top,2)
        self.assertGreaterEqual(left,0);self.assertLessEqual(right,48)

    def test_pixels_coordinate_transform_and_letterbox_agree(self):
        a=np.zeros((2,4,3),np.uint8)
        for y in range(2):
            for x in range(4):a[y,x]=[x*50,y*90,40]
        im=Image.fromarray(a);t=ViewTransform(im.size,(40,40));t.fit()
        for zoom in (1,2,8):
            t.fit();t.zoom_at(20,20,zoom);t.pan(-2,1)
            output=np.asarray(viewport_image(im,t))
            for y in range(40):
                for x in range(40):
                    point=t.cell_at(x+.5,y+.5,(4,2))
                    expected=[16,23,34] if point is None else a[point[1],point[0]]
                    np.testing.assert_array_equal(output[y,x],expected)


class FrameTests(unittest.TestCase):
    def test_summary_counts_shares_cells_and_missing_data(self):
        frame=frame_fixture();data=frame.data
        self.assertEqual(data.occupied,24);self.assertEqual(data.food_total,96.)
        self.assertEqual([r['count'] for r in data.groups],[12,12])
        self.assertIn('50.0%',frame.summary());self.assertIn('20',frame.summary())
        cell=data.cell((2,3));self.assertTrue(cell['occupied']);self.assertEqual(cell['controller_id'],0)
        self.assertAlmostEqual(cell['energy'],.3,6);self.assertAlmostEqual(cell['infrastructure'],.8,6)
        self.assertEqual(cell['food'],2.)
        self.assertFalse(data.cell((0,0))['occupied']);self.assertIsNone(data.cell((9,0)))
        imageonly=WorldFrame(Image.new('RGB',(200,100)),{'backend':'jax'},'unrecorded')
        self.assertIn('unavailable',imageonly.summary());self.assertIsNone(imageonly.data.cell((1,1)))
        old=FrameData(state_fixture());self.assertIsNone(old.food_total);self.assertEqual(old.groups,[])
        self.assertIsNone(old.cell((2,3))['controller_content'])
        initial=WorldFrame(Image.new('RGB',(8,6)),{},FOOD_PREVIEW,FrameData(reserves=np.ones((8,6),np.float32)))
        self.assertIsNone(initial.data.occupied);self.assertIn('Initial',initial.summary())

    def test_image_only_recorded_grid_and_final_timing_without_cell_inference(self):
        atlas=next(a for a in AtlasLibrary().archives if a.kind=='jax').load()
        data,known=image_only_metadata(atlas,atlas.entries[0])
        self.assertEqual(data.grid,(128,128));self.assertEqual(known['completed_updates'],50)
        self.assertIsNone(data.cell((12,23))['energy']);self.assertIsNone(data.occupied)
        self.assertIsNone(data.food_total);self.assertEqual(data.groups,[])
        legacy=NS(backend='jax',kind='legacy',metadata={})
        data,known=image_only_metadata(legacy,NS(config=None))
        self.assertIsNone(data.grid);self.assertEqual(known,{})

    def test_npz_food_capture_and_absent_resource_are_explicit(self):
        import pickle
        from scripts.coralai_rendering import rgb_image
        state=state_fixture();weights,biases=controllers()
        with tempfile.TemporaryDirectory() as temp:
            run=Path(temp);cp=run/'checkpoint_0000005';cp.mkdir();(run/'frame_states').mkdir()
            torch.save(torch.from_numpy(state),cp/'substrate.pt')
            atomic_json(cp/'meta.json',{'step':5,'git_hash':'fixture'})
            atomic_json(run/'meta.json',{'completed_steps':5,'physics_contract':'fixture','seed':303,'simulator_provenance':{}})
            with (cp/'population.pkl').open('wb') as stream:
                pickle.dump({'weights':weights,'biases':biases,'genomes':[None]*3,'genome_keys':[0,1,2],
                    'genome_id_semantics':'local_index','timestep':5},stream)
            resource=run/'frame_states/resource_0000005.npz'
            np.savez(resource,completed_update=5,capacity=np.ones((8,6),np.float32))
            atlas=NS(backend='original',directory=run)
            entry=NS(config={'seed':303},identity=1,provenance={'recorded_physics':'fixture','recorded_source_revision':'fixture'},
                     image=lambda:rgb_image(render_scoring_state(state)))
            with patch('scripts.coralai_gui_display.saved_run',return_value=run):
                _,p,data=derived_display(atlas,entry,'content',include_data=True)
                self.assertEqual(data.food_total,48.);self.assertEqual(p['source_food_reserves'],str(resource))
                resource.unlink()
                _,p,data=derived_display(atlas,entry,'content',include_data=True)
                self.assertIsNone(data.food_total);self.assertNotIn('source_food_reserves',p)

    def test_invalid_arrays_are_not_interpreted_as_state(self):
        for bad in (np.zeros((1,3,4,4)),np.full((1,14,4,4),np.nan)):
            with self.assertRaises(ValueError):FrameData(bad)
        bad=state_fixture();bad[0,13,0,0]=.5
        with self.assertRaises(ValueError):FrameData(bad)
        for reserve in (np.zeros((4,4)),np.full((8,6),-1),np.full((8,6),np.nan)):
            with self.assertRaises(ValueError):FrameData(state_fixture(),reserve)

    def test_mode_legends_and_actual_palette(self):
        self.assertIn('contents',legend(CONTENT_HSV_RGB));self.assertIn('Gray',legend(CONTENT_HSV_RGB))
        self.assertIn('cleanup',legend(COLONY_HSV_RGB));self.assertIn('maximum',legend(ROTATION_RGB))
        self.assertIn('min/max',legend(GENOME_RGB));self.assertIn('White',legend(OCCUPANCY))
        self.assertIn('Green',legend(FOOD_PREVIEW));self.assertIn('JAX',legend('jax_recorded_rgb'))
        self.assertEqual(legend('unrecorded','Recorded legacy pixels'),'Recorded legacy pixels')
        weights,biases=controllers();mapping=SignatureCache().mapping(weights,biases)
        state=np.zeros((1,14,1,1),np.float32)
        for key,sig in mapping.items():
            state[0,13]=key
            self.assertEqual(render_content_hsv_rgb(state,mapping).getpixel((0,0)),content_swatch(sig))

    def test_saved_state_loader_is_matched_and_has_timestamped_reserves(self):
        atlas=next(a for a in AtlasLibrary().archives if a.kind=='study').load()
        image,p,d=derived_display(atlas,atlas.entries[0],mode='content',include_data=True)
        self.assertEqual(p['renderer'],CONTENT_HSV_RGB);self.assertEqual(p['completed_updates'],200)
        self.assertEqual(image.size,d.grid);self.assertIsNotNone(d.food_total);self.assertTrue(d.mapping)
        np.testing.assert_array_equal(image,render_content_hsv_rgb(d.state,d.mapping))
        # The unchanged recorded scoring image still matches this exact state.
        np.testing.assert_array_equal(np.asarray(atlas.entries[0].image()),(render_scoring_state(d.state)*255).astype(np.uint8))
        original_load = torch.load
        def load(path, *args, **kwargs):
            if isinstance(path, Path) and path.name == 'resource_0000200.pt':
                return {'completed_update':199,'capacity':torch.zeros(48,48)}
            return original_load(path, *args, **kwargs)
        with patch('torch.load',side_effect=load):
            with self.assertRaisesRegex(ValueError,'timestamp'):derived_display(atlas,atlas.entries[0],mode='content',include_data=True)

    def test_live_snapshot_signatures_resources_and_old_payload(self):
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp)/'control';directory.mkdir();run=Path(temp)/'run';run.mkdir()
            atomic_json(Path(temp)/'launch.json',{'owner_pid':os.getpid()})
            weights,biases=controllers();state=torch.from_numpy(state_fixture())
            env=NS(resource_state=lambda:{'completed_update':0,'capacity':torch.full((8,6),4.)})
            control=InteractiveControl(directory,run,{'physics_contract':'fixture'},state,
                evolver=NS(combined_weights=weights,combined_biases=biases),environment=env)
            path=directory/'live_state.pt';frame=load_live_payload(path)
            self.assertEqual(frame['_inspection'].food_total,192.)
            with self.assertRaisesRegex(ValueError,'execution identity'):load_live_payload(path,'different-execution')
            self.assertEqual(frame['_source_sha256'],hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(frame['controller_signatures'],SignatureCache().mapping(weights,biases))
            count=control.signatures.computations
            control.publish(1,'running',force=True)
            self.assertEqual(control.signatures.computations,count)
            self.assertNotIn('food_reserves',load_live_payload(path)) # Timestamp mismatch stays unavailable.
            torch.save({'state':state,'completed_updates':4,'execution_id':'older'},path)
            old=load_live_payload(path)['_inspection'];self.assertIsNone(old.reserves);self.assertEqual(old.mapping,{})
            control.evolver.combined_weights=[torch.zeros(1,1,2)];control.evolver.combined_biases=[torch.zeros(1,1,1)]
            control.publish(2,'running',force=True)
            unavailable=load_live_payload(path)
            self.assertIn('controller_mapping_unavailable',unavailable)
            self.assertEqual(unavailable['_inspection'].mapping,{})
            self.assertEqual(read_json(directory/'status.json')['status'],'running')

    def test_hover_does_not_repeat_summary_scan(self):
        data=frame_fixture().data
        with patch('numpy.unique',side_effect=AssertionError('scan on hover')):
            for i in range(1000):data.cell((i%8,i%6))

    def test_live_rendering_runs_in_worker_and_discards_stale_view_or_mode(self):
        from scripts.coralai_gui_controls import ImageCache
        frame=frame_fixture();tasks=[];mode=['hsv']
        app=NS(live_state=frame.data.state,live_data=frame.data,frame_stamp='fixture',frame_update=20,
            live_origin=frame.provenance,view_generation=1,closing=False,cache=ImageCache(),
            _live_mode=lambda:mode[0],live_legend=Mock(),live_viewer=Mock(),
            async_call=lambda work,done:tasks.append((work,done)))
        with patch('scripts.coralai_rendering.render_content_hsv_rgb',wraps=render_content_hsv_rgb) as render:
            Desktop.show_live(app);render.assert_not_called()
            app.view_generation+=1
            work,done=tasks.pop();done(work());app.live_viewer.set_frame.assert_not_called()
            Desktop.show_live(app);mode[0]='scoring'
            work,done=tasks.pop();done(work());app.live_viewer.set_frame.assert_not_called()
            Desktop.show_live(app);work,done=tasks.pop();done(work())
            displayed=app.live_viewer.set_frame.call_args.args[0]
            self.assertEqual(displayed.renderer,OCCUPANCY)
            self.assertEqual(displayed.update,20);self.assertIs(displayed.data,frame.data)


class ContentColorTests(unittest.TestCase):
    def test_id_permutation_and_duplicate_contents_keep_colors(self):
        state=state_fixture();weights,biases=controllers()
        mapping=SignatureCache().mapping(weights,biases)
        original=np.asarray(render_content_hsv_rgb(state,mapping))
        ids=state[0,13].copy();state[0,13][ids==0]=2;state[0,13][ids==2]=0
        permuted={2:mapping[0],0:mapping[2]}
        np.testing.assert_array_equal(original,render_content_hsv_rgb(state,permuted))
        # Equal contents under distinct local IDs must have one palette/group.
        mapping={0:mapping[0],2:mapping[0]}
        data=FrameData(state,mapping=mapping)
        self.assertEqual(len(data.groups),1);self.assertEqual(data.groups[0]['count'],24)
        image=render_content_hsv_rgb(state,mapping)
        self.assertEqual(image.getpixel((2,2)),image.getpixel((5,2)))
        self.assertNotEqual(render_colony_hsv_rgb(state).getpixel((2,2)),render_colony_hsv_rgb(state).getpixel((5,2)))

    def test_cache_compaction_and_actual_content_edit_are_distinct(self):
        weights,biases=controllers(8);cache=SignatureCache();before=cache.mapping(weights,biases)
        after=cache.mapping([weights[i] for i in (0,2,7)],[biases[i] for i in (0,2,7)])
        self.assertEqual(after,{0:before[0],1:before[2],2:before[7]});self.assertEqual(cache.computations,8)
        biases[2].add_(1)
        changed=cache.mapping([weights[i] for i in (0,2,7)],[biases[i] for i in (0,2,7)])
        self.assertNotEqual(after[1],changed[1]);self.assertEqual(after[0],changed[0]);self.assertEqual(cache.computations,9)
        self.assertNotEqual(content_swatch(after[1]),content_swatch(changed[1]))
        # Cache drops extinct tensors, bounding storage to the current registry.
        self.assertEqual(len(cache.entries),3)

    def test_new_hues_do_not_use_frame_normalization(self):
        state=state_fixture();weights,biases=controllers();mapping=SignatureCache().mapping(weights,biases)
        content=render_content_hsv_rgb(state,mapping).getpixel((2,2))
        rgb=render_genome_rgb(state).getpixel((2,2));rotation=render_rotation_rgb(state).getpixel((2,2))
        state[0,0,0,0]=90;state[0,1,0,0]=100;state[0,13,0,0]=500
        self.assertEqual(content,render_content_hsv_rgb(state,mapping).getpixel((2,2)))
        self.assertNotEqual(rgb,render_genome_rgb(state).getpixel((2,2)))
        self.assertNotEqual(rotation,render_rotation_rgb(state).getpixel((2,2)))
        state[0,0,2,2]=10
        self.assertNotEqual(content,render_content_hsv_rgb(state,mapping).getpixel((2,2)))

    def test_existing_signature_contract_and_scoring_renderers_unchanged(self):
        weights,biases=controllers();arch=display_architecture()
        for w,b in zip(weights,biases):
            header={'architecture':arch,'W_shape':[10,24],'b_shape':[10],'dtype':'little_endian_float32'}
            blob=json.dumps(header,sort_keys=True,allow_nan=False).encode()+b'\0'+w.numpy().astype('<f4').tobytes()+b.numpy().astype('<f4').tobytes()
            self.assertEqual(controller_signature(w,b,arch),hashlib.sha256(blob).hexdigest())
        state=state_fixture();before=[np.asarray(f(state)).copy() for f in
            (render_colony_hsv_rgb,render_genome_rgb,render_rotation_rgb,render_scoring_state)]
        # Frozen from the pre-change renderers at 1130c75, independently of v2.
        hashes = ['0e3ae5a3853573dbb5b02c632e48bfd93cca124f256c9a5247800ca85c62f5c6',
                  'b752fefd2972d4654be2c4e0eeb1f03c54b1df28ace99878fb47a841c4494b6b',
                  '69bee2abfac9ba29c9507b995f3ac0acad245cb7d64746edef1c75f4d677b4fb',
                  '5bb5b399c8a80f905d7e178f449845a4c469225879bf7183cd1c90f1cb434fc6']
        self.assertEqual([hashlib.sha256(a.tobytes()).hexdigest() for a in before],hashes)
        render_content_hsv_rgb(state,SignatureCache().mapping(weights,biases))
        for expected,f in zip(before,(render_colony_hsv_rgb,render_genome_rgb,render_rotation_rgb,render_scoring_state)):
            np.testing.assert_array_equal(expected,f(state))


class RegistryCompactionTests(unittest.TestCase):
    def test_actual_evolver_cleanup_preserves_display_contents(self):
        import taichi as ti
        from scripts.verify_controller_lookup import fixture
        from coralai import evolver as module
        ti.init(arch=ti.cpu, cpu_max_num_threads=1, debug=True)
        ev=fixture(module)
        ev.combined_weights,ev.combined_biases=controllers(8)
        for x,key in enumerate((0,2,7)):ev.substrate.mem[0,13,x,0]=key
        cache=SignatureCache();mapping=cache.mapping(ev.combined_weights,ev.combined_biases)
        before=np.asarray(render_content_hsv_rgb(ev.substrate.mem,mapping))
        old=np.asarray(render_colony_hsv_rgb(ev.substrate.mem))
        self.assertEqual(ev.remove_extinct_genomes(),5)
        compacted=cache.mapping(ev.combined_weights,ev.combined_biases)
        self.assertEqual(compacted,{0:mapping[0],1:mapping[2],2:mapping[7]})
        self.assertEqual(cache.computations,8)
        np.testing.assert_array_equal(before,render_content_hsv_rgb(ev.substrate.mem,compacted))
        self.assertFalse(np.array_equal(old,render_colony_hsv_rgb(ev.substrate.mem)))


class ExportTests(unittest.TestCase):
    def test_viewport_has_actual_frame_identity_crop_and_units(self):
        frame=frame_fixture();t=ViewTransform(frame.image.size,(200,100));t.fit();t.zoom_at(100,50,4)
        image,p=viewport_export(frame,t)
        self.assertEqual(image.size,(200,100));self.assertEqual(p['execution_id'],'viewed')
        self.assertEqual(p['completed_updates'],20);self.assertEqual(p['renderer'],CONTENT_HSV_RGB)
        self.assertEqual(p['crop_bounds_source_pixels_ltrb'],list(t.bounds()))
        self.assertEqual(p['crop_bounds_grid_ltrb'],list(t.bounds()));self.assertFalse(p['selection_overlay_exported'])

    def test_full_export_freezes_frame_before_dialog_and_worker_poll(self):
        with tempfile.TemporaryDirectory() as tmp:
            frame=frame_fixture();other=frame_fixture(40,'active-worker');tasks=[]
            def dialog(*a,**kw):
                app.live_viewer.frame=other
                app.model=NS(job=Path('/active worker'))
                return Path(tmp)/'full world.png'
            app=NS(live_viewer=NS(frame=frame),root=None,
                exports=NS(destinations=NS(choose=dialog),submit=lambda n,p,w:tasks.append(w)))
            Desktop.export_live(app);tasks[0]()
            saved=read_json(Path(tmp)/'full world.json')
            self.assertEqual(saved['execution_id'],'viewed');self.assertEqual(saved['completed_updates'],20)
            np.testing.assert_array_equal(Image.open(Path(tmp)/'full world.png'),frame.image)

    def test_viewport_export_freezes_transform_and_frame_before_dialog(self):
        with tempfile.TemporaryDirectory() as tmp:
            frame=frame_fixture();t=ViewTransform(frame.image.size,(100,80));t.fit();t.zoom_at(50,40,2)
            bounds=list(t.bounds());tasks=[]
            def dialog(*a,**kw):
                view.frame=frame_fixture(40,'other');view.transform.pan(-500,-500)
                return Path(tmp)/'viewport.png'
            view=NS(frame=frame,transform=t,app=NS(root=None,exports=NS(
                destinations=NS(choose=dialog),submit=lambda n,p,w:tasks.append(w))))
            WorldViewer.export(view);tasks[0]()
            saved=read_json(Path(tmp)/'viewport.json')
            self.assertEqual(saved['execution_id'],'viewed');self.assertEqual(saved['completed_updates'],20)
            self.assertEqual(saved['crop_bounds_source_pixels_ltrb'],bounds)


class NativeViewerTests(unittest.TestCase):
    def setUp(self):
        try:self.root=tk.Tk()
        except tk.TclError as error:self.skipTest(f'Desktop unavailable: {error}')
        from scripts.coralai_gui_fonts import Typography
        self.typography=Typography(self.root, __import__('tkinter.ttk',fromlist=['Style']).Style(self.root))
        fonts=self.typography.apply(1.)
        self.root.geometry('1100x850')
        self.app=NS(root=self.root,safe=lambda f:f(),exports=Mock())
        self.view=WorldViewer(self.root,self.app);self.view.pack(fill='both',expand=True);self.view.apply_scale(fonts)
        self.root.update();self.view.set_frame(frame_fixture(),'one');self.root.update()

    def tearDown(self):
        if hasattr(self,'root'):
            for timer in self.root.tk.splitlist(self.root.tk.call('after','info')):
                self.root.after_cancel(timer)
            self.root.destroy()

    def test_real_canvas_bindings_selection_pan_wheels_focus_and_mode_state(self):
        v=self.view;c=v.canvas;t=v.transform
        x,y=round(t.offset[0]+2.5*t.scale),round(t.offset[1]+2.5*t.scale)
        c.event_generate('<Motion>',x=x,y=y);self.root.update()
        self.assertIn('(2, 2)',v.cell_label.cget('text'))
        c.event_generate('<Button-1>',x=x,y=y);self.root.update()
        self.assertEqual(v.pinned,(2,2));self.assertTrue(c.find_withtag('selection'))
        c.event_generate('<Motion>',x=0,y=0);self.root.update();self.assertIn('Pinned',v.cell_label.cget('text'))
        old=t.scale;c.event_generate('<Button-4>',x=x,y=y);self.root.update();self.assertGreater(t.scale,old)
        old=t.scale;c.event_generate('<MouseWheel>',x=x,y=y,delta=120);self.root.update();self.assertGreater(t.scale,old)
        c.event_generate('<Button-5>',x=x,y=y);self.root.update();self.assertAlmostEqual(t.scale,old)
        before=t.offset;c.event_generate('<ButtonPress-3>',x=200,y=200)
        c.event_generate('<B3-Motion>',x=180,y=180);c.event_generate('<ButtonRelease-3>',x=180,y=180)
        self.root.update();self.assertNotEqual(t.offset,before)
        v.clear_selection();self.assertIsNone(v.pinned)
        self.root.focus_force();c.focus_force();self.root.update()
        before=t.scale;c.event_generate('<KeyPress-plus>');self.root.update();self.assertGreater(t.scale,before)
        c.event_generate('<KeyPress-minus>');self.root.update();self.assertAlmostEqual(t.scale,before)
        v.expanded.set(False);v.toggle();self.root.update();self.assertFalse(v.inspector.winfo_ismapped())
        v.expanded.set(True);v.toggle();self.root.update();self.assertTrue(v.inspector.winfo_ismapped())
        # Mode changes preserve a pinned grid cell and its world region, despite 224px scoring input.
        v.pinned=(2,2);center=t.source_at(t.viewport[0]/2,t.viewport[1]/2)
        old_scale=t.scale;old_size=t.source
        frame=frame_fixture(21);frame.renderer=OCCUPANCY;frame.image=Image.fromarray((render_scoring_state(frame.data.state)*255).astype(np.uint8))
        v.set_frame(frame,'binary');self.root.update()
        self.assertEqual(v.pinned,(2,2));self.assertIn('White',v.legend_label.cget('text'))
        self.assertAlmostEqual(t.scale,old_scale*old_size[0]/224)
        # Native text bindings retain focus and data when viewer shortcuts exist.
        entry=tk.Entry(self.root);entry.pack();self.root.update();self.root.focus_force();entry.focus_force();self.root.update()
        entry.event_generate('<KeyPress>',keysym='plus');self.root.update();self.assertEqual(entry.get(),'+')
        scale=t.scale;entry.event_generate('<MouseWheel>',delta=120);self.root.update();self.assertEqual(t.scale,scale)
        v.actual();self.assertEqual(t.scale,1.);v.fit();self.assertTrue(t.fitting)
        self.root.tk.call('tk','scaling',2.0);self.root.geometry('1250x900');self.root.update()
        self.assertEqual(t.cell_at(*[t.viewport[i]/2 for i in (0,1)],frame.data.grid),(4,3))
        # Repeated same-frame calls never upload another image or scan a histogram.
        with patch('scripts.coralai_world_view_ui.ImageTk.PhotoImage') as upload, patch('numpy.unique',side_effect=AssertionError('scan')):
            for _ in range(100):v.set_frame(frame,'binary');v.motion(NS(x=300,y=300))
            upload.assert_not_called()
        imageonly=WorldFrame(Image.new('RGB',(200,100)),{'backend':'jax'},'jax_recorded_rgb')
        v.set_frame(imageonly,'jax');self.root.update()
        self.assertIsNone(v.pinned);self.assertIn('unavailable',v.summary.cget('text'));self.assertIn('JAX',v.legend_label.cget('text'))
        v.clear();self.assertEqual(v.summary.cget('text'),'No frame')


if __name__=='__main__':unittest.main()
