"""Geometry fixtures and native Tk controls only; no simulation or inference."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import hashlib
import tempfile
import time
import tkinter as tk
import unittest
from unittest.mock import patch
import zipfile
import json

import numpy as np
from scripts.coralai_food_designs import generated_mask, pending_design, experiment_imports, from_config
from scripts.coralai_shape_limits import ShapeRequest, analyze, family
from external.coralai.experiments.coral_dev.food_design import Design, compile_design, load_design


class ShapeLimitTests(unittest.TestCase):
    def test_exact_screenshot_spacing_topology_and_fit(self):
        request=ShapeRequest('spiral',48,2000,14.,4.,1.5)
        report=analyze(request);details=report['details']
        self.assertFalse(report['checked'].valid)
        self.assertEqual(report['upper'],480)
        self.assertEqual(details['necessary_area_bounds'],{'grid interior':2116,'spiral spacing':480,'grid edge':1406})
        self.assertAlmostEqual(details['pitch'],20/3)
        self.assertAlmostEqual(details['strict_thickness_limit'],16/3)
        self.assertAlmostEqual(details['requested_implied_thickness'],30.46309242345564)
        self.assertEqual(report['fit'],465)
        self.assertTrue(details['maximum_is_proven'])
        profile=family(*request.family())
        for count in range(466,481):
            self.assertIn('background components',profile.check(count).error)
        fitted=replace(request,area=report['fit'])
        self.assertTrue(analyze(fitted)['checked'].valid)
        np.testing.assert_array_equal(analyze(fitted)['checked'].mask,
            generated_mask('spiral',(48,48),465,14.,4.,1.5))
        self.assertEqual(replace(fitted,area=2000),request)
        outside=analyze(replace(request,area=20000))
        self.assertIsNone(outside['details']['requested_implied_thickness'])
        self.assertEqual(outside['fit'],465)

    def test_gaps_use_only_individually_checked_slider_positions(self):
        request=ShapeRequest('spiral',48,200)
        report=analyze(request)
        self.assertIn(1,report['choices'])
        self.assertNotIn(2,report['choices'])
        self.assertFalse(family(*request.family()).check(2).valid)
        for count in report['choices']:
            self.assertIs(type(count),int)
            self.assertTrue(family(*request.family()).check(count).valid)
        self.assertEqual(tuple(sorted(set(report['choices']))),report['choices'])

    def test_default_masks_keep_pre_change_fingerprints(self):
        cases=[('ring',180,'589b916fc56de0aa113f2f8a94f68397fd496a047392a357567bc5d848dd8483'),
               ('two_patches',180,'8f50cce5fa71c95c02e3e4015ff62be06adbd703583e65f1c06be280ae1824d3'),
               ('spiral',180,'609081e1dc506cca04faa696c0b7c34e839919dafc296f6711f97b8715321c9d'),
               ('spiral',200,'11f68665dbf106a084859a621ee118a9709570f0706cf95149cef360fe28b80e')]
        for kind,count,expected in cases:
            with self.subTest(kind=kind,count=count):
                native=generated_mask(kind,(48,48),count,14.,4.,1.5)
                self.assertEqual(hashlib.sha256(native.tobytes()).hexdigest(),expected)
                np.testing.assert_array_equal(analyze(ShapeRequest(kind,48,count))['checked'].mask,native)

    def test_limits_update_for_grid_radii_turns_and_area(self):
        base=ShapeRequest('spiral',48,200)
        first=analyze(base)
        grid=analyze(replace(base,size=64));small=analyze(replace(base,size=32))
        self.assertGreater(grid['guides']['radius'][1],first['guides']['radius'][1])
        self.assertLess(small['upper'],first['upper'])
        for changed in (replace(base,radius=12.),replace(base,inner=6.),replace(base,turns=2.)):
            report=analyze(changed)
            self.assertNotEqual(report['details']['pitch'],first['details']['pitch'])
            self.assertNotEqual(report['upper'],first['upper'])
        self.assertNotEqual(analyze(replace(base,area=300))['guides'],first['guides'])

    def test_cached_distances_and_bounded_area_probes(self):
        experiment_imports();import resource_geometry as native
        family.cache_clear()
        with patch.object(native,'_spiral_field',wraps=native._spiral_field) as field,patch.object(
                native,'rearrange_ribbon',wraps=native.rearrange_ribbon) as raster:
            analyze(ShapeRequest('spiral',48,180))
            probes=raster.call_count
            self.assertLessEqual(probes,40)
            analyze(ShapeRequest('spiral',48,201))
            self.assertEqual(field.call_count,1)
            self.assertLessEqual(raster.call_count,probes+1)
            analyze(ShapeRequest('spiral',48,201,radius=13.))
            self.assertEqual(field.call_count,2)

    def test_cancelled_work_and_mismatched_preparation(self):
        with patch('scripts.coralai_shape_limits.family') as prepare:
            self.assertIsNone(analyze(ShapeRequest('spiral',48,200),lambda:True))
            prepare.assert_not_called()
        import torch
        profile=family('spiral',48,14.,4.,1.5)
        reference=torch.zeros(32,32);reference[2,3]=1
        spec=deepcopy(profile.spec);spec['center']=[16.,16.]
        with self.assertRaisesRegex(ValueError,'does not match'):
            profile.native.rearrange_ribbon(reference,torch.zeros_like(reference),spec,prepared_spiral=profile.field)

    def test_optional_applied_metadata_cannot_replace_actual_mask_identity(self):
        from scripts.coralai_shape_controls import ShapeControls
        design=Design('Fixture',np.zeros((48,48),np.float32));design.capacity[2:4,7:9]=5
        controls=ShapeControls.__new__(ShapeControls)
        controls.editor=SimpleNamespace(model=SimpleNamespace(design=design))
        for record in ('unstructured',{'version':1,'parameters':{'kind':[]}},
                       {'version':1,'parameters':dict(kind='spiral',grid=[48,48],area=200),
                        'mask_sha256':compile_design(design)['mask_sha256']}):
            design.provenance['applied_food_shape']=record
            self.assertEqual(controls.applied_record(),{})
            self.assertEqual(compile_design(design)['covered_cells'],4)


class NativeShapeTests(unittest.TestCase):
    def setUp(self):
        from scripts.coralai_desktop import Desktop
        try:self.root=tk.Tk()
        except tk.TclError as error:self.skipTest(f'Display unavailable: {error}')
        self.temporary=tempfile.TemporaryDirectory();self.folder=Path(self.temporary.name)
        self.app=Desktop(self.root,SimpleNamespace(config=None,window_size=(1440,900),ui_scale=1.,dpi_scale=None,
            tab='food',preferences=self.folder/'preferences.json'))
        self.editor=self.app.food_editor;self.controls=self.editor.shape_controls
        self.root.update();self.editor.tool.set('Spiral');self.editor.show_tool()
        self.editor.area.variable.set('200')
        self.wait(lambda:self.controls.report is not None and not self.controls.busy)

    def tearDown(self):
        if not hasattr(self,'app'):return
        self.app.model.close();self.app.jobs.close();self.app.pool.shutdown(wait=True)
        for callback in self.root.tk.call('after','info'):self.root.after_cancel(callback)
        self.root.destroy();self.temporary.cleanup()

    def wait(self,predicate):
        deadline=time.monotonic()+15
        while time.monotonic()<deadline:
            self.root.update()
            if predicate():return
            time.sleep(.005)
        self.fail(self.editor.geometry_message.get()+' | '+self.app.message.get())

    def test_screenshot_rejection_fit_and_applied_export(self):
        editor=self.editor;controls=self.controls
        self.assertEqual(str(editor.generate_button.cget('state')),'normal')
        editor.generate('spiral');self.root.update()
        before=deepcopy(editor.model.design)
        self.assertEqual(compile_design(before)['covered_cells'],200)
        self.assertIn('200 cells',controls.applied_text.get())
        editor.area.variable.set('2000')
        self.assertEqual(str(editor.generate_button.cget('state')),'disabled')
        self.assertNotIn('Applied spiral',self.app.message.get())
        self.wait(lambda:controls.report is not None)
        self.assertFalse(controls.report['checked'].valid)
        self.assertIn('480',editor.geometry_message.get())
        self.assertIn('200 applied cells',editor.geometry_message.get())
        self.assertIn('30.463',controls.details.get('1.0','end'))
        editor.generate('spiral')
        np.testing.assert_array_equal(editor.model.design.capacity,before.capacity)
        self.assertEqual(editor.model.design.provenance,before.provenance)
        with patch('scripts.coralai_workbench.RAW',self.folder/'raw'):
            reference=editor.run_reference()
        saved=load_design(reference)
        self.assertEqual(compile_design(saved)['covered_cells'],200)
        self.assertEqual(saved.provenance['applied_food_shape']['parameters']['area'],200)
        config=pending_design(self.app.model.pending,reference)
        self.assertEqual(from_config(config).provenance['applied_food_shape']['parameters']['area'],200)
        from scripts.coralai_environment_bundle import export_bundle,snapshot_environment
        frozen=snapshot_environment(config,self.folder/'job inputs')
        self.assertEqual(load_design(frozen['env_options']['food_design']).provenance['applied_food_shape']['parameters']['area'],200)
        destination=export_bundle(reference,config,self.folder/'export')
        with zipfile.ZipFile(destination/'environment.coralai-env.zip') as archive:
            spec=json.loads(archive.read('environment.json'))
            self.assertEqual(spec['provenance']['applied_food_shape']['parameters']['area'],200)
        others=(editor.radius.variable.get(),editor.inner.variable.get(),editor.turns.variable.get())
        controls.fit()
        self.assertEqual(editor.area.variable.get(),'465')
        self.assertEqual((editor.radius.variable.get(),editor.inner.variable.get(),editor.turns.variable.get()),others)
        self.assertEqual(compile_design(editor.model.design)['covered_cells'],200)
        self.wait(lambda:controls.report is not None)
        self.assertEqual(str(editor.generate_button.cget('state')),'normal')
        editor.generate('spiral')
        self.assertEqual(compile_design(editor.model.design)['covered_cells'],465)
        self.assertEqual(editor.area.model.committed,465)
        self.assertIn('match',editor.geometry_message.get())
        self.assertIn('Applied spiral: 465',self.app.message.get())
        details=json.loads(controls.details.get('1.0','end'))
        self.assertEqual(details['applied_preview']['covered_cells'],465)
        with patch('scripts.coralai_workbench.RAW',self.folder/'raw'):
            saved=editor.run_reference()
        editor.open(saved['spec_file'],guarded=True)
        self.assertEqual(editor.area.variable.get(),'465')
        self.assertEqual(controls.applied_record()['parameters']['area'],465)
        self.assertIn('spiral',controls.applied_text.get())

    def test_native_entry_buffers_and_slider_synchronization(self):
        entry=self.editor.radius.entry
        self.editor.radius._reveal(None);self.root.update()
        self.root.focus_force();self.root.update()
        entry.focus_force();self.root.update()
        self.wait(lambda:self.root.focus_get() is entry)
        entry.delete(0,'end')
        self.root.update();self.assertEqual(self.editor.radius.variable.get(),'')
        self.wait(lambda:'whole' in self.editor.geometry_message.get() or 'positive' in self.editor.geometry_message.get())
        self.assertEqual(self.editor.radius.variable.get(),'')
        for symbol in ('1','4','period'):
            entry.event_generate('<KeyPress>',keysym=symbol);entry.event_generate('<KeyRelease>',keysym=symbol)
        self.root.update();entry.icursor(1);entry.selection_range(0,1)
        self.wait(lambda:self.controls.report is not None)
        self.assertEqual(self.editor.radius.variable.get(),'14.')
        self.assertIs(self.root.focus_get(),entry)
        self.assertEqual(entry.index('insert'),1)
        self.assertTrue(entry.selection_present())
        self.assertEqual(entry.cget('textvariable'),str(self.editor.radius.variable))
        slider=self.controls.sliders['radius']
        self.assertAlmostEqual(slider.variable.get(),14.)
        low,high=slider.bounds;value=round((low+high)/2,3)
        slider.scale.set(value);self.root.update()
        self.assertAlmostEqual(float(self.editor.radius.variable.get()),value)
        self.assertAlmostEqual(self.editor.radius.model.committed,value)
        self.wait(lambda:self.controls.report is not None)
        area=self.controls.sliders['area'];counts=area.positions
        area.scale.set(len(counts)-1);self.root.update()
        self.assertEqual(self.editor.area.variable.get(),str(counts[-1]))
        self.assertIs(type(self.editor.area.model.committed),int)
        self.editor.radius.entry.delete(0,'end');self.editor.radius.entry.insert(0,'unfinished')
        self.editor.radius.entry.event_generate('<Escape>');self.root.update()
        self.assertAlmostEqual(float(self.editor.radius.variable.get()),value)

    def test_debounce_stale_results_grid_and_responsiveness(self):
        controls=self.controls;editor=self.editor;queued=[]
        with patch.object(self.app,'async_call',side_effect=lambda work,done:queued.append((work,done))):
            editor.radius.variable.set('13.')
            self.wait(lambda:len(queued)==1)
            old_request=controls.request()
            editor.radius.variable.set('12.');editor.turns.variable.set('2.')
            self.assertEqual(controls.sliders['area'].positions,())
            tick=[];self.root.after(10,lambda:tick.append(True))
            self.wait(lambda:bool(tick))
            self.assertTrue(controls.busy)
            self.wait(lambda:controls.waiting)
            queued[0][1]((analyze(old_request),None))
            self.assertIsNone(controls.report)
            self.wait(lambda:len(queued)==2)
            queued[1][1](queued[1][0]())
            self.assertEqual(controls.report['request'].radius,12.)
            self.assertEqual(controls.report['request'].turns,2.)
            self.assertEqual(len(queued),2)
        previous=controls.report['guides']['radius'][1]
        editor.width.variable.set('64')
        self.wait(lambda:controls.report is not None and controls.report['request'].size==64)
        self.assertGreater(controls.report['guides']['radius'][1],previous)
        self.assertEqual(str(editor.generate_button.cget('state')),'disabled')
        self.assertIn('New blank grid',editor.geometry_message.get())
        self.assertEqual(editor.model.design.capacity.shape,(48,48))
