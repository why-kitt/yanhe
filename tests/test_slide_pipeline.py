import unittest
import base64
import json
import io
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from slide_pipeline import (detect_stream, profile_config, extraction_signature,
                            extraction_is_current, record_pptx_export, native_chunk_stream)
from screen_content import (AnalysisFrame, classify, page_marker, markers_equal,
                            context_equal, presentation_controls)
from slide_progress import SlideProgress


def slide(title='Mechanics', number='1', equation='v = a * t + v0'):
    a = np.full((180, 320), 255, np.uint8)
    cv2.putText(a, title, (16, 23), cv2.FONT_HERSHEY_SIMPLEX, .6, 20, 1)
    cv2.putText(a, equation, (22, 65), cv2.FONT_HERSHEY_SIMPLEX, .45, 15, 1)
    cv2.rectangle(a, (25, 90), (130, 140), 35, 1)
    cv2.line(a, (25, 140), (130, 90), 35, 1)
    cv2.putText(a, number, (298, 171), cv2.FONT_HERSHEY_SIMPLEX, .4, 30, 1)
    return a


def note(a, end, y=110):
    a = a.copy()
    cv2.line(a, (175, y), (end, y), 55, 1)
    return a


def detect(states, profile='balanced'):
    cfg = profile_config(profile)
    stats = {}
    samples = max(4, int(np.ceil(cfg.stable_seconds * cfg.fps)) + 1)
    def frames():
        for i, a in enumerate(states):
            for j in range(samples):
                yield (i * samples + j) / cfg.fps, a
    return detect_stream(frames(), cfg, stats), stats


class SlideIdentityTests(unittest.TestCase):
    def test_short_handwriting_strokes_keep_completed_page(self):
        base = slide()
        states = [base] + [note(base, end) for end in (190, 210, 240, 270)]
        for profile in ('fast', 'balanced', 'thorough'):
            with self.subTest(profile=profile):
                pages, _ = detect(states, profile)
                self.assertEqual(len(pages), 1)
                self.assertGreater(pages[0]['timestamp'], 0)
                self.assertEqual(pages[0]['first_seen'], 0)
                observed=cv2.imdecode(np.frombuffer(base64.b64decode(pages[0]['analysis_thumb']),np.uint8),0)
                np.testing.assert_array_equal(observed,states[-1])

    def test_corrected_annotation_retains_original_page_anchor(self):
        base = slide()
        first = note(base, 250)
        corrected = note(base, 260, y=115)
        pages, _ = detect([base, first, corrected])
        self.assertEqual(len(pages), 1)
        self.assertGreaterEqual(pages[0]['timestamp'], 4)

    def test_large_animated_reveal_is_one_slide(self):
        base = slide()
        revealed = base.copy()
        cv2.rectangle(revealed, (155, 45), (292, 145), 70, -1)
        pages, _ = detect([base, revealed])
        self.assertEqual(len(pages), 1)
        self.assertGreaterEqual(pages[0]['timestamp'], 2)

    def test_revisit_partial_build_does_not_replace_completed_notes(self):
        base = slide()
        full = note(base, 270)
        other = slide('Optics', '2', 'n = c / v')
        pages, _ = detect([base, full, other, base, other, full])
        self.assertEqual(len(pages), 2)
        self.assertEqual([p['first_seen'] for p in pages], [0, 4])
        self.assertLess(pages[0]['timestamp'], pages[1]['timestamp'])

    def test_annotation_added_on_revisit_updates_original_page(self):
        base = slide()
        other = slide('Optics', '2', 'n = c / v')
        pages, _ = detect([base, other, note(base, 230), other, note(base, 275)])
        self.assertEqual(len(pages), 2)
        self.assertEqual(pages[0]['first_seen'], 0)
        self.assertGreater(pages[0]['timestamp'], pages[1]['timestamp'])

    def test_capture_jitter_and_small_compression_noise_are_duplicates(self):
        base = slide()
        moved = cv2.warpAffine(base, np.float32([[1, 0, 1], [0, 1, 0]]),
                               (320, 180), borderMode=cv2.BORDER_REPLICATE)
        rng = np.random.default_rng(11)
        noisy = np.clip(moved.astype(np.int16) + rng.integers(-4, 5, moved.shape), 0, 255).astype(np.uint8)
        pages, _ = detect([base, slide('Optics', '2'), noisy, base])
        self.assertEqual(len(pages), 2)

    def test_isolated_pointer_tip_does_not_split_a_revisited_annotation(self):
        base=slide()
        cursor=base.copy()
        cursor[80:83,240]=55
        complete=note(base,270,y=125)
        pages,_=detect([cursor,slide('Optics','2'),complete])
        self.assertEqual(len(pages),2)
        self.assertEqual(pages[0]['first_seen'],0)
        self.assertGreater(pages[0]['timestamp'],pages[1]['timestamp'])

    def test_light_notes_on_dark_background_merge_across_revisits(self):
        base=255-slide(number='')
        complete=255-note(255-base,275)
        pages,_=detect([base,slide('Optics','2'),complete,base])
        self.assertEqual(len(pages),2)
        observed=cv2.imdecode(np.frombuffer(base64.b64decode(pages[0]['analysis_thumb']),np.uint8),0)
        np.testing.assert_array_equal(observed,complete)

    def test_dark_background_does_not_hide_a_changed_equation(self):
        pages,_=detect([255-slide(number='',equation='x + 1 = 3'),
                        255-slide(number='',equation='x + 2 = 4')])
        self.assertEqual(len(pages),2)

    def test_small_vertical_resizing_preserves_slide_identity(self):
        base=slide()
        high=cv2.resize(base,(1920,1080),interpolation=cv2.INTER_CUBIC)
        resized=cv2.warpAffine(high,np.float32([[1,0,0],[0,1.008,-1]]),
                               (1920,1080),borderMode=cv2.BORDER_REPLICATE)
        footer=np.full((48,320),255,np.uint8)
        cv2.putText(footer,'57',(245,36),cv2.FONT_HERSHEY_SIMPLEX,.65,80,1,cv2.LINE_AA)
        states=[AnalysisFrame(cv2.resize(a,(320,180),interpolation=cv2.INTER_AREA),footer)
                for a in (high,resized)]
        pages,_=detect(states)
        self.assertEqual(len(pages),1)

    def test_resizing_cannot_hide_replacement_body_text(self):
        footer=np.full((48,320),255,np.uint8)
        cv2.putText(footer,'57',(245,36),cv2.FONT_HERSHEY_SIMPLEX,.65,80,1,cv2.LINE_AA)
        states=[]
        for i,equation in enumerate(('INERTIAL REFERENCE','ROTATING REFERENCE')):
            high=cv2.resize(slide(equation=equation),(1920,1080),interpolation=cv2.INTER_CUBIC)
            if i:
                high=cv2.warpAffine(high,np.float32([[1,0,0],[0,1.008,-1]]),
                                    (1920,1080),borderMode=cv2.BORDER_REPLICATE)
            states.append(AnalysisFrame(cv2.resize(high,(320,180),interpolation=cv2.INTER_AREA),footer))
        pages,_=detect(states)
        self.assertEqual(len(pages),2)

    def test_presentation_toolbar_on_dark_figure_is_not_an_extra_page(self):
        base=255-slide(number='')
        base[:,:16]=255
        base[:,304:]=255
        overlay=base.copy()
        for y in range(48,129,10):
            cv2.circle(overlay,(312,y),3,205,1)
        self.assertGreater(int(presentation_controls(overlay).sum()),0)
        pages,_=detect([base,overlay,base,overlay])
        self.assertEqual(len(pages),1)

    def test_selected_pen_button_and_toolbar_side_do_not_split_a_page(self):
        base=slide()
        states=[]
        for x in (5,312):
            a=base.copy()
            for y in range(48,129,10):
                cv2.circle(a,(x,y),3,205,1)
            cv2.line(a,(x-1,71),(x+1,68),30,1)
            states.append(a)
        pages,_=detect([base,*states,base])
        self.assertEqual(len(pages),1)

    def test_numbered_reveal_can_also_move_an_existing_diagram_line(self):
        base=slide()
        full=base.copy()
        cv2.line(full,(25,140),(130,90),255,1)
        cv2.line(full,(25,140),(125,95),35,1)
        cv2.rectangle(full,(180,45),(280,140),40,1)
        cv2.line(full,(180,140),(280,45),40,1)
        cv2.line(full,(180,45),(280,140),40,1)
        pages,_=detect([base,full,base,full])
        self.assertEqual(len(pages),1)
        observed=cv2.imdecode(np.frombuffer(base64.b64decode(pages[0]['analysis_thumb']),np.uint8),0)
        np.testing.assert_array_equal(observed,full)

    def test_repeated_edge_labels_are_not_presentation_controls(self):
        base=slide()
        for y in range(50,131,20):
            cv2.putText(base,'x',(2,y),cv2.FONT_HERSHEY_SIMPLEX,.45,20,1)
        self.assertFalse(presentation_controls(base)[:,:12].any())
        changed=slide(number='2')
        for y in range(50,131,20):
            cv2.putText(changed,'x',(2,y),cv2.FONT_HERSHEY_SIMPLEX,.45,20,1)
        pages,_=detect([base,changed])
        self.assertEqual(len(pages),2)

    def test_different_page_numbers_survive(self):
        pages, _ = detect([slide(number='1'), slide(number='2')])
        self.assertEqual(len(pages), 2)

    def test_changed_equation_with_same_heading_survives(self):
        pages, _ = detect([slide(equation='x + 1 = 3'), slide(equation='x + 2 = 4')])
        self.assertEqual(len(pages), 2)

    def test_replaced_body_with_same_heading_survives(self):
        pages, _ = detect([slide(equation='INERTIAL REFERENCE'), slide(equation='ROTATING REFERENCE')])
        self.assertEqual(len(pages), 2)

    def test_first_occurrence_order_survives_later_completion(self):
        base = slide()
        other = slide('Optics', '2')
        pages, _ = detect([base, other, note(base, 270)])
        self.assertEqual(len(pages), 2)
        self.assertEqual(pages[0]['first_seen'], 0)
        self.assertGreater(pages[0]['timestamp'], pages[1]['timestamp'])

    def test_unrelated_sparse_pages_do_not_merge_by_heading(self):
        a = np.full((180, 320), 255, np.uint8)
        cv2.putText(a, 'Chapter 1', (16, 23), cv2.FONT_HERSHEY_SIMPLEX, .6, 20, 1)
        b = a.copy()
        cv2.putText(b, 'A new topic', (30, 90), cv2.FONT_HERSHEY_SIMPLEX, .5, 20, 1)
        pages, _ = detect([a, b])
        self.assertEqual(len(pages), 2)

    def test_numbered_blank_animation_state_is_replaced_by_content(self):
        full = slide()
        blank = full.copy()
        blank[35:155] = 255
        pages, _ = detect([blank, full, blank, full])
        self.assertEqual(len(pages), 1)
        self.assertGreaterEqual(pages[0]['timestamp'], 2)

    def test_faint_compression_edges_do_not_split_handwriting(self):
        base = slide()
        base[80, 175:190] = 182
        written = note(base, 270)
        written[80, 175:190] = 189
        pages, _ = detect([base, written])
        self.assertEqual(len(pages), 1)

    def test_repeated_local_animation_keeps_one_observed_representative(self):
        base = slide()
        states = []
        for i in range(10):
            a = base.copy()
            cv2.circle(a, (190 + (i % 3) * 24, 112), 10, 40, 2)
            states.append(a)
        pages, _ = detect(states)
        self.assertEqual(len(pages), 1)

    def test_similar_footer_digits_are_not_conflated(self):
        pages, _ = detect([slide(number='85'), slide(number='86'), slide(number='85')])
        self.assertEqual(len(pages), 2)

    def test_all_footer_digits_preserve_distinct_pages(self):
        pages, _ = detect([slide(number=str(i)) for i in range(10)])
        self.assertEqual(len(pages), 10)

    def test_two_state_numbered_diagram_animation_is_one_page(self):
        a,b=slide(),slide()
        cv2.circle(a,(190,110),12,30,2)
        cv2.circle(b,(230,110),12,30,2)
        pages, _ = detect([a,b])
        self.assertEqual(len(pages),1)

    def test_writing_and_revisit_without_page_number(self):
        base=slide(number='')
        other=slide('Optics',number='',equation='n = c / v')
        full=note(base,275)
        pages,_=detect([base,note(base,200),other,full,base,other])
        self.assertEqual(len(pages),2)
        observed=cv2.imdecode(np.frombuffer(base64.b64decode(pages[0]['analysis_thumb']),np.uint8),0)
        np.testing.assert_array_equal(observed,full)

    def test_millisecond_video_tail_does_not_create_empty_decode_job(self):
        frame=slide()
        def decode(path,cfg,start,end,video_info):
            if end-start<1/cfg.fps:
                raise RuntimeError('Decoder produced no thumbnails')
            yield start,frame
            yield end-.1,frame
        cfg=replace(profile_config(),native_workers=1)
        with patch('slide_pipeline.probe',return_value={'duration':40.01}), \
             patch('slide_pipeline.thumbnails',side_effect=decode):
            frames=list(native_chunk_stream('lecture.mp4',cfg))
        self.assertEqual(len(frames),4)
        self.assertAlmostEqual(frames[-1][0],39.91)


class SlideRecallTests(unittest.TestCase):
    def test_selected_frame_uses_an_observed_timestamp(self):
        a,b=slide(),slide('Optics','2')
        samples=[(j/2,a if j<4 else b) for j in range(8)]
        pages=detect_stream(iter(samples),profile_config())
        observed=dict(samples)
        for page in pages:
            self.assertIn(page['timestamp'],observed)
            actual=cv2.imdecode(np.frombuffer(base64.b64decode(page['analysis_thumb']),np.uint8),0)
            np.testing.assert_array_equal(actual,observed[page['timestamp']])

    def test_different_high_resolution_numbers_survive_identical_small_canvases(self):
        def frame(number):
            footer=np.full((48,320),255,np.uint8)
            cv2.putText(footer,number,(245,36),cv2.FONT_HERSHEY_SIMPLEX,.65,80,1,cv2.LINE_AA)
            return AnalysisFrame(slide(number=''),footer)
        a,b=frame('85'),frame('86')
        self.assertFalse(markers_equal(page_marker(a,profile_config()),page_marker(b,profile_config())))
        pages,_=detect([a,b,a,b])
        self.assertEqual(len(pages),2)

    def test_corrected_coloured_notes_merge_without_a_blank_anchor(self):
        a,b=slide(),slide()
        mask_a=np.zeros(a.shape,bool);mask_b=mask_a.copy()
        cv2.putText(a,'Written note',(160,110),cv2.FONT_HERSHEY_SIMPLEX,.35,75,1)
        cv2.putText(b,'Revised note',(160,125),cv2.FONT_HERSHEY_SIMPLEX,.35,75,1)
        mask_a[95:115,155:260]=True;mask_b[115:130,155:260]=True
        pages,_=detect([AnalysisFrame(a,annotations=mask_a),AnalysisFrame(b,annotations=mask_b)])
        self.assertEqual(len(pages),1)

    def test_sharp_number_match_is_not_overridden_by_small_canvas_noise(self):
        footer=np.full((48,320),255,np.uint8)
        cv2.putText(footer,'169',(235,36),cv2.FONT_HERSHEY_SIMPLEX,.65,80,1,cv2.LINE_AA)
        a,b=slide(number='169'),slide(number='168')
        self.assertTrue(context_equal(AnalysisFrame(a,footer),AnalysisFrame(b,footer),profile_config()))

    def test_faint_footer_fringe_does_not_change_the_observed_number(self):
        footer=np.full((48,320),255,np.uint8)
        cv2.putText(footer,'71',(245,36),cv2.FONT_HERSHEY_SIMPLEX,.65,80,1,cv2.LINE_AA)
        fringe=footer.copy()
        cv2.rectangle(fringe,(240,25),(245,36),215,1)
        a,b=[AnalysisFrame(slide(number=''),value) for value in (footer,fringe)]
        self.assertTrue(markers_equal(page_marker(a,profile_config()),page_marker(b,profile_config())))
        pages,_=detect([a,b,a])
        self.assertEqual(len(pages),1)

    def test_partially_occluded_footer_can_use_its_observed_remaining_strokes(self):
        footer=np.full((48,320),255,np.uint8)
        cv2.putText(footer,'125',(230,36),cv2.FONT_HERSHEY_SIMPLEX,.65,80,1,cv2.LINE_AA)
        covered=footer.copy()
        covered[:29,:]=255
        a,b=[AnalysisFrame(slide(number=''),value) for value in (footer,covered)]
        self.assertTrue(markers_equal(page_marker(a,profile_config()),page_marker(b,profile_config())))

    def test_matching_suffix_does_not_merge_different_length_page_numbers(self):
        states=[]
        for number in ('1','11','111','71','125','126','85','86'):
            footer=np.full((48,320),255,np.uint8)
            width=cv2.getTextSize(number,cv2.FONT_HERSHEY_SIMPLEX,.65,1)[0][0]
            cv2.putText(footer,number,(290-width,36),cv2.FONT_HERSHEY_SIMPLEX,.65,80,1,cv2.LINE_AA)
            states.append(AnalysisFrame(slide(number=''),footer))
        pages,_=detect(states)
        self.assertEqual(len(pages),len(states))

    def test_numbered_line_animation_keeps_one_representative(self):
        footer=np.full((48,320),255,np.uint8)
        cv2.putText(footer,'169',(235,36),cv2.FONT_HERSHEY_SIMPLEX,.65,80,1,cv2.LINE_AA)
        states=[]
        for i in list(range(9))+list(range(8,-1,-1)):
            a=slide(number='169')
            cv2.line(a,(185,65),(210+i*7,145),50,1)
            states.append(AnalysisFrame(a,footer))
        pages,_=detect(states)
        self.assertEqual(len(pages),1)

    def test_blank_transition_does_not_enter_course_pdf(self):
        self.assertEqual(classify(np.full((180,320),255,np.uint8),profile_config())[1],'blank_transition')
        border=np.full((180,320),255,np.uint8)
        cv2.putText(border,'1',(304,174),cv2.FONT_HERSHEY_SIMPLEX,.4,80,1)
        for y in range(40,130,9):
            cv2.line(border,(3,y),(7,y+3),100,1)
        self.assertEqual(classify(border,profile_config())[1],'blank_transition')
        self.assertEqual(classify(slide(),profile_config())[0],'slide')
        noise=np.full((180,320),255,np.uint8)
        noise[80,120]=225
        self.assertEqual(classify(noise,profile_config())[1],'blank_transition')

    def test_motion_representative_is_clear_after_a_faint_transition(self):
        base=slide()
        faint=cv2.addWeighted(base,.2,np.full_like(base,255),.8,0)
        frames=[(0,faint)]
        for i in range(1,15):
            a=base.copy()
            cv2.rectangle(a,(165+i*5,85),(210+i*5,145),50,-1)
            frames.append((i*.5,a))
        pages=detect_stream(iter(frames),profile_config())
        self.assertTrue(pages)
        for page in pages:
            observed=cv2.imdecode(np.frombuffer(base64.b64decode(page['analysis_thumb']),np.uint8),0)
            self.assertLess(observed[:30].min(),30)
            np.testing.assert_array_equal(observed,dict(frames)[page['timestamp']])

    def test_dark_teaching_diagram_is_a_slide(self):
        a=np.full((180,320),25,np.uint8)
        for row in range(30,165,18):
            cv2.putText(a,'Dynamics and suspension',(12,row),cv2.FONT_HERSHEY_SIMPLEX,.4,235,1)
        self.assertEqual(classify(a,profile_config())[0],'slide')

    def test_photo_reaching_the_bottom_is_not_a_taskbar(self):
        a=slide()
        rng=np.random.default_rng(42)
        a[75:]=rng.integers(10,160,(105,320),dtype=np.uint8)
        self.assertEqual(classify(a,profile_config())[0],'slide')

    def test_flat_taskbar_with_icons_is_other_screen(self):
        a=np.full((180,320),115,np.uint8)
        cv2.putText(a,'Desktop window',(20,80),cv2.FONT_HERSHEY_SIMPLEX,.6,230,1)
        a[172:]=246
        a[174:177,5:8]=40
        a[174:177,305:311]=40
        self.assertEqual(classify(a,profile_config())[1],'taskbar_or_window_overlay')

    def test_diagram_bottom_border_is_not_a_taskbar(self):
        for bottom in (170,175):
            a=slide(number='103')
            cv2.rectangle(a,(20,30),(300,bottom),30,1)
            self.assertEqual(classify(a,profile_config())[0],'slide')

    def test_many_same_heading_text_pages_are_not_an_animation_loop(self):
        words=('RED APPLE','GREEN BOTTLE','BLUE SCREEN','YELLOW CAUTION','WHITE CLOUD',
               'PURPLE FLOWER','ORANGE CHAIR','SILVER MIRROR','GOLD MEDAL','BLACK COFFEE')
        pages,_=detect([slide(equation=word) for word in words])
        self.assertEqual(len(pages),len(words))

    def test_phase_changes_and_completion_survive_progress_throttling(self):
        calls=[]
        progress=SlideProgress(lambda c,t,m:calls.append((c,t,m)),interval=60)
        with redirect_stdout(io.StringIO()):
            progress.update('扫描去重',0,10,span=(0,80))
            progress.update('扫描去重',5,10,span=(0,80))
            progress.update('扫描去重',10,10,span=(0,80),force=True)
            progress.update('保存图片',0,2,span=(80,100))
            progress.update('保存图片',2,2,span=(80,100),force=True)
        self.assertEqual(len(calls),4)
        self.assertEqual([x[0] for x in calls],[0,80,80,100])
        self.assertIn('保存图片',calls[-1][2])


class ExtractionCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.video=self.root/'lecture.mp4'
        self.video.write_bytes(b'source video')
        self.image=self.root/'lecture_slide_001.jpg'
        self.image.write_bytes(b'exported image')
        self.deck=self.root/'lecture.pptx'
        self.deck.write_bytes(b'exported deck')
        self.metadata=self.root/'extraction.json'
        self.write_metadata()

    def write_metadata(self):
        self.metadata.write_text(json.dumps(dict(
            signature=extraction_signature(self.video),output_files=[self.image.name])),encoding='utf-8')

    def current(self,**kwargs):
        return extraction_is_current(self.video,self.root,pptx_path=self.deck,**kwargs)

    def test_existing_deck_without_successful_export_receipt_is_rebuilt(self):
        self.assertFalse(self.current())
        record_pptx_export(self.root,self.deck)
        self.assertTrue(self.current())
        # A new extraction followed by a failed deck export must not reuse the
        # previous deck, even though that file still exists.
        self.write_metadata()
        self.assertFalse(self.current())

    def test_legacy_results_are_rebuilt(self):
        self.metadata.write_text('{}',encoding='utf-8')
        self.assertFalse(self.current())

    def test_source_change_invalidates_cached_deck(self):
        record_pptx_export(self.root,self.deck)
        self.video.write_bytes(b'a different source video')
        self.assertFalse(self.current())

    def test_profile_and_config_changes_invalidate_cached_deck(self):
        record_pptx_export(self.root,self.deck)
        self.assertFalse(self.current(profile='fast'))
        self.assertFalse(self.current(config=replace(profile_config(),fps=3)))

    def test_missing_image_or_changed_deck_invalidates_cache(self):
        record_pptx_export(self.root,self.deck)
        self.image.unlink()
        self.assertFalse(self.current())
        self.image.write_bytes(b'exported image')
        self.deck.write_bytes(b'a different deck')
        self.assertFalse(self.current())


if __name__ == '__main__':
    unittest.main()
