import io
import json
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

import batch_process
from pdf_export import create_pdf
from slide_pipeline import extraction_signature, extraction_is_current, record_document_export

try:
    import pymupdf
except ImportError:
    pymupdf = None


class PdfExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.images = self.root / 'slides'
        self.images.mkdir()
        self.output = self.root / 'course.pdf'

    def image(self, name, color='red', mode='RGB'):
        path = self.images / name
        with Image.new(mode, (1920, 1080), color) as image:
            image.save(path, format='JPEG')
        return path

    @unittest.skipIf(pymupdf is None, 'Install pymupdf to validate PDF rendering')
    def test_pdf_renders_sorted_pages_at_original_resolution(self):
        second = self.image('002.jpg', 'blue')
        first = self.image('001.jpg', 'red')
        calls = []
        with redirect_stdout(io.StringIO()):
            create_pdf(self.images, self.output, lambda c,t,m: calls.append((c,t,m)))
        with pymupdf.open(self.output) as document:
            self.assertEqual(len(document), 2)
            for index, (path, channel) in enumerate(((first, 0), (second, 2))):
                page = document[index]
                embedded = document.extract_image(page.get_images()[0][0])
                self.assertEqual((embedded['width'], embedded['height']), (1920, 1080))
                self.assertEqual(embedded['image'], path.read_bytes())
                pixel = page.get_pixmap().pixel(100,100)
                self.assertGreater(pixel[channel], 230)
                self.assertAlmostEqual(page.rect.width / page.rect.height, 16/9, places=4)
        self.assertEqual(calls[-1][0], 100)
        self.assertEqual(list(self.root.glob('*.tmp')), [])

    @unittest.skipIf(pymupdf is None, 'Install pymupdf to validate PDF rendering')
    def test_grayscale_and_cmyk_jpegs_render(self):
        self.image('001.jpg', 180, 'L')
        self.image('002.jpg', (0,255,255,0), 'CMYK')
        with redirect_stdout(io.StringIO()):
            create_pdf(self.images, self.output)
        with pymupdf.open(self.output) as document:
            self.assertEqual(len(document), 2)
            gray = document[0].get_pixmap().pixel(100,100)
            red = document[1].get_pixmap().pixel(100,100)
            self.assertTrue(all(abs(c-180) < 3 for c in gray))
            self.assertGreater(red[0],230)
            self.assertLess(red[1],30)

    def test_bad_page_preserves_existing_pdf_and_cleans_temporary_file(self):
        self.output.write_bytes(b'previous complete PDF')
        self.image('001.jpg')
        (self.images / '002.jpg').write_bytes(b'damaged JPEG')
        with redirect_stdout(io.StringIO()), self.assertRaises(OSError):
            create_pdf(self.images, self.output)
        self.assertEqual(self.output.read_bytes(), b'previous complete PDF')
        self.assertEqual(list(self.root.glob('*.tmp')), [])

    def test_empty_result_is_a_failure(self):
        with self.assertRaises(ValueError):
            create_pdf(self.images, self.output)
        self.assertFalse(self.output.exists())


class BatchPdfTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.video = self.root / 'lecture.mp4'
        self.video.write_bytes(b'source')
        self.out = self.root / 'extracted_ppt'
        self.pdf = self.out / 'lecture.pdf'
        self.slide_dir = self.out / 'lecture'
        self.collect = patch('batch_process.collect_videos',return_value=[str(self.video)])
        self.extract = patch('ppt_extractor_gpu.extract_slides',side_effect=self.extract_one)
        self.pptx = patch('ppt_extractor_gpu.create_pptx',side_effect=AssertionError('Unexpected PPTX export'))
        for patcher in (self.collect,self.extract,self.pptx):
            patcher.start()
            self.addCleanup(patcher.stop)

    def extract_one(self, video, directory, **kwargs):
        folder = Path(directory)
        folder.mkdir(parents=True,exist_ok=True)
        with Image.new('RGB',(320,180),'white') as image:
            image.save(folder/'slide_001.jpg')
        (folder/'extraction.json').write_text(json.dumps(dict(
            signature=extraction_signature(video),output_files=['slide_001.jpg'])),encoding='utf-8')
        return 1

    def run_batch(self):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return batch_process.batch_extract_slides(str(self.root))

    def test_default_output_is_pdf_and_successful_export_is_reused(self):
        result = self.run_batch()
        self.assertIn('成功',result[0]['status'])
        self.assertTrue(self.pdf.read_bytes().startswith(b'%PDF-'))
        self.assertEqual(list(self.out.glob('*.pptx')),[])
        self.assertTrue(extraction_is_current(self.video,self.slide_dir,document_path=self.pdf))
        self.assertEqual(self.run_batch()[0]['status'],'跳过')

    def test_pdf_failure_is_reported_and_retried(self):
        self.out.mkdir()
        self.pdf.write_bytes(b'previous PDF')
        legacy_failed=self.out/'lecture.pptx.failed'
        legacy_failed.write_text('previous failure')
        with patch('pdf_export.create_pdf',side_effect=OSError('disk full')):
            result=self.run_batch()
        self.assertIn('失败',result[0]['status'])
        self.assertEqual(self.pdf.read_bytes(),b'previous PDF')
        self.assertTrue(Path(str(self.pdf)+'.failed').exists())
        self.assertFalse(extraction_is_current(self.video,self.slide_dir,document_path=self.pdf))
        self.assertIn('成功',self.run_batch()[0]['status'])
        self.assertFalse(Path(str(self.pdf)+'.failed').exists())
        self.assertFalse(legacy_failed.exists())

    def test_pptx_receipt_does_not_validate_a_pdf(self):
        self.extract_one(self.video,self.slide_dir)
        pptx=self.out/'lecture.pptx'
        pptx.write_bytes(b'document')
        self.pdf.write_bytes(b'document')
        import os
        os.utime(self.pdf,ns=(pptx.stat().st_atime_ns,pptx.stat().st_mtime_ns))
        record_document_export(self.slide_dir,pptx)
        self.assertFalse(extraction_is_current(self.video,self.slide_dir,document_path=self.pdf))

    def test_zero_extracted_pages_does_not_create_a_placeholder(self):
        with patch('ppt_extractor_gpu.extract_slides',return_value=0):
            result=self.run_batch()
        self.assertIn('失败',result[0]['status'])
        self.assertFalse(self.pdf.exists())
        self.assertEqual(list(self.out.glob('*.pptx')),[])


if __name__ == '__main__':
    unittest.main()
