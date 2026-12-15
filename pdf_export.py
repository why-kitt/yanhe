# -*- coding: utf-8 -*-
"""Export slide JPEGs to PDF one page at a time, preserving image resolution."""

import io
import os
import shutil
import tempfile
from pathlib import Path

from PIL import Image, ImageOps

from slide_progress import SlideProgress


def _jpeg_source(path):
    """Read JPEG metadata without decoding; convert unusual image modes if needed."""
    with Image.open(path) as source:
        width, height = source.size
        if (source.format == 'JPEG' and source.mode in ('RGB', 'L')
                and source.getexif().get(274, 1) == 1):
            return width, height, source.mode, Path(path).open('rb')
        with ImageOps.exif_transpose(source) as oriented:
            with oriented.convert('RGB') as rgb:
                encoded = io.BytesIO()
                rgb.save(encoded, format='JPEG', quality=95)
                encoded.seek(0)
                return *rgb.size, 'RGB', encoded


def create_pdf(image_dir: str, output_pdf: str = None, progress_callback=None) -> str:
    """Write sorted JPEGs as PDF pages and replace the destination only on success."""
    images = sorted(Path(image_dir).glob('*.jpg'))
    if not images:
        raise ValueError(f'未找到可导出的课件图片: {image_dir}')
    folder = Path(image_dir)
    output = Path(output_pdf) if output_pdf is not None else folder.parent / (folder.name + '.pdf')
    output.parent.mkdir(parents=True, exist_ok=True)
    progress = SlideProgress(progress_callback)
    progress.update('生成PDF', 0, len(images), f'0/{len(images)} 页', span=(0, 98), force=True)
    print(f'\n=== 生成PDF ===\n  图片数量: {len(images)}', flush=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode='w+b', dir=output.parent,
                                         prefix=output.name + '.', suffix='.tmp', delete=False) as pdf:
            temp = Path(pdf.name)
            offsets = [0] * (3 + 3 * len(images))

            def write(value):
                pdf.write(value.encode('ascii'))

            def obj(number, body):
                offsets[number] = pdf.tell()
                write(f'{number} 0 obj\n{body}\nendobj\n')

            pdf.write(b'%PDF-1.4\n%\xe2\xe3\xcf\xd3\n')
            obj(1, '<< /Type /Catalog /Pages 2 0 R >>')
            kids = ' '.join(f'{3 + i * 3} 0 R' for i in range(len(images)))
            obj(2, f'<< /Type /Pages /Count {len(images)} /Kids [{kids}] >>')
            for i, image in enumerate(images):
                width, height, mode, source = _jpeg_source(image)
                with source:
                    page, raster, content = 3 + i * 3, 4 + i * 3, 5 + i * 3
                    page_width, page_height = width * 72 / 150, height * 72 / 150
                    box = f'{page_width:.4f} {page_height:.4f}'
                    obj(page, f'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {box}] '
                        f'/Resources << /XObject << /Im0 {raster} 0 R >> >> /Contents {content} 0 R >>')
                    source.seek(0, os.SEEK_END)
                    length = source.tell()
                    source.seek(0)
                    colors = '/DeviceGray' if mode == 'L' else '/DeviceRGB'
                    offsets[raster] = pdf.tell()
                    write(f'{raster} 0 obj\n<< /Type /XObject /Subtype /Image /Width {width} '
                          f'/Height {height} /ColorSpace {colors} /BitsPerComponent 8 '
                          f'/Filter /DCTDecode /Length {length} >>\nstream\n')
                    shutil.copyfileobj(source, pdf, length=1024 * 1024)
                    write('\nendstream\nendobj\n')
                    commands = f'q\n{page_width:.4f} 0 0 {page_height:.4f} 0 0 cm\n/Im0 Do\nQ\n'
                    obj(content, f'<< /Length {len(commands)} >>\nstream\n{commands}endstream')
                progress.update('生成PDF', i + 1, len(images), f'{i + 1}/{len(images)} 页', span=(0, 98))

            xref = pdf.tell()
            write(f'xref\n0 {len(offsets)}\n0000000000 65535 f \n')
            for offset in offsets[1:]:
                write(f'{offset:010d} 00000 n \n')
            write(f'trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n')
        progress.update('保存PDF', 0, 1, f'{len(images)} 页，正在保存', span=(98, 100), force=True)
        temp.replace(output)
        temp = None
        progress.update('保存PDF', 1, 1, f'{len(images)} 页，保存完成', span=(98, 100), force=True)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    print(f'PDF已保存: {output}\n文件大小: {output.stat().st_size / 1024 ** 2:.2f} MB', flush=True)
    return str(output)


if __name__ == '__main__':
    import sys
    if len(sys.argv) >= 2:
        create_pdf(sys.argv[1])
