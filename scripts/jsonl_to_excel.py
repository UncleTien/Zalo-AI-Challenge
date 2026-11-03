#!/usr/bin/env python3
"""Convert the ASR diagnostic JSONL into a review-friendly XLSX workbook."""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape


NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"


def col_letter(index: int) -> str:
    result = ""
    while index:
        index, rem = divmod(index - 1, 26)
        result = chr(65 + rem) + result
    return result


def inline_cell(ref: str, value: object, style: int = 0) -> str:
    style_attr = f' s="{style}"' if style else ""
    if isinstance(value, bool):
        return f'<c r="{ref}"{style_attr} t="b"><v>{int(value)}</v></c>'
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f'<c r="{ref}"{style_attr}><v>{value}</v></c>'
    text = escape("" if value is None else str(value))
    return f'<c r="{ref}"{style_attr} t="inlineStr"><is><t>{text}</t></is></c>'


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    for line in args.input.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))

    comparison_mode = bool(rows and "gipformer_text" in rows[0])
    finetune_mode = bool(rows and "asr_text_finetuned" in rows[0])
    direct_finetune_mode = finetune_mode and "reference_audio_text" not in rows[0]
    headers = (
        ["id", "audio_text", "asr_text_finetuned", "audio", "cer", "wer", "decode_seconds", "status", "error"]
        if direct_finetune_mode else
        ["id", "audio_text", "baseline_asr_text", "asr_text_finetuned", "audio", "baseline_cer", "finetuned_cer", "baseline_wer", "finetuned_wer", "improved_cer"]
        if finetune_mode else
        ["id", "audio_text", "gipformer_text", "phowhisper_text", "audio", "gipformer_cer", "phowhisper_cer", "gipformer_wer", "phowhisper_wer"]
        if comparison_mode
        else ["id", "audio_text", "asr_text", "audio", "cer", "wer", "asr_latency_ms"]
    )
    xml_rows = ["<row r=\"1\">" + "".join(inline_cell(f"{col_letter(i)}1", h, 1) for i, h in enumerate(headers, 1)) + "</row>"]
    for row_number, row in enumerate(rows, 2):
        if direct_finetune_mode:
            values = [row.get("id", ""), row.get("audio_text", row.get("reference_audio_text", "")), row.get("asr_text_finetuned", ""), row.get("audio", ""), row.get("cer", ""), row.get("wer", ""), row.get("decode_seconds", ""), row.get("status", ""), row.get("error", "")]
        elif finetune_mode:
            values = [row.get("id", ""), row.get("reference_audio_text", ""), row.get("baseline_asr_text", ""), row.get("asr_text_finetuned", ""), row.get("audio", ""), row.get("baseline_cer", ""), row.get("finetuned_cer", ""), row.get("baseline_wer", ""), row.get("finetuned_wer", ""), row.get("improved_cer", "")]
        elif comparison_mode:
            values = [row.get("id", ""), row.get("reference_audio_text", ""), row.get("gipformer_text", ""), row.get("phowhisper_text", ""), row.get("audio", ""), row.get("gipformer_cer", ""), row.get("phowhisper_cer", ""), row.get("gipformer_wer", ""), row.get("phowhisper_wer", "")]
        else:
            values = [row.get("id", ""), row.get("reference_audio_text", ""), row.get("asr_text", ""), row.get("audio", ""), row.get("comparison", {}).get("cer", ""), row.get("comparison", {}).get("wer", ""), row.get("asr_latency_ms", "")]
        cells = []
        for col_index, value in enumerate(values, 1):
            style = 2 if (col_index in (5, 6) and not comparison_mode and not finetune_mode) or (comparison_mode and col_index >= 6) or (finetune_mode and col_index >= 6) else 0
            cells.append(inline_cell(f"{col_letter(col_index)}{row_number}", value, style))
        xml_rows.append(f'<row r="{row_number}">' + "".join(cells) + "</row>")

    last_row = len(rows) + 1
    last_col = col_letter(len(headers))
    sheet_xml = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<worksheet xmlns="{NS}" xmlns:r="{REL_NS}">
  <dimension ref="A1:{last_col}{last_row}"/>
  <sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/><selection pane="bottomLeft" activeCell="A2" sqref="A2"/></sheetView></sheetViews>
  <sheetFormatPr defaultRowHeight="18"/>
  <cols>
    <col min="1" max="1" width="16" customWidth="1"/>
    <col min="2" max="4" width="52" customWidth="1"/>
    <col min="4" max="4" width="38" customWidth="1"/>
    <col min="5" max="7" width="14" customWidth="1"/>
  </cols>
  <sheetData>{''.join(xml_rows)}</sheetData>
  <autoFilter ref="A1:{last_col}{last_row}"/>
</worksheet>'''
    styles_xml = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="{NS}">
  <fonts count="2"><font><sz val="10"/><name val="Arial"/></font><font><b/><color rgb="FFFFFFFF"/><sz val="10"/><name val="Arial"/></font></fonts>
  <fills count="3"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill><fill><patternFill patternType="solid"><fgColor rgb="FF1F4E78"/><bgColor indexed="64"/></patternFill></fill></fills>
  <borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>
  <cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
  <cellXfs count="3"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/><xf numFmtId="0" fontId="1" fillId="2" borderId="0" applyFont="1" applyFill="1"/><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellXfs>
</styleSheet>'''
    workbook_xml = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="{NS}" xmlns:r="{REL_NS}"><sheets><sheet name="ASR Review" sheetId="1" r:id="rId1"/></sheets></workbook>'''
    workbook_rels = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="{PKG_REL_NS}"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/><Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/></Relationships>'''
    root_rels = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="{PKG_REL_NS}"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>'''
    content_types = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/><Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/><Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/></Types>'''

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", content_types)
        archive.writestr("_rels/.rels", root_rels)
        archive.writestr("xl/workbook.xml", workbook_xml)
        archive.writestr("xl/_rels/workbook.xml.rels", workbook_rels)
        archive.writestr("xl/styles.xml", styles_xml)
        archive.writestr("xl/worksheets/sheet1.xml", sheet_xml)
    print(json.dumps({"output": str(args.output), "rows": len(rows), "columns": headers}, ensure_ascii=False))


if __name__ == "__main__":
    main()
