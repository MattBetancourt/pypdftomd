# Third-party notices

`pypdftomd` is licensed under AGPL-3.0-or-later (see [LICENSE](LICENSE)).
The package includes project adaptations of third-party source and mechanisms,
identified below. Their upstream notices and licenses are retained here;
the project's overall license does not replace them.

Runtime dependencies are installed separately by the package manager (or, for
Tesseract, by the user). Their own licenses apply to those packages. PyMuPDF is
dual-licensed under GNU AGPL-3.0 or an Artifex commercial license; this project
uses the AGPL option and retains its AGPL-3.0-or-later project scope.

## Adapted source and mechanisms included in the package

The Python implementations below translate and modify selected upstream
mechanisms for this project's PyMuPDF geometry, region and text models. Except
for the two unmodified data tables identified under pdf-inspector and Adobe,
they are adaptations rather than unmodified copies of the upstream code. Module
names refer to files under `src/pypdftomd/`. The audited PDFtoMD port
carries an Apache-2.0 modified-file header in each liteparse-derived module.

### liteparse: Apache-2.0

Source: [run-llama/liteparse 2.16.0, commit
9f17a9d979a82eaeae5ab9e8f23fb160ed5d1b8e](https://github.com/run-llama/liteparse/tree/9f17a9d979a82eaeae5ab9e8f23fb160ed5d1b8e).

| Project modules | Adapted upstream source and mechanism |
| --- | --- |
| `track_runs.py`, `table_tracks.py`, `table_hypotheses.py`, `table_continuations.py`, `regions.py` | `crates/liteparse/src/markdown_layout/tables.rs`: borderless runs, column tracks, ruled tables, partial rows, continuation and table-run merging, with local ownership and counterexample guards. |
| `prose_rules.py` | `markdown_layout/hr.rs` and `markdown_layout/classify.rs`: guarded horizontal-rule interruptions, made non-emitting prose barriers. |
| `text_flow.py`, `regions.py` | `crates/liteparse/src/projection.rs`: XY-cut bounds, obstacle projection and fill statistics, adapted to the local region forest. |
| `flow_headings.py` | `markdown_layout/headings.rs`, `lists.rs`, `paragraphs.rs`, `classify.rs` and `projection.rs`: heading guards, caption and attribution prefixes, list parsing, continuation and monospaced-text hints. |
| `paragraphs.py` | `markdown_layout/paragraphs.rs`: paragraph-continuation evidence mapped to local line records. |
| `contents_page.py` | `markdown_layout/headings.rs` (`page_is_toc` and helpers, L195-L355) and `markdown_layout/classify.rs` (contents-title fallback of `classify_page_with_filters`, L39-L133): contents-page detection with the upstream thresholds and guards. |
| `visual_lines.py` | `crates/liteparse/src/bidi.rs` (L15-L70) and `projection.rs` (L4828-L4905): right-to-left majority test and the running-top/height line predicate. |
| `links.py` | `crates/liteparse/src/extract.rs` (L572-L616): URI-annotation item gathering, rectangle-height guard and first-target assignment, adapted to glyph-center admission. |

The abbreviated `markdown_layout/` paths above are relative to
`crates/liteparse/src/`. The pinned tree has an Apache-2.0 `LICENSE` and no
`NOTICE` file. Its license appendix contains an unfilled copyright template,
not a project-specific copyright statement; none is invented here. The complete
license text is reproduced below.

### pdf-inspector: MIT

Source: [firecrawl/pdf-inspector 1.25.2, commit
ef52f77850b29189048797a48b24862251f54fe7](https://github.com/firecrawl/pdf-inspector/tree/ef52f77850b29189048797a48b24862251f54fe7).

| Project modules | Adapted upstream source and mechanism |
| --- | --- |
| `heading_veto.py`, `heading_sequences.py`, `flow_headings.py` | `src/markdown/classify.rs`, `heading.rs`, `analysis.rs`, `convert.rs` and `preprocess.rs`: caption exclusions, heading numbering and typography, contents suppression and line joining. |
| `fontstats.py` | `src/markdown/heading.rs`, `preprocess.rs` and `analysis.rs`: dominant font size, caption spacing and base-font preparation. |
| `layout_cuts.py`, `text_flow.py`, `column_stage.py` | `src/extractor/layout.rs` (and `cross_region.rs` for `text_flow.py`): matching column sets, band merging, prose-column and list-marker guards, adapted to the local forest and atomic barriers. |
| `table_hypotheses.py`, `table_continuations.py` | `src/tables/format.rs`: selected ruled-table assignment and continuation/header guards, combined with the liteparse adaptation. |
| `track_runs.py`, `table_tracks.py` | `src/tables/grid.rs` (`find_column_index`) and `detect_heuristic.rs`: nearest-column assignment, combined with the liteparse adaptation. |
| `open_edge_header.py` | `src/tables/detect_lines.rs`, `detect_rects.rs` and `tables/mod.rs`: the open-edge grid rule that joins a column-label row above a ruled table's top rule, with its rule-intake and merging guards. |
| `glyphs.py`, `text_lines.py` | `remap_texcm_math_symbols`: the malformed `TeXCMMathsSymbols` character remap. `glyphs.py` reproduces this table unchanged; `text_lines.py` applies it. |
| `font_semantics.py` | `glyph_names.rs`: two glyph names (`arrowhookleft`, `arrowhookright`) that the Adobe Glyph List lacks. |
| `fonts.py` | Font size computed as the absolute `Tf` size times the text-matrix scale, as pdf-inspector sizes text. |

Copyright (c) 2026 Firecrawl. The full upstream MIT notice is reproduced below.
This attribution covers the selected code, data and constants; it does not imply
that pdf-inspector's bundled Adobe CMaps or optional OCR models are included here.

### Docling: MIT

Source: [docling-project/docling 2.141.0, commit
4f00195b8dadbc1a67f4cefae6b619c47e4e515f](https://github.com/docling-project/docling/tree/4f00195b8dadbc1a67f4cefae6b619c47e4e515f).

`paragraphs.py` adapts the alphanumeric line-break dehyphenation rule from
`docling/models/stages/page_assemble/page_assemble_model.py`, `sanitize_text`,
to a two-line joining function. It does not include Docling's complete text
normalization, models or weights.

Copyright The Docling Contributors. The full upstream MIT notice is reproduced
below.

### Adobe Glyph List data: BSD-3-Clause

Source: [adobe-type-tools/agl-aglfn](https://github.com/adobe-type-tools/agl-aglfn),
Adobe Glyph List
([glyphlist.txt](https://github.com/adobe-type-tools/agl-aglfn/blob/master/glyphlist.txt)),
table version 2.0, 2002-09-20.

| Project modules | Included upstream data |
| --- | --- |
| `glyph_list.py` | The complete AGL glyph-name-to-Unicode table (4,281 entries), an unmodified-data conversion to a Python dictionary. Generated mechanically from the identical `pdfminer.glyphlist.glyphname2unicode` table of `pdfminer.six==20251230` and cross-checked entry-for-entry against Adobe's published file; `tests/test_glyph_list.py` freezes the parity. |

### Algorithm references

These are local implementations informed by a reference; no upstream code is
translated or included.

- The shared-gutter banner-cut guard in `text_flow.py` was informed by
  `XYCutPlusPlusSorter.recursiveSegment`, [OpenDataLoader PDF 2.5.14, commit
  215e80f11b23ac55feb8a91a754244ad78dc3069](https://github.com/opendataloader-project/opendataloader-pdf/blob/215e80f11b23ac55feb8a91a754244ad78dc3069/java/opendataloader-pdf-core/src/main/java/org/opendataloader/pdf/processors/readingorder/XYCutPlusPlusSorter.java).
  It is not a translation or inclusion of that Java sorter or its veraPDF
  dependencies. The referenced sorter identifies Copyright 2025-2026 Hancom Inc.
  and Apache-2.0.
- The empty row and column compaction in `table_hypotheses.py` follows the
  index compaction in Docling's TableFormer predictor (`tf_predictor.py`,
  docling-ibm-models, MIT).
- `regions.py` and `vector_grid.py` use pdfplumber's default snap, join and
  edge-length tolerance values (pdfplumber, MIT) as numeric constants.

## Required runtime dependencies

These are the direct requirements of `pypdftomd`:

| Package | License | Project |
| --- | --- | --- |
| PyMuPDF 2.2 | AGPL-3.0 or Artifex Commercial License (dual) | https://github.com/pymupdf/pymupdf |
| Pillow 13.0.0 | MIT-CMU | https://github.com/python-pillow/Pillow |
| pypdf 6.21.4 | BSD-3-Clause | https://github.com/py-pdf/pypdf |

The PDFtoMD public-port audit recorded these transitive dependencies in a fresh
Windows Python 3.12 environment on 2026-11-29. Versions reflect that installation.
`pdfminer.six` and its transitive charset-normalizer, cryptography, cffi and
pycparser left the runtime dependency set on 2026-12-02 with the vendored Adobe
Glyph List; their rows are removed from this table with them. This repository's
development environment uses `uv.lock`.

| Package | Required by | License (from installed metadata) |
| --- | --- | --- |
| pymupdf-layout 2.2, pymupdf4llm 2.2 | PyMuPDF | Empty compatibility packages with no license metadata; their code now ships inside PyMuPDF under its license |
| onnxruntime 1.32.0 | PyMuPDF | MIT (bundles `ThirdPartyNotices.txt`) |
| numpy 2.5.5 | PyMuPDF, onnxruntime | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| networkx 3.7 | PyMuPDF | BSD-3-Clause |
| psutil 7.2.2 | PyMuPDF | BSD-3-Clause |
| PyYAML 6.0.4 | PyMuPDF | MIT |
| tabulate 0.10.0 | PyMuPDF | MIT |
| protobuf 7.36.2 | onnxruntime | BSD-3-Clause |
| flatbuffers 25.12.19 | onnxruntime | Apache-2.0 |
| packaging 26.4 | onnxruntime | Apache-2.0 OR BSD-2-Clause |

PyMuPDF 2.2 also ships its layout code and ONNX model files inside the
`pymupdf` package, under the package's license. These licenses permit use with
an AGPL-3.0-or-later project. Resolved versions can differ by platform and date;
check them again before distributing an environment that contains them.

## Optional OCR extras

| Package | License | Project |
| --- | --- | --- |
| pytesseract (`ocr-tesseract`) | Apache-2.0 | https://github.com/madmaze/pytesseract |
| Tesseract OCR binary (external, required by pytesseract) | Apache-2.0 | https://github.com/tesseract-ocr/tesseract |
| rapidocr (`ocr-rapid`) | Apache-2.0 | https://github.com/RapidAI/RapidOCR |
| onnxruntime (`ocr-rapid`; also a PyMuPDF requirement) | MIT | https://onnxruntime.ai |
| opencv-python (`ocr-rapid`) | MIT (wrapper); OpenCV is Apache-2.0 | https://github.com/opencv/opencv-python |

The opencv-python wheels bundle further third-party components; their licenses are
listed in the project's
[LICENSE-3RD-PARTY.txt](https://github.com/opencv/opencv-python/blob/master/LICENSE-3RD-PARTY.txt).

License sources: installed package metadata (`importlib.metadata`) for the
required runtime packages and their transitive packages, checked on 2026-11-29;
pytesseract was checked against installed metadata on 2026-11-19. The
uninstalled rapidocr and opencv-python entries retain the 2026-11-05 upstream
check; verify their resolved versions before distributing an environment
containing them. These rows do not inventory model weights or every library
bundled by optional wheels.

## Development dependencies and repository material

The `dev` and `bench` extras are optional development and benchmarking
dependencies, installed separately; their implementation code is not bundled
in the installed project wheel. Their requirement declarations may appear in
distribution metadata.

- `tests/font_sources/amsfonts/` contains AMSFonts Type 1 and AFM fixtures,
  Copyright (c) 1997, 2009, American Mathematical Society. These retain their
  SIL Open Font License 1.1 and Reserved Font Names in
  [tests/font_sources/amsfonts/OFL.txt](tests/font_sources/amsfonts/OFL.txt).
  They are test data, outside the installed package. Any source archive or
  public test port containing these fixtures must also retain that complete
  OFL file; a code-only port that excludes the fixtures does not include them.
- `docs/reference/adobe-glyph-list.md` is a project-written summary of Adobe
  Glyph List resources and copies no glyph table. Upstream data is available
  from [adobe-type-tools/agl-aglfn](https://github.com/adobe-type-tools/agl-aglfn)
  under BSD-3-Clause. Runtime glyph data ships in the package as `glyph_list.py`
  (see "Adobe Glyph List data" above); `pdfminer.six==20251230` stays a `dev`
  extra, used only as the parity reference for `tests/test_glyph_list.py`.

## Retained upstream license texts

### liteparse: complete Apache License 2.0

Source: [pinned LICENSE](https://github.com/run-llama/liteparse/blob/9f17a9d979a82eaeae5ab9e8f23fb160ed5d1b8e/LICENSE).

```text
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```

### pdf-inspector: MIT notice

Source: [pinned LICENSE](https://github.com/firecrawl/pdf-inspector/blob/ef52f77850b29189048797a48b24862251f54fe7/LICENSE).

```text
MIT License

Copyright (c) 2026 Firecrawl

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### Docling: MIT notice

Source: [pinned LICENSE](https://github.com/docling-project/docling/blob/4f00195b8dadbc1a67f4cefae6b619c47e4e515f/LICENSE).

```text
MIT License

Copyright The Docling Contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### Adobe Glyph List: BSD-3-Clause notice

Source: [LICENSE.md](https://github.com/adobe-type-tools/agl-aglfn/blob/master/LICENSE.md)
and the notice header of
[glyphlist.txt](https://github.com/adobe-type-tools/agl-aglfn/blob/master/glyphlist.txt).

```text
Copyright 2002-2019 Adobe (http://www.adobe.com/).

Redistribution and use in source and binary forms, with or
without modification, are permitted provided that the
following conditions are met:

Redistributions of source code must retain the above
copyright notice, this list of conditions and the following
disclaimer.

Redistributions in binary form must reproduce the above
copyright notice, this list of conditions and the following
disclaimer in the documentation and/or other materials
provided with the distribution.

Neither the name of Adobe nor the names of its contributors
may be used to endorse or promote products derived from this
software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND
CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES,
INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF
MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT
NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR
OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
