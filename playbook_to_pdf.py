
"""
playbook_to_pdf.py

This module converts the ACE Playbook (in Markdown format) into a formatted PDF.
It uses 'reportlab' to generate the visible content (including a clickable TOC)
and 'pypdf' to add the sidebar bookmarks (outline) as requested.

Features:
- Parses Markdown headers (#, ##, ###)
- Generates a PDF with Title Page and Table of Contents
- Adds clickable links in the TOC
- Adds a hierarchical sidebar outline (bookmarks)
"""

import os
import re
import io
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table
from reportlab.platypus.tableofcontents import TableOfContents
from reportlab.lib.units import inch
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT, TA_CENTER

from pypdf import PdfReader, PdfWriter

# ── Color Map for Slug Prefixes ──────────────────────────────────────────────
#   Each slug prefix maps to a color that conveys its semantic category.
#   Add new prefixes here when the Curator generates new slug types.
SLUG_COLORS = {
    'err':  '#C0392B',  # 🔴 Red        – Common Mistakes / Errors to Avoid
    'ctx':  '#2980B9',  # 🔵 Blue       – Context Clues & Indicators
    'code': '#8E44AD',  # 🟣 Purple     – Code Snippets & Templates
    'ph':   '#E67E22',  # 🟠 Orange     – Problem-solving Heuristics
    'misc': '#7F8C8D',  # ⚪ Gray       – Others / Uncategorized
    'fin':  '#27AE60',  # 🟢 Green      – Financial Strategies & Insights
    'prob': '#D35400',  # 🟤 Burnt Org. – Legacy Problem category (alias of ph)
    'dbt':  '#1ABC9C',  # 🌊 Teal       – Debt-related rules
    'eqt':  '#2ECC71',  # 💚 Emerald    – Equity-related rules
    'acq':  '#F39C12',  # 🌟 Gold       – M&A / Acquisition rules
    'tax':  '#9B59B6',  # 💜 Amethyst   – Tax-related rules
    'rev':  '#3498DB',  # 💙 Sky Blue   – Revenue / Concentration rules
}
DEFAULT_SLUG_COLOR = '#34495E'  # Dark slate – fallback for unknown prefixes

STATS_COLOR = '#6C3483'   # Dark purple for helpful/harmful stats
CONTENT_COLOR = '#2C3E50' # Dark slate for content text

# Regex for playbook lines: [slug-XXXXX] helpful=X harmful=Y :: content
PLAYBOOK_LINE_RE = re.compile(
    r'\[([a-z]+)-(\d+)\]\s*(helpful=\d+\s*harmful=\d+)\s*::\s*(.*)', re.IGNORECASE
)
# Regex for inline IDs: [slug-XXXXX] scattered in text
INLINE_ID_RE = re.compile(r'\[([a-zA-Z]+)-([a-zA-Z0-9-]+)\]')
# Regex for CamelCase XBRL/financial terms (e.g. PaymentsToAcquireBusinessesGross)
# Matches words starting uppercase, containing at least 2 uppercase letters, min 8 chars
CAMELCASE_RE = re.compile(r'\b([A-Z][a-z]+(?:[A-Z][a-zA-Z0-9]*)+)\b')
CAMELCASE_COLOR = '#00838F'  # Teal – stands out for domain-specific identifiers

# Error/Problem keywords (rendered in red) – contrasting pair with solution
ERROR_KEYWORDS_RE = re.compile(
    r'(Anti-pattern:|Do not |do not |Do NOT |must NOT |'
    r'must not |should not |should NOT |WRONG|wrong way|'
    r'conflate|blanket-mapping|never assign|never map)',
    re.IGNORECASE
)
ERROR_KW_COLOR = '#E74C3C'  # Bright Red

# Solution/Prevention keywords (rendered in green) – contrasting pair with error
SOLUTION_KEYWORDS_RE = re.compile(
    r'(Prevention:|Prevention checklist|prevention rule|'
    r'Instead map to|instead map to|Prefer |prefer |'
    r'Correct:|correct approach|Unit-test:|Unit-tests|'
    r'Concrete prevention:|enforce |Enforce |'
    r'must map to|should map to|assign |Assign )',
    re.IGNORECASE
)
SOLUTION_KW_COLOR = '#27AE60'  # Green


def _highlight_content(text):
    """Applies inline color highlighting to content text for CamelCase terms,
    error keywords, and solution keywords. Also breaks numbered lists onto
    separate lines for readability."""
    
    # 0. Insert line breaks before numbered items: "1) ", "2) ", etc.
    #    Skip the very first occurrence if it starts the text to avoid a leading <br/>
    text = re.sub(r'(?<!\A)\s+(\d+\)\s)', r'<br/><br/>\1', text)
    
    # Also break on dash-bullet items: " - Anti-pattern:", " - If ", etc.
    text = re.sub(r'\s+-\s+', r'<br/>- ', text)
    
    # 1. Highlight CamelCase XBRL terms (teal, bold)
    text = CAMELCASE_RE.sub(
        rf'<font color="{CAMELCASE_COLOR}"><b>\1</b></font>', text
    )
    
    # 2. Highlight error/anti-pattern keywords (red, bold)
    text = ERROR_KEYWORDS_RE.sub(
        rf'<font color="{ERROR_KW_COLOR}"><b>\1</b></font>', text
    )
    
    # 3. Highlight solution/prevention keywords (green, bold)
    text = SOLUTION_KEYWORDS_RE.sub(
        rf'<font color="{SOLUTION_KW_COLOR}"><b>\1</b></font>', text
    )
    
    # 4. Highlight inline IDs like [err-00003] with semantic colors
    def colorize_inline_id(match):
        slug = match.group(1).lower()
        id_color = SLUG_COLORS.get(slug, DEFAULT_SLUG_COLOR)
        return f'<font color="{id_color}"><b>{match.group(0)}</b></font>'
    
    text = INLINE_ID_RE.sub(colorize_inline_id, text)
    
    return text


def _format_playbook_line(match):
    """Formats a single playbook line with color-coded ID, Stats, and Content.
    Also highlights CamelCase terms and error/solution keywords."""
    slug = match.group(1).lower()
    num = match.group(2)
    stats = match.group(3)
    content = match.group(4).replace('<', '&lt;').replace('>', '&gt;')

    id_color = SLUG_COLORS.get(slug, '#7F8C8D')

    # Apply inline highlights to content
    content = _highlight_content(content)

    colored_id = f'<font color="{id_color}"><b>[{slug}-{num}]</b></font>'
    colored_stats = f'<font color="{STATS_COLOR}" size="8"><i>{stats}</i></font>'
    colored_content = f'<font color="{CONTENT_COLOR}">{content}</font>'

    return f'{colored_id} {colored_stats} :: {colored_content}'


def parse_markdown_to_flowables(markdown_text, styles):
    """
    Parses Markdown text and returns a list of ReportLab Flowables.
    Headings include bookmark keys for clickable TOC navigation.
    Also returns a list of headings for TOC generation: [(level, text, page_num_placeholder)]
    """
    flowables = []
    lines = markdown_text.split('\n')
    
    # Custom Styles
    title_style = styles['Title']
    h1_style = styles['Heading1']
    h2_style = styles['Heading2']
    h3_style = styles['Heading3']
    normal_style = styles['BodyText']
    code_style = ParagraphStyle(
        'Code',
        parent=styles['Code'],
        fontSize=8,
        leading=10,
        fontName='Courier',
        backColor=colors.lightgrey,
        borderPadding=5,
        spaceBefore=5,
        spaceAfter=5
    )
    playbook_style = ParagraphStyle(
        'PlaybookLine',
        parent=styles['BodyText'],
        fontSize=9,
        leading=12,
        spaceBefore=2,
        spaceAfter=2,
        leftIndent=10,
    )

    in_code_block = False
    code_buffer = []

    for line in lines:
        stripped_line = line.strip()

        # Code Block Handling
        if stripped_line.startswith('```'):
            if in_code_block:
                # End of code block
                full_code = "<br/>".join(code_buffer).replace(" ", "&nbsp;")
                p = Paragraph(full_code, code_style)
                flowables.append(p)
                flowables.append(Spacer(1, 0.1 * inch))
                in_code_block = False
                code_buffer = []
            else:
                # Start of code block
                in_code_block = True
            continue
        
        if in_code_block:
            code_buffer.append(line.replace("<", "&lt;").replace(">", "&gt;"))
            continue

        # ── Playbook Line Detection (color-coded) ───────────────────────
        match = PLAYBOOK_LINE_RE.match(stripped_line)
        if match:
            formatted = _format_playbook_line(match)
            p = Paragraph(formatted, playbook_style)
            flowables.append(p)
            continue

        # Header Handling – each heading gets a unique bookmark key for TOC linking
        if stripped_line.startswith('# '):
            # H1 - Chapter
            text = stripped_line[2:]
            text = text.replace("<", "&lt;").replace(">", "&gt;")
            text = _highlight_content(text)
            
            key = f"h1_{len(flowables)}"
            # Embed anchor in text for TOC linking
            anchor_text = f'<a name="{key}"/>{text}'
            p = Paragraph(anchor_text, h1_style)
            p._bookmarkName = key
            p.keepWithNext = True 
            flowables.append(PageBreak()) # Start chapters on new page
            flowables.append(p)
            flowables.append(Spacer(1, 0.2 * inch))
        elif stripped_line.startswith('## '):
            # H2 - Section
            text = stripped_line[3:]
            text = text.replace("<", "&lt;").replace(">", "&gt;")
            text = _highlight_content(text)
            
            key = f"h2_{len(flowables)}"
            anchor_text = f'<a name="{key}"/>{text}'
            p = Paragraph(anchor_text, h2_style)
            p._bookmarkName = key
            flowables.append(p)
            flowables.append(Spacer(1, 0.1 * inch))
        elif stripped_line.startswith('### '):
            # H3 - Subsection
            text = stripped_line[4:]
            text = text.replace("<", "&lt;").replace(">", "&gt;")
            text = _highlight_content(text)
            
            p = Paragraph(text, h3_style)
            flowables.append(p)
        elif stripped_line.startswith('---'):
            flowables.append(PageBreak())
        elif stripped_line:
            # Normal text
            # Hande existing simple headers from the book conversion if any left over
            if "Table of Contents" in stripped_line and len(stripped_line) < 25:
                continue # We will generate our own TOC

            # Handle bold/italic markdown
            text = line.replace("<", "&lt;").replace(">", "&gt;")
            text = re.sub(r'\*\*(.*?)\*\*', r'<b>\1</b>', text)
            text = re.sub(r'\*(.*?)\*', r'<i>\1</i>', text)
            
            # Apply highlighting (CamelCase, Keywords, Inline IDs)
            text = _highlight_content(text)
            
            p = Paragraph(text, normal_style)
            flowables.append(p)
            flowables.append(Spacer(1, 0.05 * inch))

    return flowables

class BookmarkDocTemplate(SimpleDocTemplate):
    """
    Custom DocTemplate that:
    - Captures page numbers for sidebar bookmarks (pypdf)
    - Notifies the TableOfContents flowable for in-content clickable TOC
    """
    def __init__(self, filename, **kwargs):
        super().__init__(filename, **kwargs)
        self.bookmarks = [] # list of (level, title, page_num)

    def afterFlowable(self, flowable):
        """Registers TOC entries and captures bookmark data."""
        if isinstance(flowable, Paragraph):
            style_name = flowable.style.name
            bm_key = getattr(flowable, '_bookmarkName', None)
            if style_name == 'Heading1':
                text = flowable.getPlainText()
                self.bookmarks.append((1, text, self.page))
                if bm_key:
                    self.notify('TOCEntry', (0, text, self.page, bm_key))
            elif style_name == 'Heading2':
                text = flowable.getPlainText()
                self.bookmarks.append((2, text, self.page))
                if bm_key:
                    self.notify('TOCEntry', (1, text, self.page, bm_key))


def create_pdf_with_reportlab(markdown_path, output_path, title="The ACE Playbook", subtitle="Strategies, Insights, and Heuristics"):
    """Generates the raw PDF content using ReportLab."""
    
    with open(markdown_path, 'r', encoding='utf-8') as f:
        text = f.read()

    # Pre-process: remove the "Table of Contents" section from the markdown
    # because we will generate a real PDF TOC.
    # For simplicity, we just pass the text to the parser.
    # The parser handles skipping the specific string "Table of Contents"

    styles = getSampleStyleSheet()
    
    # Customize Styles
    styles['Title'].fontSize = 24
    styles['Title'].alignment = TA_CENTER
    styles['Heading1'].fontSize = 18
    styles['Heading1'].alignment = TA_LEFT
    styles['Heading1'].spaceBefore = 20
    styles['Heading1'].textColor = colors.darkblue
    
    styles['Heading2'].fontSize = 14
    styles['Heading2'].textColor = colors.black
    styles['Heading2'].spaceBefore = 12

    # Subtitle style (separate from Heading2 so it doesn't appear in TOC/bookmarks)
    subtitle_style = ParagraphStyle(
        'Subtitle',
        parent=styles['Heading2'],
        alignment=TA_CENTER,
        textColor=colors.grey,
    )

    # TOC styles – how entries look in the Table of Contents page
    toc_h1_style = ParagraphStyle(
        'TOCHeading1',
        parent=styles['Normal'],
        fontSize=12,
        leading=16,
        leftIndent=10,
        spaceBefore=6,
        textColor=colors.darkblue,
    )
    toc_h2_style = ParagraphStyle(
        'TOCHeading2',
        parent=styles['Normal'],
        fontSize=10,
        leading=14,
        leftIndent=30,
        spaceBefore=2,
        textColor=colors.black,
    )

    doc = BookmarkDocTemplate(output_path, pagesize=letter)
    
    elements = []
    
    # ── Title Page ────────────────────────────────────────────────────────
    elements.append(Spacer(1, 2 * inch))
    elements.append(Paragraph(title, styles['Title']))
    elements.append(Spacer(1, 0.5 * inch))
    elements.append(Paragraph(subtitle, subtitle_style))
    elements.append(PageBreak())

    # ── Table of Contents (clickable, auto-generated) ────────────────────
    toc = TableOfContents()
    toc.levelStyles = [toc_h1_style, toc_h2_style]
    elements.append(Paragraph("Table of Contents", styles['Title']))
    elements.append(Spacer(1, 0.3 * inch))
    elements.append(toc)
    elements.append(PageBreak())

    # ── Content ──────────────────────────────────────────────────────────
    content_flowables = parse_markdown_to_flowables(text, styles)
    elements.extend(content_flowables)

    # multiBuild is required for TableOfContents (needs 2 passes)
    doc.multiBuild(elements)
    
    return doc.bookmarks

def add_outlines_with_pypdf(pdf_path, bookmarks):
    """
    Adds sidebar bookmarks (outline) to an existing PDF using pypdf.
    
    Args:
        pdf_path (str): Path to the PDF generated by ReportLab.
        bookmarks (list): List of (level, title, page_num). page_num is 1-based.
    """
    reader = PdfReader(pdf_path)
    writer = PdfWriter()
    
    for page in reader.pages:
        writer.add_page(page)

    # Add bookmarks
    # Maintain a stack to handle hierarchy: [None, parent_l1, parent_l2, ...]
    # But pypdf add_outline_item returns the bookmark object which can be parent.
    
    pdf_bookmarks = {} # level -> last_bookmark_obj
    
    for level, title, page_num in bookmarks:
        page_idx = page_num - 1 # pypdf is 0-indexed
        
        parent = None
        if level > 1:
            parent = pdf_bookmarks.get(level - 1)
        
        # Add the bookmark
        # Note: reportlab page numbers might include the TOC page if we had one.
        # Here we just blindly trust the captured page number.
        if 0 <= page_idx < len(writer.pages):
            bm = writer.add_outline_item(title, page_idx, parent=parent)
            pdf_bookmarks[level] = bm
        else:
            print(f"Warning: Bookmark '{title}' points to invalid page {page_idx}")

    # Overwrite the file
    with open(pdf_path, "wb") as f:
        writer.write(f)

def convert_playbook_to_pdf(markdown_source, pdf_output, title="The ACE Playbook", subtitle="Strategies, Insights, and Heuristics"):
    print(f"\n📄 Converting Markdown to PDF: {markdown_source} -> {pdf_output}")
    
    try:
        # 1. Generate PDF with ReportLab and capture bookmark data
        bookmarks = create_pdf_with_reportlab(markdown_source, pdf_output, title=title, subtitle=subtitle)
        print(f"   - Generated raw PDF with {len(bookmarks)} sections.")
        
        # 2. Add Sidebar Outlines with pypdf
        add_outlines_with_pypdf(pdf_output, bookmarks)
        print("   - Added sidebar bookmarks.")
        
        print("✅ PDF Generation Complete.")
        return True
    except PermissionError:
        print(f"❌ PERMISSION ERROR: Could not write to '{pdf_output}'.")
        print("   Please close the file if it is open in a PDF viewer and try again.")
        return False
    except Exception as e:
        print(f"❌ PDF Generation Failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    # Test run
    source = "logs/phase3_batch_run/final_playbook.txt"
    output = "logs/phase3_batch_run/ace_playbook_v2.pdf"
    if os.path.exists(source):
        convert_playbook_to_pdf(source, output)
    else:
        print(f"Source file {source} not found for testing.")
