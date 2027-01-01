import pathlib

from docutils import nodes
from sphinx.util.docutils import SphinxDirective

project = "NumPy SIMD Routines"

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosectionlabel",
    "sphinx.ext.autosummary",
]

root_doc = "index"
exclude_patterns = ["_build"]

myst_heading_anchors = 3
autosectionlabel_prefix_document = True

# Theme and options follow NumPy's doc/source/conf.py.
html_theme = "pydata_sphinx_theme"
html_theme_options = {
    "github_url": "https://github.com/numpy/numpy-simd-routines",
    "collapse_navigation": True,
    "header_links_before_dropdown": 6,
    "navbar_end": ["search-button", "theme-switcher", "navbar-icon-links"],
    "navbar_persistent": [],
    # The ULP report table needs the width.
    "secondary_sidebar_items": {
        "**": ["page-toc", "edit-this-page", "sourcelink"],
        "testing/ulp-report": [],
    },
}
html_static_path = ["_static"]
html_css_files = ["npsr.css"]
html_context = {"default_mode": "light"}
html_copy_source = False

autodoc_default_options = {"members": True, "undoc-members": True}


ULP_REPORT_HTML = """\
<div class="ulp-report">
<p id="ulp-meta" class="meta"></p>
<section id="ulp-filters" class="filters"></section>
<table id="ulp-grid" class="row-border nowrap"></table>
<script type="application/json" id="ulp-data">{data}</script>
</div>
"""


class UlpReport(SphinxDirective):
    """``ulp-report``: render the JSON report the test suite writes."""

    required_arguments = 1

    def run(self):
        rel, path = self.env.relfn2path(self.arguments[0])
        # Rebuild the page whenever the report changes, appears or goes away.
        self.env.note_dependency(rel)
        try:
            text = pathlib.Path(path).read_text()
        except FileNotFoundError:
            note = nodes.note()
            note += nodes.paragraph(
                text=f"No {rel} yet: run spin test, then spin docs again."
            )
            return [note]
        # "</" inside JSON strings would close the inline script tag early.
        data = text.replace("</", "<\\/")
        return [nodes.raw("", ULP_REPORT_HTML.format(data=data), format="html")]


def add_ulp_viewer(app, pagename, templatename, context, doctree):
    """Load the viewer only on the pages that embed a report."""
    if 'id="ulp-data"' not in context.get("body", ""):
        return
    app.add_css_file("datatables/dataTables.dataTables.min.css")
    app.add_css_file("ulp_report.css")
    app.add_js_file("datatables/dataTables.min.js", loading_method="defer")
    app.add_js_file("ulp_report.js", loading_method="defer")


def setup(app):
    app.add_directive("ulp-report", UlpReport)
    app.connect("html-page-context", add_ulp_viewer)
