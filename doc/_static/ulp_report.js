/* NPSR ULP report viewer. Takes the JSON that the `ulp-report` directive
 * (doc/conf.py) inlines into #ulp-data and prints it with DataTables.
 *
 * The payload is a render manifest (python/testing/report.py did every
 * format, ratio, mean and sort-key): each record is one table row, a scored
 * call of a test, with display strings for text and numeric fields for
 * sorting. Filtering is by facet pills above the table; a row click expands
 * the detail the manifest already carries: the worst offenders, and the
 * inputs outside the limits if there are any.
 */

"use strict";

const FACETS = ["operation", "target", "fma", "dtype", "accuracy", "status"];

/* A right-aligned monospace numeric column: sort by `numField`, show the
 * precomputed display string in `dispField`. */
const numCol = (title, numField, dispField) => ({
  title, className: "mono", data: { _: dispField, sort: numField, type: numField },
});

const COLUMNS = [
  { title: "test", data: "test" },
  { title: "op", data: "operation" },
  { title: "target", data: "target" },
  { title: "fma", data: "fma",
    render: { display: (v) => `<span class="badge fma">${v}</span>` } },
  { title: "dtype", data: "dtype" },
  { title: "max error", name: "maxErr", data: "maxErrNum", className: "dt-center",
    render: { display: (v, type, d) =>
      `<div class="bar-wrap"><span class="mono">${d.maxErr}</span>` +
      `<span class="bar"><i class="${d.barOver ? "over" : ""}" ` +
      `style="width:${Math.min(100, d.barPct)}%"></i></span>` +
      `<span class="of">/ ${d.bound} ${d.accuracy}</span></div>` } },
  numCol("mean", "meanNum", "mean"),
  numCol("misrounded", "nMisrounded", "misrounded"),
  numCol("over", "nOver", "over"),
  numCol("outside", "nOutside", "outside"),
  { title: "status", data: "status",
    render: { display: (v) =>
      `<span class="badge ${v}">${v === "pass" ? "✓ pass" : "✗ fail"}</span>` } },
];

/* ---- facet pills (above the table; DataTables keeps a clean header) ---- */

function buildFilters(payload, table) {
  const box = document.getElementById("ulp-filters");
  box.replaceChildren();
  const active = {};
  for (const f of FACETS) active[f] = new Set(payload.filter_by[f]);
  table.search.fixed("facets", (_, row) => FACETS.every((f) => active[f].has(row[f])));

  for (const f of FACETS) {
    const pills = document.createElement("div");
    pills.className = "pills";
    for (const v of payload.filter_by[f]) {
      const pill = document.createElement("button");
      pill.type = "button";
      pill.className = "pill";
      pill.textContent = v;
      pill.setAttribute("aria-pressed", "true");
      pill.addEventListener("click", () => {
        active[f].has(v) ? active[f].delete(v) : active[f].add(v);
        pill.setAttribute("aria-pressed", String(active[f].has(v)));
        table.draw();
      });
      pills.append(pill);
    }
    const facet = document.createElement("div");
    facet.className = "facet";
    const name = document.createElement("span");
    name.className = "name";
    name.textContent = f;
    facet.append(name, pills);
    box.append(facet);
  }
}

/* ---- expandable detail, built from the row ---- */

/* value on top, IEEE bits under it (old two-line layout keeps columns narrow). */
const operand = (o) => `<span class="v">${o.text}</span><span class="bits">${o.bits}</span>`;

function elementsHTML(title, elements) {
  if (!elements.length) return "";
  /* a line per output; the inputs span them */
  const rows = elements.map((o) => o.outputs.map((out, i) =>
    `<tr class="${o.over ? "over" : ""}">` +
    (i ? "" : `<td rowspan="${o.outputs.length}">${o.x.map((v) => `<span class="arg">${operand(v)}</span>`).join("")}</td>`) +
    `<td>${operand(out.actual)}</td><td>${operand(out.expected)}</td>` +
    `<td class="num">${out.residual}</td><td class="num">${out.error}</td></tr>`).join("")).join("");
  return (
    `<div class="sub-h">${title}</div>` +
    `<table class="sub"><thead><tr><th>x</th><th>actual</th>` +
    `<th>expected</th><th class="num">residual</th><th class="num">error</th></tr></thead>` +
    `<tbody>${rows}</tbody></table>`
  );
}

const detailHTML = (d) =>
  elementsHTML("worst offenders", d.offenders) +
  elementsHTML("outside the limits", d.outsiders);

function show(payload) {
  document.getElementById("ulp-meta").textContent =
    `seed ${payload.seed} · ${new Date(payload.created * 1000).toLocaleString()}`;

  const table = new DataTable("#ulp-grid", {
    data: payload.records,
    columns: COLUMNS,
    order: { name: "maxErr", dir: "desc" },
    paging: false, // render every row (print- and find-friendly)
    // the table alone, without DataTables' search box and paging controls
    layout: { topStart: null, topEnd: null, bottomStart: null, bottomEnd: null },
    // a row click toggles its detail, a child row under it
    createdRow: (tr, d) => tr.addEventListener("click", () => {
      const row = table.row(tr);
      row.child.isShown() ? row.child.hide() : row.child(detailHTML(d), "detail").show();
    }),
  });
  buildFilters(payload, table);
}

show(JSON.parse(document.getElementById("ulp-data").textContent));
