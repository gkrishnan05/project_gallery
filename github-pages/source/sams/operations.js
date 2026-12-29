const procedures = {
  add_airplane: ['airlineID','tail_num','seat_capacity','speed','locationID','plane_type','maintenanced','model','neo'],
  add_airport: ['airportID','airport_name','city','state','country','locationID'],
  add_person: ['personID','first_name','last_name','locationID','taxID','experience','miles','funds'],
  grant_or_revoke_pilot_license: ['personID','license'],
  offer_flight: ['flightID','routeID','support_airline','support_tail','progress','next_time','cost'],
  flight_landing: ['flightID'],
  flight_takeoff: ['flightID'],
  passengers_board: ['flightID'],
  passengers_disembark: ['flightID'],
  assign_pilot: ['flightID','personID'],
  recycle_crew: ['flightID'],
  retire_flight: ['flightID'],
  simulation_cycle: []
};
const views = ['flights_in_the_air','flights_on_the_ground','people_in_the_air','people_on_the_ground','route_summary','alternative_airports'];
const $ = id => document.getElementById(id);
const label = name => name.replaceAll('_',' ').replace(/\b\w/g, c => c.toUpperCase());
const proc = $('procSelect'), view = $('viewSelect');
const params = $('paramContainer'), run = $('runProcBtn'), fetchBtn = $('runViewBtn');
function options(select, values) {
  values.forEach(value => select.add(new Option(label(value), value)));
}
options(proc, Object.keys(procedures));
options(view, views);
function showTab(isProcedure) {
  [['procedureTab','procedurePanel',isProcedure],['viewTab','viewPanel',!isProcedure]].forEach(([tab,panel,active]) => {
    $(tab).setAttribute('aria-selected', String(active));
    $(tab).tabIndex = active ? 0 : -1;
    $(panel).hidden = !active;
  });
}
$('procedureTab').addEventListener('click', () => showTab(true));
$('viewTab').addEventListener('click', () => showTab(false));
document.querySelector('.tabs').addEventListener('keydown', e => {
  if (!['ArrowLeft','ArrowRight','Home','End'].includes(e.key)) return;
  e.preventDefault();
  const chooseProcedure = e.key === 'Home' || (e.key !== 'End' && e.target.id === 'viewTab');
  showTab(chooseProcedure);
  $(chooseProcedure ? 'procedureTab' : 'viewTab').focus();
});
function message(container, text, kind = 'empty') {
  const p = document.createElement('p');
  p.className = kind;
  p.textContent = text;
  container.replaceChildren(p);
}
proc.addEventListener('change', () => {
  params.replaceChildren();
  run.disabled = !proc.value;
  $('procHint').textContent = !proc.value ? 'Choose an operation to see its parameters.' :
    procedures[proc.value].length ? 'Enter the required parameters below.' : 'This procedure requires no parameters.';
  message($('outputContainer'), 'Run a procedure to see its response here.');
  if (!proc.value) return;
  procedures[proc.value].forEach(key => {
    const group = document.createElement('div');
    const lbl = document.createElement('label');
    const input = document.createElement('input');
    input.id = 'param-' + key;
    input.name = key;
    input.required = true;
    input.type = 'text';
    lbl.htmlFor = input.id;
    lbl.textContent = label(key);
    group.append(lbl, input);
    params.append(group);
  });
});
$('procedureForm').addEventListener('submit', async e => {
  e.preventDefault();
  const procedure_name = proc.value;
  if (!procedure_name) return;
  const inputs = [...params.querySelectorAll('input')].map(input => input.value);
  const out = $('outputContainer');
  run.disabled = true; proc.disabled = true;
  message(out, 'Running procedure…', 'message');
  try {
    const res = await fetch('/procedure', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({procedure_name, inputs})});
    if (!res.ok) throw new Error(await res.text() || 'Request failed (' + res.status + ')');
    const result = await res.json();
    const pre = document.createElement('pre');
    pre.textContent = JSON.stringify(result, null, 2);
    out.replaceChildren(pre);
  } catch (err) { message(out, 'Procedure failed: ' + err.message, 'message error'); }
  finally { proc.disabled = false; run.disabled = !proc.value; }
});
view.addEventListener('change', () => {
  fetchBtn.disabled = !view.value;
  $('viewHeading').textContent = view.value ? label(view.value) : 'View results';
  $('rowCount').textContent = 'Database records appear below.';
  message($('viewContainer'), 'Fetch a view to see its records here.');
});
$('viewForm').addEventListener('submit', async e => {
  e.preventDefault();
  const selected = view.value;
  if (!selected) return;
  const out = $('viewContainer');
  fetchBtn.disabled = true; view.disabled = true;
  message(out, 'Fetching records…', 'message');
  try {
    const res = await fetch('/view/' + encodeURIComponent(selected));
    if (!res.ok) throw new Error(await res.text() || 'Request failed (' + res.status + ')');
    const {columns, data} = await res.json();
    $('rowCount').textContent = data.length + (data.length === 1 ? ' record' : ' records');
    if (!data.length) { message(out, 'No records returned.'); return; }
    const table = document.createElement('table');
    const head = table.createTHead().insertRow();
    columns.forEach(col => {
      const th = document.createElement('th');
      th.scope = 'col'; th.textContent = col; head.append(th);
    });
    const body = table.createTBody();
    data.forEach(row => {
      const tr = body.insertRow();
      columns.forEach(col => { tr.insertCell().textContent = row[col] == null ? '—' : String(row[col]); });
    });
    out.replaceChildren(table);
  } catch (err) { message(out, 'View request failed: ' + err.message, 'message error'); }
  finally { view.disabled = false; fetchBtn.disabled = !view.value; }
});
