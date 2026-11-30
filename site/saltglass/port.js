import init, {extract, inspect} from './engine/pkg/saltglass_reader.js?v=contact1';
import {paintCourseChart,runCrossing} from './piloting.js?v=lookout1';

const $ = selector => document.querySelector(selector);
const log = "From the landing field at Saltglass Reach you can usually see two moons. For the third, stand on the mail shed step and look through the gap in the cliffs. Iona Vale chalked the spot for visitors. She renews the mark whenever it rains.\n\nVale captains the Kestrel for the Brackwater Packet Company. This morning she brought the company’s new tide tables over from Low Bell, along with one passenger. The tables say the mail road stays dry until noon. The passenger walked in at eleven with his boots full of water.";
const dispatch = 'Iona Vale brought the Kestrel in from Low Bell for the Brackwater Packet Company. Landed at the west berth: one passenger, one case of tide tables. Outward mail held for the eleven o’clock sounding.';
let arrivalCopy = dispatch;
const portHistory = 'At low water, the mail road runs straight across the salt. At high water, its white posts mark the channel to the west berth. The Brackwater Packet Company pays the lighthouse keeper out of the road tolls.';
const berthNews = {
  open: 'The tide table gives the mail cart until noon. A passenger walked in at eleven and is drying his socks on the radio. The clerk has put the dispatch on the board.',
  accepted: 'Captain Vale has the Kestrel facing out. The clerk has laid both notices on the counter with an ink bottle on each corner. The passenger has drawn a wet line across yesterday’s table with one finger.',
  loaded: 'The mail is aboard the Kestrel. Captain Vale has left the corrected sounding on the bridge. She recommends the west channel. No one has sounded the old cut this morning.',
  delivered: 'A wire from Low Bell hangs from the nail where the tide table used to be: “Mail received. One pair of socks left on your radio. Kindly send by next packet.”'
};
const routes = {
  west: {
    name: 'West channel',
    track: 'Saltglass Reach → West buoy → Low Bell',
    sounding: 'Notice 42 sends the Kestrel by the west channel.',
    underway: 'The lamps carry the Kestrel past the west bar with a fathom to spare. Low Bell answers on the landing frequency.',
    arrival: 'The mail clerk meets the Kestrel at the quay. The bags make the afternoon sorting.',
    reply: '“You’ve caught the outgoing sacks. Wait here while I get your receipt stamped.”'
  },
  cut: {
    name: 'Old cut',
    track: 'Saltglass Reach → Cut buoy → Low Bell',
    sounding: 'Notice 42 gives no sounding for the old cut.',
    underway: 'The old cut shoals before the turn. Vale backs into the channel and follows the lamps around the bar.',
    arrival: 'The Kestrel comes in after the afternoon sorting. The clerk signs for the bags and puts them aside for the morning.',
    reply: '“The mail cart’s gone. I’ll keep your bags dry and put them on the first run tomorrow.”'
  }
};
const flightPositions=['approach','crossing','returning'];
const catalog = {
  vessels: ['Vessel register', 0, 'The brass roll carries the names of hulls licensed at Low Bell. Once it is seated in the reader, the clerk can enter the Kestrel as a vessel on an incoming slip. A visiting ship has to wait until someone cuts a groove for her.'],
  neural:['Survey receiver',1,'Survey crews take this set to ports that have never filed a register. The operator supplies the kinds of names to listen for. The first sounding brings the GLiNER-small-v2 cartridge aboard. After that the ship does its own listening.'],
  tide:['Tide comparator',2,'Two recording heads take the same wire. Where their readings differ the machine divides the tape, leaving the clerk two entries to settle by hand. Both heads can agree on a bad reading.'],
  pilot: ['Harbor pilot', 3, 'A common fitting on the Low Bell packets. The pilot consults the port index before taking a reading from the context drum. It can settle a familiar signature even when the rest of the wire is garbled.'],
  crf: ['Context drum', 4, 'This early context drum works from a set of hand-cut rules. A word on either side of a signature can change the reading. Clerks keep the surrounding sentence on file for just this reason.'],
  registry: ['Port gazetteer', 5, 'The drum has a groove for every name on the port list. Captain Vale acquired a second groove under her surname after the packet office tired of sending her mail back unsigned.'],
  heuristic: ['Wire sorter', 6, 'A cheap mail-room set that takes its bearings from capitals and nearby words. It gives a fair account of a typed wire. The old relay at Low Bell sends everything in lower case.'],
  patterns: ['Mail shutter', 7, 'The mail office uses this fitting to pick dates and addresses out of incoming wires. A shutter blanks the marked passages when the clerk makes a copy for the public board.']
};
const readers = ['pilot','crf','registry','heuristic','patterns'];
const benchCards = {
  pilot: ['Bridge crossfeed','Raw CRF','Crossfeed','Iona Vale at Low Bell. Mail iona@example.org.'],
  crf: ['Context drum','Landing log','Sounding','Iona Vale painted a white mark on the step for visitors.','🌙 Iona Vale sounded the west berth.'],
  registry: ['Alias index','Full signature','Surname only','Iona Vale reached Low Bell.','Vale reached Low Bell.'],
  heuristic: ['Wire receiver','Typescript','Carbon copy','Dr. Alice Smith arrived in Paris.','dr. alice smith arrived in paris.'],
  patterns: ['Mail shutter','Incoming wire','Public copy','Send the May 12, 2026 sounding to iona@example.org.'],
  vessels: ['West berth · Harbor pilot','Register out','Register in',dispatch]
};
let benchSide=0, useNotice=false;
let readerFailed=false;
const key = 'anno.saltglass.v1';
let saved;
try { saved = JSON.parse(localStorage.getItem(key)); } catch {}
const state = {
  reader: readers.includes(saved?.reader) ? saved.reader : 'pilot',
  vessels: saved?.vessels === true,
  mission: ['accepted','loaded','delivered'].includes(saved?.mission) ? saved.mission : 'open',
  notice: saved?.notice==='amended'?'amended':'posted',
  amendment: readers.includes(saved?.amendment)?saved.amendment:null,
  filing: saved?.filing?.notice==='42' && Array.isArray(saved.filing.entities) ? saved.filing : null,
  receipt: saved?.receipt===true,
  sample: log,
  position: ['saltglass','choose','low-bell',...flightPositions].includes(saved?.position)
    ? saved.position : saved?.away === true ? 'approach' : 'saltglass',
  route: Object.hasOwn(routes,saved?.route) ? saved.route : null,
  flight: flightPositions.includes(saved?.position) ? saved.flight : null
};
if(state.position==='choose' && state.mission!=='loaded' ||
   state.position==='crossing' && (state.mission!=='loaded' || !state.route) ||
   ['low-bell','returning'].includes(state.position) && (state.mission!=='delivered' || !state.route)){
  state.position='saltglass';
}
let screen = 'log', selected = state.reader, ready = false, labResult = null;
let crossing;
let experiment = 'mentions';
let surveyCutoff=0.5;
let surveyLabels='person, vessel, location, organization';
const notices = {
  posted: {number:'41', text:'14 May 2026 · Tide office forecast for 15 May. Mail road passable until noon. Hold the Kestrel at Saltglass Reach for the Low Bell carts.'},
  amended: {number:'42', text:'15 May 2026 · 11:00. 🌙 Iona Vale sounded the west berth. She found two feet of water over the mail road. Load the bags here and send the Kestrel to Low Bell by the west channel.'}
};
const experiments = {
  neural:['Neural survey · GLiNER','🌙 Iona Vale sounded the west berth. She reports the mail road underwater. Send the Kestrel by the Low Bell channel.'],
  tide:['Tide comparator · CRF / HMM','🌙 Low Bell, third watch. Captain Iona Vale of the Brackwater Packet Company took the Kestrel through Fox Cut. At Saltglass Reach, Mara Fox signed for the tide book. Her receipt lists one missing page.'],
  mentions:['Mentions', log],
  compare:['Compare readers', '🌙 Iona Vale reached Low Bell. Contact iona@example.org on May 12, 2026.'],
  links:['Linked mentions', 'Iona Vale sailed to Low Bell. Iona Vale returned to Saltglass Reach.'],
  relations:['Relation candidates', 'Iona Vale founded Brackwater Packet Company.'],
  brat:['Standoff manifest (.ann)', '🌙 Iona Vale reached Low Bell.'],
  conll:['Token manifest (BIO)', 'Iona Vale reached Low Bell.'],
  redact:['Redact contacts', 'Reach the fictional harbor clerk at iona@example.org.']
};
function save() {
  const {sample,...progress}=state;
  try { localStorage.setItem(key,JSON.stringify(progress)); } catch {}
}
function el(tag,text,cls) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}
function action(name,fn) { const node=el('button',name); node.onclick=fn; return node; }
function read(text,reader=state.reader,vessels=state.vessels) {
  return JSON.parse(extract(text,reader,vessels));
}
function category(label) {
  return ({PER:'person',PERSON:'person',ORG:'organization',ORGANIZATION:'organization',
    LOC:'place',LOCATION:'place',GPE:'place',VESSEL:'vessel'})[label.toUpperCase()] || label.toLowerCase();
}
function annotated(text,entities,compact=false,showEntry=false) {
  const part=el('div'); const detail=el('output',undefined,'span-detail'); const chars=Array.from(text);
  let paragraph=el('p'), cursor=0;
  part.append(paragraph);
  function plain(string) {
    string.split('\n\n').forEach((piece,i)=>{
      if(i) {paragraph=el('p');part.append(paragraph);}
      paragraph.append(piece);
    });
  }
  // Nested entities still appear in the JSON export. Draw the longest span first.
  for(const e of [...entities].sort((a,b)=>a.start-b.start || b.end-a.end)) {
    if(e.start<cursor || e.end>chars.length || e.end<=e.start) continue;
    plain(chars.slice(cursor,e.start).join(''));
    const type=category(e.label);
    const mark=el('mark',chars.slice(e.start,e.end).join(''),type);
    const reveal=()=>{
      part.querySelector('[aria-pressed="true"]')?.setAttribute('aria-pressed','false');
      mark.setAttribute('aria-pressed','true');
      detail.textContent=compact?e.text+' · '+type:e.text+' · '+type+' · characters ['+e.start+', '+e.end+')'+(Number.isFinite(e.score)?' · model score '+e.score.toFixed(2):'');
      if(showEntry && e.source){
        const book=e.rule==='lexicon:Saltglass port registry'
          ? (type==='vessel'?'Vessel register':'Port gazetteer')
          : e.source;
        detail.append(el('small','Filed by '+book));
      }
    };
    mark.setAttribute('aria-pressed','false');mark.tabIndex=0;mark.setAttribute('role','button');mark.onclick=reveal;
    mark.onkeydown=event=>{if(event.key==='Enter'||event.key===' '){event.preventDefault();reveal();}};
    mark.title=type;mark.setAttribute('aria-label',mark.textContent+', '+type);
    paragraph.append(mark);cursor=e.end;
  }
  plain(chars.slice(cursor).join(''));
  const legend=el('div');
  for(const t of new Set(entities.map(e=>category(e.label)))) legend.append(el('span',t,'key '+t));
  part.append(legend,detail);
  return part;
}
let readerModule;
let labWorker = null;
let pending = false;

function cancelAnalysis() {
  if(pending){
    labWorker.terminate();
    labWorker=null;
    pending=false;
  }
}

function showTideTape(result,text,report){
  const spans=new Map();
  for(const reading of report.readings){
    for(const entity of reading.entities){
      const key=entity.start+'-'+entity.end;
      if(!spans.has(key))spans.set(key,{...entity,labels:{}});
      spans.get(key).labels[reading.reader]=entity.label;
    }
  }
  const rows=[...spans.values()].sort((a,b)=>a.start-b.start || b.end-a.end);
  const tape=el('table',undefined,'tide-tape');
  const header=tape.createTHead().insertRow();
  for(const title of ['Marked span',...report.readings.map(r=>r.name)]){
    const th=el('th',title);th.scope='col';header.append(th);
  }
  const body=tape.createTBody();
  let differences=0;
  for(const span of rows){
    const tr=body.insertRow();
    const marks=report.readings.map(r=>span.labels[r.reader]);
    if(marks[0]!==marks[1]){differences++;tr.className='split-reading';}
    const name=el('th',span.text);name.scope='row';
    name.append(el('small','['+span.start+', '+span.end+')'));tr.append(name);
    for(const mark of marks)tr.append(el('td',mark?category(mark):'—',mark?category(mark):''));
  }
  if(rows.length){
    const caption=tape.createCaption();caption.textContent='Comparison tape · '+differences+' split '+(differences===1?'reading':'readings');
    result.append(tape,el('p','— means the head left that character range unmarked.','small'));
  }else result.append(el('p','Blank tape. Neither head marked a name in this dispatch.'));
  for(const r of report.readings){
    const strip=el('details');
    const timing=r.inference_ms<0.1?'<0.1':r.inference_ms.toFixed(1);
    strip.append(el('summary',r.name+' tape · '+r.entities.length+' marks · '+timing+' ms'),annotated(text,r.entities));
    result.append(strip);
  }
  const source=el('a','Cartridge record · '+report.revision.slice(0,8));source.href='https://huggingface.co/'+report.repository+'/tree/'+report.revision;
  source.target='_blank';source.rel='noopener';result.append(source);
}

function showAnalysis(result,text,report){
  result.replaceChildren();
  if(report.experiment==='tide'){
    showTideTape(result,text,report);
  } else if(report.entities){
    const summary=report.experiment==='neural'?'GLiNER · '+report.entities.length+(report.entities.length===1?' return':' returns')+' · '+report.scan_ms+' ms':report.entities.length+' mentions';
    result.append(el('p',summary,'small'),annotated(text,report.entities,false,true));
    if(report.baseline){
      const comparison=el('details');
      comparison.append(el('summary','Compare '+catalog[report.baseline_reader][0]+' · '+report.baseline.length+' returns'),annotated(text,report.baseline));
      result.append(comparison);
    }
  } else if(report.readers){
    showReaderComparison(result,text,report.readers);
  } else if('manifest' in report){
    result.append(el('pre',report.manifest || 'No records in this manifest.','manifest'));
  } else if(report.experiment==='redact'){
    result.append(el('p','Pattern-based redaction · review before sharing','small'),el('p',report.redacted));
  } else {
    const links=report.experiment==='links';
    result.append(el('p',links?'Rule-based links among detected mentions':'Heuristic candidates · founded, works for, located in','small'));
    if(!report.groups.length){
      result.append(el('p',links?'No repeated mentions linked.':'No matching relation found.'));
      if(state.reader!=='registry'){
        result.append(action('Fit port gazetteer and rerun',()=>{
          state.reader='registry';labResult=null;save();draw(true);$('#heading').focus();
          $('#signal').textContent='Anno WebAssembly · '+catalog.registry[0];
        }));
      }
    }
    for(const row of report.groups){
      result.append(el('p',links?row.map(m=>m.text+' ['+m.start+', '+m.end+')').join(' ↔ '):[row.head,row.predicate,row.tail].join(' → ')));
    }
  }
}

function showReaderComparison(result,text,readings){
  const byRange=new Map();
  for(const [reader,entities] of Object.entries(readings)){
    for(const span of entities){
      const key=span.start+'-'+span.end;
      if(!byRange.has(key))byRange.set(key,{span,labels:new Map()});
      const labels=byRange.get(key).labels;
      if(!labels.has(reader))labels.set(reader,new Set());
      labels.get(reader).add(category(span.label));
    }
  }
  const rows=[...byRange.values()].sort((a,b)=>a.span.start-b.span.start || b.span.end-a.span.end);
  const source=el('details',undefined,'comparison-source');
  source.append(el('summary','Source passage'),el('p',text));
  result.append(source);
  if(!rows.length){result.append(el('p','None of the five readers marked this passage.'));return;}
  const tape=el('table',undefined,'reader-tape');
  tape.createCaption().textContent='Reader results by character range';
  const header=tape.createTHead().insertRow();
  for(const title of ['Marked span','Readings']){
    const th=el('th',title);th.scope='col';header.append(th);
  }
  const body=tape.createTBody();
  for(const {span,labels} of rows){
    const row=body.insertRow();
    const name=el('th',span.text);name.scope='row';
    name.append(el('small','['+span.start+', '+span.end+')'));row.append(name);
    const groups=new Map();
    for(const reader of Object.keys(readings)){
      const label=[...(labels.get(reader) ?? [])].sort().join(' / ') || 'Unmarked';
      if(!groups.has(label))groups.set(label,[]);
      groups.get(label).push(catalog[reader][0]);
    }
    const cell=row.insertCell();
    if(groups.size>1)row.className='split-reading';
    for(const [label,names] of groups){
      const line=el('div',undefined,'comparison-reading');
      line.append(el('strong',label,label),el('span',names.join(', ')));cell.append(line);
    }
  }
  result.append(tape,el('p','Each row compares the same character range. Unmarked means that reader left the range unmarked.','small'));
}
function arrivalSlip(entities){
  const sheet=el('section',undefined,'ledger-sheet');
  const header=el('div',undefined,'slip-head');
  const name=arrivalCopy===dispatch?'West berth · arrivals':'West berth · clerk’s\u00a0copy';
  const edit=action('Amend slip',()=>{
    const form=el('form',undefined,'slip-edit');
    const label=el('label','Clerk’s copy · this visit');label.htmlFor='arrival-copy';
    const input=el('textarea');input.id=label.htmlFor;input.rows=4;input.maxLength=480;
    input.required=true;input.value=arrivalCopy;
    const file=el('button','Read amended slip');file.type='submit';
    const enable=()=>{file.disabled=!input.value.trim();};input.oninput=enable;enable();
    const cancel=action('Cancel',()=>{form.remove();reading.hidden=false;edit.hidden=false;edit.focus();});
    cancel.type='button';
    form.onsubmit=event=>{
      event.preventDefault();
      if(!input.value.trim())return;
      arrivalCopy=input.value;draw();$('#amend-slip').focus();
    };
    form.append(label,input,file,cancel);
    if(arrivalCopy!==dispatch){
      const restore=action('Use original',()=>{input.value=dispatch;enable();input.focus();});
      restore.type='button';form.append(restore);
    }
    reading.hidden=true;edit.hidden=true;sheet.append(form);input.focus();
  });
  edit.id='amend-slip';edit.setAttribute('aria-label','Amend slip');edit.disabled=!ready;
  const reading=annotated(arrivalCopy,entities,true,true);
  header.append(el('strong',name,'bench-label'),edit);sheet.append(header,reading);
  return sheet;
}

function compareRegister(text, fitted, current){
  const comparison=el('details');
  comparison.id='register-comparison';
  comparison.append(el('summary','Compare register out and in'));
  comparison.ontoggle=()=>{
    if(!comparison.open || comparison.children.length>1)return;
    const results=el('dl');
    for(const installed of [false,true]){
      const reading=installed===fitted?current:read(text,'pilot',installed);
      const vessels=reading.filter(row=>category(row.label)==='vessel');
      const result=el('dd');
      if(vessels.length===0)result.textContent='No vessel detected';
      for(const vessel of vessels){
        result.append(el('strong',vessel.text),el('small','characters ['+vessel.start+', '+vessel.end+')'));
      }
      results.append(el('dt',installed?'Register in':'Register out'),result);
    }
    comparison.append(results);
  };
  return comparison;
}
function draw(rerun=false) {
  cancelAnalysis();
  const content=$('#content');content.replaceChildren();
  const docked=state.position==='saltglass';
  const atLowBell=state.position==='low-bell';
  $('#port').hidden=!docked;
  $('#low-bell-port').hidden=!atLowBell;
  $('#orbit').hidden=docked || atLowBell;
  $('#harbor-call').textContent={
    open:'Mail road flooded · use west berth',
    accepted:'West berth · Kestrel awaiting dispatch',
    loaded:'Mail aboard · Low Bell next',
    delivered:'Low Bell · Mail received'
  }[state.mission];
  const contact=$('#berth-contact');
  const underway=flightPositions.includes(state.position);
  contact.disabled=!docked;
  contact.hidden=underway;
  $('#contact-label').textContent=underway?'Target':'Berth contact';
  $('#target-contact').hidden=!underway;
  contact.setAttribute('aria-label',docked?'Kestrel, open west berth ledger':'Kestrel');
  $('#ship-reader').textContent=catalog[state.reader][0];
  sprite($('#fitted-icon'),catalog[state.reader][1]);
  const circuits=[['#reader-line',ready,'Reader online','Reader offline'],['#register-line',state.vessels,'Hull roll fitted','Hull roll out']];
  for(const [id,active,on,off] of circuits){
    const line=$(id);line.dataset.active=String(active);line.textContent=active?on:off;
  }
  $('#port-fix').textContent={
    saltglass:'West berth',approach:'Saltglass approach',choose:'Bound for Low Bell',
    crossing:routes[state.route]?.name,'low-bell':'Low Bell quay',returning:'Bound for Saltglass'
  }[state.position];
  $('#ship-cargo').textContent=state.mission==='loaded'?'Low Bell mail':'Empty';
  $('#ship-rail').dataset.docked=String(docked || atLowBell);
  $('#ship-rail').dataset.outbound=String(underway);
  $('#velocity-line').hidden=!underway;
  if(atLowBell){
    const vista=$('#lowbell-vista');
    if(!vista.hasAttribute('src'))vista.src='assets/low-bell.webp?v=quay1';
    const result=routes[state.route];
    $('#lowbell-call').textContent='Mail received · '+result.name;
    $('#quay-outcome').textContent=result.arrival;
    $('#quay-dialog-copy').textContent=result.arrival;
    $('#quay-dialog-line').textContent=result.reply;
    $('#quay-export').disabled=!ready;
    return;
  }
  if(!docked){
    drawFlight();
    return;
  }
  $('#heading').textContent=({log:'Saltglass Reach',ledger:'Port ledger',lab:'Reader lab',board:'Mission BBS'})[screen];
  $('#port-report').hidden=screen!=='log';
  document.querySelectorAll('[data-screen]').forEach(b=>b.setAttribute('aria-current',String(b.dataset.screen===screen)));
  $('#landing-tab').hidden=screen==='log';
  $('#export').hidden=screen==='log';
  $('#export').onclick=exportPortLog;
  const dispatchAvailable=['accepted','loaded'].includes(state.mission) || state.receipt;
  $('#export').disabled=!ready || (screen==='board' && !dispatchAvailable);
  const formatLabel = {brat:'Download .ann',conll:'Download BIO'};
  $('#export').textContent=screen==='board'?(state.receipt?'Export receipt':'Export dispatch'):(screen==='lab' && formatLabel[experiment])||'Export log';
  if(screen==='log'){
    const readPassage=action('Read a passage',()=>{
      screen='lab';experiment='mentions';labResult=null;draw();$('#sample').focus();
    });
    readPassage.className='passage-entry';
    content.append(readPassage,el('p',portHistory,'port-prose'),el('p',berthNews[state.mission],'port-prose'));
  }
  if(screen==='ledger'){
    const entities=ready?read(arrivalCopy,'pilot',state.vessels):[];
    if(ready)content.append(compareRegister(arrivalCopy,state.vessels,entities));
    content.append(arrivalSlip(entities));
    const entry=el('div',undefined,'hull-entry');
    const hull=entities.find(row=>category(row.label)==='vessel');
    const prefix=arrivalCopy===dispatch?'Kestrel · ':'';
    const lookup=hull?hull.text+' · registered vessel':prefix+'no hull entry';
    entry.append(el('span',ready?lookup:prefix+(readerFailed?'reader unavailable':'reader starting')));
    const view=action('View in Outfitter',()=>openShop('vessels'));
    view.id='view-register';entry.append(view);content.append(entry);
    content.append(el('p','Harbor pilot · vessel register '+(state.vessels?'fitted':'out'),'small'));
    if(ready){
      const ledger=el('details',undefined,'watch-ledger');
      ledger.append(el('summary','Watch ledger · trace the captain'));
      ledger.ontoggle=()=>{
        if(!ledger.open || ledger.children.length>1)return;
        const rows=read(log);
        const chain=JSON.parse(inspect(log,state.reader,state.vessels,'links'));
        const record=el('ol');
        for(const match of log.matchAll(/Iona Vale|\bVale\b|\b[Ss]he\b/g)){
          const start=Array.from(log.slice(0,match.index)).length;
          const end=start+Array.from(match[0]).length;
          const mention=rows.find(e=>e.start===start && e.end===end);
          const linked=chain.find(g=>g.some(m=>m.start===start && m.end===end));
          const status=linked?'linked to '+linked.filter(m=>m.start!==start).map(m=>m.text).join(', '):mention?'detected · '+category(mention.label):'missed';
          record.append(el('li',match[0]+' · '+status));
        }
        ledger.append(annotated(log,rows),record);
      };
      const compare=action('Compare readers on this slip',()=>{
        state.sample=arrivalCopy;experiment='compare';labResult=null;screen='lab';
        draw(true);$('#heading').focus();
      });
      compare.id='compare-slip';
      content.append(compare,ledger);
    }
  }
  if(screen==='lab') {
    const input=el('textarea');input.id='sample';input.rows=5;input.maxLength=6000;input.value=state.sample;
    const readerName=state.reader==='pilot'?'Harbor pilot · registry, patterns, hand-tuned CRF':catalog[state.reader][0];
    const caption=el('label','Local text · '+(experiment==='redact'?'Contact patterns':readerName));caption.htmlFor=input.id;
    const result=el('div',undefined,'lab-result');result.setAttribute('aria-live','polite');
    const exporter=$('#export');
    const neural=experiment==='neural', tide=experiment==='tide';
    const externalBench=neural || tide;
    const reset=()=>{
      cancelAnalysis();labResult=null;result.replaceChildren();
      scan.disabled=!ready;exporter.disabled=!ready || externalBench;stop.hidden=true;
    };
    const run=(download=false)=>{
      if(pending)return;
      const text=input.value;
      if(labResult){
        if(download)saveReport(labResult,text);
        else showAnalysis(result,text,labResult);
        return;
      }
      const fail=message=>{
        cancelAnalysis();
        result.textContent=message;
        scan.disabled=false;exporter.disabled=externalBench;stop.hidden=true;
        if(neural && /out of memory|memory allocation/i.test(message)){
          const useFitted=action('Read with '+catalog[state.reader][0],()=>{
            experiment='mentions';
            draw(true);
            $('#heading').focus();
          });
          result.replaceChildren(el('p','The survey cartridge ran out of browser memory.'),useFitted);
        }
      };
      try {
        const module = labWorker ? undefined : readerModule;
        labWorker ??= new Worker(new URL('./reader-worker.js?v=contact1',import.meta.url),{type:'module'});
        const worker=labWorker;
        pending=true;scan.disabled=true;exporter.disabled=true;
        stop.hidden=false;result.textContent=experiment==='neural'?'Opening survey receiver…':'Reading manifest…';
        worker.onmessage=({data})=>{
          if(worker!==labWorker || !pending)return;
          if(data.status){result.textContent=data.status;return;}
          stop.hidden=true;
          if(data.error){fail(data.error);return;}
          pending=false;scan.disabled=false;exporter.disabled=false;
          labResult=data.report;
          showAnalysis(result,text,labResult);
          if(download)saveReport(labResult,text);
        };
        worker.onerror=()=>{
          if(worker===labWorker)fail('Reader interrupted. Run Anno to retry.');
        };
        worker.postMessage({module,text,experiment,threshold:surveyCutoff,labels:[...new Set(surveyLabels.split(',').map(s=>s.trim()).filter(Boolean))],reader:state.reader,vessels:state.vessels,readers});
      } catch(error){fail(String(error));}
    };
    input.oninput=()=>{state.sample=input.value;reset();};
    if(tide)$('#heading').textContent='Tide comparator';
    if(neural)$('#heading').textContent='Survey receiver';
    const scan=action(tide?'Pull comparison tape':neural?'Run local survey':'Run Anno',()=>run());scan.disabled=!ready;
    const stop=action('Cancel scan',()=>{reset();result.textContent='Scan canceled.';scan.focus();});stop.hidden=true;
    if(externalBench)exporter.disabled=!labResult || !ready;
    exporter.onclick=()=>run(true);
    const selector=el('select');
    selector.id='experiment';
    for(const [value,[name]] of Object.entries(experiments)){
      const option=el('option',name);option.value=value;selector.append(option);
    }
    selector.value=experiment;
    selector.onchange=()=>{experiment=selector.value;labResult=null;draw();$('#experiment').focus();};
    const mode=el('label','Experiment ');mode.append(selector);
    const example=action('Load example',()=>{
      input.value=experiments[experiment][1]; input.oninput(); if(ready && !externalBench)run();
    });
    if(tide){
      caption.textContent='Dispatch copy';
      content.append(el('p','First pull loads 941 KiB of English WikiANN tables. Both heads read locally in Anno WebAssembly.','small'));
    }
    if(neural){
      caption.textContent='Survey passage · up to 1,200 characters';
      const label=el('label','Scan for (comma-separated)');
      const tuning=el('input');tuning.value=surveyLabels;tuning.id='survey-labels';label.htmlFor=tuning.id;
      tuning.oninput=()=>{surveyLabels=tuning.value;reset();};
      const cutoff=el('label','Minimum score ');
      const dial=el('select');dial.id='survey-cutoff';
      for(const value of [0.5,0.7,0.85]){
        const option=el('option',value.toFixed(2));option.value=value;dial.append(option);
      }
      dial.value=surveyCutoff;
      dial.onchange=()=>{surveyCutoff=Number(dial.value);reset();};
      cutoff.append(dial);
      content.append(label,tuning,cutoff,el('p','First scan downloads 183 MB of weights plus runtime and tokenizer. Your passage stays in this browser.','small'));
    }
    if(externalBench)content.prepend(mode);
    content.append(caption,input,scan,example,stop);
    if(!externalBench)content.append(mode);
    content.append(result);
    if(ready && (rerun || labResult)) run();
  }
  if(screen==='board') drawBoard(content);
}

function sailTo(position,route=state.route){
  crossing?.stop();
  crossing=null;
  state.flight=null;
  state.position=position;
  state.route=route;
  save();
  draw();
  $({saltglass:'#heading','low-bell':'#lowbell-heading'}[position] ?? '#orbit-title').focus();
  if(position==='choose')openChart();
}

function leavePort(){
  sailTo(state.mission==='loaded'?'choose':'approach');
}

function drawFlight(){
  const {position,route}=state;
  const approach=position==='approach';
  const returning=position==='returning';
  const underway=flightPositions.includes(position);
  $('#orbit').dataset.underway=String(underway);
  $('#helm').hidden=!underway;
  const field=$('#flight-field');
  field.hidden=!underway;
  if(underway && crossing)return;
  const title=$('#orbit-title');
  const message=$('#orbit-message');
  const controls=$('#flight-actions');
  controls.replaceChildren();
  const vista=$('#approach-vista');
  vista.hidden=position!=='choose';
  if(position==='choose'){
    if(!vista.hasAttribute('src'))vista.src='assets/approach.webp';
    title.textContent='Set course for Low Bell';
    message.textContent='The mail is aboard. Plot a course before clearing the berth.';
    controls.append(action('Open course chart',openChart));
    controls.append(action('Redock at Saltglass',()=>sailTo('saltglass')));
  }else{
    title.textContent=returning?'Low Bell to Saltglass':approach?'Saltglass Reach approach':routes[route].name;
    $('#helm-assist').open=matchMedia('(max-width: 760px), (pointer: coarse)').matches;
    const land=$('#land-ship');
    const abort=$('#abort-crossing');
    land.textContent=returning?'Land at Saltglass':approach?'Request landing':'Land at Low Bell';
    abort.hidden=position!=='crossing';
    abort.onclick=()=>sailTo('choose');
    land.onclick=()=>{
      if(land.disabled)return;
      if(approach || returning){
        screen=state.mission==='loaded'?'board':'log';
        sailTo('saltglass');
        return;
      }
      state.mission='delivered';
      state.receipt=true;
      screen='board';
      sailTo('low-bell');
      $('#quay-reply').showModal();
    };
    const target=$('#flight-target');
    const speed=$('#flight-speed');
    const course=$('#flight-course');
    const scope=$('#ship-rail .scope');
    const gauge=$('#velocity-line');
    const contact=$('#target-contact');
    const targetName=$('#target-name');
    const targetRange=$('#target-range');
    crossing=runCrossing(field,activeCourse(),state.flight,(reading,x,y,tender)=>{
      let call='Hold thrust toward the marked buoy, then turn for Low Bell.';
      if(reading.canDock)call=(approach || returning?'Saltglass':'Low Bell')+' to Kestrel. Berth clear. Request landing.';
      else if(reading.approaching)call='Kestrel, brake in the landing circle.';
      else if(returning)call=reading.target==='West berth'?'The west berth lamps are ahead. Saltglass is listening.':'Clear the west buoy on the return to Saltglass.';
      else if(approach)call='“Saltglass here. Return to the west berth when you’re ready to land.”';
      else if(reading.target==='Low Bell')call=routes[route].underway;
      if(message.textContent!==call)message.textContent=call;
      const range=reading.target+' · '+reading.range+' m';
      if(target.textContent!==range){
        target.textContent=range;
        targetName.textContent=reading.target;
        targetRange.textContent=reading.range+' m';
      }
      const velocity=reading.speed+' m/s';
      if(speed.textContent!==velocity){
        speed.textContent=velocity;
        gauge.textContent='Speed '+velocity;
        gauge.style.setProperty('--velocity',reading.speed+'%');
      }
      if(course.textContent!==reading.course)course.textContent=reading.course;
      land.disabled=!reading.canDock;
      const clearance=String(reading.canDock);
      if(contact.dataset.clearance!==clearance)contact.dataset.clearance=clearance;
      scope.style.setProperty('--ship-x',x*100+'%');
      scope.style.setProperty('--ship-y',y*100+'%');
      scope.style.setProperty('--target-x',reading.targetX*100+'%');
      scope.style.setProperty('--target-y',reading.targetY*100+'%');
      scope.style.setProperty('--traffic-x',tender.x*100+'%');
      scope.style.setProperty('--traffic-y',tender.y*100+'%');
    },snapshot=>{
      state.flight=snapshot;
      save();
    });
  }
}

$('#quay-receipt').onclick=()=>$('#quay-reply').showModal();
$('#quay-reply').addEventListener('close',()=>$('#quay-receipt').focus());
$('#quay-export').onclick=exportPortLog;
$('#quay-leave').onclick=()=>sailTo('returning');

const chart=$('#course-chart');
let chartFlight;

function activeCourse(){
  if(state.position==='approach')return 'home';
  if(state.position==='returning')return 'return';
  return state.route;
}

function renderChart(){
  const plotting=state.position==='choose';
  const route=plotting?chart.querySelector('input:checked').value:activeCourse();
  const entry=routes[route];
  const track=entry?.track ?? (route==='return'?'Low Bell → West buoy → Saltglass Reach':'West berth · Saltglass Reach');
  $('#chart-track').textContent=(plotting?'Course preview':'Kestrel position')+' · '+track;
  $('#chart-route').textContent=entry?.name ?? (route==='return'?'West channel · inbound':'West berth approach');
  $('#chart-sounding').textContent=entry?.sounding ?? (route==='return'?'Return by the marked west buoy.':'Brake inside the west berth circle to land.');
  $('#chart-choices').hidden=!plotting;
  $('#chart-plot').hidden=!plotting;
  $('#chart-source').hidden=!entry;
  if(entry){
    const text=state.filing?.text ?? notices.amended.text;
    const spans=state.filing?.entities ?? [];
    const reading=$('#chart-reading');
    reading.replaceChildren(annotated(text,spans,true,true));
    if(!state.filing)reading.append(el('p','The original fitted reading was not saved.','small'));
    if(state.amendment)reading.append(el('p','Clerk’s amendment · She → Iona Vale','small'));
  }
  paintCourseChart($('#chart-field'),route,chartFlight?.snapshot());
}

function openChart(){
  if(chart.open)return;
  const draft=state.route ?? 'west';
  chart.querySelector('input[value="'+draft+'"]').checked=true;
  chartFlight=crossing;
  chartFlight?.pause(true);
  $('#chart-source').open=false;
  renderChart();
  chart.showModal();
}

$('#show-chart').onclick=openChart;
$('#chart-choices').addEventListener('change',renderChart);
$('#chart-plot').onclick=()=>{
  const route=chart.querySelector('input:checked').value;
  chart.close();
  sailTo('crossing',route);
};
chart.addEventListener('close',()=>{
  if(chart.open)return;
  chartFlight?.pause(false);
  chartFlight=null;
});

const helmKeys={ArrowLeft:'left',ArrowRight:'right',ArrowUp:'thrust',ArrowDown:'brake'};
window.addEventListener('keydown',event=>{
  if((crossing || state.position==='choose') && event.code==='KeyM' && !event.repeat &&
     !event.altKey && !event.ctrlKey && !event.metaKey){
    if(chart.open)chart.close();
    else openChart();
    return;
  }
  if(chart.open)return;
  if(!crossing || event.altKey || event.ctrlKey || event.metaKey)return;
  if(event.code==='KeyL' && !event.repeat){
    $('#land-ship').click();
  }else if(Object.hasOwn(helmKeys,event.key)){
    event.preventDefault();
    crossing.control(helmKeys[event.key],true);
  }
});
window.addEventListener('keyup',event=>{
  if(Object.hasOwn(helmKeys,event.key))crossing?.control(helmKeys[event.key],false);
});
for(const button of document.querySelectorAll('[data-helm]')){
  let heldByKey=false;
  const pointers=new Set();
  const update=()=>crossing?.control(button.dataset.helm,heldByKey || pointers.size>0);
  button.addEventListener('pointerdown',event=>{
    if(event.button!==0)return;
    button.setPointerCapture(event.pointerId);
    pointers.add(event.pointerId);
    update();
  });
  button.addEventListener('lostpointercapture',event=>{
    pointers.delete(event.pointerId);
    update();
  });
  button.addEventListener('keydown',event=>{
    if(event.key===' ' || event.key==='Enter'){
      event.preventDefault();
      heldByKey=true;
      update();
    }
  });
  button.addEventListener('keyup',event=>{
    if(event.key===' ' || event.key==='Enter'){
      heldByKey=false;
      update();
    }
  });
  button.addEventListener('blur',()=>{
    heldByKey=false;
    update();
  });
}

function clerkRecord(){
  const text=notices.amended.text;
  const span=word=>{
    const start=Array.from(text.slice(0,text.indexOf(word))).length;
    return {text:word,start,end:start+Array.from(word).length};
  };
  return {source:'harbor clerk',reviewed_reader:state.amendment,
    entity:{...span('Iona Vale'),label:'PER'},coreference:{mention:span('She'),antecedent:span('Iona Vale')}};
}

function drawBoard(content){
  content.append(el('h3','Mail bags to Low Bell','dispatch-heading'));
  content.append(el('p','West berth · Tide dispatch','dispatch-row'));
  const commands=el('div',undefined,'dispatch-actions');
  if(state.mission==='open'){
    content.append(el('p','Check the latest berth sounding before the bags go aboard. The clerk needs a named witness and the ship on the notice.'));
    commands.append(action('Accept dispatch',()=>{state.mission='accepted';save();draw();document.querySelector('.slip-tabs [aria-pressed=true]').focus();}));
    content.append(commands);
    return;
  }
  if(state.mission==='loaded'){
    content.append(el('p',berthNews.loaded),action('Depart for Low Bell',leavePort));
    return;
  }
  if(state.mission==='delivered'){
    const receipt=el('section',undefined,'receipt');
    receipt.append(el('strong',state.route?'LOW BELL  /  ARRIVAL RECEIPT':'WEST BERTH  /  DEPARTURE COPY'),el('p',state.receipt?'Notice 42 · 15 May · 11:00 sounding':'Corrected tables received'),el('p','Kestrel → Low Bell'));
    if(state.route)receipt.append(el('p',routes[state.route].name+' · '+routes[state.route].arrival));
    else receipt.append(el('p','Mail transferred at the west berth. Signed for by Iona Vale.'));
    if(state.receipt)receipt.append(el('small',state.filing?'The clerk verified Iona Vale as the departure witness.':'The original fitted reading was not saved.'));
    content.append(receipt);
    if(!state.receipt)content.append(action('Replay with the two tide notices',()=>{
      state.mission='accepted';state.notice='posted';state.amendment=null;state.filing=null;save();draw();
    }));
    return;
  }
  const notice=notices[state.notice];
  const slips=el('div',undefined,'slip-tabs');
  for(const [id,n] of Object.entries(notices)){
    const tab=action('Notice '+n.number,()=>{state.notice=id;save();draw();document.querySelector('.slip-tabs [aria-pressed=true]').focus();});
    tab.setAttribute('aria-pressed',String(state.notice===id));slips.append(tab);
    const date=el('small',id==='posted'?'14 May · forecast':'15 May · 11:00');
    date.id='notice-date-'+id;
    tab.append(date);
    tab.setAttribute('aria-label','Notice '+n.number);
    tab.setAttribute('aria-describedby',date.id);
  }
  const paper=el('section',undefined,'notice-paper');
  const spans=ready?read(notice.text):[];
  paper.append(el('strong','SALTGLASS  /  SOUNDINGS OFFICE'),annotated(notice.text,spans,false,true));
  content.append(slips,paper);
  if(state.notice==='amended' && ready){
    const original=spans.find(e=>e.text==='Iona Vale');
    content.append(el('p',catalog[state.reader][0]+' reads the signature as '+(original?category(original.label):'unmarked')+'.','small'));
    if(state.amendment)content.append(el('p','Clerk’s pencil · Iona Vale = person · She → Iona Vale','pencil'),action('Erase amendment',()=>{state.amendment=null;save();draw();}));
    else content.append(action('Mark Iona Vale as person and link “She”',()=>{state.amendment=state.reader;save();draw();}));
  }
  const feedback=el('p');feedback.setAttribute('role','status');
  const send=action('File notice '+notice.number,()=>{
    if(state.notice==='posted'){feedback.textContent='The clerk taps the date. “They printed this yesterday. Who actually went down to the water?”';return;}
    if(!state.amendment){feedback.textContent='The clerk needs a named witness. Check the signature and the following pronoun.';return;}
    if(!spans.some(e=>category(e.label)==='vessel')){feedback.textContent=state.vessels?'Ship unverified. Fit Harbor pilot or Port gazetteer to read the hull register.':'Ship unverified. Fit the vessel register in the Outfitter to read the addressee.';return;}
    state.filing={notice:notice.number,text:notice.text,reader:state.reader,vessel_register:state.vessels,entities:spans,amendment:clerkRecord(),evidence_status:'filed'};
    state.mission='loaded';save();
    screen='log';draw();$('#mail-reply').showModal();
  });
  send.disabled=!ready;commands.append(send);content.append(commands,feedback);
}
$('#mail-reply').addEventListener('close',()=>{screen='board';draw();$('#heading').focus();});
function isFitted(id) {return id==='vessels'?state.vessels:state.reader===id;}
function sprite(node,i){node.style.backgroundPosition=(i%4)*100/3+'% '+Math.floor(i/4)*100+'%';}
function shop(){
  $('#done').textContent=(screen==='ledger' || (screen==='log' && selected==='vessels' && state.vessels))?'Return to ledger':'Done';
  $('#bay-reader').textContent=catalog[state.reader][0];
  $('#bay-roll').textContent=state.vessels?'Vessel register':'Empty';
  const inv=$('#inventory');inv.replaceChildren();
  for(const [id,[name,index]] of Object.entries(catalog)){
    const tile=action('',()=>{selected=id;benchSide=Number(id==='vessels' && state.vessels);shop();$('#tile-'+id).focus();});tile.id='tile-'+id;tile.className='tile';
    tile.setAttribute('aria-pressed',String(id===selected));
    const icon=el('span',undefined,'sprite');sprite(icon,index);
    tile.append(icon,name);
    if(isFitted(id)){
      tile.setAttribute('aria-description','Fitted');
      const lamp=el('span',undefined,'fit-lamp');
      lamp.setAttribute('aria-hidden','true');
      tile.append(lamp);
    }
    inv.append(tile);
  }
  const [name,index,desc]=catalog[selected];$('#item-name').textContent=name;$('#description').textContent=desc;
  sprite($('#large-icon'),index);
  $('#equipment').textContent=isFitted(selected)?'Fitted':'Available';
  $('#fit').disabled=!ready||isFitted(selected);$('#remove').disabled=!ready||selected!=='vessels'||!state.vessels;
  $('#fit').textContent=['neural','tide'].includes(selected)?'Open bench':'Fit';
  const status=$('#outfit-status');
  status.textContent=!ready?(readerFailed?'Reader offline.':'Reader starting.')
    : isFitted(selected)?'Already fitted.'
    : selected==='vessels'?'Socket empty. Fit the register to read registered hulls.':'';
  status.hidden=!status.textContent;
  if(selected==='tide'){
    $('#preview').replaceChildren(el('strong','West berth · dispatch carbon','bench-label'),el('p','Fox Cut is a channel. Mara Fox signed the receipt. Pull both tapes to see how the heads mark the two names.'));
    const plate=el('dl',undefined,'spec-plate');
    for(const [name,value] of [['Left head','CRF'],['Right head','HMM'],['Reels','941 KiB'],['Training','WikiANN · English']])
      plate.append(el('dt',name),el('dd',value));
    $('#equipment').replaceChildren(plate);
    return;
  }
  if(selected==='neural'){
    $('#preview').replaceChildren(el('strong','Variable-label survey','bench-label'),el('p','Set the dial to vessel and try the tide sounding without the ship roll.'));
    const plate=el('dl',undefined,'spec-plate');
    for(const [name,value] of [['Cartridge','GLiNER-small-v2'],['Weights','183 MB · int8'],['Label channels','1–8'],['Processor','Local CPU']]){
      plate.append(el('dt',name),el('dd',value));
    }
    $('#equipment').replaceChildren(plate);
    $('#fit').disabled=!ready;
    return;
  }
  const [test,first,second,front,back]=benchCards[selected];
  const atDesk=screen==='board' && state.mission==='accepted';
  const preview=$('#preview');preview.replaceChildren();
  if(!ready){
    preview.append(el('p',readerFailed?'The reader is offline. Reload to try the bench again.':'Warming the reader…','small'));
    return;
  }
  if(atDesk){
    const source=action(useNotice?'Try bench card':'Read notice '+notices[state.notice].number,()=>{
      useNotice=!useNotice;shop();$('#preview .paper-source').focus();
    });
    source.className='paper-source';preview.append(source);
  }
  const onNotice=atDesk && useNotice;
  const fromLedger=screen==='ledger' && selected==='vessels';
  const text=onNotice?notices[state.notice].text:fromLedger?arrivalCopy:(benchSide && back?back:front);
  let reader=selected;
  if(selected==='pilot' && !onNotice && !benchSide)reader='crf';
  if(selected==='vessels')reader='pilot';
  const withRoll=selected==='vessels'?Boolean(benchSide):state.vessels;
  const shutter=selected==='patterns' && !onNotice && benchSide;
  const rows=read(text,reader,withRoll);
  preview.append(el('strong',onNotice?'Notice '+notices[state.notice].number:test,'bench-label'));
  if(!onNotice || selected==='vessels'){
    const switches=el('div',undefined,'bench-switches');
    [first,second].forEach((label,i)=>{
      const button=action(label,()=>{benchSide=i;shop();$('#preview [aria-pressed=true]').focus();});
      button.setAttribute('aria-pressed',String(benchSide===i));switches.append(button);
    });
    preview.append(switches);
  }
  if(shutter)preview.append(el('p',inspect(text,reader,withRoll,'redact'),'bench-copy'));
  else preview.append(annotated(text,rows,selected==='vessels'));
  if(selected==='vessels'){
    const hull=rows.find(row=>category(row.label)==='vessel');
    const plate=el('dl',undefined,'spec-plate');
    for(const [name,value] of [
      ['Ship socket',state.vessels?'Register fitted':'Empty'],
      ['Bench roll',benchSide?'Inserted':'Withdrawn'],
      ['Hull return',hull?hull.text+' · vessel':'No match']
    ]) plate.append(el('dt',name),el('dd',value));
    $('#equipment').replaceChildren(plate);
    return;
  }
  const count=shutter?'Public copy':rows.length+' '+(rows.length===1?'mention':'mentions');
  const mechanisms={pilot:'Hybrid reader',crf:'Hand-tuned CRF',registry:'Gazetteer',heuristic:'Case heuristics',patterns:'Pattern matching'};
  const plate=el('dl',undefined,'spec-plate');
  for(const [label,value] of [['Mechanism',mechanisms[selected]],['Reader bay',isFitted(selected)?'Fitted':'Available'],['Bench return',count]]){
    plate.append(el('dt',label),el('dd',value));
  }
  $('#equipment').replaceChildren(plate);

}
function updateFit(){
  labResult=null;save();shop();draw();
  (selected==='vessels'?$('#done'):$('#tile-'+selected)).focus();
  $('#signal').textContent='Anno WebAssembly · '+catalog[state.reader][0];
}
$('#fit').onclick=()=>{if(selected==='neural' || selected==='tide'){
  if(screen==='board' && state.mission==='accepted')state.sample=notices[state.notice].text;
  else if(state.sample===log)state.sample=experiments[selected][1];
  screen='lab';experiment=selected;labResult=null;$('#outfitter').close();draw();$('#heading').focus();return;
}if(selected==='vessels'){state.vessels=true;benchSide=1;}else state.reader=selected;updateFit();};
$('#remove').onclick=()=>{state.vessels=false;benchSide=0;updateFit();};
let shopEntry;
function openShop(item){
  shopEntry=document.activeElement;
  $('#bench-drawer').open=screen!=='log';
  selected=item;benchSide=Number(item==='vessels' && state.vessels);
  useNotice=screen==='board' && state.mission==='accepted';
  shop();$('#outfitter').showModal();$('#tile-'+item).focus();
}
$('#shop').onclick=()=>openShop(screen==='log'?'vessels':state.reader);
$('#done').onclick=()=>{
  if(screen==='log' && selected==='vessels' && state.vessels){
    screen='ledger';draw();shopEntry=$('#view-register');
  }
  $('#outfitter').close();
};
$('#outfitter').addEventListener('close',()=>{
  if(screen==='lab' && ['neural','tide'].includes(selected))return;
  const origin=shopEntry?.id?document.getElementById(shopEntry.id):null;
  (origin || $('#shop')).focus();
  if(screen==='ledger' && selected==='vessels' && state.vessels){
    const mark=$('.ledger-sheet mark.vessel');
    if(mark){mark.classList.remove('stamp');void mark.offsetWidth;mark.classList.add('stamp');}
  }
});
$('#berth-contact').onclick=()=>{screen='ledger';draw();$('#heading').focus();};
document.querySelectorAll('[data-screen]').forEach(b=>b.onclick=()=>{screen=b.dataset.screen;draw();$('#heading').focus();});
$('#leave').onclick=leavePort;
function exportPortLog(){
  const dispatchCopy=screen==='board' || state.position==='low-bell';
  if(!dispatchCopy){
    const reader=screen==='ledger'?'pilot':state.reader;
    saveReport({reader,entities:read(arrivalCopy,reader)},arrivalCopy);
    return;
  }
  const notice=notices[state.notice];
  const report={...(state.filing ?? {notice:notice.number,text:notice.text})};
  if(!state.filing){
    if(state.notice==='amended' && state.amendment)report.amendment=clerkRecord();
    const legacy=state.mission==='loaded' || state.mission==='delivered';
    Object.assign(report,legacy?{reader:null,vessel_register:null,entities:[],evidence_status:'legacy_unrecorded'}:
      {reader:state.reader,vessel_register:state.vessels,entities:read(notice.text),evidence_status:'draft'});
  }
  if(state.receipt){
    report.receipt={signed_by:'Iona Vale',signed_as:'departure witness',vessel:'Kestrel',destination:'Low Bell'};
    if(state.route){
      report.receipt.route=routes[state.route].name;
      report.receipt.arrival=routes[state.route].arrival;
    }
  }
  saveReport(report,report.text);
}
function saveReport(report,text){
  const source=report.experiment==='redact'?{}:{text};
  const manifest='manifest' in report;
  const fitted=report.experiment==='tide'?{}:{reader:report.experiment==='neural'?report.model:state.reader,vessel_register:state.vessels};
  const blob=new Blob([manifest?report.manifest:JSON.stringify({...fitted,...report,...source},null,2)],{type:manifest?'text/plain':'application/json'});
  const a=el('a');a.href=URL.createObjectURL(blob);a.download=manifest?(experiment==='brat'?'saltglass.ann':'saltglass.bio'):'saltglass-log.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
};
draw();
if(state.position==='choose')openChart();
try {
  const response=await fetch(new URL('./engine/pkg/saltglass_reader_bg.wasm?v=contact1',import.meta.url));
  if(!response.ok)throw new Error('Reader download failed');
  readerModule=WebAssembly.compileStreaming && response.headers.get('Content-Type')?.split(';')[0]==='application/wasm'
    ? await WebAssembly.compileStreaming(response)
    : await WebAssembly.compile(await response.arrayBuffer());
  await init({module_or_path:readerModule});ready=true;draw();if($('#outfitter').open)shop();if(chart.open)renderChart();$('#signal').textContent='Anno WebAssembly · '+catalog[state.reader][0];}
catch {readerFailed=true;draw();if($('#outfitter').open)shop();$('#signal').textContent='Reader unavailable. Reload to retry.';}
