const params=new URLSearchParams(location.search);
const id=params.get('project'), files=sources[id], select=document.querySelector('#files'), output=document.querySelector('#source'), download=document.querySelector('#download');
let current='', request=0;
if(!files){document.querySelector('#title').textContent='Project unavailable';select.hidden=true;download.hidden=true;document.querySelector('#copy').hidden=true;}
else{
 const project=projects.find(p=>p.id===id);
 document.querySelector('#title').textContent=project.title+(params.has('notebook')?' · Notebook':' · Source');
 document.title=project.title+' · Source';
 files.forEach(f=>{const option=document.createElement('option');option.value=f;option.textContent=f;select.append(option)});
 if(params.has('notebook') && project.notebook && files.includes(project.notebook))select.value=project.notebook;
 async function show(){
  const f=select.value, token=++request;current='';output.textContent='Loading…';download.href=f;download.download=f.split('/').pop();
  try{
   const response=await fetch(f);if(!response.ok)throw Error();const raw=await response.text();if(token!==request)return;current=raw;output.replaceChildren();
   if(f.endsWith('.ipynb')){
    const nb=JSON.parse(raw);nb.cells.forEach((c,i)=>{const block=document.createElement('section');block.className='source-cell';const label=document.createElement('div');label.className='cell-label';label.textContent=(c.cell_type==='markdown'?'Markdown':'Code')+' · '+(i+1);block.append(label);
     const pre=document.createElement('pre');if(c.cell_type==='markdown')pre.className='md';pre.textContent=Array.isArray(c.source)?c.source.join(''):c.source;block.append(pre);output.append(block);
    });
   }else{const pre=document.createElement('pre');pre.textContent=raw;output.append(pre);}
  }catch(e){if(token===request)output.textContent='Unable to load this file. Serve the site over HTTP or use GitHub Pages.';}
 }
 select.onchange=show;show();
}
document.querySelector('#copy').onclick=async()=>{const b=document.querySelector('#copy');try{await navigator.clipboard.writeText(current);b.textContent='Copied';}catch(e){b.textContent='Copy unavailable';}setTimeout(()=>b.textContent='Copy source',1800)};
