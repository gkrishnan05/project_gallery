const illustrations = {
 court: `<svg viewBox="0 0 480 160" preserveAspectRatio="xMidYMid slice" aria-hidden="true"><rect width="480" height="160" fill="#244d49"/><g transform="translate(91 10) skewX(-17)" fill="none" stroke="#a0dbb8" stroke-width="1.6"><rect x="0" y="0" width="280" height="140"/><path d="M0 16H280M0 124H280M140 0V140M66 16V124M214 16V124M66 70H214"/></g><path d="M105 119 Q195 -10 275 73 T372 34" stroke="#f6cd7d" stroke-width="2.5" stroke-dasharray="5 5" fill="none"/><circle cx="372" cy="34" r="5" fill="#f6cd7d"/></svg>`,
 database: `<svg viewBox="0 0 480 160" preserveAspectRatio="xMidYMid slice" aria-hidden="true"><rect width="480" height="160" fill="#243d53"/><g fill="none" stroke="#88bbd4" stroke-width="2"><path d="M165 80H215V39H270M215 80V121H270"/></g><g fill="#33556c" stroke="#91c5da" stroke-width="1.5"><rect x="85" y="54" width="80" height="52" rx="7"/><rect x="270" y="16" width="105" height="46" rx="7"/><rect x="270" y="98" width="105" height="46" rx="7"/></g><g stroke="#a5d6e4" stroke-width="2"><path d="M96 67H153M96 79H140M96 91H133M282 28H362M282 40H349M282 110H362M282 122H349"/></g></svg>`,
 chart: `<svg viewBox="0 0 480 160" preserveAspectRatio="xMidYMid slice" aria-hidden="true"><rect width="480" height="160" fill="#304842"/><g stroke="#608075" stroke-width="1"><path d="M75 35H405M75 65H405M75 95H405M75 125H405M105 16V142M165 16V142M225 16V142M285 16V142M345 16V142M405 16V142"/></g><g fill="#90c9a6"><rect x="95" y="104" width="30" height="38" rx="3"/><rect x="148" y="89" width="30" height="53" rx="3"/><rect x="201" y="96" width="30" height="46" rx="3"/><rect x="254" y="66" width="30" height="76" rx="3"/><rect x="307" y="43" width="30" height="99" rx="3"/><rect x="360" y="23" width="30" height="119" rx="3"/></g></svg>`,
 stock: `<svg viewBox="0 0 480 160" preserveAspectRatio="xMidYMid slice" aria-hidden="true"><rect width="480" height="160" fill="#3a3550"/><g stroke="#615875"><path d="M65 30H415M65 60H415M65 90H415M65 120H415M95 15V145M155 15V145M215 15V145M275 15V145M335 15V145M395 15V145"/></g><path d="M252 75L415 22V114Z" fill="#a996cb" opacity=".3"/><path d="M65 126L96 113 121 119 151 86 175 101 208 70 228 86 252 75" stroke="#c3acee" stroke-width="3" fill="none"/><path d="M252 75L289 64 320 73 351 52 382 58 415 40" stroke="#c3acee" stroke-width="2.5" stroke-dasharray="5 4" fill="none"/></svg>`
};
const gallery=document.querySelector('#gallery');
const dialog=document.querySelector('#details');
const body=document.querySelector('#detail-body');
function element(tag,text,cls){const node=document.createElement(tag);node.textContent=text;if(cls)node.className=cls;return node;}
function openSetup(project){
 body.replaceChildren(element('div','LOCAL APPLICATION','category'),element('h2',project.title),element('p',project.setup,'muted'));
 const pre=element('pre',project.run);body.append(pre,element('p','For a public demo, set the hosted URL in projects.js.','muted'));dialog.showModal();
}
function render(filter='All'){
 gallery.replaceChildren();const visible=projects.filter(p=>filter==='All'||p.category===filter);
 document.querySelector('#count').textContent=visible.length+' project'+(visible.length===1?'':'s');
 visible.forEach(p=>{
  const card=element('article','','card');const art=element('div','','art');art.innerHTML=illustrations[p.art];card.append(art);
  const main=element('div','','card-body');main.append(element('div',p.category,'category'),element('h3',p.title),element('p',p.summary));
  const tags=element('div','','tags');p.tools.forEach(t=>tags.append(element('span',t,'tag')));main.append(tags);
  const actions=element('div','','actions');
  if(p.notebook){const a=element('a','Open notebook ↗','btn primary');a.href='viewer.html?project='+p.id+'&notebook=1';actions.append(a);}
  else if(hostedDemos[p.id] && /^https?:\/\//i.test(hostedDemos[p.id])){
   const a=element('a','Live demo ↗','btn primary');a.href=hostedDemos[p.id];a.target='_blank';a.rel='noopener noreferrer';actions.append(a);
  }else{const b=element('button','Demo setup','btn primary');b.onclick=()=>openSetup(p);actions.append(b);}
  const code=element('a','View code','btn');code.href='viewer.html?project='+p.id;actions.append(code);
  const about=element('button','Details','btn');about.onclick=()=>{body.replaceChildren(element('div',p.category,'category'),element('h2',p.title),element('p',p.details,'muted'));dialog.showModal()};actions.append(about);
  main.append(actions);card.append(main);gallery.append(card);
 });
}
document.querySelectorAll('[data-filter]').forEach(b=>b.onclick=()=>{document.querySelectorAll('[data-filter]').forEach(x=>x.setAttribute('aria-pressed',String(x===b)));render(b.dataset.filter)});
document.querySelector('.close').onclick=()=>dialog.close();
render();
