import {repo,base,versions} from './releases.js';
const list=document.querySelector('#list'), refresh=document.querySelector('#reload'), cacheKey='speedbowled-releases-v1';
function node(type,text,cls){
  const el=document.createElement(type);
  if(text)el.textContent=text;
  if(cls)el.className=cls;
  return el;
}
function link(text,url,cls){
  const el=node('a',text,cls);el.href=url;return el;
}
function show(rows,warning){
  list.replaceChildren();
  for(const [i,item] of rows.entries()){
    const row=node('div',null,'release'),info=node('div'),buttons=node('div',null,'downloads');
    if(!i)info.append(node('small','Latest release'),node('br'));
    info.append(link(item.prefix,base+'/tag/'+item.tag,'title'));
    const date=new Intl.DateTimeFormat('en-GB',{dateStyle:'medium'}).format(new Date(item.date));
    info.append(node('p',date+'   ·   Release notes and checksums ↗'));
    const path=base+'/download/'+item.tag+'/';
    buttons.append(link('Android APK ↓',path+item.android),link('Windows ZIP ↓',path+item.windows));
    row.append(info,buttons);list.append(row);
  }
  if(warning||!rows.length){
    const msg=node('p',warning||'The first builds have not been published yet. ');
    msg.append(link('Check GitHub releases ↗',base));list.append(msg);
  }
}
async function load(){
  refresh.disabled=true;list.setAttribute('aria-busy','true');
  try{
    const all=[];
    for(let page=1;;page++){
      const res=await fetch('https://api.github.com/repos/'+repo+'/releases?per_page=100&page='+page,{cache:'no-cache',signal:AbortSignal.timeout(12500)});
      if(!res.ok)throw new Error('Release service unavailable');
      const rows=await res.json();
      all.push(...rows);
      if(rows.length<100)break;
    }
    show(versions(all));
    try{localStorage.setItem(cacheKey,JSON.stringify(all.map(({tag_name,draft,prerelease,published_at,assets})=>({tag_name,draft,prerelease,published_at,assets:assets.map(({name,size,state})=>({name,size,state}))}))));}catch{}
  }catch{
    let stored=[];
    try{stored=versions(JSON.parse(localStorage.getItem(cacheKey)||'[]'));}catch{}
    show(stored,stored.length?'Showing saved listings. Check for updates on GitHub. ':'Unable to check versions just now. ');
  }finally{refresh.disabled=false;list.removeAttribute('aria-busy');}
}
refresh.addEventListener('click',load);load();
