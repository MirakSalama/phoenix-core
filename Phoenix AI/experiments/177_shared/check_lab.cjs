// Exercise the replay logic and tooltip data without using the user's browser.
const vm=require('node:vm'),fs=require('node:fs'),assert=require('node:assert/strict');
const root=require('node:path');
const file=process.argv[2]||root.join(__dirname,'preview.html');
const html=fs.readFileSync(file==='-'?0:file,'utf8');
const script=[...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m=>m[1]).find(s=>s.includes('const runs='));
const noop=()=>{}, context=new Proxy({
  createLinearGradient:()=>({addColorStop:noop}),createRadialGradient:()=>({addColorStop:noop}),
  getImageData:()=>({data:[]}), measureText:s=>({width:s.length*8})
},{get:(x,p)=>p in x?x[p]:noop});
function el(){const attrs={};return {children:[],style:{setProperty:noop},getContext:()=>context,value:'1',
  classList:{toggle:noop,contains:()=>false},append(...n){this.children.push(...n)},replaceChildren(){this.children=[]},
  setAttribute(k,v){attrs[k]=v},getAttribute:k=>attrs[k],toggleAttribute:noop,addEventListener:noop,
  getBoundingClientRect:()=>({top:0,left:0,width:1200,height:960}),clientWidth:1200,clientHeight:960,
  offsetWidth:240,offsetHeight:120}}
const ids={},document={getElementById(id){return ids[id]??=el()},createElement:el,body:el(),addEventListener:noop};
vm.runInNewContext(script+`
assert.equal(runs.length,18);
assert.equal(idx,14);
for(let i=0;i<runs.length;i++){
 choose(i,false);
 for(const value of [.08,.25,.45,.58,.75,.95]){
  t=value;draw();
  assert($('phaseTitle').textContent);
  assert(!$('stat').innerHTML.includes('undefined'));
  if(i<13)continue;
  for(let x=0;x<5;x++)for(let y=0;y<6;y++){
    hover={i:x,j:y};draw();
    const lines=$('tip').children.map(c=>c.textContent);
    assert(lines.length>=5 && lines.every(l=>l&&!String(l).match(/undefined|NaN/)));
  }
  hover=null;
 }
}
assert.equal(runs[idx][0],177);
for(const [v,k,word] of [[.03,0,'confirmed'],[.55,1,'likely']]){
 t=v;draw();
 assert($('stat').innerHTML.startsWith(speeds.shared[k]));
 assert($('phaseTitle').textContent.includes(word));
}
choose(16,false);
assert.equal(runs[idx][0],176);
assert.equal($('layoutSwitch').hidden,false);
assert.equal($('routeCase').hidden,true);
for(const [v,idx176,word] of [[0.03,0,'confirmed'],[.55,1,'strong']]){
 t=v; draw();
 assert($('stat').innerHTML.startsWith(speeds.selective[idx176]));
 assert($('phaseTitle').textContent.includes(word));
}
assert.equal($('layoutB').textContent,'Selective');
choose(15,false);
assert.equal(runs[idx][0],174);
assert.equal($('routeCase').hidden,true);
assert.match($('stat').innerHTML,/13\.00/);
choose(14,false);
for(const select of ['145','146','160','164']){
 $('routeCase').onchange({target:{value:select}});
 for(const v of [.1,.28,.43,.6,.8,.91]){
  t=v;draw();
  assert.equal($('routeCase').hidden,false);
  assert($('stat').innerHTML.startsWith(routeRates[select][v>.5?1:0]));
 }
 for(const bend of [true,false]){
 const routes=modelRoutes(bend);
 assert.equal(routes.length,8);
 assert.equal(new Set(routes.flat().map(p=>p.join())).size,20);
 for(const [i,path] of routes.entries()){
  assert.equal(path.length,i<2?4:2);
  for(let k=1;k<path.length;k++){
    const [a,b]=path[k-1],[x,y]=path[k];
    assert.equal(Math.abs(a-x)+Math.abs(b-y),1);
    if(!bend)assert.equal(a,x);
  }
 }
}
 }
choose(13,false);assert($('routeCase').hidden);
t=.25;draw();assert($('stat').innerHTML.includes('5.16'));t=.75;draw();assert($('stat').innerHTML.includes('19.38'));
`,{document,window:{addEventListener:noop},requestAnimationFrame:noop,history:{replaceState:noop},location:{hash:'#172'},assert,matchMedia:()=>({matches:false})},{timeout:7000});
console.log('Checked 18 experiments, 108 frames, both routes and 900 tooltip states.');
