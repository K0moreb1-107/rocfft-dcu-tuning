// Offline application-logic checks only. No browser, network, rendering, or UI.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),path=require('node:path');
const root=path.resolve('outputs/EXP133-TRTRT融合性能结果'),file=path.join(root,'交互性能报告.html');
const html=fs.readFileSync(file,'utf8'),scripts=[...html.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/gi)];
assert.equal(scripts.length,3);assert(scripts.every(x=>! /\bsrc\s*=/.test(x[1])));
for(const script of scripts.filter(x=>!x[1].includes('application/json')))new vm.Script(script[2]);
const fixtures=new Map(),plots=new Map();
function element(id){if(fixtures.has(id))return fixtures.get(id);const e={id,value:['direction','structure'].includes(id)?'all':id==='sort'?'N':'',style:{},children:[],rows:[],textContent:'',handlers:{},classList:{toggle(){}},addEventListener(n,f){this.handlers[n]=f;},append(x){this.children.push(x);},replaceChildren(...x){this.children=x;},on(n,f){this.handlers[n]=f;},scrollIntoView(){}};
 let markup='';Object.defineProperty(e,'innerHTML',{get(){return markup;},set(v){markup=v;this.rows=[...v.matchAll(/<tr data-id="([^"]+)"/g)].map(x=>({dataset:{id:x[1]},classList:{toggle(){}}}));}});fixtures.set(id,e);return e;}
const json=scripts.find(x=>x[1].includes('application/json'))[2];element('data').textContent=json;
const context=vm.createContext({document:{getElementById:element,createElement:t=>element('new'+Math.random())},Plotly:{react(id,traces,layout){plots.set(id,{traces,layout});return Promise.resolve(element(id));}},console,setTimeout});
vm.runInContext(scripts[2][2],context);const evaluate=s=>vm.runInContext(s,context);const data=JSON.parse(json);
assert.equal(evaluate('visible.length'),50);assert.equal(plots.get('overview').traces.reduce((n,t)=>n+t.x.length,0),50);
for(const row of data.rows){context.selectCase(`${row.N}-${row.direction}`);for(const figure of ['scatter','sequence']){const actual=plots.get(figure);assert.equal(actual.traces.length,2);for(const [j,arm] of ['previous','candidate'].entries()){assert.equal(actual.traces[j].y.length,30);assert.deepEqual(Array.from(actual.traces[j].y),row[arm].samples_ms.map(x=>x*1000));assert.deepEqual(Array.from(actual.traces[j].customdata,x=>x[0]),Array.from({length:30},(_,i)=>i+1));}}}
element('direction').value='z2d';context.refresh();assert.equal(evaluate('visible.length'),25);
for(const structure of new Set(data.rows.map(x=>x.structure))){element('structure').value=structure;context.refresh();assert.equal(evaluate('visible.length'),5);}
element('direction').value='d2z';element('structure').value='all';element('search').value='135252';context.refresh();assert.equal(evaluate('visible.length'),1);assert.equal(evaluate('visible[0].speedup'),0.8620071636730127);
element('search').value='no-match';context.refresh();assert.equal(evaluate('visible.length'),0);assert.equal(plots.get('scatter').traces.length,0);
element('search').value='';element('direction').value='all';element('sort').value='speedup';context.refresh();assert.equal(evaluate('visible[0].N'),135252);
const result={complete:true,method:'Node VM syntax and application logic with inert Plotly/DOM interfaces; no browser or rendered visual inspection.',cases_checked:50,raw_points_checked:3000,filters:['direction','five structural classes','size search','no matches','speedup sort','case selection'],external_script_dependencies:0,browser_visual_inspection:'not performed: browser security policy blocks file: preview; no workaround attempted'};
fs.writeFileSync(path.join(root,'报告脚本检查.json'),JSON.stringify(result,null,2)+'\n');console.log(JSON.stringify(result));
