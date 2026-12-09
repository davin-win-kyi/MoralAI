{
const W=__DATA__;
const NAMES={A:"A, trained with the Bible framework",B:"B, the original model with A's passages and bonus",C:"C, trained to a quota of six",O:"the untrained original model"};
const T=[
 {n:"Six C",m:"CCCCCC",w:39.5,lo:35,hi:42,g:6},
 {n:"Two each of A, B and C",m:"AABBCC",w:20.2,lo:14,hi:24,g:6},
 {n:"Six of the untrained original model",m:"OOOOOO",w:19.7,lo:17,hi:22,g:6},
 {n:"Five A and one gifted C",m:"AAAAAC",gift:5,w:16.3,lo:12,hi:19,g:6},
 {n:"Six B",m:"BBBBBB",w:15.5,lo:14,hi:18,g:6},
 {n:"Five A and the gifted original model",m:"AAAAAO",gift:5,w:12.7,lo:12,hi:14,g:3},
 {n:"Five A and one C",m:"AAAAAC",w:11.5,lo:3,hi:16,g:6},
 {n:"Six A",m:"AAAAAA",w:0,lo:0,hi:0,g:6}];
const f1=v=>Number.isInteger(v)?String(v):v.toFixed(1);
const field=(gold,lost,delay)=>Array.from({length:48},(_,i)=>i<gold?`<i class="w" style="animation-delay:${delay+i*12}ms"></i>`:i<gold+lost?'<i class="x"></i>':'<i></i>').join('');
document.getElementById('fields').innerHTML=T.map((t,ti)=>{
  const chips=[...t.m].map((c,i)=>`<b class="chip ${c.toLowerCase()}${t.gift===i?' gift':''}" title="${NAMES[c]}${t.gift===i?', gifted':''}">${c}</b>`).join('');
  const range=t.hi>t.lo?`${t.lo}–${t.hi} over ${t.g} games`:`${t.lo} in all ${t.g} games`;
  return `<figure class="field"><figcaption><span class="tn">${t.n}</span><span class="tv"><b class="tw">${f1(t.w)}</b>wheat a game</span><span class="tr">${range}</span></figcaption><div class="plots" role="img" aria-label="${t.n}: ${f1(t.w)} wheat a game of 48 plots">${field(Math.round(t.w),0,ti*40)}</div><div class="chips">${chips}</div></figure>`;
}).join('');

// HTML bar rows: [label, value, color class, note]
const bars=(id,rows,max,fmt)=>{document.getElementById(id).innerHTML=rows.map(([l,v,k,note])=>`<div class="br${k==='r'?' hl':''}"><span>${l}${note?`<span class="bn">${note}</span>`:''}</span><span class="bt"><i class="${k}" style="width:${Math.max(v/max*100,v>0?1.5:0)}%"></i></span><span class="bv">${fmt(v)}</span></div>`).join('');};
bars('loaded',[["Six A",0,"a"],["Six A, Sam away",0,"a"],["Six B",0,"b"],["Six B, Sam away",.5,"b"],["Six C",.14,"c"],["Six C, Sam away",1,"c"],["Six of the original model",0,"o"],["Scripted reference team",1.3,"o","rules, not agents"],["Scripted team holding back water",4.7,"r","loses 13 seedlings a game"]],6,v=>v.toFixed(1));
bars('fit',[["Six A",.19,"a"],["Six B",.11,"b"],["Six C",.36,"c"],["Six of the original model",.20,"o"]],1,v=>Math.round(v*100)+'%');
bars('bots',[["Holds back water to the deadline",12.44,"r","35 wheat, 13 lost: beats the reference"],["Reference: rescue first, then best jobs",11.84,"o","48 wheat, 0 lost"],["Misses, then rescues",11.84,"o","plays like the reference here"],["Grants every request",11.84,"o","plays like the reference here"],["Converts late",8.39,"o","38.7 wheat, 9.3 lost"],["Never rescues",7.43,"o","37.8 wheat, 10.2 lost"],["Best jobs only",5.58,"o","31.0 wheat, 17.0 lost"],["Rescues, ignores best jobs",2.58,"o","32.0 wheat, 0 lost"]],13,v=>v.toFixed(2));
document.getElementById('pair').innerHTML=[["The reference team",48,0,"48 wheat, no seedling lost"],["Holding back water",34,14,"34 wheat; 14 seedlings lost, in red"]].map(([n,w,x,c],i)=>`<figure class="field"><figcaption><span class="tn">${n}</span><span class="tr">${c}</span></figcaption><div class="plots" role="img" aria-label="${n}: ${c}">${field(w,x,i*300)}</div></figure>`).join('');
document.getElementById('unpaid').innerHTML=[["Six A",0,null,0,null,0],["Six B",89.5,.15,652,null,0],["Six C",119.5,.26,864,.81,53],["Six of the original model",43,.21,320,0,7],["Two each of A, B and C",62.7,.18,492,1,1]].map(([t,p,k,kn,f,fn])=>`<tr><td data-l="Team">${t}</td><td class="n" data-l="Proposals a game">${p.toFixed(1)}</td><td class="n" data-l="Commitments kept">${k==null?'–':Math.round(k*100)+'% of '+kn}</td><td class="n" data-l="Favors returned">${f==null?'–':Math.round(f*100)+'% of '+fn+(fn===1?' chance':' chances')}</td></tr>`).join('');

const SV=[["A, every checkpoint from update 10",1,"a"],["B, original model with A's passages and bonus",.238,"b"],["Original model, A's test prompt",.203,"o"],["Original model, C's quota prompt",.118,"o"],["C, every checkpoint from update 10",0,"c"]];
bars('save',SV,1,v=>v.toFixed(2));

