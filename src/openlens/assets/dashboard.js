// Reuse fixed category colors across gauges, legends, and monthly bars.
(()=>{
const data=JSON.parse(document.getElementById('consumption-data').textContent);
const colors={'Entertainment':'#A78BFA','Sports':'#4ADE80','Lifestyle & Culture':'#F472B6','Tech & Science':'#38BDF8','Economy & Business':'#FBBF24','Politics':'#818CF8','Society & Crime':'#FB923C','International & World':'#2DD4BF','Health & Wellness':'#A3E635','Environment':'#5EEAD4'};
const el=id=>document.getElementById(id),period=el('consumption-period'),metric=el('consumption-metric'),parent=el('consumption-parent');
const range=el('trend-range'),mode=el('trend-mode');
const fmt=n=>n.toLocaleString('ko-KR'),pct=(n,d)=>d?(100*n/d).toFixed(1)+'%':'—',sum=(rows,k)=>rows.reduce((n,r)=>n+r[k],0),color=name=>colors[name]||'#94A3B8';
const names=[...new Set(data.all.map(r=>r.parent))].sort();
for(const month of Object.keys(data.months).reverse())period.add(new Option(month,month));
for(const name of names)parent.add(new Option(name,name));
function node(tag,text,cls){const n=document.createElement(tag);if(text!==undefined)n.textContent=text;if(cls)n.className=cls;return n;}
function choose(name){parent.value=parent.value===name?'':name;render();}
function group(rows,key){const result=new Map();for(const r of rows){if(!result.has(r[key]))result.set(r[key],{watches:0,unique:0});const g=result.get(r[key]);g.watches+=r.watches;g.unique+=r.unique;}return [...result].sort((a,b)=>b[1][metric.value]-a[1][metric.value]);}
function gauge(name,g,denominator,tint,onClick,active=false,globalTotal=null,key=null){
 const k=key||metric.value;
 const wrap=node(onClick?'button':'div',undefined,'gauge-button'+(active?' active':''));
 if(onClick){wrap.type='button';wrap.addEventListener('click',onClick);wrap.setAttribute('aria-pressed',String(active));}
 const line=node('div',undefined,'gauge-line');line.append(node('span',name),node('span',pct(g[k],denominator),'gauge-value'));
 const track=node('div',undefined,'gauge-track'),fill=node('div',undefined,'gauge-fill');fill.style.width=(denominator?100*g[k]/denominator:0)+'%';fill.style.background=tint;track.append(fill);
 const extra=globalTotal===null?'':` · 전체 대비 ${pct(g[k],globalTotal)}`;
 wrap.append(line,track,node('small',`${fmt(g.watches)}회 · ${fmt(g.unique)}개${extra}`,'gauge-counts'));return wrap;
}
function cell(row,text){row.append(node('td',text));}
function render(){
 const rows=period.value==='all'?data.all:data.months[period.value],selected=parent.value?rows.filter(r=>r.parent===parent.value):rows;
 const total=sum(rows,metric.value),scope=sum(selected,metric.value),months=Object.keys(data.months);
 el('stat-watches').textContent=fmt(sum(rows,'watches'))+'회';el('stat-unique').textContent=fmt(sum(rows,'unique'))+'개';
 el('stat-period').textContent=period.value==='all'?months.length+'개월':period.value;
 el('stat-range').textContent=period.value==='all'?(months.length?months[0]+' — '+months.at(-1):'기록 없음'):'선택한 달의 전체 기록';
 el('metric-caption').textContent=metric.value==='watches'?'시청 횟수 기준':'고유 영상 기준';
 const bars=el('interest-bars');bars.replaceChildren();
 for(const [name,g] of group(rows,'parent'))bars.append(gauge(name,g,total,color(name),()=>choose(name),parent.value===name));
 if(!rows.length)bars.append(node('p','이 기간에는 기록이 없습니다.','empty'));
 el('detail-title').textContent=parent.value||'전체 카테고리';el('detail-title').style.color=parent.value?color(parent.value):'var(--text)';
 const stats=el('detail-stats');stats.replaceChildren();for(const [label,value] of [['시청 횟수',fmt(sum(selected,'watches'))+'회'],['고유 영상',fmt(sum(selected,'unique'))+'개'],['전체 대비',pct(scope,total)]]){const item=node('div');item.append(node('strong',value),node('span',label));stats.append(item);}
 const children=el('child-bars');children.replaceChildren();
 if(parent.value){for(const [name,g] of group(selected,'child'))children.append(gauge(name,g,scope,color(parent.value),null,false,total));if(!selected.length)children.append(node('p','이 기간에는 해당 카테고리 기록이 없습니다.','empty'));}
 else children.append(node('p','왼쪽 관심사 게이지를 선택하면 하위 카테고리의 비중을 확인할 수 있습니다.','empty'));
 renderTrend();renderSources();
 el('consumption-coverage').textContent=`전체 기록 ${fmt(data.watches)}회 · ${fmt(data.unique)}개 영상 · 분류 미연결 ${fmt(data.unmatched_unique)}개 · 월 경계 ${data.timezone}. 아래 콘텐츠 보관함은 기간 필터와 관계없이 전체 분류 목록을 표시합니다.`;
}
// Show channel concentration and repeat viewing for the selected period and category.
function renderSources(){
 const panel=el('source-panel');if(!data.sources){panel.hidden=true;return;}panel.hidden=false;
 const m=(data.sources[period.value]||{})[parent.value||''];
 el('source-scope').textContent=(period.value==='all'?'전체 기간':period.value)+' · '+(parent.value||'전체 카테고리');
 const stats=el('source-stats'),channels=el('source-channels'),repeats=el('source-repeats');stats.replaceChildren();channels.replaceChildren();repeats.replaceChildren();
 if(!m||!m.watches){stats.append(node('p','이 범위에는 기록이 없습니다.','empty'));el('source-note').textContent='';return;}
 for(const [label,value] of [['상위 5개 채널 비중',m.known_watches?(100*m.top5_share).toFixed(1)+'%':'—'],['시청 절반을 채우는 채널',fmt(m.channels_for_half)+'개'],['실질 채널 수',m.effective_channels?fmt(Math.round(m.effective_channels))+'개':'—'],['반복 시청 비중',pct(m.repeat_watches,m.watches)]]){const item=node('div');item.append(node('strong',value),node('span',label));stats.append(item);}
 const tint=parent.value?color(parent.value):'var(--accent)';
 for(const c of m.top_channels)channels.append(gauge(c.name,c,m.known_watches,tint,null,false,null,'watches'));
 if(!m.top_channels.length)channels.append(node('p','채널 정보가 연결된 시청이 없습니다.','empty'));
 for(const r of m.top_repeats){const li=node('li',r.title);li.append(node('small',`${fmt(r.watches)}회${r.channel?' · '+r.channel:''}`));repeats.append(li);}
 if(!m.top_repeats.length)repeats.append(node('p','반복 시청한 영상이 없습니다.','empty'));
 el('source-note').textContent=`채널 확인 ${pct(m.known_watches,m.watches)} (${fmt(m.known_watches)}/${fmt(m.watches)}회) · 채널 ${fmt(m.channels)}개 · 반복 시청 영상 ${fmt(m.repeated_videos)}개 · 채널 게이지는 시청 횟수 기준`;
}
// Draw monthly stacks from the same aggregate data, without external libraries.
function renderTrend(){
 let entries=Object.entries(data.months);if(range.value!=='all')entries=entries.slice(-Number(range.value));
 const countMax=Math.max(1,...entries.map(([,rows])=>sum(rows,metric.value)));
 const chart=el('month-chart');chart.replaceChildren();chart.style.minWidth=(entries.length*40)+'px';
 const axis=el('chart-axis');axis.replaceChildren();const max=mode.value==='share'?100:countMax;
 for(const fraction of [1,.5,0])axis.append(node('span',mode.value==='share'?max*fraction+'%':fmt(Math.round(max*fraction))));
 for(const [month,rows] of entries){
 const column=node('div',undefined,'month-column'+(period.value===month?' selected':'')),stack=node('div',undefined,'month-stack');
 const denominator=sum(rows,metric.value);stack.style.height=(mode.value==='share'?(denominator?100:0):100*denominator/countMax)+'%';
 for(const name of names){const amount=sum(rows.filter(r=>r.parent===name),metric.value);if(!amount)continue;
 const segment=node('button',undefined,'month-segment');segment.type='button';segment.style.height=(100*amount/denominator)+'%';segment.style.background=color(name);segment.style.opacity=parent.value&&parent.value!==name?'.16':'1';
 const description=`${month} · ${name}: ${fmt(amount)}${metric.value==='watches'?'회':'개'} (${pct(amount,denominator)})`;
 segment.title=description;segment.setAttribute('aria-label',description);segment.addEventListener('click',()=>{period.value=month;parent.value=name;render();});stack.append(segment);}
 column.append(stack,node('span',month.slice(2).replace('-','.'),'month-label'));chart.append(column);}
 const legend=el('chart-legend');legend.replaceChildren();for(const name of names){const button=node('button');button.type='button';button.setAttribute('aria-pressed',String(parent.value===name));const dot=node('i');dot.style.background=color(name);button.append(dot,document.createTextNode(name));button.style.opacity=parent.value&&parent.value!==name?'.4':'1';button.addEventListener('click',()=>choose(name));legend.append(button);}
 el('trend-note').textContent=(metric.value==='watches'?'시청 횟수':'고유 영상 수')+' 기준 · '+(mode.value==='share'?'각 월 전체를 100%로 표시':'각 월의 전체 건수를 높이로 표시')+(parent.value?' · '+parent.value+' 강조':' · 카테고리 색상을 눌러 선택')+' · 상단 기간과 독립적인 추이';
 const body=el('consumption-months');body.replaceChildren();for(const [month,rows] of entries){const selected=parent.value?rows.filter(r=>r.parent===parent.value):rows,tr=node('tr');for(const value of [month,fmt(sum(selected,'watches')),fmt(sum(selected,'unique')),pct(sum(selected,'watches'),sum(rows,'watches')),pct(sum(selected,'unique'),sum(rows,'unique'))])cell(tr,value);body.append(tr);}
}
for(const input of [period,metric,parent,range,mode])input.addEventListener('change',render);render();
})();
