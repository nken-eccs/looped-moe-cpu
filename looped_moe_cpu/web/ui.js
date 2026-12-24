'use strict';
const el = id => document.getElementById(id);
const input = el('prompt'), historyPane = el('history'), log = el('log');
const send = el('send'), stopBtn = el('stop');
let conversation = [], running = null, composing = false;

for (let i=0; i<35; i++) {
  const a = i/34, oval = document.createElementNS('http://www.w3.org/2000/svg','ellipse');
  const values = {cx:155,cy:72.5,rx:115-28*Math.sin(Math.PI*a),ry:21+27*Math.sin(Math.PI*a),
    transform:'rotate('+(-27+54*a)+' 155 72.5)',opacity:0.45+0.28*Math.cos(2*Math.PI*a)};
  for (const [key,val] of Object.entries(values)) oval.setAttribute(key,String(val));
  el('paths').append(oval);
}
async function health(){
  const badge = el('health');
  try {
    const res = await fetch('/health');
    if (!res.ok || (await res.json()).model !== 'neutrino-2') throw Error();
    badge.className='ready'; badge.textContent='稼働中';
  } catch {
    badge.className='off'; badge.textContent='未接続';
  }
}
health();
window.addEventListener('online',health);
window.addEventListener('focus',health);
function refresh(){
  input.style.height='auto';
  input.style.height=input.scrollHeight+'px';
  send.disabled=!input.value.trim();
  send.hidden=!!running;
  stopBtn.hidden=!running;
}
function bottom(){historyPane.scrollTop=historyPane.scrollHeight;}
function nearEnd(){return historyPane.scrollHeight-historyPane.scrollTop-historyPane.clientHeight<110;}
function node(type,cls,parent,text){
  const x=document.createElement(type);
  if(cls) x.className=cls;
  if(text) x.textContent=text;
  parent.append(x);
  return x;
}
function copyControl(parent,content){
  const b=node('button','',parent);
  b.innerHTML='<svg viewBox="0 0 24 24"><rect x="8" y="8" width="13" height="13" rx="2"/><path d="M16 5V4a1 1 0 0 0-1-1H5a2 2 0 0 0-2 2v10a1 1 0 0 0 1 1h1"/></svg>';
  const label=node('span','',b,'コピー');
  b.onclick=async()=>{
    try {
      await navigator.clipboard.writeText(content);
      label.textContent='コピーしました';
    } catch {
      const range=document.createRange();
      range.selectNodeContents(parent.previousElementSibling);
      const s=window.getSelection(); s.removeAllRanges();s.addRange(range);
      label.textContent='選択しました';
    }
    setTimeout(()=>{label.textContent='コピー';},1700);
  };
}
function cancel(){
  if (!running) return;
  const req=running;
  req.controller.abort();
  fetch('/stop',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({request_id:req.id}),keepalive:true}).catch(()=>{});
}
function reset(){
  cancel();running=null;conversation=[];
  log.replaceChildren();document.body.classList.remove('live');
  input.value='';el('capacity').textContent='4K コンテキスト';
  refresh();input.focus();
}
async function ask(question){
  const text=question.trim();
  if (!text || running) return;
  const id=Array.from(crypto.getRandomValues(new Uint8Array(16)),x=>x.toString(16).padStart(2,'0')).join('');
  const req=running={controller:new AbortController(),id};
  const messages=[...conversation,{role:'user',content:text}];
  document.body.classList.add('live');
  node('div','user',log,text);
  const row=node('div','assistant',log), logo=node('img','',row);
  logo.src='/logo.svg';logo.alt='';
  node('b','',row,'Neutrino-2');
  const answer=node('div','answer loading',row,'入力を処理中');
  const stats=node('div','stats',row);
  input.value='';refresh();bottom();
  let output='',finish='',timing,usage,complete=false;
  try {
    const res=await fetch('/v1/chat/completions',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({messages,stream:true,model:'neutrino-2',request_id:id}),signal:req.controller.signal});
    if (!res.ok) {
      const msg=await res.json().catch(()=>null);
      throw Error(msg?.error?.message || 'サーバーに接続できません。少し待って再送してください。');
    }
    const reader=res.body.getReader(), decoder=new TextDecoder();
    let buf='';
    while (!complete) {
      const {value,done}=await reader.read();
      if(done) break;
      if(running!==req) return;
      buf+=decoder.decode(value,{stream:true});
      const parts=buf.split('\n');
      buf=parts.pop();
      for(const line of parts){
        if(!line.startsWith('data: ')) continue;
        if(line.trim()==='data: [DONE]'){complete=true;break;}
        const msg=JSON.parse(line.slice(6));
        if(msg.error) throw Error('推論に失敗しました。もう一度お試しください。');
        const choice=msg.choices[0], chunk=choice.delta.content;
        if(chunk) {
          const scroll=nearEnd();
          if(!output) {answer.className='answer';answer.textContent='';}
          output+=chunk;
          answer.append(document.createTextNode(chunk));
          if(scroll) bottom();
        }
        if(choice.finish_reason) {
          finish=choice.finish_reason;timing=msg.timing;usage=msg.usage;
        }
      }
    }
    if(!complete || !output) throw Error('回答を取得できませんでした。再送してください。');
  } catch(err) {
    if(running!==req) return;
    const aborted=req.controller.signal.aborted;
    finish=aborted?'stopped':'error';
    if(!output){
      answer.className=aborted?'answer':'answer error';
      answer.textContent=aborted?'生成を停止しました。':(err.name==='TypeError'?'接続を確認して、もう一度お試しください。':err.message);
      if(!input.value) input.value=text;
    }
    if(!aborted) health();
  } finally {
    if(running===req){
      const scroll=nearEnd();
      if(output.trim()){
        conversation=[...messages,{role:'assistant',content:output}];
        const status=finish==='stopped'?'途中で停止しました':finish==='length'?'出力上限に達しました':finish==='error'?'接続が途切れました':
          (usage.completion_tokens+' トークン · '+timing.seconds.toFixed(1)+' 秒');
        const rate=timing?.tokens_per_second;
        const label=node('span','',stats,status+(rate>0?' · '+rate.toFixed(1)+' トークン/秒':''));
        if(timing?.first_token>0){
          label.title='回答開始まで '+timing.first_token.toFixed(2)+' 秒。生成速度は回答開始後の平均です。';
        }
        copyControl(stats,output);
        if(usage) el('capacity').textContent=usage.total_tokens.toLocaleString('ja-JP')+' / 4,096 トークン';
      }
      running=null;refresh();
      if(scroll) bottom();
    }
  }
}
input.addEventListener('input',refresh);
input.addEventListener('compositionstart',()=>composing=true);
input.addEventListener('compositionend',()=>composing=false);
input.addEventListener('keydown',e=>{
  if(e.key==='Enter' && !e.shiftKey && !e.isComposing && !composing && e.keyCode!==229 && !matchMedia('(pointer:coarse)').matches) {
    e.preventDefault();
    if(!running) ask(input.value);
  }
});
el('ask').onsubmit=e=>{e.preventDefault();ask(input.value);};
el('new').onclick=reset;
stopBtn.onclick=cancel;
el('info').onclick=()=>el('about').showModal();
el('about').onclick=e=>{if(e.target===el('about') && e.target.getBoundingClientRect().left>e.clientX) e.target.close();};
const examples=['ニュートリノとは何ですか？小学生にもわかるように一文で説明してください。','「明日お会いできるのを楽しみにしています」を自然な英語に訳してください。','卵とご飯を使って、15分で作れる夕食を一つ提案してください。作り方は3ステップで簡潔に。'];
document.querySelectorAll('#examples button').forEach((button,i)=>button.onclick=()=>ask(examples[i]));
refresh();
