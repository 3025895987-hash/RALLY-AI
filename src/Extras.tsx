import {useState,useEffect} from 'react'
import {ArrowUpRight,ChevronRight,Download,Film,Play,ScanLine,Settings2,Undo2,UserRound} from 'lucide-react'
import {api,reason} from './net'
import {coaching,clock} from './domain'
import {Sheet} from './Shared'
import type {Job, Personal, Rally} from './types'
type Coach={name:string;venue:string;tags:string[];bio:string;contact?:string}
export function CoachCard({data,seek}:{data:Personal;seek:(t:number)=>void}){
 const [people,set]=useState<Coach[]>([]),[selected,open]=useState<Coach>(),[failed,fail]=useState(false)
 const advice=coaching(data)
 useEffect(()=>{
   api<Coach[]>('/api/coaches').then(set).catch(()=>fail(true))
 },[])
 const matched=people.filter(p=>advice.tag&&p.tags.includes(advice.tag))
 return <section id="coach" className="coach-card">
 <h2 className="r-heading"><em>04</em>训练建议</h2>
 <div className="coach-body">
 <h3>{advice.title}</h3><p>{advice.fact}</p>
 {advice.time!=null&&<button className="text-btn" onClick={()=>seek(advice.time!)}><Play size={14} fill="currentColor"/>回看这一拍 · {clock(advice.time)}</button>}
 {advice.drill&&<><h4>下一次怎么练</h4><p>{advice.drill}</p></>}
 {advice.tag&&<><h4>擅长{advice.tag}的线下教练</h4>
 {matched.map(c=><button key={c.name+c.venue} className="person-row" onClick={()=>open(c)}>
 <span className="coach-icon"><UserRound/></span><span><b>{c.name}</b><small>{c.venue} · {c.tags.join(' / ')}</small></span><ChevronRight size={18}/></button>)}
 {!matched.length&&<p>{failed?'教练资料暂时不可用':'暂无匹配的教练，建议咨询球馆的'+advice.tag+'专项课。'}</p>}</>}
 </div>
 {selected&&<Sheet title={selected.name} onClose={()=>open(undefined)}>
 <div className="coach-body"><b>{selected.venue}</b><h4>教学专长</h4><p>{selected.tags.join(' · ')}</p>
 <h4>推荐理由</h4><p>本次建议练习{advice.tag}。{selected.bio}</p>
 {selected.contact&&<><h4>课程咨询</h4><p>{selected.contact}</p>{/^[0-9 +()\-]{5,30}$/.test(selected.contact)&&<a className="primary full" href={'tel:'+selected.contact}>联系教练<ArrowUpRight size={18}/></a>}</>}</div></Sheet>}
 </section>
}
export function Exporter({id,parts,onClose}:{id:string;parts:Rally[];onClose:()=>void}){
 const [picked,change]=useState<number[]>(parts.length<=12&&parts.reduce((n,p)=>n+p.end-p.start,0)<=120?parts.map((_,i)=>i):[])
 const [busy,wait]=useState(false),[url,done]=useState(''),[error,warn]=useState('')
 const selected=parts.filter((_,i)=>picked.includes(i))
 const duration=selected.reduce((n,p)=>n+p.end-p.start,0)
 useEffect(()=>()=>{if(url)URL.revokeObjectURL(url)},[url])
 async function exportClips(){
   const c=new AbortController(),timer=setTimeout(()=>c.abort(),120000)
   wait(true);warn('')
   try{
     const response=await fetch('/api/jobs/'+id+'/highlight',{method:'POST',headers:{'Content-Type':'application/json'},
       body:JSON.stringify({ranges:selected.map(s=>[s.start,s.end])}),signal:c.signal})
     if(!response.ok)throw Error((await response.json()).detail||'导出失败，请重试')
     const blob=await response.blob()
     if(!blob.size||!blob.type.includes('video'))throw Error('集锦生成失败，请重试')
     done(URL.createObjectURL(blob))
   }catch(e){warn(c.signal.aborted||e instanceof TypeError?'连接超时，请稍后重试':reason(e))}finally{clearTimeout(timer);wait(false)}
 }
 return <Sheet title={url?'集锦已生成':'一键集锦'} onClose={onClose} busy={busy}>
 {url?<><video className="upload-preview" playsInline controls src={url}/><a download="rally-highlights.mp4" className="primary full" href={url}><Download size={18}/>下载 MP4</a></>:
 <><p className="hint">选取原片片段，最多 12 段，共 2 分钟。</p>
 {parts.map((p,i)=><label className="pick-row" key={i}>
 <input type="checkbox" disabled={busy} checked={picked.includes(i)} onChange={e=>change(e.target.checked?[...picked,i]:picked.filter(n=>n!==i))}/>
 片段 {i+1}<time>{clock(p.start)} – {clock(p.end)}</time></label>)}
 {error&&<p className="warning">{error}</p>}
 {duration>120&&<p className="warning">超过两分钟，请先在回放中分段后再选取。</p>}
 <button disabled={busy||!selected.length||duration>120||selected.length>12} className="primary full" onClick={exportClips}><Film size={17}/>{busy?'正在生成集锦…':'生成集锦 · '+clock(Math.round(duration))}</button></>}</Sheet>
}
export function TitleEdit({job,onUpdate,onClose}:{job:Job;onUpdate:(j:Job)=>void;onClose:()=>void}){
 const [name,set]=useState(job.title),[busy,wait]=useState(false),[error,warn]=useState('')
 return <Sheet title="训练名称" busy={busy} onClose={onClose}>
 <form onSubmit={async e=>{e.preventDefault();if(busy||!name.trim())return;wait(true)
 try{onUpdate(await api<Job>('/api/jobs/'+job.id,'PATCH',{title:name.trim()}));onClose()}catch(e){warn(reason(e))}finally{wait(false)}}}>
 <input aria-label="训练名称" maxLength={100} className="field" value={name} onChange={e=>set(e.target.value)} autoFocus/>
 {error&&<p className="warning">{error}</p>}
 <button className="primary full" disabled={!name.trim()||busy}>保存名称</button></form></Sheet>
}
export function SplitSheet({at,duration,marks,save,onClose}:{at:number;duration:number;marks:number[];save:(v:number[])=>void;onClose:()=>void}){
 const [error,warn]=useState('')
 const canAdd=[0,...marks,duration].every(m=>Math.abs(m-at)>=.2)
 function commit(v:number[]){try{save(v);onClose()}catch{warn('浏览器无法保存，请检查可用空间')}}
 return <Sheet title="手动分段" onClose={onClose}>
 <p className="hint">在两次对拉之间暂停，再添加分界。分段保存在这个浏览器中。</p>
 <button className="primary full" disabled={!canAdd} onClick={()=>commit([...marks,at].sort((a,b)=>a-b))}>在 {at.toFixed(2)} 秒分开</button>
 {!canAdd&&<p className="hint">请先拖动进度条，避开开头、结尾和已有分界。</p>}
 {marks.map(m=><button key={m} className="pick-row" onClick={()=>commit(marks.filter(v=>v!==m))}><time>{m.toFixed(2)} 秒</time><Undo2 size={16}/>移除分界</button>)}
 {error&&<p className="warning">{error}</p>}
 </Sheet>
}
export function Menu({open,onClose}:{open:(type:'title'|'calibrate'|'export'|'pick')=>void;onClose:()=>void}){
 return <Sheet title="训练选项" onClose={onClose}>
 <button className="pick-row" onClick={()=>open('pick')}><UserRound size={19}/>切换球员</button>
 <button className="pick-row" onClick={()=>open('title')}><Settings2 size={19}/>修改训练名称</button>
 <button className="pick-row" onClick={()=>open('calibrate')}><ScanLine size={19}/>校准球场</button>
 <button className="pick-row" onClick={()=>open('export')}><Film size={19}/>制作集锦</button></Sheet>
}
