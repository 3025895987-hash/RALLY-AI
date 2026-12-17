import {useState,useEffect,useMemo,useRef} from 'react'
import {ArrowUp,ChevronRight,ChevronsLeftRight,Ellipsis,Film,Play,ScanLine,ArrowRight} from 'lucide-react'
import {Header,Sheet} from './Shared'
import {Identity} from './main'
import {Sections} from './Sections'
import {FitnessSummary,FitnessDetail,useWeights,WeightSheet} from './Fitness'
import {CoachCard,Exporter,Menu,SplitSheet,TitleEdit} from './Extras'
import {Calibration} from './Calibration'
import {Replay} from './Replay'
import type {Cue} from './Replay'
import {api,loadResult,source,reason} from './net'
import {clock,dateLabel,personal,movement,segments,playWindow,recognitionNote,reviewed} from './domain'
import type {Edit,Job,Personal,Result,Side} from './types'
import './report.css'
type Props={job:Job;jobs:Job[];onUpdate:(v:Job)=>void;onPick:(s:Side)=>Promise<void>;back:()=>void}
type Panel='pick'|'title'|'menu'|'export'|'compare'|'calibrate'|'parts'|'split'|'weight'|null
const links=[['rallies','回合'],['chart','图解'],['stats','数据'],['coach','建议']]
function useWide(){
 const [wide,change]=useState(()=>matchMedia('(min-width: 1000px)').matches)
 useEffect(()=>{const q=matchMedia('(min-width: 1000px)'),listener=()=>change(q.matches)
 q.addEventListener('change',listener);return ()=>q.removeEventListener('change',listener)},[])
 return wide
}
function Rail(){
 const [active,select]=useState(0)
 useEffect(()=>{
   const measure=()=>{
     let i=0
     for(const [n,[id]] of links.entries())if((document.getElementById(id)?.getBoundingClientRect().top??Infinity)<innerHeight*.35)i=n
     if(document.documentElement.scrollHeight-window.scrollY-innerHeight<=2)i=3
     select(i)
   }
   measure();window.addEventListener('scroll',measure,{passive:true});return ()=>window.removeEventListener('scroll',measure)
 },[])
 return <nav aria-label="训练报告目录" className="rail">{links.map(([id,name],i)=>
  <button key={id} aria-current={i===active?'location':undefined} onClick={()=>document.getElementById(id)?.scrollIntoView({block:'start'})}>{name}</button>)}
  <button aria-label="回到顶部" onClick={()=>window.scrollTo(0,0)}><ArrowUp size={18}/></button></nav>
}
function Overview({data,matchHits,drops}:{data:Personal;matchHits?:number;drops?:number}){
 const valid=data.shots.filter(s=>s.stroke!=='serve'&&s.success!==undefined)
 const rate=valid.length>1?+(valid.filter(s=>s.success).length*100/valid.length).toFixed(2):null
 const count=data.shots.filter(s=>s.landing).length
 return <div className="overview">
 {matchHits!=null&&<div><b>{matchHits}</b><small>双方击球</small></div>}
 {drops!=null?<div><b>{drops}</b><small>落地标记</small></div>:
 <div><b>{rate==null?count:rate+'%'}</b><small>{rate==null?'已定位落点':'回球成功率 · 估算'}</small></div>}
 <div><b>{data.shots.length}</b><small>{matchHits==null?'我的击球':data.side==='near'?'近端击球':'远端击球'}</small></div>
 {drops!=null?<div><b>{count}</b><small>{data.side==='near'?'近端落点':'远端落点'}</small></div>:
 <div><b>{clock(Math.round(data.duration),true)}</b><small>{data.multi?'录像时长':'训练时长'}</small></div>}
 {matchHits==null&&!!data.rallyLengths.length&&<div><b>{data.rallyLengths.length}</b><small>完整回合</small></div>}
 </div>
}
function readMarks(id:string):number[]{
 try{const items=JSON.parse(localStorage.getItem('chapters-'+id)??'[]')
 return Array.isArray(items)?items.filter(n=>Number.isFinite(n)):[]}catch{return []}
}
export function Report(props:Props){
 const {job,back}=props
 const [r,set]=useState<Result>(),[error,warn]=useState(''),[retry,load]=useState(0)
 useEffect(()=>{
  let live=true;warn('')
  loadResult(job).then(d=>{if(live)set(d)}).catch(e=>{if(live)warn(reason(e))})
  return ()=>{live=false}
 },[job.id,job.revision,retry])
 if(error||!r)return <><Header back={back}/><main className="center-page"><p>{error||'正在打开训练报告…'}</p>{error&&<button className="primary full" onClick={()=>load(retry+1)}>重试</button>}</main></>
 return <Details {...props} result={r} replace={set}/>
}
function Details({job,jobs,onPick,onUpdate,back,result,replace}:Props&{result:Result;replace:(r:Result)=>void}){
 const wide=useWide()
 const [cue,jump]=useState<Cue>({at:0,play:false}),[watch,view]=useState(false)
 const [panel,open]=useState<Panel>(null),[marks,mark]=useState(()=>readMarks(job.id)),[at,split]=useState(0)
 const [compareId,compare]=useState<string>(),[older,setOlder]=useState<Result>(),[notice,message]=useState('')
 const hasSegments=!!result.rallies?.length||marks.length>0
 const parts=useMemo(()=>segments(result,marks),[result,marks])
 const r=useMemo(()=>marks.length&&!result.rallies?.length?{...result,rallies:parts}:result,[marks,parts,result])
 const me=job.side!
 const [weights,saveWeights]=useWeights(job.id)
 const [segment,selectSegment]=useState(-1)
 const part=r.multi?parts[segment]:undefined
 const stats=useMemo(()=>part?{...r,duration:part.end-part.start,distance:part.distance,
   active_seconds:part.active_seconds,tracked_seconds:part.tracked_seconds}:r,[part,r])
 const current=useMemo(()=>{
   const all=personal(r,me)
   if(!part)return all
   return {...all,distance:undefined,tracked:undefined,active:undefined,...movement(stats,me),
     duration:stats.duration,shots:all.shots.filter(s=>s.time>=part.start&&s.time<part.end)}
 },[r,me,part,stats])
 const other=useMemo(()=>{
   const {shots}=personal(r,me==='near'?'far':'near')
   return part?shots.filter(s=>s.time>=part.start&&s.time<part.end):shots
 },[r,me,part])
 const drops=useMemo(()=>reviewed(r).filter(e=>
   e.kind==='bounce'&&(!part||e.time_s>=part.start&&e.time_s<part.end)),[r,part])
 const located=new Set(current.shots.concat(other).filter(s=>s.landing).map(s=>s.id))
 const linked=drops.filter(e=>e.shot_id&&located.has(e.shot_id)).length
 const note=useMemo(()=>recognitionNote(r),[r])
 const choices=jobs.filter(j=>j.id!==job.id&&j.status==='ready'&&j.side)
 const previous=choices.find(j=>j.id===compareId)??choices.find(j=>j.createdAt<job.createdAt)
 const previousId=previous?.id
 useEffect(()=>{
   let live=true;setOlder(undefined);message('')
   if(!r.multi&&!note&&previous)loadResult(previous).then(v=>{if(live){
     if(recognitionNote(v)||v.multi){if(compareId)message('请选择有完整击球记录的单场训练');return}
     const m=readMarks(previous.id)
     setOlder(m.length&&!v.rallies?.length?{...v,rallies:segments(v,m)}:v)
   }}).catch(()=>{if(live)message('暂时无法读取对比记录，可重新选择。')})
   return ()=>{live=false}
 },[previousId,previous?.revision,note,r.multi,compareId])
 const historical=useMemo(()=>older&&previous?.side?personal(older,previous.side):undefined,[older,previous?.side])
 const modal=useRef<HTMLDialogElement>(null)
 useEffect(()=>{const m=modal.current;if(!wide&&watch)m?.showModal()
   return ()=>{m?.close()}},[wide,watch])
 function play(t:number,end?:number){open(null);jump({at:Math.max(0,t),play:true,end});if(!wide)view(true)}
 const seek=(t:number)=>{const clip=playWindow(r,t);play(clip.at,clip.end)}
 const close=()=>open(null)
 async function onEdit(edits:Edit[]){
   const j=await api<Job>('/api/jobs/'+job.id+'/edits','PUT',{edits,expectedRevision:job.revision});replace({...result,edits});onUpdate(j)
 }
 const player=<Replay job={job} r={r} cue={cue} onEdit={onEdit}
 onClose={wide?undefined:()=>view(false)} onSplit={result.rallies?.length?undefined:t=>{split(t);open('split')}}/>
 const primary=parts.reduce((max,p,i)=>p.count>parts[max].count?i:max,0)
 const clip=(index:number)=>{
  const p=parts[index],pic=source(job,'thumb.jpg?t='+Math.max(p.start,Math.min(p.start+.3,p.end-.1)))
  return <button className="highlight" key={index} aria-label={hasSegments?'播放第 '+(index+1)+' 段':'播放完整录像'} onClick={()=>play(p.start,p.end)}>
    <img alt="" src={pic}/><span>{!hasSegments?'完整录像':r.multi?'第 '+(index+1)+' 段 · '+p.count+' 拍':index===primary?'击球最多':'第 '+(index+1)+' 回合'}</span>
    <b><Play fill="currentColor" size={14}/></b><time>{clock(Math.round(p.end-p.start))}</time></button>
 }
 const show=[primary,...parts.map((_,i)=>i).filter(i=>i!==primary)].slice(0,5)
 return <>
 <Header back={back} right={<div className="report-nav"><button aria-label="训练选项" className="plain" onClick={()=>open('menu')}><Ellipsis/></button></div>}/>
 <main className="report">
 <div className="report-id"><div className="training-meta">
 <span>{dateLabel(job.createdAt)}</span><bdi>{job.title}</bdi></div>
 <button className="player-chip" onClick={()=>open('pick')}><strong>对拉 · 单打</strong>
 <span><img alt="" src={source(job,me+'.jpg')}/>{r.multi?(me==='near'?'近端球员':'远端球员'):me==='near'?'球员 1':'球员 2'}<ChevronsLeftRight size={15}/></span></button>
 </div>
 {wide&&<aside className="sticky-player">{player}</aside>}
 <div className="report-body">
 {job.error&&<button className="warning" onClick={()=>open('calibrate')}>{job.error} · 重新校准</button>}
 <section className="featured" id="rallies">
 <div className="r-heading"><h2><em>01</em>{r.multi?'分段回看':note&&!hasSegments?'录像回看':'精选回合'}</h2>
 <button className="clip-action" onClick={()=>open('export')}><Film size={18}/>一键集锦</button></div>
 {note&&<div className="recognition-note" role="status">
   <span>{note.text}</span>
   {note.time!=null&&note.side===me&&<button onClick={()=>seek(note.time!)}><Play size={13} fill="currentColor"/>回看 {note.time.toFixed(2)} 秒</button>}
 </div>}
 {r.multi&&<div className="segment-filter">
   <div role="group" aria-label="统计范围">
     <button aria-pressed={!part} onClick={()=>selectSegment(-1)}>全部</button>
     {parts.map((p,i)=><button key={p.start} aria-pressed={segment===i} onClick={()=>selectSegment(i)}>第 {i+1} 段</button>)}
   </div>
   <p>{part?clock(part.start)+' – '+clock(part.end):parts.length+' 段 · '+clock(Math.round(r.duration),true)}　已配对 {linked} · 未配对 {drops.length-linked}</p>
 </div>}
 <Overview data={current} drops={r.multi?drops.length:undefined} matchHits={part?.count??(r.multi?parts.reduce((total,part)=>total+part.count,0):undefined)}/>
 {r.calibration==='estimated'?<button className="cal-tip" onClick={()=>open('calibrate')}><ScanLine size={17}/>校准球场后查看跑动距离和热量<ChevronRight size={16}/></button>:
 <FitnessSummary current={current} kg={weights[me]}/>}
 <div className={'reel'+(parts.length===1?' solo':'')}>{r.multi?parts.map((_,i)=>clip(i)):show.map(clip)}</div>
 <button className="all-btn" onClick={()=>r.multi?play(part?.start??0,part?.end):hasSegments?open('parts'):play(0)}><Play size={17} fill="currentColor"/>{r.multi||!hasSegments?'逐拍回看':'查看全部回合'}</button>
 </section>
 {!note&&!r.multi&&(older||choices.length>1||notice)&&<button className="compare-bar" onClick={()=>open('compare')}>{notice||'训练对比'}<span>{previous?dateLabel(previous.createdAt)+' · '+previous.title:'选择训练'}<ChevronRight size={15}/></span></button>}
 <Sections key={segment} current={current} other={other} onPick={onPick} previous={note?undefined:historical} previousDate={previous?dateLabel(previous.createdAt,true):undefined}
    segmentCounts={current.estimatedStats&&r.multi?(part?[part.count]:parts.map(p=>p.count)):undefined}
    fitness={<FitnessDetail result={stats} job={job} weights={weights} edit={()=>open('weight')} calibrate={()=>open('calibrate')}/>}
    onCompare={()=>open('compare')} onSeek={seek}/>
 {r.multi&&!part?<section className="rr-section" id="coach"><div className="r-heading"><h2><em>04</em>分段反馈</h2></div>
   <div className="segment-feedback">{parts.map((p,i)=><button key={p.start} onClick={()=>{selectSegment(i);requestAnimationFrame(()=>document.getElementById('coach')?.scrollIntoView())}}>第 {i+1} 段 · {p.count} 拍</button>)}</div>
 </section>:<CoachCard data={current} seek={seek}/>}
 <button className="end-report" onClick={back}>返回我的训练 <ArrowRight size={16}/></button>
 </div>
 <Rail/>
 </main>
 {!wide&&watch&&<dialog className="mobile-player" aria-label="球路回放" ref={modal} onCancel={()=>view(false)} onClick={e=>{if(e.target===e.currentTarget)view(false)}}>{player}</dialog>}
 {panel==='menu'&&<Menu open={open} onClose={close}/>}
 {panel==='weight'&&<WeightSheet job={job} result={stats} weights={weights} onClose={close} save={saveWeights}/>}
 {panel==='pick'&&<Sheet title="切换球员" onClose={close}><Identity job={job} onClose={close} onPick={async s=>{await onPick(s);close()}}/></Sheet>}
 {panel==='title'&&<TitleEdit job={job} onClose={close} onUpdate={onUpdate}/>}
 {panel==='calibrate'&&<Calibration job={job} result={r} onClose={close} onApply={async corners=>{
  const next=await api<Job>('/api/jobs/'+job.id+'/calibrate','POST',{corners});close();onUpdate(next)
 }}/>}
 {panel==='split'&&<SplitSheet at={at} duration={r.duration} marks={marks} onClose={close}
 save={v=>{localStorage.setItem('chapters-'+job.id,JSON.stringify(v));mark(v)}}/>}
 {panel==='export'&&<Exporter id={job.id} parts={parts} onClose={close}/>}
 {panel==='compare'&&<Sheet title="选择对比训练" onClose={close}>
 {choices.map(j=>
 <button className="pick-row" key={j.id} onClick={()=>{compare(j.id);close()}}><span>{dateLabel(j.createdAt)}　{j.title}</span>{previousId===j.id&&<span className="comparison-pill">当前对比</span>}</button>)}</Sheet>}
 {panel==='parts'&&<Sheet title="全部回合" onClose={close}>
 {parts.map((part,i)=><button className="pick-row" key={i} onClick={()=>play(part.start,part.end)}><Play size={16}/>第 {i+1} 回合 · {part.count} 拍<time>{clock(part.start)} – {clock(part.end)}</time></button>)}</Sheet>}
 </>
}
