import {useEffect,useRef,useState,useMemo} from 'react'
import {Pause,Play,X,Flag,Check,ChevronRight,Undo2,Trash2,Eye,EyeOff,SlidersHorizontal,VolumeX,Volume2} from 'lucide-react'
import type {Edit, EventData,Job,Result,Side,Point} from './types'
import {source,reason} from './net'
import {clock,reviewed,playWindow} from './domain'
import {Sheet} from './Shared'
import './replay.css'

export type Cue={at:number;end?:number;play:boolean}
const label=(e:EventData,me:Side|null)=>e.kind==='bounce'?'落地':e.side===me?'我击球':e.side?'对手击球':'击球'
function MarkEditor({e,onClose,onSave,changed,review}:{e:EventData;onClose:()=>void;onSave:(v:Edit|null)=>Promise<void>;changed:boolean;review?:boolean}){
 const added=e.id.startsWith('manual-')
 const [stroke,changeStroke]=useState<Edit['stroke']>(e.stroke??'unknown')
 const [kind,select]=useState<Edit['kind']>(e.kind)
 const [point,place]=useState<Point|undefined>(e.court_uv)
 const [side,choose]=useState<Side>(e.side??'near')
 const [verdict,decide]=useState<Edit['verdict']>(e.verdict)
 const [busy,setBusy]=useState(false),[error,warn]=useState('')
 async function save(edit:Edit|null){
   if(busy)return
   setBusy(true);try{await onSave(edit);onClose()}catch(err){warn(reason(err))}finally{setBusy(false)}
 }
 return <Sheet title={(added&&!changed?'补记击球 · ':'更正标记 · ')+e.time_s.toFixed(2)+' 秒'} onClose={onClose} busy={busy}>
 {!added&&<div className="event-options">{(['hit','bounce','deleted'] as const).map((v,i)=><button key={v} aria-pressed={kind===v} onClick={()=>select(v)}>{['击球','落地','删除标记'][i]}</button>)}</div>}
 {kind==='hit'?<div className="event-options">{(['near','far'] as const).map(s=><button key={s} aria-pressed={side===s} onClick={()=>choose(s)}>{s==='near'?'近端球员':'远端球员'}</button>)}</div>:null}
 {kind==='hit'&&<div className="event-options">{(['forehand','backhand','serve','unknown'] as const).map((s,i)=>
   <button key={s} aria-pressed={stroke===s} onClick={()=>changeStroke(s)}>{['正手','反手','发球','未分类'][i]}</button>)}</div>}
 {review&&kind==='hit'&&<>
  <div className="hint">本拍结果</div>
  <div className="event-options verdict-options" role="group" aria-label="本拍结果">
    {([undefined,'in','net','out','unknown'] as const).map((v,i)=>
      <button key={v??'auto'} aria-pressed={verdict===v} onClick={()=>decide(v)}>
        {['自动','成功','下网',stroke==='serve'?'未进区':'出界','待定'][i]}
      </button>)}
  </div>
 </>}
 {kind==='bounce'?<><p className="hint">按原片方向，轻点球场标出落点。下方为近端。</p>
 <svg className="edit-court" viewBox="-24 -12 148 224" aria-label="选择落点" onClick={evt=>{
 const box=evt.currentTarget.getScreenCTM()
 if(!box)return
 const p=new DOMPoint(evt.clientX,evt.clientY).matrixTransform(box.inverse());place([p.x/100,p.y/200])}}>
 <path d="M-16 0 H116 V200 H-16Z M0 0V200 M100 0V200 M0 46H100 M0 154H100 M50 46V154" fill="#164b40" stroke="#9bd3b6" vectorEffect="non-scaling-stroke"/>
 <path d="M-22 100H122" stroke="#fafafa" strokeWidth="2"/>
 {point&&<circle cx={point[0]*100} cy={point[1]*200} r="4.2" fill="var(--lime)" stroke="#121212"/>}
 </svg></>:null}
 {kind==='deleted'?<p className="hint">此标记将从报告中移除，之后可在修正记录中恢复。</p>:null}
 {changed&&<button className="text-btn" disabled={busy} onClick={()=>save(null)}><Undo2 size={15}/>{added?'删除补记':'恢复原判'}</button>}
 {error&&<p className="warning">{error}</p>}
 <button className="primary full" disabled={busy||kind==='bounce'&&!point} onClick={()=>save(kind==='hit'?{id:e.id,kind,side,stroke,verdict,...(added?{frame:e.frame}:{})}:kind==='deleted'?{id:e.id,kind}:{id:e.id,kind,court_uv:point})}>
 {kind==='deleted'?<Trash2 size={16}/>:<Check size={16}/>}{added&&!changed?'保存补记':'保存更正'}</button>
 </Sheet>
}
function Racket({points}:{points:Point[]}){
 if(points.length!==5)return null
 const [top,bottom,handle,left,right]=points
 const face=[top,right,bottom,left]
 // Tangents at the four rim points follow the opposite pair of landmarks.
 const control=(i:number,sign:number)=>face[i].map((v,j)=>v+sign*.276*(face[(i+1)%4][j]-face[(i+3)%4][j]))
 const rim=face.map((_,i)=>{
   const next=(i+1)%4
   return 'C'+control(i,1)+' '+control(next,-1)+' '+face[next]
 }).join(' ')
 return <g className="racket">
 <path d={'M'+handle+' L'+bottom+' M'+top+' '+rim+' Z'} fill="none" stroke="currentColor" strokeWidth={1.7}/>
 {points.map(([x,y],i)=><circle key={i} cx={x} cy={y} r={i===2?2.4:2} fill={i===2?'white':'currentColor'} stroke="#102331" strokeWidth={.7}/>)}
 </g>
}
function Tracks({now,r,events,from,traces,rackets}:{now:number;r:Result;events:EventData[];from:number;traces:boolean;rackets:boolean}){
 const i=Math.min(r.positions.length-1,Math.max(0,Math.floor(now*r.fps+.0001)))
 const tail=r.positions.slice(Math.max(Math.round(from*r.fps),i-Math.round(.25*r.fps)),i+1)
 const dot=r.positions[i]
 const recent=events.filter(e=>e.image_xy&&e.time_s>=from&&e.time_s<=now+.001&&now-e.time_s<(e.kind==='hit'?.35:2.6))
 return <svg viewBox="0 0 640 360" preserveAspectRatio="none" className="traces" aria-hidden="true">
 {rackets&&r.racket_frames?.[i]?.map((points,n)=><Racket key={n} points={points}/>)}
 {traces&&<>
 {tail.map((p,n)=>p&&tail[n-1]?<line key={n} x1={tail[n-1]![0]} y1={tail[n-1]![1]} x2={p[0]} y2={p[1]}
 stroke="#e4ff04" strokeLinecap="round" opacity={(n+1)/tail.length} strokeWidth={.75+2*n/tail.length}/>:null)}
 {dot&&<circle cx={dot[0]} cy={dot[1]} r="5.5" stroke="var(--lime)" strokeWidth="1.6" fill="none"/>}
 {recent.map(e=>e.kind==='bounce'?
 <ellipse key={e.id} cx={e.image_xy![0]} cy={e.image_xy![1]} rx={10} ry={4.7} stroke="#0fffcf" strokeWidth="2" fill="#00ffb420"/>:
 <g key={e.id} className={e.estimated?'contact estimated':'contact'} transform={'translate('+e.image_xy!+')'}>
 <circle r={12} stroke="currentColor" strokeWidth={2} strokeDasharray={e.estimated?'5 3':undefined} fill="none"/>
 {e.estimated?<path d="M-4 -4L4 4M-4 4L4 -4" stroke="currentColor" strokeWidth={2}/>:<circle r={2.6} fill="currentColor"/>}
 </g>)}
 </>}
 </svg>
}
type Props={job:Job;r:Result;cue:Cue;onClose?:()=>void;onEdit?:(e:Edit[])=>Promise<void>;onSplit?:(t:number)=>void}
export function Replay({job,r,cue,onClose,onEdit,onSplit}:Props){
 const ref=useRef<HTMLVideoElement>(null)
 const [silent,mute]=useState(true),[aspect,resize]=useState(16/9)
 const [playing,play]=useState(false),[now,time]=useState(cue.at),[rate,speed]=useState(1)
 const [traces,show]=useState(true),[error,warn]=useState(''),[editor,set]=useState<EventData>(),[manage,toggle]=useState(false)
 const [rackets,showRackets]=useState(true)
 const hasRackets=useMemo(()=>!!r.racket_frames&&Object.keys(r.racket_frames).length>0,[r.racket_frames])
 const end=useRef<number|undefined>(cue.end), list=useRef<HTMLDivElement>(null)
 const events=useMemo(()=>reviewed(r),[r])
 let active=events.length-1
 while(active>=0&&events[active].time_s>now+.03)active--
 const from=r.rallies?.find(v=>v.start<=now&&v.end>now)?.start??0
 if(active>=0&&events[active].time_s<from)active=-1
 const last=events[active]
 const path=source(job,'video.mp4').split('?')[0]
 function start(){
   const el=ref.current
   if(!el)return
   el.play().catch((err)=>{if(err.name!=='AbortError'&&err.name!=='NotAllowedError')warn('暂时无法播放，请重试')})
 }
 function jump(at:number,run=false,until?:number){
  const el=ref.current;if(!el)return
  end.current=until;time(at);el.currentTime=Math.max(0,at);el.playbackRate=rate
  if(run)start();else el.pause()
 }
 useEffect(()=>{
  const el=ref.current!
  const go=()=>jump(cue.at,cue.play,cue.end)
  if(el.readyState>=1)go()
  else el.addEventListener('loadedmetadata',go,{once:true})
  return ()=>el.removeEventListener('loadedmetadata',go)
 },[cue,path])
 useEffect(()=>{
   if(!playing)return
   let raf=0
   const tick=()=>{
    const el=ref.current;if(!el)return
    if(end.current!=null&&el.currentTime>=end.current-.01){el.pause();end.current=undefined}
    time(el.currentTime);raf=requestAnimationFrame(tick)
   }
   tick();return ()=>cancelAnimationFrame(raf)
 },[playing])
 useEffect(()=>{
   if(active<0||!list.current)return
   const row=list.current.children[active] as HTMLElement
   if(row)list.current.scrollTop=row.offsetTop-list.current.clientHeight/2+row.offsetHeight/2
 },[active])
 const edit=(entry:EventData)=>{jump(entry.time_s);set(entry)}
 const review=(t:number)=>{const clip=playWindow(r,t);jump(clip.at,true,clip.end)}
 const edited=(r.edits||[])
 function addHit(){
   const frame=Math.min(r.positions.length-1,Math.max(0,Math.round((ref.current?.currentTime??now)*r.fps)))
   const existing=events.find(e=>e.frame===frame&&e.kind==='hit')
   edit(existing??{id:'manual-'+frame,frame,time_s:frame/r.fps,kind:'hit',side:job.side??'near'})
 }
 const describe=(e:EventData)=>r.multi&&e.kind==='hit'?(e.side==='near'?'近端':'远端')+
    (e.stroke==='serve'?'发球':e.stroke==='forehand'?'正手':e.stroke==='backhand'?'反手':'击球'):label(e,job.side)
 return <div className="player-panel">
 <div className="player-heading"><h3>球路回放</h3>
 <button className="plain" aria-label={silent?'打开声音':'静音'} onClick={()=>{if(ref.current)ref.current.muted=!silent;mute(!silent)}}>{silent?<VolumeX size={18}/>:<Volume2 size={18}/>}</button>
 {hasRackets&&<button aria-pressed={rackets} className="overlay-toggle racket-toggle" onClick={()=>showRackets(!rackets)}>
 <svg aria-hidden="true" width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
 <g transform="rotate(38 12 12)"><ellipse cx="12" cy="8.5" rx="5.4" ry="7"/><path d="M12 15.5V22.5"/></g>
 </svg>球拍</button>}
 <button aria-pressed={traces} className="overlay-toggle" onClick={()=>show(!traces)}>{traces?<Eye size={17}/>:<EyeOff size={17}/>} 轨迹</button>
 {onClose&&<button className="plain" aria-label="关闭回放" onClick={onClose}><X size={22}/></button>}</div>
 <div className="viewfinder" style={{aspectRatio:aspect,maxWidth:55*aspect+'vh'}}>
 <video ref={ref} playsInline muted={silent} preload="metadata" src={path} poster={source(job,'cover.jpg')} aria-label="训练录像"
 onLoadedMetadata={e=>{const v=e.currentTarget;if(v.videoHeight&&v.videoWidth)resize(v.videoWidth/v.videoHeight)}}
 onPlay={()=>play(true)} onPause={()=>play(false)} onSeeked={e=>time(e.currentTarget.currentTime)}
 onLoadedData={()=>warn('')} onError={()=>warn('视频无法加载，请检查连接后重试')}/>
 {(traces||hasRackets&&rackets)&&<Tracks now={now} r={r} events={events} from={from} traces={traces} rackets={rackets}/>}
 <button className="main-play" aria-label={playing?'暂停视频':'播放视频'} onClick={()=>playing?ref.current?.pause():start()}>{!playing&&<Play size={22} fill="currentColor"/>}</button>
 {last&&traces&&now-last.time_s<1.2&&<span className="last-tag">{describe(last)}{last.estimated&&<span className="estimate"> · 推算</span>} · {last.time_s.toFixed(2)} s</span>}
 </div>
 {error&&<button className="warning" onClick={()=>{ref.current?.load();warn('')}}>{error}</button>}
 <div className="scrub">
 <button aria-label={playing?'暂停':'播放'} className="plain" onClick={()=>playing?ref.current?.pause():start()}>{playing?<Pause size={17} fill="currentColor"/>:<Play size={17} fill="currentColor"/>}</button>
 <span className="num">{clock(now>=r.duration-1/r.fps?Math.round(r.duration):now)}</span>
 <input type="range" aria-label="播放进度" min={0} max={r.duration} step={1/r.fps} value={now} onChange={e=>jump(Number(e.target.value),playing)}/>
 <span className="num">{clock(Math.round(r.duration))}</span>
 <select value={rate} aria-label="播放速度" onChange={e=>{const x=Number(e.target.value);speed(x);ref.current!.playbackRate=x}}>{[.25,.5,1,1.5,2].map(n=><option value={n} key={n}>{n}×</option>)}</select></div>
 <div className="event-head"><b>逐拍记录</b><span>{events.filter(e=>e.kind==='hit').length} 拍 · {events.filter(e=>e.kind==='bounce').length} 次落地</span>
 {onSplit&&<button onClick={()=>{ref.current?.pause();onSplit(now)}}><Flag size={14}/>分段</button>}
 {onEdit&&<button onClick={()=>{ref.current?.pause();toggle(!manage)}}><SlidersHorizontal size={14}/>{manage?'完成':'修正'}</button>}</div>
 {manage&&r.positions.length>0&&<button className="add-hit" onClick={addHit}>＋ 补记击球 · {now.toFixed(2)} 秒</button>}
 <div className="event-list" ref={list}>
 {events.map((e,i)=><div key={e.id} className={'event '+(active===i?'cur':'')}>
 <button className="event-link" onClick={()=>manage?edit(e):review(e.time_s)}>
 <i className={e.kind}/>{describe(e)}{e.estimated&&<small className="estimate">推算</small>}{edited.some(v=>v.id===e.id)&&<small>已修正</small>}<time>{e.time_s.toFixed(2)} s</time>{manage?'更正':<ChevronRight size={16}/>}</button></div>)}
 {!events.length&&<p className="hint">暂无击球标记</p>}
 {manage&&edited.filter(v=>v.kind==='deleted').map(v=>{
   const item=r.events.find(e=>e.id===v.id)!
   return <button className="event-link" key={item.id} onClick={()=>edit(item)}><Undo2 size={15}/>已移除 · {item.time_s.toFixed(2)} 秒<time>恢复</time></button>
 })}
 </div>
 {editor&&onEdit&&<MarkEditor e={editor} review={r.canReviewOutcome} changed={edited.some(x=>x.id===editor.id)} onClose={()=>set(undefined)} onSave={async v=>{
   const changed=edited.filter(x=>x.id!==editor.id)
   if(v)changed.push(v)
   await onEdit(changed)
 }}/>}
 </div>
}
