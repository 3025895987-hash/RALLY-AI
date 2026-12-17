import {useCallback,useEffect,useRef,useState,Component} from 'react'
import type {ReactNode} from 'react'
import {createRoot} from 'react-dom/client'
import {ArrowUpFromLine,ChevronRight,QrCode,ArrowUpRight,Timer,Film,ChevronLeft,Video,AlertCircle,RefreshCcw,Check} from 'lucide-react'
import '@fontsource/exo-2/latin-900-italic.css'
import '@fontsource/barlow-condensed/latin-500.css'
import '@fontsource/barlow-condensed/latin-600.css'
import '@fontsource/barlow-condensed/latin-700.css'
import './base.css'
import type {Job,Side} from './types'
import {api,source,upload,reason} from './net'
import {clock,dateLabel} from './domain'
import {Connection,Header,Sheet} from './Shared'
import {Report} from './Report'
import {Calibration} from './Calibration'
const key=()=>Array.from(crypto.getRandomValues(new Uint8Array(16)),n=>n.toString(16).padStart(2,'0')).join('')
const go=(path='')=>{location.hash='/'+path}
const getId=()=>location.hash.replace(/^#\/?/,'').split('/')[0]
function Card({job:j}:{job:Job}){
 return <button className="record" onClick={()=>go(j.id)}>
 <span className="rec-cover">{j.status==='ready'?<img src={source(j,'cover.jpg')} alt=""/>:<Film size={25}/>}
 {j.duration?<em>{clock(Math.round(j.duration))}</em>:null}</span>
 <span className="rec-name"><strong>{j.title}</strong>
 <small>{dateLabel(j.createdAt)} · {j.status==='ready'?(j.side?'个人训练报告':'请选择球员'):j.status==='failed'?'分析失败':j.status==='queued'?'正在排队':'分析中 '+j.progress+'%'}</small></span>
 <ChevronRight size={18}/></button>
}
function Home({jobs,notify,onRefresh,banner}:{jobs:Job[];notify:(j:Job)=>void;onRefresh:()=>void;banner:string}){
 const [qr,setQR]=useState(false),[file,pick]=useState<File>(),[error,setError]=useState(''),[busy,setBusy]=useState(false)
 const [pct,progress]=useState(0),[video,setVideo]=useState(''),[showVideo,setShowVideo]=useState(true)
 const [dragging,setDragging]=useState(false)
 const input=useRef<HTMLInputElement>(null),request=useRef(''),controller=useRef<AbortController|null>(null)
 useEffect(()=>()=>controller.current?.abort(),[])
 useEffect(()=>{if(!file)return;const url=URL.createObjectURL(file);setVideo(url);setShowVideo(true);return ()=>URL.revokeObjectURL(url)},[file])
 useEffect(()=>{
   if(!busy)return
   const warn=(e:BeforeUnloadEvent)=>{e.preventDefault();e.returnValue=true}
   window.addEventListener('beforeunload',warn)
   return ()=>window.removeEventListener('beforeunload',warn)
 },[busy])
 function choose(f:File|undefined){
  if(!f||controller.current)return
  setError('');progress(0);request.current=key()
  if(!f.size||!/[.](mp4|mov|m4v|webm|mkv|avi|3gp)$/i.test(f.name)){
    setError(!f.size?'录像文件是空的，请重新选择':'请选择 MP4、MOV 或其他支持的视频文件');pick(undefined);return
  }
  pick(f)
 }
 async function start(){
   if(!file||controller.current)return
   const con=new AbortController()
   controller.current=con;setBusy(true);setError('');progress(0)
   try{
     await api('/api/jobs')
     if(con.signal.aborted)return
     const job=await upload(file,request.current,progress,con.signal)
     notify(job);go(job.id)
   }catch(e){setError(reason(e))}finally{controller.current=null;setBusy(false)}
 }
 return <>
 <Header right={<button className="connect-btn" aria-label="手机扫码" onClick={()=>setQR(true)}><QrCode size={19}/><span>手机扫码</span></button>}/>
 <main className="home">
 <input ref={input} type="file" accept="video/*,.mkv,.m4v" aria-label="选择训练录像" hidden onChange={e=>{choose(e.target.files?.[0]);e.target.value=''}}/>
 <section className="hero" data-dragging={dragging}
   onDragOver={e=>{e.preventDefault();setDragging(e.dataTransfer.types.includes('Files'))}}
   onDragLeave={e=>{if(!(e.relatedTarget instanceof Node && e.currentTarget.contains(e.relatedTarget)))setDragging(false)}}
   onDrop={e=>{e.preventDefault();setDragging(false);choose(e.dataTransfer.files[0])}}>
   <div className="hero-content">
     <h1>网球训练复盘</h1>
     <p>上传单打录像，逐拍回看击球与落点</p>
     <div className="upload-action">
       <button className="primary" onClick={()=>input.current?.click()}><ArrowUpFromLine size={20} strokeWidth={2.3}/>上传录像</button>
       <span className="drop-hint">{dragging?'松开即可预览':'或将录像拖到这里'}</span>
     </div>
   </div>
 </section>
 {error&&!file?<div className="warning" role="alert">{error}</div>:null}
 <div className="home-grid"><section>
 <div className="rec-title"><h2>我的训练</h2><button className="plain muted" aria-label="刷新训练记录" onClick={onRefresh}><RefreshCcw size={17}/></button></div>
 {banner?<div className="warning" role="status">{banner}</div>:null}
 {jobs.length?<div className="records">{jobs.map(j=><Card key={j.id} job={j}/>)}</div>:null}
 {!jobs.length&&!banner?<div className="new-hint">
   <Film size={28} strokeWidth={1.5} aria-hidden="true"/>
   <p>还没有训练记录</p>
   <small>上传后，录像和分析报告会保存在这里</small>
 </div>:null}
 </section><aside className="pc-qr"><Connection/></aside></div>
 </main>
 {qr&&<Sheet title="连接手机" onClose={()=>setQR(false)}><Connection/></Sheet>}
 {file&&<Sheet title={busy?'正在上传':'确认录像'} onClose={()=>{pick(undefined);setError('')}} busy={busy}>
 {video&&showVideo?<video key={video} className="upload-preview" src={video} playsInline controls muted preload="metadata" onError={()=>setShowVideo(false)}/>:null}
 <div className="file"><Video size={18}/><b>{file.name}</b><small>{(file.size/1048576).toFixed(1)} MB</small></div>
 {busy?<><progress value={pct} max={100}/><p className="muted">{pct===100?'正在保存录像…':'已上传 '+pct+'%，请保持页面打开'}</p>
 <button className="secondary full" onClick={()=>controller.current?.abort()}>取消上传</button></>:
 <><p className="hint">建议选用底线后方的固定全场录像。单段最多 5 分钟，文件不超过 1 GB。</p>
 {error&&<p role="alert" className="warning">{error}</p>}
 <div className="actions"><button className="secondary" onClick={()=>input.current?.click()}>重新选择</button>
 <button className="primary" onClick={start}>{error?'重试上传':'开始分析'}<ArrowUpRight size={19}/></button></div></>}
 </Sheet>}</>
}
export function Identity({job,onPick,onClose}:{job:Job;onPick:(s:Side)=>Promise<void>;onClose:()=>void}){
 const [side,select]=useState(job.side),[busy,save]=useState(false),[error,warn]=useState('')
 return <div className="identity">
 <button className="back-btn" onClick={onClose}><ChevronLeft size={18}/>返回</button>
 <h2>哪一位是你？</h2><p>按录像开始时的位置选择球员</p>
 <div className="players">{(['near','far'] as const).map((s,i)=>
 <button disabled={busy} aria-pressed={s===side} key={s} onClick={()=>select(s)}><img alt="" src={source(job,s+'.jpg')}/><span>球员 {i+1} · {i?'远端':'近端'}</span>{s===side&&<Check size={26}/>}</button>)}</div>
 {error&&<p className="warning">{error}</p>}
 <button className="primary full" disabled={!side||busy} onClick={async()=>{if(side){save(true);try{await onPick(side)}catch(e){warn(reason(e))}finally{save(false)}}}}>{busy?'保存中…':'查看我的报告'}</button></div>
}
function Status({job,onRetry,onUpdate}:{job:Job;onRetry:()=>Promise<void>;onUpdate:(j:Job)=>void}){
 const [busy,set]=useState(false),[error,warn]=useState(''),[calibrate,open]=useState(false)
 const failed=job.status==='failed'
 return <div className="status-panel">
 {failed?<AlertCircle size={40}/>:<div className="pulse"><Timer size={38}/></div>}
 <h1>{failed?'分析未完成':job.status==='queued'?'正在排队':'正在分析训练录像'}</h1>
 <p>{failed?job.error:job.stage}</p>
 {failed&&job.canCalibrate&&<button className="primary full" disabled={busy} onClick={()=>open(true)}>校准球场后重试</button>}
 {failed&&calibrate&&<Calibration job={job} result={{corners:[[245.5,106],[393,106],[450,282.5],[190.5,282.5]]}}
 onClose={()=>open(false)} onApply={async corners=>{
  const next=await api<Job>('/api/jobs/'+job.id+'/calibrate','POST',{corners});open(false);onUpdate(next)
 }}/>}
 {!failed&&<><progress aria-label="分析进度" max={100} value={job.progress}/><strong className="num">{job.progress}%</strong>
 <p className="muted">分析将在后台继续，<br/>完成后可在「我的训练」中查看报告。</p></>}
 <div className="actions"><button className="secondary" onClick={()=>go()}>返回首页</button>
 {failed&&<button className="primary" disabled={busy} onClick={async()=>{set(true);try{await onRetry()}catch(e){warn(reason(e))}finally{set(false)}}}>重新分析</button>}</div>
 {error&&<p className="warning">{error}</p>}</div>
}
function App(){
 const [id,open]=useState(getId),[jobs,list]=useState<Job[]>([]),[warn,tell]=useState(''),[loaded,done]=useState(false),[epoch,bump]=useState(0)
 const seq=useRef(0)
 useEffect(()=>{const change=()=>{
   open(getId());window.scrollTo(0,0)
 }
 window.addEventListener('hashchange',change);return ()=>window.removeEventListener('hashchange',change)},[])
 const refresh=useCallback(async()=>{
   const n=++seq.current
   try{const items=await api<Job[]>('/api/jobs');if(seq.current===n){list(items);tell('');done(true)}}
   catch(e){if(n===seq.current)tell(reason(e)+'，恢复连接后自动刷新')}
 },[])
 const update=(j:Job)=>{seq.current++;list(old=>old.some(x=>x.id===j.id)?old.map(x=>x.id===j.id?j:x):[j,...old]);tell('');done(true);bump(i=>i+1)}
 const active=jobs.some(j=>['queued','running'].includes(j.status))
 useEffect(()=>{
   let live=true,t:number
   async function poll(){
     await refresh()
     if(live)t=window.setTimeout(poll,active?1700:warn?4500:20000)
   }
   poll()
   window.addEventListener('online',refresh);window.addEventListener('focus',refresh)
   return ()=>{live=false;clearTimeout(t);window.removeEventListener('online',refresh);window.removeEventListener('focus',refresh)}
 },[active,epoch,!!warn,refresh])
 const job=jobs.find(j=>j.id===id)
 const side=async (s:Side)=>{
   update(await api<Job>('/api/jobs/'+id,'PATCH',{side:s}))
 }
 if(!id)return <Home jobs={jobs} notify={update} onRefresh={refresh} banner={warn}/>
 if(job?.status==='ready'&&job.side)return <Report key={id} job={job} jobs={jobs} onUpdate={update} onPick={side} back={()=>go()}/>
 return <><Header back={()=>go()}/><main className="center-page">
 {warn&&<p className="warning">{warn}</p>}
 {!job?<div className="status-panel"><p>{loaded?'当前浏览器里没有这份记录':'正在读取训练记录…'}</p><button className="secondary" onClick={()=>go()}>返回首页</button></div>:
 job.status==='ready'?<Identity job={job} onPick={side} onClose={()=>go()}/>:
 <Status key={id} job={job} onUpdate={update} onRetry={async()=>update(await api<Job>('/api/jobs/'+id+'/retry','POST'))}/>}
 </main></>
}
class SafeScreen extends Component<{children:ReactNode},{failed:boolean}>{
 state={failed:false}
 static getDerivedStateFromError(){return {failed:true}}
 render(){return this.state.failed?<main className="center-page"><p>页面加载失败，请返回重新打开。</p><a className="primary" href="/">我的训练</a></main>:this.props.children}
}
createRoot(document.getElementById('root')!).render(<SafeScreen><App/></SafeScreen>)
