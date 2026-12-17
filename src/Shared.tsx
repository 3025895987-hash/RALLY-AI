import {useEffect,useRef,useState} from 'react'
import type {ReactNode} from 'react'
import {X,ChevronLeft,Wifi,RefreshCcw} from 'lucide-react'
import {QRCodeSVG} from 'qrcode.react'
import {api} from './net'
export function Logo(){return <span className="brand">RALLY<span>AI</span></span>}
export function Header({back,right}:{back?:()=>void;right?:ReactNode}){
 return <header className={'top '+(back?'inner':'')}><div className="top-in">
 {back?<button className="plain" aria-label="返回" onClick={back}><ChevronLeft size={26} /></button>:null}
 <a className="home-link" href="#/" aria-label="我的训练"><Logo/></a>
 {right}</div></header>
}
export function Sheet({title,onClose,children,wide=false,busy=false}:{title:string;onClose:()=>void;children:ReactNode;wide?:boolean;busy?:boolean}){
 const dialog=useRef<HTMLDialogElement>(null)
 useEffect(()=>{
   const el=dialog.current!;el.showModal()
   return ()=>el.close()
 },[])
 return <dialog aria-label={title} ref={dialog} className={'sheet'+(wide?' wide':'')} onCancel={e=>{e.preventDefault();if(!busy)onClose()}}
 onClick={e=>{if(!busy&&e.target===e.currentTarget)onClose()}}>
 <div className="sheet-in"><div className="sheet-head"><h2>{title}</h2><button className="plain" aria-label="关闭" onClick={onClose} disabled={busy}><X size={22}/></button></div>
 {children}</div></dialog>
}
export function Connection(){
 const [urls,setUrls]=useState<string[]>(),[index,select]=useState(0)
 const refresh=()=>{setUrls(undefined);select(0);api<{urls:string[]}>('/api/connect').then(d=>setUrls(d.urls)).catch(()=>setUrls([]))}
 useEffect(refresh,[])
 const url=urls?.[index]
 return <div className="connect">
 <div className="qr">{url?<QRCodeSVG value={url} size={170} marginSize={3} level="M"/>:<Wifi size={44}/>}</div>
 <div className="qr-info"><h3>手机扫码上传</h3>
 <p>{url?'手机和电脑连接同一 Wi-Fi 后扫码':urls?'未找到局域网地址，请连接 Wi-Fi':'正在获取地址…'}</p>
 {urls&&urls.length>1?<select aria-label="切换网络" value={index} onChange={e=>select(Number(e.target.value))}>{urls.map((u,i)=><option key={u} value={i}>{u}</option>)}</select>:<bdi>{url}</bdi>}
 <button className="text-btn" onClick={refresh}><RefreshCcw size={14}/>刷新地址</button></div>
 </div>
}
