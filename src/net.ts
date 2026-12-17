import type {Job, Result} from './types'
export function reason(e:unknown){return e instanceof Error?e.message:'暂时无法连接，请重试'}
export async function api<T>(url:string,method='GET',data?:unknown):Promise<T>{
  const controller=new AbortController(), timer=setTimeout(()=>controller.abort(),25000)
  try{
    const res=await fetch(url,{method,signal:controller.signal,cache:'no-store',...(method==='GET'?{}:{
      headers:{'Content-Type':'application/json'},body:JSON.stringify(data??{})})})
    const body=await res.json().catch(()=>null)
    if(!res.ok||!body)throw new Error(body?.detail??(res.status===404?'未找到这份记录':'无法加载数据，请稍后再试'))
    return body
  }catch(e){
    if(e instanceof TypeError||controller.signal.aborted)throw new Error('连接中断，请检查手机和电脑的网络')
    throw e
  }finally{clearTimeout(timer)}
}
export function source(j:Job,path:string){
 return '/api/jobs/'+j.id+'/media/'+path+(path.includes('?')?'&':'?')+'v='+j.revision
}
export async function loadResult(j:Job){
 const r=await api<Result>('/api/jobs/'+j.id+'/result')
 if(!Array.isArray(r.events)||!r.fps||!Array.isArray(r.positions)||!(r.duration>0))throw new Error('报告内容不完整，请重新分析')
 return r
}
export function upload(file:File,key:string,onProgress:(n:number)=>void,signal:AbortSignal):Promise<Job>{
 return new Promise((resolve,reject)=>{
   const x=new XMLHttpRequest()
   x.open('POST','/api/jobs')
   x.responseType='json'
   x.timeout=610000
   x.upload.onprogress=e=>{if(e.lengthComputable)onProgress(Math.round(100*e.loaded/e.total))}
   x.onerror=()=>reject(new Error('上传中断，请检查网络后重试'))
   x.ontimeout=()=>reject(new Error('上传超时，请缩短视频后重试'))
   x.onabort=()=>reject(new Error('已取消上传'))
   x.onload=()=>x.status>=200&&x.status<300&&x.response?.id?resolve(x.response):
      reject(new Error(x.response?.detail??'上传失败，请重新选择视频'))
   signal.addEventListener('abort',()=>x.abort(),{once:true})
   const form=new FormData()
   form.append('file',file);form.append('requestId',key)
   x.send(form)
 })
}
