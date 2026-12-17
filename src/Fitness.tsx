import {useState} from 'react'
import {ChevronRight, Flame, Footprints, PencilLine} from 'lucide-react'
import {Sheet} from './Shared'
import {calories, movement, validWeight} from './domain'
import {source} from './net'
import type {Job, Personal, Result, Side} from './types'
import './fitness.css'

type Weights = Record<Side,number>
type Props = {job:Job; result:Result; weights:Weights}
const defaultKg = 70
function playerOrder(side:Side):Side[]{return side==='near'?['near','far']:['far','near']}
function label(side:Side){return side==='near'?'球员 1':'球员 2'}
function amount(n?:number){
  if(n==null)return '—'
  return n>0&&n<.05?'<0.1':n.toFixed(1)
}
export function useWeights(jobId:string){
  const key='rally-weight-'+jobId
  const [weights,set]=useState<Weights>(()=>{
    const value={near:defaultKg,far:defaultKg}
    try{
      const saved=JSON.parse(localStorage.getItem(key)??'{}')
      for(const side of ['near','far'] as const)if(validWeight(saved?.[side]))value[side]=saved[side]
    }catch{/* Private browsing may block storage. */}
    return value
  })
  function save(next:Weights){
    set(next)
    try{localStorage.setItem(key,JSON.stringify(next));return true}catch{return false}
  }
  return [weights,save] as const
}

export function FitnessSummary({current,kg}:{current:Personal;kg:number}){
  const kcal=calories(current.active,kg)
  const partial=current.tracked!=null&&current.tracked<current.duration*.95
  return <button className="fitness-summary" aria-controls="fitness" title="查看体能对比" onClick={()=>{
    const detail=document.getElementById('fitness')
    detail?.focus({preventScroll:true})
    detail?.scrollIntoView({block:'start'})
  }}>
    <span><Footprints aria-hidden size={20}/><span>
      <strong>{amount(current.distance)}{current.distance!=null&&<em> m</em>}</strong>
      <small>{partial?'已追踪距离':'跑动距离'}</small>
    </span></span>
    <span><Flame aria-hidden size={20}/><span>
      <strong>{amount(kcal)}{kcal!=null&&<em> kcal</em>}</strong>
      <small>预估消耗{kcal!=null&&' · '+kg+' kg'}</small>
    </span></span>
    <ChevronRight aria-hidden size={17}/>
  </button>
}

function Comparison({title,unit,left,right}:{title:string;unit:string;left?:number;right?:number}){
  const value=(n?:number)=><strong>{amount(n)}{n!=null&&<em> {unit}</em>}</strong>
  const share=left!=null&&right!=null&&left+right>0?left/(left+right):null
  return <div className="fitness-row">
    <div>{value(left)}<span>{title}</span>{value(right)}</div>
    {share!=null&&<div className="fitness-bar" aria-hidden><i style={{width:share*100+'%'}}/></div>}
  </div>
}

export function FitnessDetail({job,result,weights,edit,calibrate}:Props&{edit:()=>void;calibrate:()=>void}){
  const sides=playerOrder(job.side!)
  const [me,other]=sides.map(s=>movement(result,s))
  const hasDistance=me.distance!=null||other.distance!=null
  const partial=[me,other].some(m=>m.tracked!=null&&m.tracked<result.duration*.95)
  const hasTime=me.active!=null||other.active!=null
  const estimated=result.calibration==='estimated'
  return <div id="fitness" tabIndex={-1} className="rr-group fitness">
    <div className="rr-heading">
      <h3>体能对比</h3>
      {hasTime&&<button className="fitness-edit" onClick={edit}><PencilLine size={14}/>调整体重</button>}
    </div>
    {!hasDistance?<div className="fitness-empty">
      {estimated?<button onClick={calibrate}>校准球场后查看跑动距离和热量 <ChevronRight size={15}/></button>:
        !result.distance?'这份报告没有跑动数据。':
        '未能连续追踪球员。请换一段能看清球场和双方脚步的录像。'}
    </div>:<div className="fitness-body">
      <div className="fitness-pair">
        {sides.map((s,i)=><div key={s}>
          <img alt="" src={source(job,s+'.jpg')}/>
          <span>{label(s)}{result.multi?(s==='near'?' · 近端':' · 远端'):i===0?' · 我':''}{hasTime&&<small>{weights[s]} kg</small>}</span>
        </div>)}
      </div>
      <Comparison title="跑动距离" unit="m" left={me.distance} right={other.distance}/>
      {hasTime&&<>
        <Comparison title="预估消耗" unit="kcal" left={calories(me.active,weights[sides[0]])} right={calories(other.active,weights[sides[1]])}/>
        <Comparison title="运动时长" unit="s" left={me.active} right={other.active}/>
      </>}
      {partial&&<Comparison title="追踪时长" unit="s" left={me.tracked} right={other.tracked}/>}
      {(partial||me.distance==null||other.distance==null)&&<p>仅统计连续追踪到的片段，追踪不足时显示横线。</p>}
      {hasTime&&<p>热量按体重和单打运动时长估算，长时间停留不计入。</p>}
    </div>}
  </div>
}

function parseKg(input:string){
  const text=input.trim().replace(',','.')
  if(!/^\d{1,3}(?:\.\d)?$/.test(text))return
  const n=Number(text)
  return validWeight(n)?n:undefined
}
export function WeightSheet({job,result,weights,onClose,save}:Props&{onClose:()=>void;save:(next:Weights)=>boolean}){
  const [inputs,change]=useState({near:String(weights.near),far:String(weights.far)})
  const [unsaved,warn]=useState(false)
  const near=parseKg(inputs.near), far=parseKg(inputs.far)
  const invalid=near==null||far==null
  return <Sheet title="调整体重" onClose={onClose}>
    <form className="weight-form" onSubmit={e=>{
      e.preventDefault()
      if(near!=null&&far!=null){
        if(save({near,far}))onClose()
        else warn(true)
      }
    }}>
      <p className="hint">默认按 {defaultKg} kg 估算，可分别调整。</p>
      {playerOrder(job.side!).map((s,i)=>{
        const kg=parseKg(inputs[s])
        const {active}=movement(result,s)
        return <label className="weight-player" key={s}>
          <span><img alt="" src={source(job,s+'.jpg')}/>{result.multi?(s==='near'?'近端':'远端'):label(s)}{i===0&&!result.multi?' · 我':''}</span>
          <span className="weight-input">
            <input aria-label={label(s)+'体重'} inputMode="decimal" autoComplete="off" value={inputs[s]}
              aria-invalid={kg==null} onChange={e=>change({...inputs,[s]:e.target.value})}/>
            kg
          </span>
          <small aria-live="polite">{active==null?'暂无热量数据':
            '运动 '+amount(active)+' 秒　预估消耗 '+amount(kg==null?undefined:calories(active,kg))+' kcal'}</small>
        </label>
      })}
      {invalid&&<p className="warning" role="alert">请输入 20 至 300 kg 的体重，最多保留一位小数。</p>}
      {unsaved&&<p role="status" className="warning">热量已更新，当前浏览器无法保存体重。</p>}
      <button className="primary full" disabled={invalid}>保存体重</button>
    </form>
  </Sheet>
}
