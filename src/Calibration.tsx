import { useEffect, useRef, useState } from 'react'
import { ArrowDown, ArrowLeft, ArrowRight, ArrowUp, RotateCcw, X } from 'lucide-react'
import type { Job, Point, Result } from './types'
import './calibration.css'

type Props = {
  job: Job
  result: Pick<Result,'corners'|'edits'>
  onApply: (corners: Point[]) => Promise<void>
  onClose: () => void
}

const labels = ['远端左角','远端右角','近端右角','近端左角']
const moves = [
  { key: 'ArrowLeft', delta: [-1,0], arrow: ArrowLeft, name: '向左' },
  { key: 'ArrowUp', delta: [0,-1], arrow: ArrowUp, name: '向上' },
  { key: 'ArrowDown', delta: [0,1], arrow: ArrowDown, name: '向下' },
  { key: 'ArrowRight', delta: [1,0], arrow: ArrowRight, name: '向右' },
]
const bound = (n: number, max: number) => Math.min(max, Math.max(0, Math.round(n * 10) / 10))

function ordered(c: Point[]) {
  return c[0][0] < c[1][0] && c[3][0] < c[2][0] && c[0][1]+c[1][1] < c[2][1]+c[3][1]
    && c.every(([x,y],i) => {
      const [a,b] = c[(i+3)%4]
      const [u,v] = c[(i+1)%4]
      return (x-a)*(v-y)-(y-b)*(u-x) > 1
    })
}

// Project the painted guides through the four corners supplied by the user.
function Lines({corners, valid}: {corners:Point[]; valid:boolean}) {
  const outline = corners.map(p => p.join(',')).join(' ')
  if (!valid) return <polygon points={outline} stroke="#ff4570" fill="#fb365920"/>
  const [[x0,y0],[x1,y1],[x2,y2],[x3,y3]] = corners
  const a = x1-x2, b = x3-x2, c = x0-x1+x2-x3
  const d = y1-y2, e = y3-y2, f = y0-y1+y2-y3
  const scale = a*e-b*d
  const g = (c*e-b*f) / scale
  const h = (a*f-c*d) / scale
  const at = (u:number, v:number) => {
    const t = 1 + g*u + h*v
    const x = (x0*(1-u-v) + (1+g)*x1*u + (1+h)*x3*v) / t
    const y = (y0*(1-u-v) + (1+g)*y1*u + (1+h)*y3*v) / t
    return `${x},${y}`
  }
  return <>
    <polygon points={outline} stroke="#e2ff00" fill="#e2ff001c"/>
    <path d={`M${at(0,3/13)}L${at(1,3/13)} M${at(0,10/13)}L${at(1,10/13)}
      M${at(.5,3/13)}L${at(.5,10/13)}`} stroke="#25f8d5"/>
    <path d={`M${at(-1/6,0)}L${at(-1/6,1)} M${at(7/6,0)}L${at(7/6,1)}
      M${at(-1/6,.5)}L${at(7/6,.5)}`} stroke="white" strokeDasharray="6 5" opacity=".72"/>
  </>
}

export function Calibration({job,result,onApply,onClose}: Props) {
  const [points,setPoints] = useState(result.corners)
  const [chosen,pick] = useState(0)
  const [loading,setLoading] = useState<'loading'|'error'|'ready'>('loading')
  const [reload,retry] = useState(0)
  const [submitting,setSubmitting] = useState(false)
  const [error,setError] = useState('')
  const [confirm,ask] = useState(false)
  const dialog = useRef<HTMLDialogElement>(null)
  const dragging = useRef<{id:number;index:number;dx:number;dy:number}|null>(null)
  const url = `/api/jobs/${job.id}/media/cover.jpg?v=${job.revision}&r=${reload}`
  const valid = ordered(points)
  const editing = !confirm && !submitting && loading === 'ready'
  const [u,v] = points[chosen]

  useEffect(() => {
    const node = dialog.current!
    node.showModal()
    node.querySelector('h2')?.focus()
    const original = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    return () => { node.close(); document.body.style.overflow = original }
  },[])

  function move(index: number, x:number, y:number) {
    setError('')
    setPoints(prev => prev.map((p,i) => i === index ? [bound(x,640),bound(y,360)] : p))
  }
  function drag(e: React.PointerEvent<HTMLDivElement>) {
    if (!editing || !e.isPrimary || e.button > 0) return
    const start = e.type === 'pointerdown'
    const canvas = e.currentTarget
    const rect = canvas.getBoundingClientRect()
    const x = (e.clientX - rect.left) * 640 / rect.width
    const y = (e.clientY - rect.top) * 360 / rect.height
    if (start) {
      const pin = (e.target as HTMLElement).closest<HTMLElement>('[data-pin]')
      const index = pin ? Number(pin.dataset.pin) : chosen
      pick(index)
      canvas.setPointerCapture(e.pointerId)
      dragging.current = {id:e.pointerId,index,dx:pin ? points[index][0]-x : 0,dy:pin ? points[index][1]-y : 0}
    }
    const active = dragging.current
    if (active?.id === e.pointerId) move(active.index, x+active.dx, y+active.dy)
  }
  function nudge(dx:number,dy:number) { move(chosen,u+dx,v+dy) }
  async function apply() {
    if (!valid || submitting || loading !== 'ready') return
    if (result.edits?.length && !confirm) { ask(true); return }
    setSubmitting(true)
    setError('')
    try { await onApply(points) }
    catch (err) {
      setError(err instanceof Error ? err.message : '保存失败，请重试')
      setSubmitting(false)
    }
  }
  function dismiss() {
    if (submitting) return
    if (confirm) ask(false)
    else onClose()
  }
  return <dialog className="rc-sheet" ref={dialog} aria-labelledby="rc-title"
    onCancel={e => {e.preventDefault(); dismiss()}}
    onKeyDown={e => {
      if (!editing) return
      const move = moves.find(m => m.key === e.key)
      if (move) {e.preventDefault(); nudge(move.delta[0],move.delta[1])}
    }}>
    <div className="rc-pane">
      <header className="rc-header">
        <button type="button" aria-label="关闭球场校准" onClick={dismiss} disabled={submitting}><X size={21}/></button>
        <h2 id="rc-title" tabIndex={-1}>校准球场</h2>
        <button type="button" disabled={!editing} onClick={() => {setPoints(result.corners);pick(0);setError('')}}><RotateCcw size={14}/>重置</button>
      </header>
      <div className="rc-main">
        <p className="rc-hint">将四个圆点对准单打边线与底线的交点</p>
        <div className="rc-board" onPointerDown={drag} onPointerMove={drag} onPointerUp={() => {dragging.current=null}}
          onLostPointerCapture={() => {dragging.current=null}}>
          <img src={url} alt="录像中的网球场" draggable={false}
            onLoad={() => setLoading('ready')} onError={() => setLoading('error')}/>
          {loading === 'ready' ? <>
            <svg viewBox="0 0 640 360" aria-hidden="true" fill="none" strokeWidth="2.25">
              <Lines corners={points} valid={valid}/>
            </svg>
            {points.map(([x,y],i) => <button type="button" className="rc-pin" key={i} data-pin={i}
              disabled={!editing} style={{left:x/6.4+'%',top:y/3.6+'%'}} onClick={() => pick(i)}
              aria-pressed={chosen === i} aria-label={labels[i]} />)}
          </> : <div className="rc-status">
            {loading === 'loading' ? '正在加载球场…' :
              <button type="button" onClick={() => {setLoading('loading');retry(r=>r+1)}}>画面加载失败，点此重试</button>}
          </div>}
        </div>
        <div className="rc-options" role="group" aria-label="选择球场角点">
          {labels.map((label,i) => <button type="button" key={label} aria-pressed={chosen===i} disabled={!editing} onClick={() => pick(i)}>{label}</button>)}
        </div>
        <div className="rc-zoom">
          <div className="rc-preview" aria-hidden="true">
            {loading === 'ready' && <svg viewBox={`${u-24} ${v-18} 48 36`}>
              <image href={url} width="640" height="360" preserveAspectRatio="none"/>
              <path d={`M${u-15} ${v}h12m6 0h12M${u} ${v-15}v12m0 6v12`} stroke="#e2ff00" strokeWidth=".65"/>
              <circle cx={u} cy={v} r="3.2" fill="none" stroke="#e2ff00" strokeWidth=".55"/>
            </svg>}
          </div>
          <div>
            <p>拖动圆点或点按画面，方向键微调</p>
            <div className="rc-arrows">
              {moves.map(({key,arrow:Icon,delta,name}) => <button type="button" key={key} disabled={!editing} aria-label={name+'微调'}
                onClick={() => nudge(delta[0],delta[1])}><Icon size={17}/></button>)}
            </div>
          </div>
        </div>
        <p className="rc-instruction">黄色线框沿单打场地内侧边线，青色线条对准发球区。以画面中的左右方向为准。</p>
      </div>
      <footer className="rc-foot">
        {confirm && <p className="rc-message">重新分析会清除这段录像的手动修正，确认继续吗？</p>}
        {(error || !valid) && <p className="rc-message" role="alert">{error || '请检查四角位置，球场边线不能交叉。'}</p>}
        <div className="rc-cta">
          <button type="button" disabled={submitting} onClick={dismiss}>{confirm ? '返回调整' : '取消'}</button>
          <button type="button" disabled={submitting || !valid || loading !== 'ready'} onClick={apply}>
            {submitting ? '正在保存…' : confirm ? '确认重新分析' : '应用并重新分析'}
          </button>
        </div>
      </footer>
    </div>
  </dialog>
}
