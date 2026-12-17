import { useState } from 'react'
import {clock,fromBaseline,shares,zoneShares} from './domain'
import {reason} from './net'
import type { Fault, Personal, Point as UV, Shot, Side } from './types'
import './sections.css'

type Props = {
  current: Personal
  other: Shot[]
  segmentCounts?: number[]
  onPick: (side:Side) => Promise<void>
  fitness: React.ReactNode
  previous?: Personal
  previousDate?: string
  onSeek: (seconds: number) => void
  onCompare: () => void
}

type Seek = Props['onSeek']
type Stroke = NonNullable<Shot['stroke']>
type Layer = 'landing' | 'hit' | 'path'
type Bounds = 'in' | 'out'
const strokeName = { forehand: '正手', backhand: '反手', serve: '发球' }
const strokeColor = { forehand: '#ef296e', backhand: '#04c4b6', serve: '#ffad12', unknown: '#def600' }
const layers: Record<Layer, string> = { landing: '落点', hit: '站位', path: '轨迹' }
const sideName = {near:'近端',far:'远端'}
const sideColor = {near:'#dfff53',far:'#65d9ff'}
function timeLabel(seconds: number) {
  const t = Math.round(seconds * 100)
  return clock(t / 100) + '.' + String(t % 100).padStart(2, '0')
}
const courtX = (u: number) => 96 + 176 * u
const courtY = (v: number) => 72 + 376 * v
const inBounds = ([u, v]: UV) => u >= 0 && u <= 1 && v >= 0 && v <= 1
// A serve can land within the singles lines but outside its service box.
const landedIn = (s:Shot,point:UV) => s.fault ? false : s.outcome==='manual'&&s.success ? true : inBounds(point)
const shotColor = (s: Shot) => strokeColor[s.stroke ?? 'unknown']
const strokeLabel = (s: Shot) => s.stroke ? strokeName[s.stroke] : '击球'

function Title({ number, text }: {number: string; text: string}) {
  return <h2 className="rr-title"><span>{number}</span>{text}</h2>
}

// Keep the scale fixed when filtering, including shots from behind the baseline.
function courtFrame(shots: Shot[]) {
  let pad = 0, top = 0, bottom = 515
  for (const s of shots) {
    for (const point of [s.hit, s.landing, ...s.path ?? []]) {
      if (!point) continue
      const x = courtX(point[0]), y = courtY(point[1])
      pad = Math.max(pad, 50 - x, x + 50 - 368)
      top = Math.min(top, y - 38)
      bottom = Math.max(bottom, y + 38)
    }
  }
  return {top, bottom, viewBox:`${-pad} ${top} ${368 + 2*pad} ${bottom-top}`}
}

function Zones({ landings, hits, frame, side }: {landings: UV[]; hits: UV[]; frame:ReturnType<typeof courtFrame>; side:Side}) {
  const left = landings.filter(([x]) => x < 1/3).length
  const right = landings.filter(([x]) => x > 2/3).length
  const deep = landings.filter(([,y]) => fromBaseline(y,side) > 288/376).length
  const net = hits.filter(([,y]) => fromBaseline(y,side) > 88/376).length
  const back = hits.filter(([,y]) => fromBaseline(y,side) <= 0).length
  const laneY=side==='near'?frame.top+19:frame.bottom-13
  const row=(y:number)=>side==='near'?y:520-y
  function group(counts:number[], points:UV[]) {
    const max = Math.max(...counts)
    return zoneShares(counts).map((value, i) => value == null ? null : (
      <text key={i} x={points[i][0]} y={points[i][1]}
        fill={max === counts[i] ? '#fff' : '#989799'}>{value}%</text>
    ))
  }
  return <g textAnchor="middle" className="rr-zones" pointerEvents="none">
    {group([left, landings.length-left-right, right], [[125,laneY],[184,laneY],[243,laneY]])}
    {group([deep, landings.length-deep], [[34,row(118)],[34,row(213)]])}
    <g className="rr-right">{group([net, hits.length-net-back, back], [[335,row(315)],[335,row(405)],[335,row(475)]])}</g>
    <text x="34" y={frame.top+19} fill={sideColor.far}>远端</text>
    <text x="34" y={frame.bottom-13} fill={sideColor.near}>近端</text>
  </g>
}

function Court({ shots, other, side, show, frame, onSeek }: {shots:Shot[]; other:Shot[]; side:Side; show:Layer[]; frame:ReturnType<typeof courtFrame>; onSeek:Seek}) {
  const showHits = show.includes('hit')
  const showLandings = show.includes('landing')
  const hits = showHits ? shots.flatMap(s => s.hit ? [s.hit] : []) : []
  const landings = showLandings ? shots.flatMap(s => s.landing ? [s.landing] : []) : []
  const paths = show.includes('path') ? shots.filter(s => s.path && s.path.length > 1) : []
  const marks: {shot:Shot; type:'hit'|'landing'; point:UV; owner:Side}[]=[]
  if(showHits)for(const shot of other)if(shot.hit)marks.push({shot,type:'hit',point:shot.hit,owner:side==='near'?'far':'near'})
  for(const shot of shots){
    if(showHits && shot.hit)marks.push({shot,type:'hit',point:shot.hit,owner:side})
    if(showLandings && shot.landing)marks.push({shot,type:'landing',point:shot.landing,owner:side})
  }
  const [selected, setSelected] = useState<string>()
  function activate(shot: Shot) {
    setSelected(shot.id)
    onSeek(shot.time)
  }
  function action(shot: Shot, label: string) {
    return {
      role:'button',
      tabIndex: 0,
      'aria-label':`回放 ${timeLabel(shot.time)} ${shot.stroke ? strokeName[shot.stroke] : ''}${label}`,
      onClick: () => activate(shot),
      onKeyDown: (e: React.KeyboardEvent) => {
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); activate(shot) }
      },
    }
  }

  return <div className="rr-court">
    <svg viewBox={frame.viewBox} aria-label="网球场击球分布" role="group">
      <g fill="none" stroke="#39393a" strokeWidth="0.8" strokeDasharray="4 3">
        <path d="M0 72H368M0 160H368M0 360H368M0 448H368"/>
        <path d="M154.66 32V260M213.33 32V260" transform={side==='far'?'translate(0 520) scale(1 -1)':undefined}/>
      </g>
      <g fill="none" stroke="#565656" strokeWidth="1.75">
        <rect x="64" y="72" width="240" height="376"/>
        <path d="M96 72V448M272 72V448M96 160H272M96 360H272M184 160V360M184 72v4M184 448v-4"/>
        <path strokeWidth="4" d="M50 260H318"/>
      </g>
      <Zones landings={landings} hits={hits} frame={frame} side={side} />
      {paths.map(s => (
        <g key={s.id} className="rr-mark" {...action(s, '轨迹')}>
          <polyline stroke={shotColor(s)} strokeWidth={selected === s.id ? 2 : 1.3}
            opacity={selected === s.id ? 1 : Math.max(.16, Math.min(.82, 5/paths.length))}
            fill="none" strokeLinecap="round" points={s.path!.map(([u,v]) => `${courtX(u)},${courtY(v)}`).join(' ')} />
        </g>
      ))}
      {marks.map(({type, shot, point, owner}) => {
        const x = courtX(point[0])
        const y = courtY(point[1])
        const color = type==='hit'?sideColor[owner]:shotColor(shot)
        const radius = marks.length > 75 ? 3.45 : 4.25
        return <g key={shot.id+type} className="rr-mark" data-side={owner} data-type={type} transform={`translate(${x} ${y})`} {...action(shot, sideName[owner]+layers[type])}>
          <circle r={marks.length > 75 ? 5 : 11} fill="transparent" pointerEvents="all"/>
          {type === 'hit' ?
            <path d="M-4 0h8M0 -4v8" strokeWidth={owner===side?2.1:1.6} stroke={color}/> :
            landedIn(shot,point) ?
              <circle r={radius} fill={color} stroke="#0004" strokeWidth=".4"/> :
              <circle r={radius-.35} stroke={color} strokeWidth="1.55" fill="none"/>
          }
          {selected === shot.id && <circle r="7.8" fill="none" stroke="white" strokeWidth="1.3"/>}
        </g>
      })}
    </svg>
  </div>
}

function Diagram({ current, other, onSeek, onPick }: Pick<Props,'current'|'other'|'onSeek'|'onPick'>) {
  const {shots,side} = current
  const player = current.multi ? (current.side === 'near' ? '近端球员' : '远端球员') : '你'
  const strokes: Array<'all'|Stroke> = ['all','forehand','backhand','serve']
  const [tab, choose] = useState<'all'|Stroke>('all')
  const [visible, setVisible] = useState<Layer[]>(['landing','hit'])
  const [bound, setBound] = useState<Bounds>()
  const [help, setHelp] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, warn] = useState('')
  const heading=<div className="rr-chart-head">
    <Title number="02" text="击球图解" />
    <div className="rr-sides" role="group" aria-label="切换报告球员">
      {(['near','far'] as const).map(s=><button key={s} aria-pressed={side===s} disabled={busy}
        onClick={async()=>{
          if(side===s)return
          setBusy(true);warn('')
          try{await onPick(s)}catch(e){warn(reason(e))}finally{setBusy(false)}
        }}>{sideName[s]}</button>)}
    </div>
  </div>
  const tabLabel = (item: 'all'|Stroke) => item === 'all' ? '全部' : strokeName[item]
  const filtered = tab === 'all' ? shots : shots.filter(s => s.stroke === tab)
  const hasLanding = filtered.some(s => s.landing)
  const plotted = bound && hasLanding ? filtered.filter(s => s.landing && landedIn(s,s.landing) === (bound === 'in')) : filtered
  const options = (Object.keys(layers) as Layer[]).filter(layer =>
    plotted.some(s => layer === 'path' ? (s.path?.length ?? 0) > 1 : s[layer]))
  const enabled = visible.filter(l => options.includes(l))
  const shown = enabled.length ? enabled : options.slice(0,1)
  const unclassified = plotted.filter(s => !s.stroke).length
  function selectTab(item: 'all'|Stroke) {
    choose(item)
    setVisible(['landing','hit'])
    setBound(undefined)
  }
  function selectLayer(layer: Layer) {
    if (!shown.includes(layer)) setVisible([...shown, layer])
    else setVisible(shown.length > 1 ? shown.filter(l => l !== layer) : options)
  }
  const comparison=tab==='all'&&!bound?other:[]
  const colors = (Object.keys(strokeColor) as (Stroke|'unknown')[]).filter(s =>
    plotted.some(shot => (shot.stroke ?? 'unknown') === s && (shown.includes('landing')&&shot.landing || shown.includes('path')&&shot.path)))
  if (!shots.length) return <section className="rr-section" id="chart">
    {heading}
    {error&&<p role="alert">{error}</p>}
    <p className="rr-no-shots">暂未识别到{player}的击球。</p>
  </section>
  return <section className="rr-section" id="chart">
    {heading}
    {error&&<p role="alert">{error}</p>}
    <div className="rr-filters">
      <div className="rr-tabs" role="group" aria-label="击球类型">
        {strokes.map(item => <button key={item} type="button" aria-pressed={tab === item} aria-label={tabLabel(item)}
          onClick={() => selectTab(item)}>{tabLabel(item)}
          <small>{item === 'all' ? shots.length : shots.filter(s => s.stroke === item).length}</small>
        </button>)}
      </div>
      {(options.length > 1 || hasLanding) && <div className="rr-options" role="group" aria-label="球场显示">
        {options.length > 1 && options.map(layer =>
          <button type="button" key={layer} aria-pressed={shown.includes(layer)}
            onClick={() => selectLayer(layer)}>{layers[layer]}</button>)}
        {options.length > 1 && hasLanding && <span />}
        {hasLanding && (['in','out'] as const).map(value => <button type="button" key={value} className="rr-bound"
          aria-pressed={!bound || bound === value}
          onClick={() => setBound(bound === value ? undefined : value)}>{value === 'in' ? '界内' : '界外'}</button>)}
      </div>}
      {plotted.length === 0 ? <div className="rr-empty" role="status">
        <p>{!filtered.length ? `暂未识别到${player}的${tabLabel(tab)}。` : `没有${bound === 'in' ? '界内' : '界外'}落点。`}</p>
        <button type="button" onClick={() => selectTab('all')}>查看全部 {shots.length} 拍</button>
      </div> : <>
        <div className="rr-caption">
          <h3 aria-live="polite">{tabLabel(tab)} {plotted.length} 拍{unclassified > 0 && ` · 未分类 ${unclassified} 拍`}</h3>
          {shown.length > 0 && <button type="button" className="rr-info" aria-label="查看图例说明" aria-expanded={help} onClick={() => setHelp(!help)}>i</button>}
        </div>
        {shown.length === 0 ? <p className="rr-help">暂未定位球场位置，可直接回看击球。</p> :
          help && <p className="rr-help">方向与录像一致，远端在上，近端在下。＋ 是击球时脚下的估计位置，连线示意回球方向。{sideName[side]}的落点分布标在对侧底线和左侧，站位分布标在右侧。点选标记可回看这一拍。</p>}
        <div className="rr-timeline" key={tab + (bound ?? '')}>
          {plotted.map(s => <button type="button" key={s.id} onClick={() => onSeek(s.time)}
            aria-label={`回看${strokeLabel(s)} ${timeLabel(s.time)}`}>▶ <time>{timeLabel(s.time)}</time></button>)}
        </div>
      </>}
    </div>
    {shown.length > 0 && <>
      <div className="rr-legend">
        {shown.includes('hit') && <div>击球站位{(['far','near'] as const).map(s=>
          (s===side?plotted:comparison).some(v=>v.hit)&&<span key={s}><b style={{color:sideColor[s]}}>＋</b>{sideName[s]}</span>)}</div>}
        {shown.includes('landing') && <div>{sideName[side]}落点<span>● 界内</span><span>○ 界外</span></div>}
        {colors.length>0&&<div>{sideName[side]}拍型{colors.map(c => <span key={c}><i style={{background:strokeColor[c]}}/>{c === 'unknown' ? '未分类' : strokeName[c]}</span>)}</div>}
      </div>
      <Court shots={plotted} other={comparison} side={side} show={shown} frame={courtFrame([...shots,...other])} onSeek={onSeek}/>
    </>}
  </section>
}

type Value = number | undefined
type Rate = {won: number; total: number; value: Value}
type Pair = {now: Shot[]; before: Shot[]; estimated?: boolean}
type Category = 'rally' | 'stroke' | 'serve'
const statTitle = {rally:'回合表现',stroke:'击球表现',serve:'发球表现'}
const zones = {left:'左区',right:'右区'}
const hands = ['forehand','backhand'] as const
const sides = ['left','right'] as const
const average = (values: number[]): Value => values.length ? values.reduce((a,b) => a+b, 0)/values.length : undefined
const peak = (values: number[]): Value => values.length ? values.reduce((a,b) => Math.max(a,b)) : undefined
const digitsText = (v: number, digits=2) => String(Number(v.toFixed(digits)))
function successRate(shots: Shot[], allowSingle=false): Rate {
  let total = 0, won = 0
  for (const s of shots) {
    if (typeof s.success !== 'boolean') continue
    total++
    if (s.success) won++
  }
  return {won, total, value:total>1 || (allowSingle && total===1) ? won/total * 100 : undefined}
}
function speed(shots: Shot[]) {
  const recorded = shots.flatMap(s => typeof s.speed === 'number' && s.speed > 0 ? [s.speed] : [])
  return [average(recorded), peak(recorded)]
}
function select(pair: Pair, predicate: (s: Shot) => boolean): Pair {
  return {...pair, now:pair.now.filter(predicate), before:pair.before.filter(predicate)}
}
function Delta({value,base}: {value:Value; base:Value}) {
  if (value == null || base == null) return null
  const diff = +(value-base).toFixed(1)
  const sign = diff > 0 ? 'up' : diff < 0 ? 'down' : 'even'
  const direction = diff > 0 ? '增加' : diff < 0 ? '减少' : '持平'
  return <div className={`rr-change rr-${sign}`} aria-label={direction+Math.abs(diff)}>
    <i aria-hidden="true"/>{diff ? Math.abs(diff) : '0.0'}
  </div>
}
function ValueBlock({value,base,label,percent=false,decimals=2}: {
  value: Value; base: Value; label?:string; percent?:boolean; decimals?:number
}) {
  return <div className="rr-value">
    <Delta value={value} base={base}/>
    <div className="rr-number">{value == null ? <span className="rr-na">—</span> :
      <>{digitsText(value, decimals)}{percent && <small>%</small>}</>}
    </div>
    {label && <div className="rr-label">{label}</div>}
  </div>
}
function rallies(lengths:number[]) {
  const data = [...lengths].sort((a,b) => a-b)
  const n = data.length
  const short = data.filter(v => v < 5).length
  const long = data.filter(v => v > 8).length
  const median = n ? (data[Math.floor((n-1)/2)]+data[Math.floor(n/2)])/2 : undefined
  return {
    parts: shares([short, n-short-long, long]),
    metrics:[peak(data), average(data), median],
  }
}
function Rallies({now,before,clips=false}: {now:number[];before:number[];clips?:boolean}) {
  const cur = rallies(now)
  const old = rallies(before)
  const ratioLabels = clips ? ['少于 5 拍','5–8 拍','超过 8 拍'] : ['5球以下回合','5–8球回合','8球以上回合']
  const statLabels = clips ? ['单段最多拍数','平均每段拍数','拍数中位数'] : ['最大回合击球数','平均回合击球数','回合击球中位数']
  return <div className="rr-rallies">
    <div className="rr-three">
      {ratioLabels.map((label,i) => <ValueBlock key={label} label={label} value={cur.parts[i]} base={old.parts[i]} percent decimals={1} />)}
    </div>
    <div className="rr-rally-track" aria-hidden="true">
      {cur.parts.map((p,i) => <i key={i} style={{width:`${p ?? 0}%`}}/>)}
    </div>
    <div className="rr-three">
      {statLabels.map((label,i) => <ValueBlock key={label} label={label} value={cur.metrics[i]} base={old.metrics[i]}/>)}
    </div>
  </div>
}
function RateBlock({data,label,large=false}: {data:Pair; label:string; large?:boolean}) {
  const rate = successRate(data.now,data.estimated)
  const prior = successRate(data.before)
  if(data.estimated && !rate.total)return <div className="rr-rate">
    <div className="rr-missing">{data.now.length ? '待判定' : '无样本'}</div>
    <div className="rr-label">{label}</div>
  </div>
  return <div className={large ? 'rr-total' : 'rr-rate'}>
    {large && <h4>{label}</h4>}
    <ValueBlock value={rate.value} base={prior.value} percent label={large ? undefined : label} decimals={data.estimated?1:2}/>
    {rate.total > 0 &&
      <div className="rr-ratio"><strong>{rate.won}</strong>/{rate.total}</div>}
    <div className="rr-meter" aria-hidden="true">
      {rate.value != null && <i style={{width:`${rate.value}%`}} />}
    </div>
  </div>
}
function Pose({hand}:{hand:'forehand'|'backhand'}) {
  return <span className={`rr-pose rr-${hand}`} aria-hidden="true"/>
}
function Success({data,serves}:{data:Pair;serves:boolean}) {
  return <>
    <div className={data.estimated?'rr-success rr-estimated':'rr-success'}>
      <RateBlock label={data.estimated ? (serves?'发球成功率':'回球成功率')+' · 已判定' :
        serves ? '总发球成功率' : '总击球成功率'} data={data} large />
      <div className="rr-two">
        {serves ? sides.map(z => <RateBlock key={z} label={zones[z]} data={select(data,s => s.zone === z)} />)
          : hands.map(h => <RateBlock key={h} label={strokeName[h]+'成功率'} data={select(data,s => s.stroke === h)} />)}
      </div>
    </div>
    {!serves && hands.map(hand => {
      const handData = select(data,s => s.stroke === hand)
      if(data.estimated && !handData.now.some(s=>s.direction))return null
      return <div key={hand} className="rr-detail">
        <Pose hand={hand}/>
        <div className="rr-breakdown">
          <h4>{strokeName[hand]}成功率</h4>
          <div className="rr-two">
            <RateBlock label="直线成功率" data={select(handData,s => s.direction === 'line')}/>
            <RateBlock label="斜线成功率" data={select(handData,s => s.direction === 'cross')}/>
          </div>
        </div>
      </div>
    })}
  </>
}
function SpeedNumbers({data,large=false}: {data:Pair;large?:boolean}) {
  const now = speed(data.now)
  const before = speed(data.before)
  if(data.estimated && now[0]==null)return <span className="rr-missing">{data.now.length?'暂无法估速':'无样本'}</span>
  return <div className="rr-two">
    {['平均球速','最高球速'].map((label,i) => <div className="rr-speed" key={label}>
      {large && <h4>{label}(km/h)</h4>}
      <ValueBlock value={now[i]} base={before[i]} label={large ? undefined : label+'(km/h)'} decimals={data.estimated?1:2}/>
    </div>)}
  </div>
}
function Ranking({shots,onSeek}:{shots:Shot[];onSeek:Seek}) {
  const [open, setOpen] = useState(false)
  const ranked = shots.filter(s => s.speed != null && s.speed > 0).sort((a,b) => b.speed!-a.speed!).slice(0,10)
  if (!ranked.length) return null
  return <div className="rr-ranking">
    <button type="button" aria-expanded={open} onClick={() => setOpen(!open)}>
      <span>本场球速排行榜</span>
      <span>{open ? '收起' : '查看榜单'} <b aria-hidden="true">›</b></span>
    </button>
    {open && ranked.map((shot,i) => <button type="button" key={shot.id}
      onClick={() => onSeek(shot.time)} className="rr-rank-row">
      <b>{String(i+1).padStart(2,'0')}</b>
      <span>{strokeLabel(shot)}</span>
      <time>{timeLabel(shot.time)}</time>
      <strong>{digitsText(shot.speed!)} km/h</strong>
      <i aria-hidden="true">▶</i>
    </button>)}
  </div>
}
function Speeds({data,serves,onSeek}: {data:Pair; serves:boolean; onSeek:Seek}) {
  return <>
    <div className="rr-speeds">
      {data.estimated && <div className="rr-speed-note">
        <b>{serves?'发球':'击球'}球速 · 估算</b>
        <span>{data.now.filter(s=>s.speed!=null&&s.speed>0).length} / {data.now.length} 拍</span>
        <p>从触拍到首次落地的水平平均速度</p>
      </div>}
      <SpeedNumbers data={data} large/>
      <Ranking shots={data.now} onSeek={onSeek}/>
    </div>
    {serves ? <div className="rr-serve-speeds">
      {sides.map(z => <div className="rr-detail" key={z}>
        <h4>{zones[z]}球速</h4>
        <SpeedNumbers data={select(data,s => s.zone === z)}/>
      </div>)}
    </div> : hands.map(h => <div className="rr-detail" key={h}>
      <Pose hand={h}/>
      <div className="rr-breakdown">
        <h4>{strokeName[h]}球速</h4>
        <SpeedNumbers data={select(data,s => s.stroke === h)}/>
      </div>
    </div>)}
  </>
}

function ShotCounts({data,onSeek,current}:{data:Pair;onSeek:Seek;current:Personal}) {
  const located = select(data, s => !!s.landing)
  function counts(items: Shot[]) {
    const left = items.filter(s => s.landing![0] < 1/3).length
    const right = items.filter(s => s.landing![0] > 2/3).length
    return [left,items.length-left-right,right]
  }
  const count = counts(located.now)
  const percentages = zoneShares(count)
  const before = zoneShares(counts(located.before))
  const compare = data.before.length > 0
  return <div className="rr-counts">
    <div className="rr-two">
      <ValueBlock label={current.multi ? (current.side === 'near' ? '近端击球数' : '远端击球数') : '我的击球数'}
        value={data.now.length} base={compare ? data.before.length : undefined}/>
      <ValueBlock label="已定位落点" value={located.now.length} base={compare ? located.before.length : undefined}/>
    </div>
    {located.now.length === 1 && <p className="rr-single">仅定位到 1 个落点，暂不显示区域占比。</p>}
    {located.now.length > 1 && <>
      <div className="rr-rally-track" aria-hidden="true">
        {percentages.map((v,i) => <i key={i} style={{width:`${v ?? 0}%`}}/>)}
      </div>
      <div className="rr-three">
        {['左路','中路','右路'].map((zone,i) => <ValueBlock key={zone}
          value={percentages[i]} percent decimals={1} base={before[i]} label={`${zone} · ${count[i]}球`}/>)}
      </div>
    </>}
    {data.now.length > 0 && <div className="rr-timeline">
      {data.now.map((s,i) => <button type="button" key={s.id} onClick={() => onSeek(s.time)}
        aria-label={`回看第${i+1}拍`}>▶ <time>{timeLabel(s.time)}</time></button>)}
    </div>}
  </div>
}

function Metrics({available,label,children}: {available:boolean;label:string;children:React.ReactNode}) {
  return available ? children : <details className="rr-placeholder">
    <summary>{label}<span>—</span></summary>
    {children}
  </details>
}

const faultLabels:Record<Fault,string>={net:'下网',wide:'出边线',long:'出底线',serveLong:'发球过长',wrongBox:'发错区',short:'未过网',out:'出界'}
const reviewLabels={conflict:'落点与回击冲突',close:'落点贴线',contact:'触球待确认',reply:'对手截击待确认',
  zone:'发球站位不明',manual:'待确认'}
function reviewLabel(s:Shot){
  return s.outcome && s.outcome in reviewLabels ? reviewLabels[s.outcome as keyof typeof reviewLabels] : '落点不明'
}
function EstimateSummary({data,serve,side,onSeek}:{data:Pair;serve:boolean;side:Side;onSeek:Seek}) {
  const pending=data.now.filter(s=>s.success==null)
  const faults=data.now.filter(s=>s.success===false)
  const returned=data.now.filter(s=>s.outcome==='return').length
  const judged=data.now.length-pending.length
  return <div className="rr-method">
    <p><b>{sideName[side]}{serve?'发球':'回球'} · 估算</b>
      <span>{judged} / {data.now.length} 拍可判定</span></p>
    <div className="rr-tally">
      <span>成功 <strong>{judged-faults.length}</strong></span>
      <span>失误 <strong>{faults.length}</strong></span>
      <span>待定 <strong>{pending.length}</strong></span>
    </div>
    <div>{serve?'按每次发球统计，落入对角发球区计成功。':
      '不含发球。落在对方界内或被对手截击计成功。'}</div>
    {returned>0&&<div>其中 {returned} 拍按对手截击估计，不计入线路统计。</div>}
    {faults.length>0 && <div className="rr-review rr-faults">
      <div>失误回看 · {faults.length} 拍</div>
      {faults.map(s=>{
        const label=s.fault==='out'&&serve?'未进区':s.fault?faultLabels[s.fault]:'失误'
        return <button type="button" key={s.id} aria-label={`回看${timeLabel(s.time)} · ${label}`} onClick={()=>onSeek(s.time)}>
          <span>{label}</span><time>▶ {timeLabel(s.time)}</time>
        </button>
      })}
    </div>}
    {pending.length>0 && <div className="rr-review">
      <div>待判定 {pending.length} 拍 · 不计入成功率</div>
      {pending.map(s=><button type="button" key={s.id} aria-label={`回看${timeLabel(s.time)} · ${reviewLabel(s)}`} onClick={()=>onSeek(s.time)}>
        <span>{reviewLabel(s)}</span>
        <time>▶ {timeLabel(s.time)}</time>
      </button>)}
    </div>}
  </div>
}

function StatGroup({name,current,previous,previousDate,onCompare,onSeek,segmentCounts}: Props & {name:Category}) {
  const [enabled, setEnabled] = useState(true)
  const compare = enabled ? previous : undefined
  const serve = name === 'serve'
  const inCategory = (s:Shot) => (s.stroke === 'serve') === serve
  const all = {now:current.shots,before:compare?.shots ?? [],estimated:current.estimatedStats}
  const data = select(all,inCategory)
  const hasSuccess = data.now.some(s => s.success !== undefined)
  const hasSpeed = data.now.some(s => s.speed != null && s.speed > 0)
  const canCompare = previous && (name === 'rally'
    ? current.rallyLengths.length && previous.rallyLengths.length
    : (!hasSuccess && !serve && previous.shots.length > 0) ||
      data.before.some(s => (hasSuccess && s.success != null) || (hasSpeed && s.speed != null)))
  return <div className="rr-group">
    <div className="rr-heading">
      <h3>{name==='rally'&&segmentCounts?'分段表现':statTitle[name]}</h3>
      {name==='rally'&&segmentCounts&&<span className="rr-clip-count">双方合计 · {segmentCounts.length} 段</span>}
      {!!canCompare && <div className="rr-toggle-wrap">
        <button type="button" onClick={() => {setEnabled(true); onCompare()}}>
          {previousDate} 数据对比
        </button>
        <button className="rr-toggle" type="button" role="switch" aria-checked={enabled}
          aria-label={statTitle[name]+'数据对比'} onClick={() => setEnabled(!enabled)}><i/></button>
      </div>}
    </div>
    {name === 'rally' ? segmentCounts ?
      (segmentCounts.length>1?<Rallies now={segmentCounts} before={[]} clips/>:
        <div className="rr-no-shots">本段双方共击球 {segmentCounts[0]??0} 拍</div>) :
      <Metrics available={current.rallyLengths.length > 0} label="完整回合数据">
        <Rallies now={current.rallyLengths} before={compare?.rallyLengths ?? []} />
      </Metrics> :
      <>
        {(!hasSuccess || all.estimated) && !serve && <ShotCounts data={all} current={current} onSeek={onSeek}/>}
        {all.estimated && (data.now.length?
          <EstimateSummary data={data} serve={serve} side={current.side} onSeek={onSeek}/>:
          <div className="rr-no-shots">{sideName[current.side]}未识别到{serve?'发球':'回球'}</div>)}
        {(!all.estimated||hasSuccess)&&<Metrics available={hasSuccess} label={serve ? '发球成功率' : '击球成功率'}>
          <Success data={data} serves={serve}/>
        </Metrics>}
        {(!all.estimated||hasSpeed)&&<Metrics available={hasSpeed} label={serve ? '发球球速' : '击球球速'}>
          <Speeds data={data} serves={serve} onSeek={onSeek}/>
        </Metrics>}
        {all.estimated && data.now.length>0 && !hasSpeed && <div className="rr-no-shots">球路不完整，暂无法估速</div>}
      </>}
  </div>
}

export function Sections(props: Props) {
  return <>
    <Diagram key={props.current.side} {...props}/>
    <section className="rr-section" id="stats">
      <Title number="03" text="详细数据" />
      {props.fitness}
      {(['rally','stroke','serve'] as const).map(name => <StatGroup key={name} name={name} {...props}/>)}
    </section>
  </>
}
