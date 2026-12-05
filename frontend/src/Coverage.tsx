import {useState} from 'react'
import world from './world.svg'

const locations = [
  {city:'New York',country:'United States',lat:40.7128,lon:-74.006,source:'City Ledger',time:'09:15',topic:'Initial vote report'},
  {city:'London',country:'United Kingdom',lat:51.5074,lon:-0.1278,source:'Metro Review',time:'11:40',topic:'Cost estimate introduced'},
  {city:'Singapore',country:'Singapore',lat:1.3521,lon:103.8198,source:'Public Wire',time:'14:05',topic:'Route details added'},
]
const point = ({lat,lon}: typeof locations[number]) => [(lon+180)*2,(83-lat)*2]
const control = 'min-h-11 rounded-md px-3 text-sm hover:bg-panel aria-pressed:bg-panel aria-pressed:text-evidence'

const concepts = [
  {label:'Transit expansion',kind:'Case',relation:'Central topic',detail:'Three fictional publications cover the same transit decision through different angles.'},
  {label:'Council vote',kind:'Concept',relation:'Decision',detail:'City Ledger leads with the council’s approval of phase one.'},
  {label:'Project cost',kind:'Concept',relation:'Funding',detail:'Metro Review highlights the estimated cost. The excerpt does not establish long-term costs.'},
  {label:'Station access',kind:'Concept',relation:'Impact',detail:'Public Wire focuses on what the proposed corridor changes mean for riders.'},
  {label:'7–2 approval',kind:'Excerpt',relation:'City Ledger · CL-01',detail:'“The council approved the first phase in a 7–2 vote.”'},
  {label:'$240M estimate',kind:'Excerpt',relation:'Metro Review · MR-01',detail:'“The first phase is estimated to cost $240 million.”'},
  {label:'Two stations',kind:'Excerpt',relation:'Public Wire · PW-01',detail:'“The first phase adds two stations to the corridor.”'},
]

function ConceptMap() {
  const [selected,setSelected]=useState(0)
  const active=concepts[selected]
  function node(i:number) {
    const {label,kind}=concepts[i]
    return <button key={label} onClick={()=>setSelected(i)} aria-pressed={i===selected} className={`relative z-10 mx-auto flex min-h-14 w-full max-w-44 flex-col items-center justify-center rounded-md border bg-panel px-1 py-2 text-center text-sm font-semibold hover:bg-graphite focus-visible:outline-evidence ${i===selected?'border-insight text-insight':kind==='Excerpt'?'border-evidence text-evidence':'border-canvas/40 text-canvas'}`}><span className="font-mono text-xs uppercase">{kind}</span>{label}</button>
  }
  return <>
    <div className="relative grid grid-cols-3 grid-rows-3 items-center gap-x-2 bg-graphite px-3 sm:gap-x-4 sm:px-5">
      <svg aria-hidden="true" viewBox="0 0 300 300" preserveAspectRatio="none" className="pointer-events-none absolute inset-y-0 left-3 h-full w-[calc(100%-1.5rem)] sm:left-5 sm:w-[calc(100%-2.5rem)]">
        {[50,150,250].map((x,i)=><g key={x} fill="none" strokeWidth="1.5"><path d={`M150 50V100H${x}V150`} stroke={selected===i+1||selected===i+4?'#D6A85F':'#F8FAFC'} vectorEffect="non-scaling-stroke"/><path d={`M${x} 150V250`} stroke={selected===i+4?'#D6A85F':'#38BDF8'} strokeDasharray="4 4" vectorEffect="non-scaling-stroke"/></g>)}
      </svg>
      <div className="col-span-3 py-4">{node(0)}</div>
      {concepts.slice(1).map((concept,i)=><div key={concept.label} className="py-4">{node(i+1)}</div>)}
    </div>
    <div className="flex flex-wrap gap-x-5 gap-y-2 border-y border-canvas/20 bg-graphite px-4 py-3 text-sm"><span>Solid · Topic relationship</span><span className="text-evidence">Dashed · Supporting excerpt</span><span className="text-insight">Amber · Selected node</span></div>
    <div aria-live="polite" className="px-4 py-4"><p className="font-mono text-xs uppercase text-insight">{active.relation}</p><h3 className="mt-1 font-semibold">{active.label}</h3><p className="mt-1 text-sm leading-6">{active.detail}</p></div>
    <p className="border-t border-canvas/20 px-4 py-2 font-mono text-xs">3 CONCEPTS · 3 EXCERPTS · FICTIONAL CASE</p>
  </>
}

export default function Coverage({timeline=false}:{timeline?:boolean}) {
  const [index,setIndex]=useState(0)
  const [mode,setMode]=useState('Map')
  const [failed,setFailed]=useState(false)
  const loc=locations[index]
  return <section className="overflow-hidden rounded-lg border border-canvas/20 bg-panel">
    <header className="flex flex-wrap items-center justify-between gap-2 border-b border-canvas/20 px-4 py-2">
      <div><p className="font-mono text-xs tracking-widest text-evidence">CASE INTELLIGENCE</p><h2 className="font-semibold">Coverage network</h2></div>
      {!timeline&&<div role="group" className="flex flex-wrap rounded-lg bg-graphite p-1" aria-label="Visualization">{['Map','Connections','Concept map'].map(view=><button key={view} className={control} onClick={()=>setMode(view)} aria-pressed={mode===view}>{view}</button>)}</div>}
    </header>
    {!timeline&&mode==='Concept map'?<ConceptMap/>:<>
    {!timeline&&<div className="relative bg-graphite">
      <div className="absolute left-3 top-3 z-10 rounded border border-canvas/20 bg-graphite px-2 py-1 font-mono text-xs text-canvas">{mode==='Map'?'GEOGRAPHIC VIEW':'SOURCE RELATIONSHIPS'}</div>
      <svg viewBox="0 0 720 294" role="img" aria-label={mode==='Map'?'World map linking New York, London, and Singapore':'Three sample publications connected to the transit expansion case'} className="block min-h-44 w-full">
        {mode==='Map'?<>
          <path d="M0 46h720M0 106h720M0 166h720M0 226h720M120 0v294M240 0v294M360 0v294M480 0v294M600 0v294" stroke="#1E293B" strokeDasharray="3 5"/>
          {!failed&&<image href={world} width="720" height="294" onError={()=>setFailed(true)}/>}
          <path d="M212 85Q275 33 360 63T568 163" fill="none" stroke="#38BDF8" strokeWidth="1.5" strokeDasharray="5 5"/>
        </>:<><path d="M160 140 360 112 570 140M360 112v110" stroke="#38BDF8" strokeDasharray="5 5" fill="none"/><circle cx="360" cy="112" r="10" fill="#D6A85F"/><text x="360" y="90" textAnchor="middle" fill="#F8FAFC" fontSize="17">Transit expansion</text></>}
        {locations.map((p,i)=>{const [x,y]=mode==='Map'?point(p):[[160,140],[360,222],[570,140]][i];const color=i===index?'#D6A85F':'#38BDF8';return <g key={p.city}><circle cx={x} cy={y} r="13" fill="#111827" stroke={color} strokeWidth="1.5"/><circle cx={x} cy={y} r="5" fill={color}/><text x={x} y={y+34} textAnchor="middle" fill="#F8FAFC" fontSize="17" fontWeight="600" stroke="#111827" strokeWidth="5" paintOrder="stroke">{mode==='Map'?p.city:p.source}</text></g>})}
      </svg>
      {failed&&mode==='Map'&&<p className="px-4 pb-2 text-sm">Map boundaries unavailable. Location coordinates are listed below.</p>}
    </div>}
    <div className="grid grid-cols-3 border-y border-canvas/20 bg-graphite" aria-label="Select an event">{locations.map((p,i)=><button key={p.city} onClick={()=>setIndex(i)} aria-pressed={index===i} className="flex min-h-14 min-w-0 flex-col items-start justify-center border-r border-canvas/20 px-2 text-left text-sm last:border-r-0 hover:bg-panel aria-pressed:bg-panel aria-pressed:text-evidence sm:px-4"><span className="font-mono text-xs">{p.time} UTC</span>{p.city}</button>)}</div>
    <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-3 text-sm" aria-live="polite"><div><strong>{loc.city}, {loc.country}</strong><p className="mt-1">{loc.source} · {loc.topic}</p></div><span className="font-mono text-xs text-insight">{loc.lat.toFixed(2)}°, {loc.lon.toFixed(2)}°</span></div>
    <p className="border-t border-canvas/20 px-4 py-2 text-xs font-mono">Real locations · Fictional reporting links{!timeline&&' · Natural Earth boundaries'}</p>
    </>}
  </section>
}
