export type Side = 'near' | 'far'
export type Point = [number,number]
export type Fault = 'net'|'wide'|'long'|'wrongBox'|'serveLong'|'short'|'out'
export type Verdict = 'in'|'net'|'out'|'unknown'
export type Shot = {
 id: string; time: number; stroke?: 'forehand'|'backhand'|'serve'; speed?: number;
 direction?: 'line'|'cross'; zone?: 'left'|'right'; success?: boolean;
 outcome?: 'landing'|'return'|'conflict'|'close'|'contact'|'reply'|'zone'|'manual'|'trajectory';
 fault?:Fault;
 // All court positions stay in camera coordinates. The far baseline is y=0.
 hit?: Point; landing?: Point; path?: Point[];
}
export type Movement = {distance?:number; tracked?:number; active?:number}
export type Personal = Movement & {multi?:boolean; estimatedStats?:boolean; side:Side; shots:Shot[]; rallyLengths:number[]; duration:number}
export type Job = {
 id:string; title:string; createdAt:string; status:'queued'|'running'|'ready'|'failed'; stage:string;
 progress:number; error:string|null; side:Side|null; duration:number|null; revision:number; canCalibrate?:boolean
}
export type EventData = {id:string;frame:number;time_s:number;kind:'hit'|'bounce';side?:Side;image_xy?:Point;court_uv?:Point;
 estimated?:boolean; verdict?:Verdict;
 stroke?:Shot['stroke'];speed?:number;direction?:Shot['direction'];zone?:Shot['zone'];success?:boolean;
 hit_uv?:Point;path_uv?:Point[]; landing_uv?: Point; shot_id?:string}
export type Edit = {id:string;kind:'hit'|'bounce'|'deleted';stroke?:Shot['stroke']|'unknown';frame?:number;side?:Side;court_uv?:Point;verdict?:Verdict}
export type Rally = {start:number;end:number;count:number;complete?:boolean; distance?:Result['distance']; tracked_seconds?:Result['tracked_seconds']; active_seconds?:Result['active_seconds']}
export type Result = {
 vision?:string; canReviewOutcome?:boolean;
 duration:number; fps:number; corners:Point[]; calibration:'manual'|'estimated'|'auto';
 multi?:boolean; cover_frame?:number; court_frames?:Record<string,Point[]>;
 positions:(Point|null)[]; events:EventData[]; edits?:Edit[]; rallies?: Rally[];
 landing_links?:boolean; racket_frames?:Record<string,Point[][]>;
 distance?:Partial<Record<Side,number>>; tracked_seconds?:Partial<Record<Side,number>>
 active_seconds?:Partial<Record<Side,number>>
}
