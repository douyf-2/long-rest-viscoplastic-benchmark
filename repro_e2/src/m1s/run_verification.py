import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from execution_stage1.common import *
from m1 import m1_model as old
from m1 import run_verification as regression
from m1s.m1s_adapter import Adapter,event_table,output_table,simulate,legacy,substeps,COARSE_H
from m1s.m1s_reference import ve
from m1s.a2_gates import refinement, sensitivity


def square(Q,L,U,n):
    return [(v,q,q) for _ in range(n) for v,q in ((L,Q),(U,0.))]


def cards():
    blocks=[(300.,.1,.2,5),(600.,.4,.2,5),(1000.,1.6,.2,5)]
    A=sum((square(*x) for x in blocks),[])
    Ar=sum((square(*x) for x in blocks[::-1]),[])
    B=sum((square(1000.,1.6,.02,1)+square(300.,.1,.02,1) for _ in range(5)),[])
    C=sum((square(Q,.4,1.,1) for Q in (150.,1500.,200.,1200.,300.,1000.)),[])+[(1000.,0.,0.)]
    T=square(600.,.1234567,.2345671,2)+square(300.,.1,.2,1)
    return dict(A=A,A_reverse=Ar,B=B,C=C,T_event=T)


def resume_check(P,events,table,level,scale):
    """Check loading, hold, amplitude node pre/post, with cache+stats persisted."""
    import math
    t=table['t'];N=3*sum(int(np.ceil((b-a)/(COARSE_H-16*max(math.ulp(float(a)),math.ulp(float(b))))))*2**level for a,b in zip(t,t[1:]))
    baseline=Adapter(P,scale,N)
    snapshots=[];records=[]
    for i,(a,b) in enumerate(zip(t,t[1:])):
        baseline.cursor=int(table['event'][i]);baseline.jump_done=False
        pre=baseline.state();baseline.jump(float(table['qR'][i]));post=baseline.state()
        qa,qb=map(float,(table['qR'][i],table['qL'][i+1]))
        for ta,tb in substeps(float(a),float(b),COARSE_H,level):
            q0=qa if ta==a else qa+(qb-qa)*(ta-a)/(b-a)
            q1=qb if tb==b else qa+(qb-qa)*(tb-a)/(b-a)
            fl=baseline.step(ta,tb,q0,q1)
        records.append((pre,post,baseline.state(),fl))
    targets=[('loading',next(i for i in range(len(t)-1) if table['qR'][i]>0 and table['qL'][i]==table['qR'][i])),
             ('hold',next(i for i in range(len(t)-1) if table['qR'][i]==table['qL'][i+1]==0)),
             ('event-pre',next(i for i in range(1,len(t)-1) if table['qL'][i]!=table['qR'][i])),
             ('event-post',next(i for i in range(1,len(t)-1) if table['qL'][i]!=table['qR'][i]))]
    rows=[]
    for label,cut in targets:
        m=Adapter(P,scale,N)
        state=records[cut][1 if label=='event-post' else 0]
        m.restore(json.loads(json.dumps(state)))
        ok=True
        for i in range(cut,len(t)-1):
            if i!=cut:
                m.cursor=int(table['event'][i]);m.jump_done=False
            m.jump(float(table['qR'][i]))
            a,b=t[i],t[i+1];qa,qb=map(float,(table['qR'][i],table['qL'][i+1]))
            for ta,tb in substeps(float(a),float(b),COARSE_H,level):
                q0=qa if ta==a else qa+(qb-qa)*(ta-a)/(b-a)
                q1=qb if tb==b else qa+(qb-qa)*(tb-a)/(b-a)
                fl=m.step(ta,tb,q0,q1)
            ok &= m.state()==records[i][2] and fl==records[i][3]
        rows.append(dict(location=label,output_index=cut,passed=bool(ok)))
    return rows


def main():
    here=ROOT/'m1s';parameter=here/'params_m1s.json'
    files=list(here.glob('*.py'))+[ROOT/'m1'/f for f in ('m1_model.py','m1_reference.py','run_verification.py')]
    r=Run('m1s','M1S_PROTOCOL_V1_DRAFT.md',files,parameter,run_material='m1')
    card=json.loads(parameter.read_text(encoding='utf-8'))
    assert card['coarse_h']==COARSE_H and card['use_level']==2
    r.manifest.update(change_reason='A3',amendments=['AMENDMENT_A1_M1_STEP.md','AMENDMENT_A2_M1S_GATES.md','AMENDMENT_A3_FLOAT_LIMIT.md'],
                      ground_truth_steps=[COARSE_H/2**k for k in range(4)])
    write_json(r.path/'MANIFEST.json',r.manifest)
    P=old.load_params(ROOT/'m1/params_d12hr_55C.json')
    try:
        r.active='S0'
        source=ROOT/'m1/runs/20261026-003520'
        mf=json.loads((source/'MANIFEST.json').read_text(encoding='utf-8'))
        ok=mf['code_sha256']['m1_model.py']==sha(ROOT/'m1/m1_model.py') and mf['params_sha256']==sha(ROOT/'m1/params_d12hr_55C.json')
        ok &= all(mf['results'][k]['pass'] for k in ('V4','V5','V6','V7'))
        r.gate('S0',[dict(file=str(source/f),sha256=sha(source/f),passed=ok) for f in ('MANIFEST.json','SUMMARY_ZH.md','V4_errors.csv','V6.csv')],ok)
        r.active='S1'
        ok4,ok6,errs,summary,_=regression.gate_V4_V6(P,str(r.path))
        r.gate('S1_original_V4_V6',summary,ok4 and ok6)
        rows=[]
        # Legacy adapter delegates to old exact grid, all states and event arrays.
        for card in ('S1','S2','S3'):
            for dt in regression.DTS:
                knots=regression.build(regression.PATHS[card])
                a,ra=legacy(P,knots,dt)
                baseline_path=old.Path(knots,dt)
                b=old.M1Model(P,baseline_path)
                rb=old.Recorder(baseline_path.n_end,fields=old.NODE_FIELDS,flags=True,interval_fields=old.INTERVAL_FIELDS)
                b.run(baseline_path.n_end,rb)
                good=a.state()==b.state() and a.stats==b.stats and ra.right==rb.right
                good &= all(bit_equal(ra.arr[k],rb.arr[k]) for k in ra.arr)
                good &= all(bit_equal(ra.iarr[k],rb.iarr[k]) for k in ra.iarr)
                good &= all(bit_equal(ra.flags[k],rb.flags[k]) for k in ra.flags)
                rows.append(dict(card=card,dt=dt,passed=bool(good)))
        r.gate('S1_bitwise',rows,all(x['passed'] for x in rows))
        r.active='S2';rows=[];saved={};state_rows=[];start_rows=[]
        for name,ph in cards().items():
            events=event_table(ph);table=output_table(events,ph)
            write_json(r.path/(name+'_EVENTS.json'),dict(phases=ph,events=[[float(x).hex() for x in e] for e in events],
                       outputs={k:([float(x).hex() for x in v] if k!='event' else v.tolist()) for k,v in table.items()}))
            # Scale-setting pass is recorded, never treated as an accepted level.
            # Root residual budgets retain the original fixed state scales.
            r.log(name+' 固定尺度预计算（不计通过）')
            sm,sa,sr,sf=simulate(P,events,table,3,.01)
            scales=[float(np.sqrt(np.mean(sa[:,k]**2))) for k in (0,1,2,6)]
            nonzero=[x for x in scales if x>0]
            scale=min(nonzero)
            write_json(r.path/(name+'_SCALES.json'),dict(rms=scales,root_strain_scale=scale,source='finest-scale setup, not accepted gate output',stats=sm.stats))
            sol=[];right=[]
            for level in range(4):
                r.log(name+' level='+str(level))
                m,a,ar,fl=simulate(P,events,table,level,scale)
                sol.append(a);right.append(ar)
                write_json(r.path/(name+f'_L{level}_STATS.json'),m.stats)
                state_rows.append(dict(card=name,level=level,**{k:m.stats[k] for k in (
                    'simultaneous_count','simultaneous_duration','first_trigger','last_trigger',
                    'trigger_duration','trigger_count','update_count')},
                    coverage='covered' if m.stats['simultaneous_count'] else 'coverage-insufficient',passed=True))
                np.savez(r.path/(name+f'_L{level}.npz'),**table,left=a,right=ar,flags=fl)
            reduction,starts=refinement(name,events,table,sol,right,G)
            rows.extend(reduction);start_rows.extend(starts)
            csv_write(r.path/'S2_Y0_TSTAR.csv',start_rows)
            csv_write(r.path/'S3.csv',state_rows)
            # Arbitrary continuous event VE, disabled VP, independent history.
            vm,va,vr,vf=simulate(P,events,table,0,scale,vp=False)
            er=rel(va[:,0],ve(events,table,P));err=rel(vr[:,0],ve(events,table,P,'right'))
            rows.append(dict(card=name,variable='VE_event',E_use=max(er,err),passed=max(er,err)<=G))
            csv_write(r.path/'S2.csv',rows)
            if not all(x['passed'] for x in rows):
                r.gate('S2',rows,False)
            saved[name]=(events,table,scale,sol[-1],right[-1])
        r.gate('S2',rows)
        r.gate('S3',state_rows)
        r.active='S4';rows=[]
        for name,(events,table,scale,base,base_right) in saved.items():
            m,tight,tr,fl=simulate(P,events,table,3,scale,True)
            rows.extend(sensitivity(name,events,table,base,base_right,tight,tr,G))
            np.savez(r.path/(name+'_TIGHT.npz'),**table,left=tight,right=tr,flags=fl)
            write_json(r.path/(name+'_TIGHT_STATS.json'),m.stats)
        r.gate('S4',rows,all(x['passed'] for x in rows))
        r.active='S5';rows=[]
        for name in ('B','C'):
            events,table,scale,_,_=saved[name]
            for row in resume_check(P,events,table,3,scale):rows.append(dict(card=name,**row))
        r.gate('S5',rows,all(x['passed'] for x in rows))
    except Exception as ex:
        r.finish(ex);return 1
    r.finish();return 0


if __name__=='__main__':sys.exit(main())
