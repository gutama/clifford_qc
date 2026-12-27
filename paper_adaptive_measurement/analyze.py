"""Reproduce tables, figures, and verification checks using the saved families."""
from pathlib import Path
import argparse, hashlib, json, csv
if not __debug__:
    raise RuntimeError("Run without -O to enable the verification checks")
import numpy as np
from scipy.stats import binomtest
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--tables-only", action="store_true", help="Skip plotting and the Matplotlib dependency")
parser.add_argument("--output", type=Path, help="Write generated files to another directory")
args = parser.parse_args()
root=Path(__file__).resolve().parent
data=root/'records' if (root/'records').exists() else root.parent/'benchmarks'
out=args.output or root/'results'
out.mkdir(exist_ok=True)
def read(name,version):
    raw=(data/(name+'.json')).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==digests[name+'.json']
    d=json.loads(raw)
    assert d['schema_version']==name+'_v'+str(version)
    assert d['calibration_timing']=='pre_drift_locked'
    return d
digests={l.split()[1]:l.split()[0] for l in (root/'SHA256SUMS').read_text().splitlines()}
m=read('multi_budget_validation',3)['systems']
d=read('drift_interval_coverage',3)['systems']
c=read('correlated_combined',2)['cases']
sys=['beh2','lih','h4','equilibrium','water']
labels=[r'BeH$_2$', 'LiH',r'H$_4$',r'H$_2$O eq.',r'H$_2$O str.']
sc=['base']+['before/drift_'+x for x in ['random_10','common_10','jump']]
sn=['Stable','Independent','Common','Jump']
bud=[2,4,8,16]
arms=['current/1','current','new']
gen=np.random.default_rng(2402712)
def write(name,rows):
    with open(out/(name+'.csv'),'w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
def tex(name,rows):
    (out/(name+'.tex')).write_text(''.join(' & '.join(row)+r' \\'+'\n' for row in rows))
def interval(a,b):
    ix=gen.integers(len(a),size=(20000,len(a)))
    return np.quantile(a[ix].sum(1)/b[ix].sum(1),[.025,.975])
def rm(x): return np.sqrt(np.mean(x))
def pct(x): return f'{x*100:.1f}'
def ci(h,n):
    l,r=binomtest(h,n).proportion_ci(.95)
    return pct(l)+'--'+pct(r)
# Keep family arrays for pairing across budgets and policies.
R={}; B=[]; pairs=[]; V=[]; cal=[]; tb=[]; cv=[]
for i,k in enumerate(sys):
    n=8 if i<3 else 10
    for j,s in enumerate(sc):
        for b in bud:
            z=m[k]['budgets'][str(b)+'M']
            fam=z['rows']
            assert [r['family'] for r in fam]==list(range(9800,9800+(24 if n==8 else 8)))
            estimates={}
            for a in arms:
                rows=[r['scenarios'][s][a] for r in fam]
                for r,q in zip(fam,rows):
                    assert q['calibration']==r['pre_drift_calibration'][a]['shots']
                    assert q['calibration']+q['endpoint']+((1960000 if a=='new' else 3920000)+(4+3*n)*20000)*b//16==b*1_000_000
                x=np.array([q['error']**2+q['shot'] for q in rows])
                assert np.isclose(rm(x),z['summary'][s][a]['rmse'])
                R[k,j,b,a]=x
                estimates[a]=rm(x)
            x,y=[R[k,j,b,a] for a in ['new','current/1']]
            lo,hi=interval(x,y)
            B.append(dict(system=k,scenario=sn[j],budget_M=b,ref=estimates['current/1'],replanned=estimates['current'],
                          adaptive=estimates['new'],ratio=x.mean()/y.mean(),low=lo,high=hi))
        x=R[k,j,8,'new'];y=R[k,j,16,'current/1']
        l,h=interval(x,y)
        pairs.append(dict(system=k,scenario=sn[j],ratio=x.mean()/y.mean(),low=l,high=h))
        tb.append([labels[i] if j==0 else '',sn[j],*[f'{v:.3f}' for v in [rm(y),rm(R[k,j,16,'current']),rm(R[k,j,16,'new']),rm(x)]],
                   f'{x.mean()/y.mean():.3f}',f'[{l:.3f}, {h:.3f}]'])
        if not j:
            cal.append([labels[i]]+[f"{np.mean([r['scenarios'][s]['new']['calibration'] for r in m[k]['budgets'][str(b)+'M']['rows']])/1e6:.3f}" for b in bud])
        # The coverage record uses a separate 16M sample with multinomial draws.
        coverage = {}
        for a in arms:
            rows=[r['scenarios'][s][a] for r in d[k]['rows']]
            assert [r['family'] for r in d[k]['rows']]==list(range(9840,9840+(64 if n==8 else 16)))
            for r,q in zip(d[k]['rows'],rows):
                assert np.isclose(q['draw_root']-q['draw_sel'],q['direction'],atol=1.e-9)
                assert not q['failed'] and r['pre_drift_calibration'][a]['shots']==q['calibration']
            for typ in ['standard','drift_aware','full_prior']:
                hits=sum(q['intervals'][typ]['covered_root'] for q in rows)
                w=np.mean([2*q['intervals'][typ]['half_width'] for q in rows])
                assert hits==d[k]['summary'][s][a]['intervals'][typ]['hits_root']
                V.append(dict(system=k,scenario=sn[j],arm=a,kind=typ,n=len(rows),root_hits=hits,
                        width=w,sampled_rmse=rm(np.square([r['draw_root'] for r in rows]))))
                coverage[a, typ] = V[-1]
        st, dr = (coverage['new', typ] for typ in ('standard','drift_aware'))
        cv.append([labels[i] if not j else '',sn[j],str(dr['n']),str(st['root_hits']),str(dr['root_hits']),
                   ci(dr['root_hits'],len(rows)),f"{st['width']:.2f}",f"{dr['width']:.2f}"])
write('risk',B);write('half',pairs);write('coverage',V)
tex('half',tb);tex('cal',cal);tex('coverage',cv)
for q in [B,pairs]:
    print(len(q),'lower',sum(r['ratio']<1 for r in q),'upper below one',sum(r['high']<1 for r in q))
print('replanned vs adaptive',sum(r['adaptive']<r['replanned'] for r in B))
sampled = {(v['system'], v['scenario'], v['arm']): v['sampled_rmse'] for v in V if v['kind']=='standard'}
print('sampled improvement', sum(sampled[k,s,'new'] < sampled[k,s,'current/1'] for k in sys for s in sn))
hf_jump = [r['scenarios'][sc[3]]['new'] for r in d['beh2']['rows']]
for typ in ('standard','drift_aware'):
    flags = [q['intervals'][typ] for q in hf_jump]
    print('HF BeH2 jump', typ, 'hits, discordant', sum(r['covered_sel'] for r in flags),
          sum(r['covered_sel'] != r['covered_root'] for r in flags))
print('HF jump selection and population RMS',
      [rm(np.square([r[col] for r in hf_jump])) for col in ('direction','pop_error')])
print('half ratios',min(p['ratio'] for p in pairs), max(p['ratio'] for p in pairs))
# Each correlated-state cohort has its own unit and target.
ck=['beh2_corr_q20_subspace__guadalupe','hubbard4_u2_subspace__guadalupe','beh2_corr_q50__guadalupe','beh2_corr_q50__boston','hubbard4__guadalupe']
cn=[r'BeH$_2$ 80/20',r'Hubbard $2\to4$',r'BeH$_2$ 50/50 G',r'BeH$_2$ 50/50 B','Hubbard 4']
C=[]; tc=[]; split=[]; scatter=[]
for i,k in enumerate(ck):
    fam=c[k]['rows']
    assert [r['family'] for r in fam]==list(range(9920,9960))
    for j,s in enumerate(sc):
        scores={}
        draws={}
        for a in ['archived/none','archived/joint','drift/none','drift/oracle','drift/joint']:
            rows=[r['scenarios'][s]['arms'][a] for r in fam]
            for q,r in zip(rows,fam):
                assert not q['failed']
                joint=a.endswith('joint')
                assert q['calibration']+q['endpoint']+q['pilot_shots']+560000+160000*joint==16000000
                if a.startswith('drift'):
                    assert q['calibration']==r['pre_drift_calibration']['joint' if joint else 'none']['shots']
            v,u,t=[np.array([r[l] for r in rows]) for l in ['draw','draw_endpoint','selection_error']]
            assert np.allclose(v,u+t,atol=1e-9,rtol=0) and min(t)>-1e-8
            draws[a] = rows, v, u, t
            scores[a]=v**2
            assert np.isclose(rm(v*v),c[k]['summary'][s]['arms'][a]['sampled_rmse'])
        rows,v,u,t = draws['drift/joint']
        if i<2 and sn[j]=='Common':
            for arm in ('archived/joint','drift/joint'):
                print(k, arm, 'signed mean and selection RMS', draws[arm][1].mean(), rm(draws[arm][3]**2))
        p=scores['drift/joint']; y=scores['archived/joint']
        l,h=interval(p,y)
        hs=np.array([q['hw_drift'] for q in rows])
        hit=np.abs(v)<=hs; sel=np.abs(u)<=hs
        assert np.array_equal(hit,[q['cov_root_drift'] for q in rows])
        assert np.array_equal(sel,[q['cov_sel_drift'] for q in rows])
        dec=[np.mean(u*u),np.mean(t*t),np.mean(2*u*t),np.mean(v*v)]
        C.append(dict(case=k,scenario=sn[j],**{a:rm(b) for a,b in scores.items()},ratio=p.mean()/y.mean(),low=l,high=h,
            endpoint=dec[0],selection=dec[1],interaction=dec[2],total=dec[3],root=hit.sum(),selected=sel.sum(),
            selected_only=sum(sel&~hit),root_only=sum(hit&~sel),width=2*hs.mean()))
        tc.append([cn[i] if not j else '',sn[j],*[f'{rm(scores[a]):.3f}' for a in ['archived/joint','drift/none','drift/joint']],
                 f'{p.mean()/y.mean():.4f}',f'[{l:.4f}, {h:.4f}]'])
        if i<2:
            split.append([cn[i] if not j else '',sn[j],*[f'${x:.3f}$' for x in dec],str(sel.sum()),str(hit.sum())])
        if i==0 and j in (2,3):
            scatter.append((j,u,t,hs,hit,sel))
            print(sn[j],C[-1],ci(int(hit.sum()),40))
write('combined',C);tex('combined',tc);tex('split',split)
print('combined',sum(x['ratio']<1 for x in C),sum(x['high']<1 for x in C))
# No selection for direct controls. Report all cells, including the nominally stable ones.
controls = []
for index in (2, 3, 4):
    counts = []
    for scenario in sn:
        row, = [z for z in C if z['case']==ck[index] and z['scenario']==scenario]
        assert row['selection'] < 1e-15 and row['selected_only'] == row['root_only'] == 0
        counts.append(int(row['root']))
    controls.append([cn[index], *map(str,counts), str(sum(counts))])
tex('controls', controls)
print('Direct control hits', sum(int(row[-1]) for row in controls))

# Compare only arms rerun together. Do not mix new stochastic draws with archived AJ.
with (root/'drift_ablation.csv').open() as f:
    reruns = list(csv.DictReader(f))
assert len(reruns) == 80
ablation = []
for i, key in enumerate(ck[:2]):
    records = [r for r in reruns if r['case'] == key.split('__')[0]]
    archive = c[key]['rows']
    assert [int(r['family']) for r in records] == [r['family'] for r in archive]
    def values(field):
        x = np.array([float(r[field]) for r in records])
        assert np.all(np.isfinite(x))
        return x
    assert np.all(values('calibration')+values('endpoint') == 13_320_000)
    audit = [r['pre_drift_calibration']['joint'] for r in archive]
    assert np.array_equal(values('calibration'), [r['shots'] for r in audit])
    matches = sum(a['hist_sha256']==r['register_sha256'] for a,r in zip(audit,records,strict=True))
    old = [r['scenarios'][sc[2]]['arms']['drift/joint']['draw'] for r in archive]
    print(key, 'register hashes and AJ draws matching archive', matches,
          sum(np.isclose(old,values('aj'),rtol=0,atol=1e-7)))
    assert np.all(values('selection') >= -1e-8)
    for name in ('aj', 'fixed', 'refit'):
        assert np.all(values(name + '_risk') > 0)
    baseline = values('aj')**2
    for arm, title in [('fixed','Fixed counts'), ('refit','Refit counts')]:
        squared = values(arm)**2
        low,high = interval(squared,baseline)
        ratio = squared.mean()/baseline.mean()
        approx = values(arm+'_risk').mean()/values('aj_risk').mean()
        ablation.append([cn[i] if arm=='fixed' else '',title,f'{rm(baseline):.3f}',f'{rm(squared):.3f}',
                         f'{ratio:.2f}',f'[{low:.2f}, {high:.2f}]',f'{approx:.2f}'])
tex('ablation', ablation)
if args.tables_only:
    raise SystemExit(0)

# Two figures. Font outlines are embedded in the PDFs.
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
navy='#173348'; teal='#00766e'; orange='#b6451c'; gold='#c58a2e'; grey='#617482'
mpl.rcParams.update({'font.size':9,'text.color':navy,'axes.labelcolor':navy,'axes.edgecolor':'#95a9b0',
    'xtick.color':navy,'ytick.color':navy,'axes.spines.top':False,'axes.spines.right':False,
    'axes.titleweight':'bold','pdf.fonttype':42,'axes.linewidth':.65})
fig,axs=plt.subplots(2,2,figsize=(7,4.45),sharex=True,sharey=True)
curves=list(zip(labels,[teal,orange,navy,'#71558e',gold],['o','s','^','D','v']))
for j,ax in enumerate(axs.flat):
    for k,(lab,col,mk) in zip(sys,curves):
        y=[R[k,j,b,'new'].mean()/R[k,j,b,'current/1'].mean() for b in bud]
        ax.plot(range(4),y,marker=mk,ms=5,mfc='white',mew=1.2,color=col,lw=1.45,label=lab)
    ax.axhline(1,color=grey,lw=1,ls='--')
    ax.set_yscale('log');ax.set_ylim(.0085,1.25)
    ax.set_yticks([.01,.03,.1,.3,1],['0.01','0.03','0.1','0.3','1'])
    ax.set_xticks(range(4),bud);ax.minorticks_off()
    ax.grid(axis='y',lw=.45,color='#cedbdd');ax.set_axisbelow(True)
    ax.set_title('ABCD'[j]+'   '+sn[j],loc='left',fontsize=10)
fig.subplots_adjust(top=.92,bottom=.213,left=.125,right=.98,wspace=.09,hspace=.37)
fig.legend(*axs[0,0].get_legend_handles_labels(),ncol=5,frameon=False,loc='lower center',columnspacing=1.6)
fig.text(.53,.109,'Total shots (millions)',ha='center',fontsize=10)
fig.text(.013,.57,'MSE ratio, adaptive / reference',rotation=90,va='center',fontsize=10)
fig.savefig(out/'risk.pdf',metadata={'CreationDate':None});plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(7,3.35),sharey=True,sharex=True)
for ax,(j,u,t,h,hit,sel) in zip(axs,scatter):
    a,b=u/h,(u+t)/h
    order=np.argsort(t/h)
    ax.axhspan(-1,1,color='#e2f2f0')
    for level in [-1,1]: ax.axhline(level,color=teal,lw=.65,ls='--')
    ax.axhline(0,color='white')
    ax.vlines(np.arange(40),a[order],b[order],color='#899ca3',lw=1.05)
    ax.scatter(np.arange(40),a[order],facecolor='white',edgecolor=navy,linewidth=.85,s=15,zorder=3)
    ax.scatter(np.arange(40),b[order],c=np.where(hit[order],teal,orange),s=10,zorder=4)
    ax.set_xticks([0,9,19,29,39],[1,10,20,30,40])
    ax.set_title(('A   Common drift' if j==2 else 'B   Single-qubit jump')+f'    ({hit.sum()}/40)',loc='left',fontsize=10)
    ax.set_xlim(-1.25,40.25)
axs[0].set_ylabel('Signed error / interval half-width')
fig.subplots_adjust(left=.095,bottom=.30,right=.98,wspace=.08,top=.88)
fig.text(.54,.155,'Families ordered by normalized selection error',ha='center')
fig.legend(handles=[Line2D([],[],ls='',marker='o',markersize=5,mfc=fc,mec=cl,label=l) for fc,cl,l in
           [('white',navy,'Selected energy'),(teal,teal,'Root covered'),(orange,orange,'Root missed')]],
           loc='lower center',ncol=3,frameon=False,handletextpad=.3)
fig.savefig(out/'selection.pdf',metadata={'CreationDate':None});plt.close(fig)
