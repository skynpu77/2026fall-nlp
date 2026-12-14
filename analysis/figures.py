"""Redraw the report figures from the archived results and training logs."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

here = Path(__file__).resolve().parent
root = here.parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, default=root / "reproduced" / "figures")
dest = parser.parse_args().output
data = root / "results"
dest.mkdir(parents=True, exist_ok=True)
audit = json.loads((here / "allocation.json").read_text())
base = audit["source"]["calibration"]
first = json.loads((data / "b6-6h-report/comparison.json").read_text())["primary"]
new = json.loads((data / "b6-hard256-report/independent_256.json").read_text())["paired_D_minus_E"]
navy, muted, line = "#17354B", "#455E70", "#D2DFE5"
teal, orange, ink = "#006E67", "#AF4D21", "#182E3B"
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":8.3, "text.color":ink,
                     "axes.labelcolor":muted, "xtick.color":muted, "ytick.color":muted,
                     "pdf.fonttype":42, "axes.spines.top":False, "axes.spines.right":False,
                     "axes.spines.left":False, "axes.edgecolor":line, "axes.axisbelow":True,
                     "xtick.major.size":0, "ytick.major.size":0, "axes.labelpad":5})

def done(fig, name):
    fig.savefig(dest / (name + ".pdf"), metadata={"Creator":"B6 analysis", "CreationDate":None})
    plt.close(fig)

def allocation():
    fig=plt.figure(figsize=(5.5,1.21))
    ax=fig.add_axes([0,0,1,1])
    ax.set(xlim=(-24,70), ylim=(-.5,3.35))
    ax.axis("off")
    dark, light = "#275772", "#B8DBE8"
    ax.text(-23.75,2.93,"Reward rule",fontweight="bold",va="center",color=navy)
    for x,c,s in [(0,dark,"All eight correct"),(29,light,"Mixed outcomes")]:
        ax.add_patch(Rectangle((x,2.78),1.62,.30,color=c,linewidth=0))
        ax.text(x+2.6,2.93,s,va="center",color=navy,fontsize=8.2)
    ax.text(69.8,2.93,"Total",ha="right",va="center",fontweight="bold",color=navy)
    ax.plot([-23.75,69.8],[2.57,2.57],color=line,lw=.65)
    for y,key,label in [(2,"C","C   Fixed, 0.200"), (1,"D","D   Gated, 0.200"), (0,"E","E   Fixed, 0.156")]:
        row=base[key]
        total=row["total"]
        ac=row["deductions"][2]
        ax.text(-23.75,y,label,va="center",color=ink,fontsize=8.3)
        ax.barh(y,ac,height=.73,color=dark)
        ax.barh(y,total-ac,height=.73,left=ac,color=light)
        ax.text(ac/2,y,f"{ac:.2f}",va="center",ha="center",color="white",fontsize=8.3,fontweight="bold")
        ax.text(ac+(total-ac)/2,y,f"{total-ac:.2f}",va="center",ha="center",color=navy,fontsize=8.3)
        ax.text(69.8,y,f"{total:.2f}",va="center",ha="right",color=ink,fontweight="bold",fontsize=8.6)
    done(fig,"allocation")

def forest():
    fig=plt.figure(figsize=(5.5,1.65))
    for j,(label,metric,margin,span) in enumerate([("Pass@1 difference (pp)","pass@1",2,3.2),
                                    ("Mean token change (%)","token_change_relative",5,6.0)]):
        pos=.156 + j*.437
        ax=fig.add_axes([pos,.178,.382,.625])
        ax.set_xlim(-span,span)
        ax.set_ylim(-.46,1.62)
        ax.axvspan(-margin,margin,color="#E1F1ED",linewidth=0)
        for y in [1,0]:
            ax.plot([0,0],[y-.31,y+.16],color="#78928C",lw=.78,ls=(0,(2.5,2.5)))
        for y,src,col in [(1,first,muted),(0,new,teal)]:
            rec=src[metric]
            p=rec["point"]*100
            lo,hi=[100*k for k in rec["paired_seed_and_question_ci95"]]
            ax.errorbar(p,y,xerr=[[p-lo],[hi-p]],color=col,lw=1.55,capsize=3,
                        marker="o" if y==0 else "s",ms=4 if y==0 else 3.7,
                        mfc=col if y==0 else "white",mew=1.0)
            txt=f"{p:+.2f}  [{lo:+.2f}, {hi:+.2f}]".replace("-","−")
            ax.text(0,y+.22,txt,ha="center",va="bottom",color=col,fontsize=7.9,
                    fontweight="bold" if y==0 else "normal")
        if not j:
            ax.set_yticks([1,0],["Initial 64","New 256"])
            ax.tick_params(axis="y",pad=6)
            ax.get_yticklabels()[1].set_fontweight("bold")
            ax.get_yticklabels()[1].set_color(teal)
        else:
            ax.set_yticks([])
        ax.set_xticks([-margin,0,margin],[f"−{margin}","0",f"+{margin}"])
        ax.set_title(label,fontsize=8.8,fontweight="bold",color=navy,pad=7)
    done(fig,"intervals")

def mechanism():
    fig=plt.figure(figsize=(5.5,1.98))
    ax=fig.add_axes([.075,.286,.39,.546])
    bx=fig.add_axes([.573,.286,.412,.546])
    ax.set_title("A   Penalty coefficient",loc="left",fontweight="bold",fontsize=8.65,color=navy,pad=7)
    bx.set_title("B   Change in advantages",loc="left",fontweight="bold",fontsize=8.65,color=navy,pad=7)
    x=list(range(9))
    ax.plot(x,[audit["lambda_E"]]*9,lw=1.35,ls="--",color=orange)
    ax.plot(x,[.2*max(0,k/4-1) for k in x],marker="o",ms=3.65,lw=1.45,color=teal)
    ax.set(xlim=(-.38,8.38),ylim=(-.012,.217),xticks=x,yticks=[0,.05,.10,.15,.20])
    ax.set_xlabel("Correct responses out of eight",fontsize=8.0)
    ax.set_yticklabels(["0",".05",".10",".15",".20"])
    for a in [ax,bx]:
        a.grid(axis="y",lw=.6,color="#DFE6E9")
        a.tick_params(labelsize=7.75)
    for arm,color,dx in [("D",teal,-.188),("E",orange,.188)]:
        a=base[arm]["abs_centered_change"]
        for i,amt in enumerate([sum(a[:2]),a[2]]):
            bx.bar(i+dx,amt,width=.344,color=color)
            bx.text(i+dx,amt+.75,f"{amt:.2f}",va="bottom",ha="center",fontsize=7.65,color=color,fontweight="bold")
    bx.set(ylim=(0,22.4),xlim=(-.48,1.48),xticks=[0,1],yticks=[0,5,10,15,20])
    bx.set_xticklabels(["Mixed","All correct"])
    bx.set_xlabel("Group outcome",fontsize=8.0)
    fig.legend(handles=[Line2D([],[],color=teal,marker="o",ms=3.4,lw=1.6,label="Gate D"),
                        Line2D([],[],color=orange,linestyle="--",lw=1.6,label="Calibrated fixed E")],
               frameon=False,loc="lower center",ncol=2,borderaxespad=.02,fontsize=8.2)
    done(fig,"mechanism")

allocation()
forest()
mechanism()

def curves():
    """Replay the two updates for each rollout group and smooth within each seed."""
    import re
    import tarfile
    from statistics import mean

    records={}
    with tarfile.open(root/'artifacts'/'b6-final-adapters.tar.gz') as archive:
        for m in archive:
            match=re.fullmatch(r"run/training/s(41|73)/([DE])/(steps|rollouts)/(\d+)\.json",m.name)
            if match:
                seed,arm,kind,i=match.groups()
                records[seed,arm,kind,int(i)]=json.load(archive.extractfile(m))

    fig=plt.figure(figsize=(5.5,1.83))
    axs=[fig.add_axes([x,.319,.236,.522]) for x in [.079,.419,.753]]
    for ax,label,ticks,fmt,bounds in zip(axs, ['Rollout accuracy','Entropy (nats/token)','Tokens per answer'],
            [[.4,.6,.8,1],[.06,.08,.10,.12],[400,600,800]],
            ['.0%','.2f','.0f'],[(.27,1.02),(.047,.126),(245,980)]):
        ax.set(xlim=(1,48),ylim=bounds,xticks=[1,24,48],yticks=ticks)
        ax.set_yticklabels([format(z,fmt) for z in ticks])
        ax.set_title(label,fontsize=8.15,color=navy,fontweight='bold',pad=6)
        ax.grid(axis="y",lw=.55,color="#DFE6E9")
        ax.tick_params(labelsize=7.5,pad=2.75)
    xs=list(range(1,49))
    for arm,color in [('D',teal),('E',orange)]:
        streams=[[],[],[]]
        for seed in ('41','73'):
            seq=[[],[],[]]
            for i in range(48):
                r=records[seed,arm,'rollouts',i]
                updates=[records[seed,arm,'steps',j] for j in (2*i+1,2*i+2)]
                nats=sum(x['entropy_nats_sum'] for x in updates)
                denom=sum(x['valid_tokens'] for x in updates)
                for k,metric in enumerate([mean(r['correct']),nats/denom,mean(r['tokens'])]):
                    seq[k].append(metric)
            for k,series in enumerate(seq):
                streams[k].append([mean(series[max(0,i-4):i+1]) for i in range(48)])
        for ax,ys in zip(axs,streams):
            pairs=list(zip(*ys))
            ax.fill_between(xs,list(map(min,pairs)),list(map(max,pairs)),color=color,alpha=.125,lw=0)
            ax.plot(xs,list(map(mean,pairs)),color=color,lw=1.08)
    fig.text(.5,.151,"Training group",ha="center",fontsize=8,color=muted)
    fig.legend(handles=[Line2D([],[],color=teal,lw=1.5,label="Gate D"),
                        Line2D([],[],color=orange,lw=1.5,label="Calibrated fixed E")],
               frameon=False,loc="lower center",ncol=2,borderaxespad=.01,fontsize=8.1)
    done(fig,'training-curves')

curves()
