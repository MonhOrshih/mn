from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
from matplotlib.colors import ListedColormap
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,'svg.fonttype':'none'})
OUT=Path.cwd()/'figures'
OUT.mkdir(exist_ok=True)
BLUE='#235875';INK='#182F3D';PALE='#EDF3F6';GRAY='#62717C'
def canvas(w,h,title,sub):
    f=plt.figure(figsize=(w,h));ax=f.add_axes([0,0,1,1]);ax.set(xlim=(0,w),ylim=(0,h));ax.axis('off')
    ax.text(.25,h-.23,title,fontsize=15,fontweight='bold',va='top',color=INK)
    ax.text(.25,h-.59,sub,fontsize=10.2,va='top',color=GRAY)
    return f,ax
def box(ax,x,y,w,h,t,size=10.6,fill=PALE,bold=False):
    t=t.replace('⊙',r'$\odot$')
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.012,rounding_size=.05',facecolor=fill,edgecolor=BLUE,linewidth=.95))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=size,color=INK,linespacing=1.3,fontweight='bold' if bold else 'normal')
def ar(ax,x1,y1,x2,y2):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=10.5,lw=1,color=BLUE))
def skip(ax,start,end,x):
    ax.plot([start[0],x,x,end[0]],[start[1],start[1],end[1],end[1]],color=BLUE,lw=.9)
    ar(ax,x,end[1],end[0],end[1])
def save(f,n):
    for ext in ('png','svg'):f.savefig(OUT/f'{n}.{ext}',dpi=240,facecolor='white')
    plt.close(f)

f,ax=canvas(6.4,6.5,'mBERT ба XLM-R  Нэг давхаргын тооцоолол',
    'Матрицын хэмжээг нэг хосын L токеноор тэмдэглэв · post-norm бүтэц')
box(ax,1.02,5.23,4.90,.43,'Оролт H · L × 768',bold=True)
for x,t in [(1.02,'Q = H WQ + bQ'),(2.72,'K = H WK + bK'),(4.42,'V = H WV + bV')]:
    box(ax,x,4.48,1.50,.43,t,size=10.1);ar(ax,x+.75,5.23,x+.75,4.91)
box(ax,1.02,3.48,4.90,.65,'12 толгой болгон хуваах · Qj, Kj, Vj: L × 64\nAj = softmax(Qj Kjᵀ / √64 + M)\nAj → Dropout → Aj Vj',size=10.8)
for x in [1.77,3.47,5.17]:ar(ax,x,4.48,x,4.13)
box(ax,1.02,2.76,4.90,.43,'Толгойнуудыг залгах → Linear 768 → 768 → Dropout',size=10.4)
ar(ax,3.47,3.48,3.47,3.19)
box(ax,1.02,2.10,4.90,.43,'Өмнөх H-г нэмэх → LayerNorm → U',bold=True)
ar(ax,3.47,2.76,3.47,2.53);skip(ax,(1.02,5.45),(1.02,2.31),.45)
ax.text(.25,3.85,'H',fontsize=11,color=BLUE)
box(ax,1.02,1.19,4.90,.63,'Linear 768 → 3,072 → GELU\nLinear 3,072 → 768 → Dropout',size=11)
ar(ax,3.47,2.10,3.47,1.82)
box(ax,1.02,.50,4.90,.43,'Өмнөх U-г нэмэх → LayerNorm → дараагийн H',bold=True)
ar(ax,3.47,1.19,3.47,.93);skip(ax,(3.47,1.97),(1.02,.71),.73)
ax.text(.47,1.40,'U',fontsize=11,color=BLUE)
ax.text(.25,.16,'M нь зөвшөөрөгдөөгүй байрлалыг хаах маск. Dropout зөвхөн сургалтад идэвхтэй.',fontsize=9.2,color=GRAY)
save(f,'05_transformer_block')

f,ax=canvas(7.0,7.2,'EmbeddingGemma 2  Нэг давхаргын бүтэц',
    '24 давхарга тус бүрд анхаарал, gated FFN, PLE гэсэн гурван үлдэгдэл холбоос бий')
x=.62;w=4.35;c=x+w/2
items=[(5.97,.39,'Оролт Hi · L × 512'),
       (4.97,.70,'RMSNorm → bidirectional GQA\nQ/K/V тус бүр нормчлогдоно. Q/K-д RoPE\nГаралтын projection → RMSNorm'),
       (4.29,.39,'Оролт Hi-г нэмэх → Ui'),
       (3.33,.65,'RMSNorm → gated FFN\nGELU(gate) ⊙ up → down → RMSNorm'),
       (2.65,.39,'Өмнөх Ui-г нэмэх → Vi'),
       (1.68,.66,'PLE gate: GELU(Vi Wg) ⊙ Pi\nProjection → RMSNorm → Vi-г нэмэх'),
       (.75,.61,'Тогтмол si скаляраар үржүүлэх\nДараагийн Hi₊₁ · L × 512')]
prev=None
for y,h,t in items:
    box(ax,x,y,w,h,t,size=10.8,bold=h==.39)
    if prev is not None:ar(ax,c,prev,c,y+h)
    prev=y
skip(ax,(x,6.16),(x,4.49),.22)
skip(ax,(c,4.13),(x,2.85),.40)
box(ax,5.25,5.74,1.42,.62,'Анхны токен\nembedding E₀',size=10.2,fill='white')
box(ax,5.25,4.25,1.42,1.12,'Projection\n512 → 24 × 512\n1/√512\nreshape +\nRMSNorm',size=10.2,fill='white')
ar(ax,5.96,5.74,5.96,5.37)
box(ax,5.25,2.75,1.42,.75,'i давхаргын\nPLE: Pi\nL × 512',size=10.2,fill='white')
ar(ax,5.96,4.25,5.96,3.50)
ax.plot([5.96,5.96],[2.75,2.01],color=BLUE,lw=1);ar(ax,5.96,2.01,4.98,2.01)
ax.text(.27,.31,'si нь checkpoint-д хадгалсан, сургалтаар шинэчлэгддэггүй скаляр.',fontsize=9.5,color=GRAY)
save(f,'06_eg2_block')

f=plt.figure(figsize=(7.2,5.5));f.patch.set_facecolor('white')
f.text(.04,.95,'Attention mask',fontsize=15,fontweight='bold',color=INK)
f.text(.04,.895,'Бараан нүд = зөвшөөрсөн холбоо · цагаан нүд = хаасан холбоо',fontsize=11,color=GRAY)
axes=[f.add_axes([.07,.51,.36,.28]),f.add_axes([.56,.51,.36,.28]),f.add_axes([.07,.075,.36,.27]),f.add_axes([.56,.075,.36,.27])]
cm=ListedColormap(['white',BLUE])
joint=np.ones((20,20)); independent=np.zeros((40,40));independent[:20,:20]=1;independent[20:,20:]=1
idx=np.arange(2000);local=(np.abs(idx[:,None]-idx[None,:])<=512).astype(float)
matrices=[joint,independent,local,np.ones((20,20))]
titles=['XLM-R: А, Б хамт · L = 20','EG2: хоёр тусдаа 20 токены оролт','EG2 local: L = 2,000, |i−j| ≤ 512','EG2 local: L = 20, бүх байрлал ойр']
for ax,m,t in zip(axes,matrices,titles):
    ax.imshow(m,cmap=cm,vmin=0,vmax=1,interpolation='nearest',aspect='auto');ax.set_title(t,fontsize=10.7,pad=9)
    ax.set_xticks([]);ax.set_yticks([]);ax.set_xlabel('Key байрлал',fontsize=9);ax.set_ylabel('Query байрлал',fontsize=9)
    for sp in ax.spines.values():sp.set_color('#9AA9B3');sp.set_linewidth(.7)
axes[0].axvline(10.5,color='white',lw=.8,ls='--');axes[0].axhline(10.5,color='white',lw=.8,ls='--')
axes[1].axvline(19.5,color='#9AA9B3',lw=.7);axes[1].axhline(19.5,color='#9AA9B3',lw=.7)
f.text(.04,.435,'Баруун дээд зураг нь тусдаа оролтуудыг зэрэгцүүлсэн тайлбарын зураг.',fontsize=8.9,color=GRAY)
f.text(.04,.014,'Маск нь архитектурын зөвшөөрдөг холбоосыг харуулна.',fontsize=9,color=GRAY)
save(f,'07_attention_masks')
print(OUT)
