"""Build the two-slide Math 221 progress presentation (python-pptx 1.0.2)."""

import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'report/presentation'
OUT.mkdir(parents=True, exist_ok=True)
model = json.loads((ROOT/'report/data/model_evaluation.json').read_text())['modes']
bench = json.loads((ROOT/'report/data/optimization.json').read_text())['cases']
wins = sum(c['timings']['cuda_graph']['triton_packed']['median_us'] <
           c['timings']['cuda_graph']['fp16_original']['median_us'] for c in bench)
b, q = model['fp16'], model['triton']

NAVY='102A43'; TEAL='007F7A'; LIGHT='EEF6F5'; BG='F8FAFC'; INK='1B3248'
MUTED='526779'; LINE='D9E2EC'; ORANGE='A54C16'; WHITE='FFFFFF'
prs=Presentation()
prs.slide_width=Inches(13.333333)
prs.slide_height=Inches(7.5)
prs.core_properties.title='INT4 weight quantization — Math 221 progress report'
prs.core_properties.subject='Two-slide project overview, progress, findings, and next steps'
prs.core_properties.author='Math 221 Project'


def rect(slide,x,y,w,h,color,radius=False):
    sh=slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
                              Inches(x),Inches(y),Inches(w),Inches(h))
    sh.fill.solid();sh.fill.fore_color.rgb=RGBColor.from_string(color)
    sh.line.fill.background()
    if radius:
        sh.adjustments[0]=.12
    return sh


def text(slide,x,y,w,h,value,size=20,color=INK,bold=False,align=PP_ALIGN.LEFT):
    sh=slide.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h))
    tf=sh.text_frame;tf.clear();tf.word_wrap=True
    tf.margin_left=tf.margin_right=Inches(.01)
    tf.margin_top=tf.margin_bottom=Inches(.02)
    for i,line in enumerate(value.split('\n')):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph()
        p.text=line;p.alignment=align;p.space_after=Pt(5)
        p.font.name='Arial';p.font.size=Pt(size);p.font.bold=bold
        p.font.color.rgb=RGBColor.from_string(color)
    return sh


def base(number,label,title,subtitle=None):
    s=prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid();s.background.fill.fore_color.rgb=RGBColor.from_string(BG)
    rect(s,0,0,13.333333,.11,TEAL)
    text(s,.52,.28,11,.28,'MATH 221  /  '+label,12,TEAL,True)
    text(s,.52,.78,12.3,.65,title,32,NAVY,True)
    if subtitle:text(s,.54,1.43,12,.4,subtitle,19,MUTED)
    text(s,.54,7.12,11,.2,'GROUPWISE INT4 WEIGHT QUANTIZATION  •  PROJECT PROGRESS',10,MUTED)
    text(s,12.1,7.05,.7,.3,f'{number} / 2',12,MUTED,align=PP_ALIGN.RIGHT)
    return s


s=base(1,'PROJECT OVERVIEW','Smaller weights. Faster inference?',
       'Groupwise INT4 weights with FP16 activations')
text(s,.58,2.1,5.2,.35,'PROBLEM',15,TEAL,True)
text(s,.58,2.53,5.2,1.05,'At small batch sizes, reading FP16 weights can limit inference speed.',23)
text(s,.58,3.96,5.2,.35,'OBJECTIVE',15,TEAL,True)
text(s,.58,4.39,5.2,1.12,'Measure the tradeoff between storage, numerical error, and latency.',23)
rect(s,6.2,2.02,6.57,3.86,WHITE,True)
text(s,6.45,2.19,5.9,.34,'PLANNED APPROACH',15,TEAL,True)
steps=[('1','Quantize groups','w ≈ s_g q,  q ∈ {−7, …, 7}'),
       ('2','Pack the codes','Two 4-bit weights per byte + group scales'),
       ('3','Compute on the GPU','Decode tiles in Triton; multiply in FP16')]
for i,(n,heading,body) in enumerate(steps):
    y=2.78+i*.95
    rect(s,6.48,y,.43,.43,LIGHT,True)
    text(s,6.5,y+.015,.39,.35,n,17,TEAL,True,PP_ALIGN.CENTER)
    text(s,7.08,y-.02,5.3,.37,heading,20,NAVY,True)
    text(s,7.08,y+.39,5.3,.44,body,18,INK)
rect(s,.54,6.15,12.24,.65,NAVY,True)
text(s,.78,6.28,11.8,.35,'Evaluate: PyTorch reference → GPU layer benchmarks → real-model test',20,WHITE)

notes1='''SLIDE 1 — Project overview (about 1 minute 25 seconds)
Our project asks whether storing neural-network weights in four bits can reduce memory use and make inference faster without too much accuracy loss.

The motivation is small-batch inference, such as generating one token at a time. In that setting, reading a large weight matrix can be a bottleneck. Four-bit codes use one quarter of the space of FP16 weights before accounting for scale metadata. But a smaller representation does not automatically mean faster computation.

Our approach groups weights along each row. Within a group, we approximate each weight by an integer code multiplied by a shared scale. We use a symmetric range from minus seven to seven. We then pack two codes into each byte.

Activations remain floating point. The Triton kernel reads packed bytes, reconstructs only the weight tiles it needs, and multiplies those tiles with FP16 activations. It never writes a full reconstructed weight matrix to GPU memory.

We evaluate the tradeoff in stages: first against a PyTorch numerical reference, then with isolated GPU benchmarks, and finally in a pretrained language model.'''
s.notes_slide.notes_text_frame.text=notes1

s=base(2,'PROGRESS & NEXT STEPS','Compression worked; model-level gains did not')
text(s,.57,1.69,5.1,.35,'COMPLETED',15,TEAL,True)
items=['Custom quantizer + TorchAO reference','Exact packing + optimized Triton kernel','30 passing tests; layer + model studies']
for i,item in enumerate(items):
    text(s,.6,2.19+i*.55,.23,.3,'•',20,TEAL,True)
    text(s,.91,2.17+i*.55,4.8,.46,item,19,INK)
rect(s,.57,4.04,5.1,1.24,LIGHT,True)
text(s,.79,4.18,4.7,.28,'ISOLATED LAYER BENCHMARK',12,TEAL,True)
text(s,.79,4.53,4.7,.35,f'Faster than FP16 in {wins}/16 cases',21,NAVY,True)
text(s,.79,4.97,4.7,.23,'CUDA graph replay · RTX 4060 Laptop GPU',12,MUTED)

text(s,6.02,1.69,6.72,.39,'REAL-MODEL CHECK: SmolLM2-135M',16,TEAL,True)
xs=[6.04,9.15,11.14]; widths=[3.05,1.75,1.6]
for x,w,v in zip(xs,widths,['Metric','FP16','Our INT4']):
    text(s,x,2.28,w,.35,v,16,MUTED,True)
rect(s,6.03,2.72,6.7,.018,LINE)
rows=[('Storage (MiB)',f"{b['memory']['tensor_payload_bytes']/2**20:.1f}",f"{q['memory']['tensor_payload_bytes']/2**20:.1f}"),
      ('Perplexity ↓',f"{b['quality']['perplexity']:.2f}",f"{q['quality']['perplexity']:.2f}"),
      ('Generation (s)',f"{b['timing']['total_ms']['median']/1000:.3f}",f"{q['timing']['total_ms']['median']/1000:.3f}")]
for i,row in enumerate(rows):
    y=2.89+i*.57
    for j,(x,w,v) in enumerate(zip(xs,widths,row)):
        text(s,x,y,w,.41,v,20,ORANGE if j==2 and i>0 else INK,j>0)
text(s,6.05,4.68,6.67,.48,'WikiText-2 test; batch 1, 128-token prompt + 64 output tokens.\nStorage = model tensor payload; lower perplexity is better.',11,MUTED)

rect(s,.54,5.65,12.24,1.15,NAVY,True)
text(s,.78,5.79,11.8,.28,'BEFORE THE FINAL PRESENTATION',13,'8CE0D5',True)
text(s,.78,6.15,11.75,.43,'Explain the tradeoffs and limits; if time permits, test smaller groups or selective FP16.',19,WHITE)

notes2='''SLIDE 2 — Progress and next steps (about 1 minute 55 seconds)
We have completed the custom quantizer, an independent reference using official TorchAO functions, exact packing, and a Triton kernel. All thirty tests pass. Packing preserves the integer codes exactly, but converting the original weights into those codes is approximate.

After optimization, our kernel beats FP16 in eleven of sixteen isolated layer cases under CUDA graph replay on the laptop GPU. That is a conditional result, not a claim that every workload is faster.

The real-model test is the important challenge. We replaced all 210 attention and feed-forward projections in SmolLM2-135M, leaving embeddings and the output head in FP16. On the full WikiText-2 test split, model tensor storage fell from about 257 to 108 mebibytes. However, perplexity rose from 14.81 to 23.04; lower is better. Generating 64 tokens took about 1.89 seconds instead of 1.11 seconds in warmed eager execution.

A control using the same quantized weights through PyTorch gets essentially the same perplexity. That points to our quantization scheme as the main quality problem. We have not isolated the causes of the generation slowdown; different layer shapes and dispatch overhead are hypotheses.

Before the final presentation, we will consolidate these findings and clearly explain the limitations. If time permits, we can test smaller groups or keep sensitive projections in FP16, selecting settings on validation data. The conclusion is that compression saves storage, but does not by itself guarantee accurate or faster inference.'''
s.notes_slide.notes_text_frame.text=notes2+'\n\nEvidence: report/data/optimization.json; report/data/model_evaluation.json; report/data/model_gpu_tests.txt.\nModel: https://huggingface.co/HuggingFaceTB/SmolLM2-135M\nDataset: https://huggingface.co/datasets/Salesforce/wikitext\nPerplexity protocol: https://huggingface.co/docs/transformers/perplexity'

assert len(prs.slides)==2
prs.save(OUT/'progress_slides.pptx')
(OUT/'speaker_notes.txt').write_text(notes1+'\n\n'+notes2+'\n')
print('Saved editable deck and speaker notes to',OUT)
print('Spoken-script word count:',len((notes1+' '+notes2).split()))
