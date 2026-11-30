from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import argparse, csv, json, shutil
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'labeled_rgbt_pairs'
PAPER = 'https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/08026.pdf'
SUPPLEMENT = 'https://arxiv.org/html/2403.08997v2'

def metrics(path, thermal=False):
    with Image.open(path) as image:
        a = np.asarray(image)
        if thermal and (a.dtype != np.uint16 or a.ndim != 2):
            raise ValueError('Expected single-channel uint16 thermal input')
        if not thermal:
            a = np.asarray(image.convert('L'))
        a = a.astype(np.float32)
    p1, p99 = np.percentile(a, [1, 99])
    std = float(a.std())
    # Raw thermal counts are NOT temperatures. Do not use full uint16 range
    # as a contrast denominator: these files occupy a narrow sensor range.
    step = 4 if thermal else 1
    hist = np.bincount((a.ravel() / step).astype(np.int32))
    probabilities = hist[hist > 0] / a.size
    entropy = float(-(probabilities * np.log2(probabilities)).sum())
    dominant = float(hist.max() / a.size)
    small = np.asarray(Image.fromarray(a).resize((240, 150), Image.Resampling.BOX))
    limit = 4 if thermal else 2
    spatial = float(np.percentile(small, 99) - np.percentile(small, 1))
    near_constant = (std <= limit and p99 - p1 <= 4 * limit) or dominant >= .995
    # Low contrast alone is review-only: water and nighttime images can be useful.
    review = not near_constant and (spatial < (80 if thermal else 25) or entropy < 3)
    return dict(std=round(std, 5), p01_p99=round(float(p99-p1), 5),
                spatial_range=round(spatial, 5), entropy_bits=round(entropy, 5),
                dominant_fraction=round(dominant, 6), low_information=bool(near_constant),
                quality_review=bool(review))

def inspect(rgb):
    flight, frame = rgb.stem.rsplit('_eo-', 1)
    thermal = SOURCE / 'thermal16' / (flight + '_thermal-' + frame + '.tiff')
    mask = SOURCE / 'annotations' / (flight + '_mask-' + frame + '.png')
    ground = flight.startswith(('big_bear_', 'arroyo_seco_'))
    row = dict(pair_id=flight+'_'+frame, flight=flight,
               rgb=str(rgb.relative_to(ROOT)), thermal=str(thermal.relative_to(ROOT)),
               annotation=str(mask.relative_to(ROOT)),
               altitude_status='below_60_ground_capture' if ground else 'uncertain',
               estimated_altitude_m='',
               altitude_evidence='Ground capture location documented in supplement' if ground else
               'No per-frame height; paper reports aerial footage mostly around 40m. Not evidence of >=60m.',
               altitude_source=SUPPLEMENT if ground else PAPER)
    try:
        for prefix, path in [('rgb', rgb), ('thermal', thermal)]:
            row.update({prefix+'_'+k:v for k,v in metrics(path, prefix=='thermal').items()})
        if not mask.exists():
            raise FileNotFoundError(str(mask))
        with Image.open(mask) as m, Image.open(rgb) as r:
            if m.size != r.size:
                raise ValueError('Mask/RGB size mismatch')
        row['quality_status'] = 'reject' if row['rgb_low_information'] or row['thermal_low_information'] else 'review' if row['rgb_quality_review'] or row['thermal_quality_review'] else 'pass'
        row['error'] = ''
    except Exception as exc:
        row['quality_status'] = 'reject'
        row['error'] = str(exc)
    return row

def sheet(rows, destination):
    rows = rows[:36]
    if not rows:
        return
    canvas = Image.new('RGB', (960, 180*((len(rows)+2)//3)), 'white')
    draw = ImageDraw.Draw(canvas)
    for i, row in enumerate(rows):
        x, y = (i%3)*320, (i//3)*180
        for j, key in enumerate(['rgb','thermal']):
            with Image.open(ROOT / row[key]) as im:
                if key == 'thermal':
                    a = np.asarray(im).astype(np.float32)
                    lo, hi = np.percentile(a,[1,99])
                    im = Image.fromarray((np.clip((a-lo)/max(hi-lo,1),0,1)*255).astype(np.uint8))
                im = im.convert('RGB'); im.thumbnail((158,120))
                canvas.paste(im,(x+j*160,y))
        title = row['pair_id']
        draw.text((x+2,y+122), title[:45], fill='black')
        draw.text((x+2,y+138), title[45:90], fill='black')
        draw.text((x+2,y+154), row['quality_status']+' / '+row['altitude_status'][:26], fill='black')
    canvas.save(destination)

def main():
    parser=argparse.ArgumentParser(description='Non-destructive paired RGB/thermal dataset filtering')
    parser.add_argument('--policy', choices=['audit','strict','aerial'],default='audit')
    args=parser.parse_args()
    out=ROOT/'dataset_filter'; out.mkdir(exist_ok=True)
    files=sorted((SOURCE/'color').glob('*.jpg'))
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows=list(pool.map(inspect,files))
    for row in rows:
        row['decision'] = 'exclude' if row['quality_status']=='reject' or row['altitude_status']=='below_60_ground_capture' else 'altitude_review'
        if args.policy=='aerial' and row['decision']=='altitude_review':
            row['decision']='retain_unverified_altitude'
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (out/'audit.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    for label, selected in [('excluded',[r for r in rows if r['decision']=='exclude']),('altitude_review',[r for r in rows if r['decision']=='altitude_review']),('retained',[r for r in rows if r['decision']=='retain_unverified_altitude'])]:
        with (out/(label+'.csv')).open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(selected)
    selected = [r for r in rows if r['decision']=='retain_unverified_altitude']
    if args.policy!='audit':
        target=out/('aerial_unverified' if args.policy=='aerial' else 'strict_60m')
        for folder in ['rgb','thermal_png16','annotations']:
            (target/folder).mkdir(parents=True,exist_ok=True)
        for row in selected:
            shutil.copy2(ROOT/row['rgb'], target/'rgb'/Path(row['rgb']).name)
            shutil.copy2(ROOT/row['annotation'], target/'annotations'/Path(row['annotation']).name)
            with Image.open(ROOT/row['thermal']) as image:
                dest=target/'thermal_png16'/(Path(row['thermal']).stem+'.png')
                image.save(dest)
                with Image.open(dest) as check:
                    if not np.array_equal(np.asarray(image),np.asarray(check)):
                        raise RuntimeError('Thermal PNG round-trip mismatch: '+str(dest))
    summary=dict(total_pairs=len(rows),policy=args.policy,decisions=dict(Counter(r['decision'] for r in rows)),
                 quality=dict(Counter(r['quality_status'] for r in rows)),
                 altitude=dict(Counter(r['altitude_status'] for r in rows)),exported_pairs=len(selected) if args.policy!='audit' else 0,
                 note='No frame has verified altitude >=60m. Strict policy exports zero images. Ground captures excluded from documented capture method; no invented per-image meter estimates.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    sheet([r for r in rows if r['altitude_status']=='below_60_ground_capture' and not r['error']][::9],out/'ground_examples.jpg')
    sheet(sorted([r for r in rows if not r['error']],key=lambda r:r['thermal_spatial_range']),out/'lowest_thermal_information.jpg')
    sheet(sorted([r for r in rows if not r['error']],key=lambda r:r['rgb_spatial_range']),out/'lowest_rgb_information.jpg')
    (out/'README.md').write_text('''# RGB / thermal filtering audit
Original dataset is preserved. audit.csv records paired decisions and raw quality measurements.

The dataset paper (section 3.2) reports aerial scenes mostly captured at 40m:
https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/08026.pdf
The supplement table S2 identifies Big Bear and Arroyo Seco as ground captures:
https://arxiv.org/html/2403.08997v2
Other frames remain altitude-uncertain. The 40m dataset description is not a per-frame height.
Neither monocular apparent object size nor uncalibrated depth establishes a reliable 60m cutoff.

Quality: RGB luminance and native uint16 thermal counts are assessed separately at full resolution.
Near-constant frames: std <=2 and p99-p1 <=8 for RGB; std <=4 and p99-p1 <=16 thermal; or >=99.5% in one quantization bin (1 RGB / 4 thermal counts).
One bad modality excludes its pair. Low spatial contrast or entropy is flagged for review, not automatically rejected. Thresholds are conservative heuristics, not sensor-calibrated SNR limits.
Thermal is non-radiometric: raw counts must not be interpreted as temperature.
Contact sheets stretch thermal for display only. Exports preserve all 16-bit values and validate every PNG by pixel equality.

Run from the workspace: python filter_dataset.py --policy audit
--policy strict exports only proven >=60m frames (currently none).
--policy aerial exports usable frames excluding documented ground captures; altitude is unverified and takeoff/landing can remain.
Both policies preserve paired RGB, thermal, and segmentation masks. No model training is performed.
''',encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    main()
