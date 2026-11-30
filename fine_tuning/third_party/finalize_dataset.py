from pathlib import Path
import csv,json,shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'dataset_filter'
# Inclusive filename frame-number ranges, selected from visual sequence review.
# These are aerial-view decisions, not numeric altitude estimates.
RANGES={
 '2022-05-15_ColoradoRiver_flight1':(1980,37620),
 '2022-05-15_ColoradoRiver_flight2':(1610,5417),
 '2022-05-15_ColoradoRiver_flight3':(1698,10188),
 '2022-05-15_ColoradoRiver_flight4':(4318,13270),
 '2022-12-20_Castaic_Lake_flight1':(887,45789),
 '2022-12-20_Castaic_Lake_flight2':(753,2373),
 '2022-12-20_Castaic_Lake_flight3':(5767,49402),
 '2022-12-20_Castaic_Lake_flight4':(980,50630),
 'caltech_duck_ONR_2023-03-21-09-59-39':(3542,47922),
 'caltech_duck_ONR_2023-03-21-14-06-04':(2478,45242),
 'caltech_duck_ONR_2023-03-22-08-44-31':(1944,54020),
 'caltech_duck_ONR_2023-03-22-14-41-46':(2941,35087),
}

def export(row):
    target=OUT/'aerial_filtered'
    rgb=ROOT/row['rgb']; mask=ROOT/row['annotation']; thermal=ROOT/row['thermal']
    shutil.copy2(rgb,target/'rgb'/rgb.name)
    shutil.copy2(mask,target/'annotations'/mask.name)
    dest=target/'thermal_png16'/(thermal.stem+'.png')
    with Image.open(thermal) as image:
        image.save(dest)
        with Image.open(dest) as check:
            if check.mode not in ('I;16','I') or not np.array_equal(np.asarray(image),np.asarray(check)):
                raise RuntimeError('PNG pixel verification failed: '+str(dest))
    row['export_rgb']=str((target/'rgb'/rgb.name).relative_to(ROOT))
    row['export_thermal']=str(dest.relative_to(ROOT))
    row['export_annotation']=str((target/'annotations'/mask.name).relative_to(ROOT))
    return row

def main():
    with (OUT/'audit.csv').open(newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f))
    for row in rows:
        flight=row['flight']; frame=int(Path(row['rgb']).stem.rsplit('_eo-',1)[1])
        if row['quality_status']=='reject': reason='low_information_or_invalid_pair'
        elif flight.startswith(('big_bear_','arroyo_seco_')): reason='documented_ground_capture'
        elif flight.startswith('caltech-coregistered-nature-dataset_'): reason='ground_sequence_visual_review'
        elif flight=='caltech_duck_ONR_2023-03-22-14-31-06': reason='ground_sequence_visual_review'
        elif flight not in RANGES: reason='unreviewed_sequence'
        elif not RANGES[flight][0] <= frame <= RANGES[flight][1]: reason='ground_or_low_takeoff_landing_visual_review'
        else: reason='useful_aerial_view_altitude_unverified'
        row['decision']='retain' if reason=='useful_aerial_view_altitude_unverified' else 'exclude'
        row['decision_reason']=reason
        row['estimated_altitude_m']=''
        row['altitude_status']='unverified_not_a_60m_filter'
    target=OUT/'aerial_filtered'
    for folder in ['rgb','thermal_png16','annotations']: (target/folder).mkdir(parents=True,exist_ok=True)
    selected=[r for r in rows if r['decision']=='retain']
    print('Exporting '+str(len(selected))+' RGB / uint16 PNG / mask triples',flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i,_ in enumerate(pool.map(export,selected),1):
            if i%200==0: print('Exported and verified '+str(i),flush=True)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    for filename,subset in [('final_manifest.csv',rows),('retained.csv',selected),('excluded.csv',[r for r in rows if r['decision']=='exclude'])]:
        with (OUT/filename).open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(subset)
    summary=dict(total_pairs=len(rows),retained_pairs=len(selected),excluded_pairs=len(rows)-len(selected),
        reasons=dict(Counter(r['decision_reason'] for r in rows)),
        quality=dict(Counter(r['quality_status'] for r in rows)),
        verified_png_roundtrips=len(selected),
        policy='Revised user request: remove ground views; retain useful aerial imagery. No minimum altitude assertion.',
        original_files_modified=False)
    (OUT/'final_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    (OUT/'visual_ranges.json').write_text(json.dumps(RANGES,indent=2),encoding='utf-8')
    with (OUT/'README.md').open('a',encoding='utf-8') as f:
        f.write('\n## Final revised policy and export\nThe user revised the request to remove ground views and retain useful aerial images.\nRun `python finalize_dataset.py` after `python filter_dataset.py --policy audit`.\n`aerial_filtered/rgb`, `aerial_filtered/thermal_png16`, and `aerial_filtered/annotations` contain the paired training data.\n`final_manifest.csv` and `final_summary.json` are authoritative final results; audit.csv and summary.json describe the preliminary quality audit.\n`visual_ranges.json` records inclusive filename-number keep ranges. Ground and low takeoff/landing decisions are visual heuristics, not measured altitudes. Boundary choices are approximate. All listed aerial sequences were sampled for scene context; flight beginnings/endings were reviewed in detail. No claim of exhaustive visual review of every retained frame.\nNo frames met the conservative near-constant rejection rule. This does not imply every frame has rich semantic information.\nThermal PNGs retain native single-channel uint16 values; RGB and masks are copied unchanged. Every PNG was compared pixel-for-pixel against its TIFF source.\nNo train/validation split has been created. Use flight/location groups when splitting to avoid adjacent-frame leakage.\n')
    print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__': main()
