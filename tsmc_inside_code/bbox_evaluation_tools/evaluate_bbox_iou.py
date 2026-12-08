#!/usr/bin/env python
"""檢查原圖/GT/預測框對位，並以一對一配對計算 bbox IoU。"""
import argparse
import csv
import json
import math
import re
from datetime import datetime
from pathlib import Path


def norm(value):
    return re.sub(r'[^a-z0-9]', '', value.lower())


def extract_coords(node, parts):
    if not parts:
        return [node]
    if isinstance(node, list):
        return [value for child in node for value in extract_coords(child, parts)]
    if not isinstance(node, dict):
        return []
    # 同時支援巢狀 adc.object.coord 或字面鍵 "adc object coord"。
    found = []
    for key, value in node.items():
        if norm(key) == norm(''.join(parts)):
            found.append(value)
        elif norm(key) == norm(parts[0]):
            found.extend(extract_coords(value, parts[1:]))
    return found


def flatten_boxes(value):
    if isinstance(value, dict) and set(value) == {'0','1','2','3'}:
        return flatten_boxes([value[str(i)] for i in range(4)])
    if not isinstance(value, list):
        raise ValueError('coord 必須是 [x1,y1,x2,y2] 或多框陣列')
    if not value:
        return []
    if len(value) == 4 and all(isinstance(x, (float, int)) and not isinstance(x, bool) for x in value):
        return [list(map(float, value))]
    return [box for child in value for box in flatten_boxes(child)]


def validate_box(box, width, height, inclusive):
    if len(box) != 4 or not all(math.isfinite(x) for x in box):
        raise ValueError(f'框座標不是四個有限數值：{box}')
    x1, y1, x2, y2 = box
    max_x, max_y = (width-1, height-1) if inclusive else (width, height)
    if x1 < 0 or y1 < 0 or x2 > max_x or y2 > max_y or x2 < x1 or y2 < y1:
        raise ValueError(f'框超出 {width}x{height} 或角點順序錯誤：{box}')
    if not inclusive and (x2 == x1 or y2 == y1):
        raise ValueError(f'框面積為零：{box}')


def iou(a, b, inclusive=False):
    extra = 1 if inclusive else 0
    area = lambda r: (r[2]-r[0]+extra)*(r[3]-r[1]+extra)
    inter = max(0, min(a[2],b[2])-max(a[0],b[0])+extra)*max(0, min(a[3],b[3])-max(a[1],b[1])+extra)
    union = area(a)+area(b)-inter
    return inter/union if union else 0.0


def match_boxes(matrix, threshold):
    # 最大配對數：增廣路徑保證一個 GT 最多計一次 TP；非逐框貪心。
    owner = {}
    def augment(pred, visited):
        candidates = sorted(range(len(matrix[pred])), key=lambda g: matrix[pred][g], reverse=True)
        for gt in candidates:
            if matrix[pred][gt] < threshold or gt in visited:
                continue
            visited.add(gt)
            if gt not in owner or augment(owner[gt], visited):
                owner[gt] = pred
                return True
        return False
    for pred in range(len(matrix)):
        augment(pred, set())
    return sorted((pred,gt) for gt,pred in owner.items())


def write_csv(path, rows, fields):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predictions', type=Path, required=True, help='inference 的 predicted_bboxes.json')
    p.add_argument('--image-root', type=Path, help='原圖+同名 JSON 的根目錄；未指定使用匯出的原圖路徑')
    p.add_argument('--gt-path', default='adc.object.coord', help='JSON 鍵階層，以 . 分隔；忽略大小寫與空白底線')
    p.add_argument('--gt-space', choices=['pixels','normalized'], default='pixels')
    p.add_argument('--gt-width', type=int, help='若 GT 標在不同解析度，明確填標註畫布寬/高')
    p.add_argument('--gt-height', type=int)
    p.add_argument('--inclusive', action='store_true', help='角點為包含末端像素時面積使用 +1；預設連續座標')
    p.add_argument('--iou-threshold', type=float, default=.5)
    p.add_argument('--output-dir', type=Path, required=True)
    a = p.parse_args()
    try:
        from PIL import Image, ImageDraw, ImageOps
        Image.MAX_IMAGE_PIXELS = None
        if not 0 < a.iou_threshold <= 1:
            raise ValueError('IoU threshold 必須在 (0,1]')
        if (a.gt_width is None) != (a.gt_height is None):
            raise ValueError('gt-width/gt-height 必須同時提供')
        if a.gt_width is not None and (min(a.gt_width,a.gt_height) <= 0 or a.gt_space=='normalized'):
            raise ValueError('GT 畫布尺寸必須大於零，且不能與 normalized 同時使用')
        data=json.loads(a.predictions.read_text(encoding='utf-8-sig'))
        if data.get('coordinate_space') != 'original_image_pixels' or data.get('coordinate_format') != 'xyxy':
            raise ValueError('預測座標須為原圖 pixel xyxy')
        output=a.output_dir/datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
        (output/'overlays').mkdir(parents=True,exist_ok=False)
        prepared,errors,seen=[],[],set()
        for item in data['images']:
            if item['status'].upper().startswith('GOLDEN'):
                continue
            try:
                name=item['filename']
                if name in seen:raise ValueError('預測原圖名稱重複')
                seen.add(name)
                source=Path(item['source_path'])
                if a.image_root:
                    source=(a.image_root/name).resolve()
                    if not source.is_relative_to(a.image_root.resolve()):raise ValueError('圖片名超出 image-root')
                with Image.open(source) as im:
                    if im.getexif().get(274,1)!=1:raise ValueError('原圖有 EXIF 旋轉，需先確認與模型方向一致')
                    width,height=im.size
                if (width,height)!=(item['width'],item['height']):raise ValueError('原圖尺寸與預測紀錄不同')
                gt_file=source.with_suffix('.json')
                gt_data=json.loads(gt_file.read_text(encoding='utf-8-sig'))
                values=extract_coords(gt_data,a.gt_path.split('.'))
                if not values:raise ValueError(f'JSON 找不到 {a.gt_path}，不會當成無 GT')
                gt=[box for value in values for box in flatten_boxes(value)]
                for box in gt:
                    if a.gt_space=='normalized':
                        if any(x<0 or x>1 for x in box):raise ValueError('normalized 座標必須介於 0 和 1')
                        box[:]=[box[0]*width,box[1]*height,box[2]*width,box[3]*height]
                    elif a.gt_width is not None:
                        box[:]=[box[0]*width/a.gt_width,box[1]*height/a.gt_height,box[2]*width/a.gt_width,box[3]*height/a.gt_height]
                    validate_box(box,width,height,a.inclusive)
                pred=[list(map(float,b['xyxy'])) for b in item['boxes']]
                for box in pred:validate_box(box,width,height,a.inclusive)
                prepared.append((name,source,gt_file,width,height,pred,gt))
            except (OSError,ValueError,KeyError,TypeError) as e:
                errors.append(dict(filename=item.get('filename',''),error=str(e)))
        if errors:
            write_csv(output/'alignment_errors.csv',errors,['filename','error'])
            raise ValueError(f'有 {len(errors)} 張無法對位；請看 {output}/alignment_errors.csv，未產生整體指標')
        if not prepared:raise ValueError('沒有可評估的非 Golden 圖片')
        per_image,pairs,gt_best=[],[],[]
        tp_total=fp_total=fn_total=0
        matched_ious=[]
        for index,(name,source,gt_file,width,height,pred,gt) in enumerate(prepared,1):
            matrix=[[iou(pb,gb,a.inclusive) for gb in gt] for pb in pred]
            matches=match_boxes(matrix,a.iou_threshold)
            selected=set(matches)
            tp=len(matches);fp=len(pred)-tp;fn=len(gt)-tp
            tp_total+=tp;fp_total+=fp;fn_total+=fn
            matched_ious.extend(matrix[pr][g] for pr,g in matches)
            overlay=output/'overlays'/f'{index:06d}.jpg'
            per_image.append(dict(filename=name,source_path=str(source),gt_json=str(gt_file),width=width,height=height,
                                  pred_count=len(pred),gt_count=len(gt),tp=tp,fp=fp,fn=fn,overlay=str(overlay)))
            for pr,row in enumerate(matrix):
                for g,value in enumerate(row):pairs.append(dict(filename=name,pred_index=pr,gt_index=g,iou=value,matched=int((pr,g) in selected)))
            for g in range(len(gt)):
                gt_best.append(dict(filename=name,gt_index=g,best_iou=max((row[g] for row in matrix),default=0)))
            with Image.open(source) as im:
                image=im.convert('RGB');image.thumbnail((1600,1600));sx=image.width/width;sy=image.height/height
                draw=ImageDraw.Draw(image)
                for label,boxes,color in [('GT',gt,'lime'),('PRED',pred,'red')]:
                    for j,b in enumerate(boxes):
                        xy=(b[0]*sx,b[1]*sy,b[2]*sx,b[3]*sy);draw.rectangle(xy,outline=color,width=3);draw.text((xy[0],max(0,xy[1]-12)),f'{label} {j}',fill=color)
                canvas=Image.new('RGB',(image.width,image.height+35),'black');canvas.paste(image,(0,35));ImageDraw.Draw(canvas).text((5,8),'GT=green | PRED=red | verify alignment before interpreting IoU',fill='white');canvas.save(overlay)
            print(f'[{index}/{len(prepared)}] {name}: TP={tp} FP={fp} FN={fn}',flush=True)
        ratio=lambda x,y:x/y if y else None
        summary=dict(predictions=str(a.predictions.resolve()),image_count=len(prepared),effective_threshold=data.get('effective_threshold'),
                     gt_path=a.gt_path,gt_space=a.gt_space,gt_width=a.gt_width,gt_height=a.gt_height,
                     coordinate_convention='inclusive_pixel' if a.inclusive else 'continuous_xyxy',iou_threshold=a.iou_threshold,
                     matching='maximum-cardinality one-to-one, high-IoU edges visited first; not maximum summed IoU',
                     tp=tp_total,fp=fp_total,fn=fn_total,precision=ratio(tp_total,tp_total+fp_total),recall=ratio(tp_total,tp_total+fn_total),
                     matched_mean_iou=ratio(sum(matched_ious),len(matched_ious)),
                     gt_mean_best_iou=ratio(sum(r['best_iou'] for r in gt_best),len(gt_best)),
                     note='Check overlays first. GT mean best IoU includes missed GT as 0; matched mean only includes matches. Not mAP.')
        (output/'metrics.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
        (output/'metrics.txt').write_text('\n'.join(f'{k}: {v}' for k,v in summary.items()),encoding='utf-8')
        write_csv(output/'per_image.csv',per_image,list(per_image[0]))
        write_csv(output/'pairwise_iou.csv',pairs,['filename','pred_index','gt_index','iou','matched'])
        write_csv(output/'gt_best_iou.csv',gt_best,['filename','gt_index','best_iou'])
        print(f'結果：{output.resolve()}')
    except (OSError,ValueError,KeyError,TypeError,ImportError) as e:
        p.exit(1,f'ERROR：{e}\n')


if __name__=='__main__':main()
