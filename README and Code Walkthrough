# Part B: Faster R-CNN Inference (PyTorch / torchvision)

## 1. Setup
```
python -m venv venv && venv\Scripts\activate      (Windows)   |  source venv/bin/activate (Mac/Linux)
pip install -r requirements.txt
```
Repository used: https://github.com/pytorch/vision (torchvision). Model: `fasterrcnn_resnet50_fpn`
(ResNet-50 + FPN backbone, trained on COCO, 91 class ids / 80 real classes).
Weights (~160 MB) download automatically on the first run and are cached in `~/.cache/torch/hub/checkpoints`.

Key files in the cloned repo (`torchvision/models/detection/`):
- `faster_rcnn.py`  – FasterRCNN class, `fasterrcnn_resnet50_fpn()` builder, weight URLs, TwoMLPHead, FastRCNNPredictor
- `rpn.py`          – RegionProposalNetwork, AnchorGenerator (anchors, objectness, proposal filtering + NMS)
- `roi_heads.py`    – RoIHeads (RoIAlign pooling, class/box heads, score filter, per-class NMS)
- `transform.py`    – GeneralizedRCNNTransform (resize + normalize + batching)
- `_utils.py`, `torchvision/ops/boxes.py` – box encode/decode, `batched_nms`

## 2. Run
```
# put 10+ varied images in input_images/
python detect.py --input input_images --output results --threshold 0.5
python detect.py --input input_images --output results --compare 0.3 0.5 0.8   # threshold experiment
```
Outputs: annotated PNGs in `results/` plus `summary.csv` (image, threshold, count, detections).

## 3. Code understanding: where each step happens
| Step | In `detect.py` | What happens inside torchvision |
|---|---|---|
| Model architecture | `fasterrcnn_resnet50_fpn(...)` in `load_model` | Builds ResNet-50+FPN backbone, AnchorGenerator, RPN, RoIHeads (`faster_rcnn.py`) |
| Pretrained weights | `weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT` | Downloads and loads COCO state_dict; `.eval()` switches to inference mode |
| Preprocessing | `read_image` + `weights.transforms()` | uint8 -> float [0,1]; inside the model `GeneralizedRCNNTransform` resizes (min side 800) and normalizes with ImageNet mean/std |
| Forward pass | `model([x])` under `torch.no_grad()` | Backbone -> feature maps -> RPN -> RoI Align -> box head |
| Prediction generation | `out = {boxes, labels, scores}` | `RoIHeads.postprocess_detections` |
| Bounding-box processing | (inside model) | Anchors + RPN deltas -> proposals; head deltas applied via `box_coder.decode`; boxes clipped to image and rescaled to original size |
| Confidence filtering | `scores >= thr` in `filter_and_draw` | Model already drops scores < `box_score_thresh` (0.05); we apply our own threshold on top |
| NMS | `model.roi_heads.nms_thresh` (default 0.5) | RPN: NMS on proposals (0.7). Final: class-wise `batched_nms` in `roi_heads.py` |
| Visualization | `draw_bounding_boxes` + `write_png` | Draws box, "label score" text, saves PNG |

### How one image flows through the pipeline (say this in the demo)
1. Read image, convert to a float tensor.
2. Resize/normalize. The backbone (ResNet-50+FPN) produces multi-scale feature maps.
3. The RPN places anchors on every feature-map cell and predicts objectness + box offsets. The best ~1000 are kept after NMS (0.7) as proposals.
4. RoI Align crops each proposal from the feature maps into a fixed 7x7 grid.
5. The box head (2 FC layers) predicts class scores + refined box offsets per proposal.
6. Boxes are decoded, low scores (<0.05) removed, per-class NMS (0.5) applied, at most 100 detections kept.
7. `detect.py` filters by your threshold, draws boxes with labels and scores, and saves the image.

## 4. Experiment log (fill in after running)
| Experiment | Images used | Observation | Likely reason |
|---|---|---|---|
| Multiple objects (street, kitchen) | | | |
| Small vs large objects | | | Small objects have few feature-map pixels; stride loses detail |
| Threshold 0.3 vs 0.5 vs 0.8 | | Low: more boxes, more false positives. High: cleaner, but misses | Precision/recall trade-off |
| Wrong or missed detections | | | Occlusion, unusual pose, poor light, class not in COCO, similar-looking classes |

Include at least 5 annotated outputs from `results/` in your slides.

## 5. Demo checklist
1. Show the GitHub repo (pytorch/vision) and open `faster_rcnn.py`, `rpn.py`, `roi_heads.py`.
2. Show `load_model()` and explain weight loading.
3. Point to the input folder and run `detect.py`.
4. Open the results; explain boxes, labels, scores.
5. Re-run with `--threshold 0.3` and `0.8`; show the difference.
