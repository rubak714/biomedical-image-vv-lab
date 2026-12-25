# 📊 Results

<!-- Written by scripts/documents.py. Do not edit by hand. -->

50 test images, 33 versions of each, 1,650 results for every method. Computer: Linux x86_64, 2 threads, no graphics card. Model `aae5988e8c264377`.

## Requirements

| | Requirement | Limit | Measured |
|---|---|---|---|
| REQ-01 | Refuse unusable input with a reason code. | at least 100% | 100.0% ✅ met |
| REQ-02 | Mean object F1 (IoU 0.5) on clean test images. | at least 0.85 | 0.899 ✅ met |
| REQ-03 | Mean foreground Dice on clean test images. | at least 0.90 | 0.930 ✅ met |
| REQ-04 | Median absolute count error on clean test images. | at most 5% | 5.4% ❌ not met |
| REQ-05 | Largest loss of mean F1 over all eight faults at level 2. | at most 0.10 | 0.042 ✅ met |
| REQ-06 | Share of failed results that the quality gate stops. | at least 90% | 87.5% ❌ not met |
| REQ-07 | Share of good results that the quality gate stops by mistake. | at most 10% | 30.5% ❌ not met |
| REQ-08 | Share of repeated runs with a bit-identical result. | at least 100% | 100.0% ✅ met |
| REQ-09 | 95th percentile of time per image on a CPU. | at most 2.00 | 0.529 s ✅ met |
| REQ-10 | Largest area error on drawn phantoms with known size. | at most 2% | 45.8% ❌ not met |
| REQ-11 | Share of records that hold image hash, model hash, version, method, gate decision and research-use label. | at least 100% | 100.0% ✅ met |
| REQ-12 | Share of simulated ageing runs where the drift warning comes before the first failed result. | at least 90% | 100.0% ✅ met |
| REQ-13 | Share of stable runs with a false drift warning. | at most 5% | 7.8% ❌ not met |

## Five methods on untouched images

| Method | Object F1 | Area, Dice | Count error, median | Merged | Split | F1 on spoiled images |
|---|---|---|---|---|---|---|
| Otsu | 0.768 | 0.894 | 17.4% | 318 | 8 | 0.634 |
| Local threshold | 0.745 | 0.883 | 18.2% | 382 | 7 | 0.617 |
| Otsu and watershed | 0.830 | 0.892 | 6.3% | 198 | 39 | 0.677 |
| U-Net, clean training | 0.868 | 0.928 | 7.8% | 236 | 27 | 0.602 |
| **U-Net, spoiled training** | 0.899 | 0.930 | 5.4% | 167 | 35 | 0.810 |

**Count against the human count:** 2,236 found, 2,460 annotated. On average -7.0% per image, and 95% of the images are expected between -23.9% and +10.0%.

## Damage

![F1 against damage level](assets/robustness.svg)

F1 of the main method:

| Fault | Untouched | Level 1 | Level 2 | Level 3 | Level 4 |
|---|---|---|---|---|---|
| Camera noise | 0.899 | 0.884 | 0.873 | 0.823 | 0.613 |
| Too few photons | 0.899 | 0.884 | 0.870 | 0.837 | 0.777 |
| Out of focus | 0.899 | 0.897 | 0.890 | 0.786 | 0.487 |
| Dim lamp | 0.899 | 0.891 | 0.882 | 0.868 | 0.780 |
| Uneven light | 0.899 | 0.896 | 0.894 | 0.867 | 0.809 |
| Overexposed | 0.899 | 0.897 | 0.857 | 0.655 | 0.072 |
| Background haze | 0.899 | 0.896 | 0.892 | 0.883 | 0.869 |
| Dust and fibres | 0.899 | 0.889 | 0.886 | 0.849 | 0.769 |

## The quality gate

![Failed results stopped by the gate](assets/gate.svg)

| Images | Failed | Stopped | Good | Stopped by mistake |
|---|---|---|---|---|
| Untouched | 2 | 1 | 48 | 6 |
| Camera noise | 50 | 43 | 150 | 53 |
| Too few photons | 30 | 25 | 170 | 49 |
| Out of focus | 49 | 44 | 151 | 64 |
| Dim lamp | 26 | 19 | 174 | 34 |
| Uneven light | 27 | 24 | 173 | 49 |
| Overexposed | 84 | 80 | 116 | 38 |
| Background haze | 14 | 10 | 186 | 46 |
| Dust and fibres | 22 | 20 | 178 | 72 |

95% intervals: 83.3% to 90.8% of the failed results are stopped, and 28.1% to 33.0% of the good ones. The 33 versions of one image are related, so the true uncertainty is larger than these intervals.

## The weak lamp

In 400 simulated runs of 80 images, 261 reached a wrong result. The warning came first in 100.0% of them, typically 35 images earlier. False warnings with a stable lamp: 7.8%.
