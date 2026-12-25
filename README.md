# Biomedical Image Analysis: Verification, Validation and Risk Lab

**Can I trust this cell count?** This lab counts cell nuclei in microscope images, spoils the images on
purpose, and measures how often a wrong number would leave without a warning. Real public images,
13 requirements, 17 failure modes, for 0 €.

[![CI](https://github.com/rubak714/biomedical-image-vv-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/rubak714/biomedical-image-vv-lab/actions/workflows/ci.yml)
![Python 3.11 to 3.13](https://img.shields.io/badge/python-3.11%20to%203.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/pytorch-U--Net-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/opencv-classical%20methods-5C3EE8?logo=opencv&logoColor=white)
![Streamlit](https://img.shields.io/badge/streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Images: BBBC038, CC0](https://img.shields.io/badge/images-BBBC038%20%C2%B7%20CC0-0F766E)
![Not a medical device](https://img.shields.io/badge/not%20a-medical%20device-BE185D)
[![License: MIT](https://img.shields.io/badge/license-MIT-ff9900)](LICENSE)

![The same cells four times: human annotation, untouched, out of focus and with too few photons. Green outlines were released, red ones were stopped](docs/assets/examples.png)

<sub>Look closely at the second picture: it was released, and still a few nuclei have no green
outline. "Released" means probably good enough, not perfect.</sub>

> [!IMPORTANT]
> **This is an educational prototype, not a medical device.** It is not validated for clinical use and
> must not be used for a diagnosis. Claude, an AI assistant, wrote the code, and I say
> [exactly who did what](docs/AI_ASSISTANCE.md).

⏱️ **In a hurry?** Look at the [results](#-results), at the [requirement that is not met](#-the-honest-part)
and at the [risk table](docs/FMEA.md).

| 🔎 Understand | 🛠️ Use | ✅ Check |
|---|---|---|
| [The problem](#-the-problem) | [Start it](#-start-it) | [All results](docs/RESULTS.md) |
| [How it works](#-how-it-works) | [Dashboard](#-dashboard) | [Traceability](docs/TRACEABILITY.md) |
| [Decisions](#-decisions-and-their-price) | [Measure again](#-measure-everything-again) | [Risks](docs/FMEA.md) |
| [Engineering Footprints](#-rubaiyas-engineering-footprints) | | [Limits](#-limits) |

## 🧭 The problem

A program that counts cells always gives a number. It gives one for a sharp image, and it also gives one
when the lamp is weak, the focus is lost or dust lies on the glass. The number looks equally sure both
times.

In the life sciences, conclusions are built on such numbers. So the interesting question is not only
"how good is the method?" but also:

1. What happens to it when the image gets worse?
2. Does it notice when it is wrong?
3. Can I prove both, with limits that were fixed before the test?

## 🧩 How it works

![Block diagram: the image passes an input check, a neural network and a second method, and a quality gate that releases or stops the result](docs/assets/how-it-works.svg)

| Step | What happens |
|---|---|
| **Input check** | A file that is not a usable image is refused, with a reason |
| **Neural network** | A small U-Net sorts every pixel into inside, border or background. The border keeps neighbours apart |
| **Second method** | A classical method without any learning looks at the same image. Two different ways rarely make the same mistake |
| **Quality gate** | 19 warning signs give one estimate: how good is this result, probably? |
| **Released** | Count, size and a record with the fingerprint of the image and of the model |
| **Stopped** | No number at all, only the reasons in plain words |

## 📊 Results

<!-- results:start -->
| Question | Result |
|---|---|
| Requirements met | **8 of 13** |
| Nuclei found one by one, F1 on untouched images | **0.899** (Otsu: 0.768) |
| The same, average over all spoiled images | **0.810** (Otsu: 0.634, U-Net with clean training: 0.602) |
| Failed results stopped by the gate | **266 of 304** (87.5%) |
| Good results stopped by mistake | 411 of 1,346 (30.5%) |
| Wrong results among those that leave | **3.9%** instead of 18.4% |
| Broken inputs refused | 100% |
| Weak lamp noticed before the first wrong result | 100% of 261 simulated runs |
| Time per image on a CPU, 95th percentile | 0.53 s |
<!-- results:end -->

Measured on 50 images that were never used for training or tuning, each in 33 versions. A script writes
these numbers, nobody types them, and GitHub measures them again on another computer.
[All results](docs/RESULTS.md)

**F1** is 1 when every nucleus is found exactly once, and 0 when none is. A result under 0.70 counts as
failed.

![F1 against damage level for eight faults and three methods](docs/assets/robustness.svg)

## 🔍 The honest part

<!-- honest:start -->
**5 of 13 requirements are not met**, and I leave them in the table. Moving a limit after the test would be easy and worthless.

| Not met | Limit | Measured | Why |
|---|---|---|---|
| Median absolute count error on clean test images. | at most 5% | 5.4% | The network counts too few. Most missed nuclei are seen, but joined with a neighbour or badly outlined. The ones it does not see at all are mostly small |
| Share of failed results that the quality gate stops. | at least 90% | 87.5% | The limit was set on the tuning images, and new images were a little harder |
| Share of good results that the quality gate stops by mistake. | at most 10% | 30.5% | The gate is safe but too strict. This is the biggest open problem |
| Largest area error on drawn phantoms with known size. | at most 2% | 45.8% | The network has only seen the soft edges of a microscope and shrinks drawn discs with razor-sharp edges. The gate stopped all 20 of them |
| Share of stable runs with a false drift warning. | at most 5% | 7.8% | With only 20 images to learn what is normal, chance looks like drift too often |
<!-- honest:end -->

The gate shows the real conflict of such a system. Every step towards safety costs good results
([measured on the tuning images](docs/FOOTPRINTS.md#-the-price-of-safety)). I chose safety, because a
refused image costs another photo and a silent wrong number can cost a conclusion.

## 🚀 Start it

```bash
git clone https://github.com/rubak714/biomedical-image-vv-lab
cd biomedical-image-vv-lab
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev,dashboard]"
pytest
```

The 50 test images and the trained models are included, so nothing else has to be downloaded.

Measure one image, or see the state of all requirements:

```bash
vvlab analyse data/test/images/0bda515e370294ed94efd36bd53782288acacb040c171df2ed97fd691fc9d8fe.tif
vvlab status
```

## 🎛️ Dashboard

```bash
streamlit run dashboard.py
```

Choose an image, choose a fault, turn up the damage, and watch the moment when the gate says stop.

![Dashboard with an image out of focus, the result and the errors](docs/assets/dashboard.png)

## 🔁 Measure everything again

```bash
python scripts/study.py test         # 8,250 results, some minutes on four cores
python scripts/verify.py             # judge all 13 requirements
python scripts/documents.py          # write the numbers into the documents
```

## ⚠️ What could possibly go wrong?

An FMEA lists how something can fail, and rates how bad it is, how often it happens and whether anybody
notices. The last two are often guessed. Here **nine of 17 failure modes are rated from measurements**:
the study counts how often a fault ruins the result, and how often the gate notices.

Two risks stay open whatever the software does: somebody could use the result for a diagnosis, and a
completely new kind of image could get a confident wrong answer. [The whole table](docs/FMEA.md)

## 🧠 Decisions and their price

| Decision | Why | The price |
|---|---|---|
| Limits first, test second | a limit that is chosen afterwards always fits | a requirement can fail in public |
| Withhold the number of a stopped result | a number with a warning gets copied without the warning | the user has to take another image |
| Train with spoiled images | the first network had only seen good ones | training takes a little longer |
| Keep a simple second method | it cannot make the same learning mistakes | more to maintain |
| Safe gate instead of comfortable gate | a silent wrong number is worse than another photo | many good results are refused |

Alternatives and reasons: [decisions](docs/DECISIONS.md)

## 👣 Rubaiya's Engineering Footprints

The way to this lab, with its wrong turns. The [whole page](docs/FOOTPRINTS.md) takes five minutes.

| | |
|---|---|
| 🌱 **Curiosity Before Code** | Four questions, and what the experiments answered |
| 🏛️ **The Failure Museum** | The gate that nobody would have used, and the five looks that saw nothing new |
| 📉 **When the Data Disagrees With My Expectations** | A forecast, published before the test, next to the result |
| 💬 **Claude Suggested, Rubaiya Questioned** | Who asked for what, and what is still open |
| 🏥 **If This Were a Real Medical Device** | What would be missing, step by step |

## 🚧 Limits

- The faults are **simple models** of real microscope problems. No real microscope was used.
- 50 test images are few, and some come from the same experiments as the training images.
- The gate knows the eight faults from its training. When blur was hidden from it, it stopped only
  30% of the failed blurred results instead of 94%.
- One person's annotation is taken as the truth. People also disagree about nuclei.

More: [limits and next steps](docs/LIMITATIONS.md)

## 🙋 Who made this

I am Rubaiya. I have a B.Sc. in Electrical, Electronic and Communication Engineering and an M.Sc. in
Communication Systems and Networks, and I am a co-author of a
[scientific article about mitochondria in microscope images](https://doi.org/10.1016/j.bspc.2025.107762).
I chose this topic and the rules. Claude, an AI assistant, designed and wrote the code, the tests and the
first version of the documents. This repository contains nothing from the article.

What I have run and reviewed myself is in my [learning journal](docs/LEARNING_JOURNAL.md).

<details>
<summary>📁 Folders in this repository</summary>

```
requirements/    13 requirements with their limits
risk/            17 failure modes
src/vvlab/       input check, methods, faults, gate, drift warning, records
scripts/         training, study, tuning, verification, figures, documents
experiments/     what did not work
data/test/       50 public images with annotations
models/          two small networks and the gate
results/         every measured value
docs/            plan, results, risks, traceability, decisions, footprints
```

</details>

<details>
<summary>📖 Sources</summary>

- Images: [BBBC038v1](https://bbbc.broadinstitute.org/BBBC038), Broad Bioimage Benchmark Collection,
  Caicedo et al., [Nature Methods 2019](https://doi.org/10.1038/s41592-019-0612-7)
- Selection and split: [StarDist](https://github.com/stardist/stardist)
- Network idea: Ronneberger et al., [U-Net](https://arxiv.org/abs/1505.04597)
- Risk management: [ISO 14971:2019](https://www.iso.org/standard/72704.html)

</details>

[MIT License](LICENSE)
