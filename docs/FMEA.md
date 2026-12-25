# ⚠️ What could possibly go wrong?

<!-- Written by scripts/documents.py. Do not edit by hand. -->

Educational exercise. Severity is my judgement of what a wrong number would do to a research conclusion. A manufacturer would rate harm to people with clinical experts.

The usual FMEA multiplies severity, occurrence and detection. Two of them are normally guessed. Here they come from the test wherever 📏 stands, and from judgement where 💭 stands.

| ID | Failure mode | | S | O and D before | RPN before | O and D after | RPN after | Control |
|---|---|---|---|---|---|---|---|---|
| FM-17 | A new kind of image, for example tissue in colour, gets a confident wrong answer | 💭 | 9 | 6, 10 | 540 | 6, 8 | **432** | None that is proven. This risk stays open |
| FM-06 | Blur melts nuclei together | 📏 | 9 | 8, 10 | 720 | 6, 5 | **270** | Training with blur, sharpness sign in the gate |
| FM-07 | A weak lamp hides dim nuclei | 📏 | 9 | 8, 10 | 720 | 4, 6 | **216** | Quality gate and drift warning |
| FM-04 | Camera noise is taken for nuclei | 📏 | 7 | 8, 10 | 560 | 6, 5 | **210** | Training with noise, quality gate |
| FM-05 | Too few photons tear nuclei apart | 📏 | 7 | 8, 10 | 560 | 6, 5 | **210** | Training with photon noise, quality gate |
| FM-09 | Overexposure swells and joins nuclei | 📏 | 9 | 9, 10 | 810 | 7, 3 | **189** | Clipping sign in the gate |
| FM-03 | Touching nuclei are counted as one | 💭 | 7 | 8, 9 | 504 | 4, 6 | **168** | The network learns the border as its own class |
| FM-10 | Haze fills the gaps between nuclei | 📏 | 7 | 8, 10 | 560 | 4, 6 | **168** | Training with haze, quality gate |
| FM-02 | Nuclei are missed although the image is fine | 📏 | 7 | 7, 10 | 490 | 3, 7 | **147** | Trained network, checked by a second method |
| FM-08 | Uneven light turns background into a nucleus | 📏 | 7 | 9, 10 | 630 | 4, 5 | **140** | Training with uneven light, quality gate |
| FM-12 | The gate stops good results until people ignore it | 💭 | 7 | 7, 5 | 245 | 5, 4 | **140** | A limit for good results that are refused, reasons in plain words |
| FM-16 | Somebody uses the result for a diagnosis | 💭 | 10 | 3, 9 | 270 | 2, 7 | **140** | Research label in every record. A label can be ignored, so this risk stays open |
| FM-11 | Dust is counted as a nucleus | 📏 | 4 | 8, 10 | 320 | 4, 4 | **64** | Training with dust, second method |
| FM-15 | The scoring itself is wrong | 💭 | 9 | 4, 9 | 324 | 2, 3 | **54** | Phantoms with a known answer, cases counted by hand |
| FM-13 | Another model or version is used and nobody notices | 💭 | 7 | 5, 9 | 315 | 2, 2 | **28** | Image hash, model hash and version in every record |
| FM-14 | The answer is too slow, so people skip the check | 💭 | 4 | 4, 3 | 48 | 2, 2 | **16** | Time limit is tested |
| FM-01 | A file that is not a usable image gets a number | 💭 | 7 | 5, 9 | 315 | 1, 2 | **14** | Input check with reason codes |

**Before** means plain Otsu without a gate. **After** means the trained network with the gate.

## Scales

- **Severity:** 1 no effect, 4 repeat the measurement, 7 wrong research conclusion, 9 wrong conclusion that looks right, 10 harm to a person
- **Occurrence:** from the measured share of failed results while the fault is present at level 1 to 3: over 50% is 9, 30% is 8, 20% is 7, 10% is 6, 5% is 4, 2% is 3, below 2
- **Detection:** from the measured share of failed results that the gate stops: 99% is 2, 95% is 3, 90% is 4, 80% is 5, 60% is 6, 40% is 7, 20% is 8, below 9. Without a gate it is 10

Occurrence counts how often a fault ruins the result once it is there. How often real microscopes have this fault is not known here.

## What this exercise is not

ISO 14971 asks for the probability and the severity of **harm to people**, and for a decision about the remaining risk against the benefit. An FMEA looks at failures of parts and at how easily they are detected. It can feed a risk file, but it does not replace one. A low RPN is also no permission: FM-16 and FM-17 stay open whatever the product says.
